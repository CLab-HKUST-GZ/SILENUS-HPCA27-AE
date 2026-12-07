import os
import sys
import types
from types import MethodType

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM


SPARSE_ATTN_ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2] / "simulator" / "fig14a" / "software" / "research")
MINFERENCE_ROOT = os.path.join(SPARSE_ATTN_ROOT, "MInference")
for _path in (os.path.join(MINFERENCE_ROOT, "minference"), MINFERENCE_ROOT, SPARSE_ATTN_ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)


_TILELANG_STUBBED = False
try:
    import tilelang as _tilelang  # noqa: F401
except ModuleNotFoundError:
    _TILELANG_STUBBED = True
    tilelang_stub = types.ModuleType("tilelang")
    tilelang_language_stub = types.ModuleType("tilelang.language")

    def _missing_tilelang(*args, **kwargs):
        raise ImportError("tilelang is required only for MInference LeanK; install tilelang or use kv_type=dense")

    tilelang_stub.compile = _missing_tilelang
    tilelang_stub.jit = _missing_tilelang
    tilelang_language_stub.symbolic = _missing_tilelang
    sys.modules["tilelang"] = tilelang_stub
    sys.modules["tilelang.language"] = tilelang_language_stub

from minference import MInference  # noqa: E402
from minference.modules import kvcompression as _minference_kvcompression  # noqa: E402
from minference.modules.minference_forward import minference_prefill_forward  # noqa: E402
import minference.patch as _minference_patch  # noqa: E402


_orig_dynamic_cache_with_repeat_init = _minference_kvcompression.DynamicCacheWithRepeat.__init__


def _dynamic_cache_with_repeat_init_compat(self, config, *args, **kwargs):
    _orig_dynamic_cache_with_repeat_init(self, config, *args, **kwargs)
    if not hasattr(self, "key_cache"):
        self.key_cache = []
    if not hasattr(self, "value_cache"):
        self.value_cache = []
    if not hasattr(self, "_seen_tokens"):
        self._seen_tokens = 0


_minference_kvcompression.DynamicCacheWithRepeat.__init__ = _dynamic_cache_with_repeat_init_compat


def _forward_llama_decoder_layer_transformers_4_5x(
    self,
    hidden_states: torch.Tensor,
    attention_mask=None,
    position_ids=None,
    past_key_value=None,
    past_key_values=None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position=None,
    position_embeddings=None,
    chunk_size: int = 96_000,
    **kwargs,
):
    if past_key_value is None:
        past_key_value = past_key_values
    residual = hidden_states.clone()
    _, seq_len, _ = hidden_states.shape
    if chunk_size == -1:
        chunk_size = seq_len

    for start_idx in range(0, seq_len, chunk_size):
        end_idx = min(seq_len, start_idx + chunk_size)
        hidden_states[:, start_idx:end_idx, :] = self.input_layernorm(
            hidden_states[:, start_idx:end_idx, :]
        )

    attention_outputs = self.self_attn(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_value=past_key_value,
        output_attentions=output_attentions,
        use_cache=use_cache,
        cache_position=cache_position,
        position_embeddings=position_embeddings,
        **kwargs,
    )
    hidden_states = attention_outputs[0]
    if residual.device != hidden_states.device:
        residual = residual.to(hidden_states.device)
    hidden_states = residual + hidden_states

    for start_idx in range(0, seq_len, chunk_size):
        end_idx = min(seq_len, start_idx + chunk_size)
        part_hidden_states = hidden_states[:, start_idx:end_idx, :].clone()
        part_hidden_states = self.post_attention_layernorm(part_hidden_states)
        part_hidden_states = self.mlp(part_hidden_states)
        hidden_states[:, start_idx:end_idx, :] += part_hidden_states

    return hidden_states


_minference_patch.forward_llama_decoder_layer = _forward_llama_decoder_layer_transformers_4_5x


LLAMA31_MINFERENCE_MODEL_NAME = "meta-llama/Meta-Llama-3.1-8B-Instruct"
LLAMA31_MINFERENCE_CONFIG = os.path.join(
    MINFERENCE_ROOT,
    "minference",
    "configs",
    "Llama_3.1_8B_Instruct_128k_kv_out_v32_fit_o_best_pattern_v2.json",
)
GLM4_MINFERENCE_MODEL_NAME = "THUDM/glm-4-9b-chat-1m"
GLM4_MINFERENCE_CONFIG = os.path.join(
    MINFERENCE_ROOT,
    "minference",
    "configs",
    "GLM_4_9B_1M_instruct_kv_out_v32_fit_o_best_pattern.json",
)


def _patch_with_minference(model, default_model_name: str, default_config_path: str):
    attn_type = os.environ.get("MINFERENCE_ATTN_TYPE", "minference")
    model_name = os.environ.get("MINFERENCE_MODEL_NAME", default_model_name)
    config_path = os.environ.get("MINFERENCE_CONFIG_PATH", default_config_path)
    starting_layer = int(os.environ.get("MINFERENCE_STARTING_LAYER", "-1"))
    kv_type = os.environ.get("MINFERENCE_KV_TYPE", "dense")
    is_search = os.environ.get("MINFERENCE_IS_SEARCH", "0").lower() in ("1", "true", "yes")
    if kv_type == "leank" and _TILELANG_STUBBED:
        raise ImportError("MINFERENCE_KV_TYPE=leank requires tilelang, but tilelang is not installed")

    if attn_type == "minference" and not is_search and not os.path.exists(config_path):
        raise FileNotFoundError(f"MInference config not found: {config_path}")
    if is_search:
        os.makedirs(os.path.dirname(os.path.abspath(config_path)), exist_ok=True)

    print(
        "[MInference] patch model: "
        f"attn_type={attn_type} model_name={model_name} config_path={config_path} "
        f"starting_layer={starting_layer} kv_type={kv_type} is_search={is_search}",
        flush=True,
    )
    return MInference(
        attn_type=attn_type,
        model_name=model_name,
        config_path=config_path,
        starting_layer=starting_layer,
        kv_type=kv_type,
        is_search=is_search,
    )(model)


def _allow_glm_input_ids_validation(model):
    original_validate = model._validate_model_kwargs

    def _validate_model_kwargs_compat(self, model_kwargs):
        try:
            return original_validate(model_kwargs)
        except ValueError as exc:
            message = str(exc)
            if "['input_ids']" in message and "not used by the model" in message:
                reduced = dict(model_kwargs)
                reduced.pop("input_ids", None)
                return original_validate(reduced)
            raise

    model._validate_model_kwargs = MethodType(_validate_model_kwargs_compat, model)
    return model


def _patch_glm_generation_compat(model):
    if not hasattr(model, "_supports_cache_class"):
        model._supports_cache_class = False
    if not hasattr(model, "_supports_static_cache"):
        model._supports_static_cache = False
    num_layers = getattr(getattr(model, "config", None), "num_layers", None)
    if num_layers is not None:
        layers = getattr(getattr(getattr(model, "transformer", None), "encoder", None), "layers", None)
        if layers is not None:
            for layer in layers:
                attention = getattr(layer, "self_attention", None)
                if attention is not None:
                    attention._minference_num_hidden_layers = num_layers
    return model


def _glm_apply_rotary_pos_emb(attention, states, rotary_pos_emb):
    apply_rotary_pos_emb = attention.__class__.forward.__globals__["apply_rotary_pos_emb"]
    return apply_rotary_pos_emb(states, rotary_pos_emb)


def _glm_dense_attention(query_layer, key_layer, value_layer, attention_mask):
    if attention_mask is None and query_layer.shape[2] == key_layer.shape[2]:
        return F.scaled_dot_product_attention(query_layer, key_layer, value_layer, is_causal=True)
    if attention_mask is not None:
        if attention_mask.dtype != torch.bool:
            attention_mask = attention_mask.to(torch.bool)
        if attention_mask.ndim == 2:
            attention_mask = attention_mask[:, None, None, :]
        else:
            attention_mask = ~attention_mask
    return F.scaled_dot_product_attention(query_layer, key_layer, value_layer, attention_mask)


def _normalize_glm_kv_cache(kv_cache):
    if kv_cache is None:
        return None
    if torch.is_tensor(kv_cache):
        if kv_cache.ndim >= 2 and kv_cache.shape[0] == 1 and kv_cache.shape[1] == 2:
            kv_cache = kv_cache.squeeze(0)
        if kv_cache.ndim >= 1 and kv_cache.shape[0] == 2:
            return kv_cache[0], kv_cache[1]
        return None
    if isinstance(kv_cache, (list, tuple)):
        if len(kv_cache) == 2:
            cache_k, cache_v = kv_cache
            if cache_k is None or cache_v is None:
                return None
            return cache_k, cache_v
        if len(kv_cache) == 1:
            return _normalize_glm_kv_cache(kv_cache[0])
    return None


def _glm_minference_context(attention, query_layer, key_layer, value_layer, attention_mask):
    q_len = query_layer.shape[2]
    kv_len = key_layer.shape[2]
    if attention_mask is not None or q_len == 1 or kv_len != q_len:
        return _glm_dense_attention(query_layer, key_layer, value_layer, attention_mask)

    prefill_kwargs = {
        "attention_mask": attention_mask,
        "layer_idx": int(getattr(attention, "_minference_layer_idx", attention.layer_number - 1)),
        "num_hidden_layers": int(getattr(attention, "_minference_num_hidden_layers")),
        "attn_forward_config": getattr(attention, "_minference_attn_forward_config"),
    }
    return minference_prefill_forward(query_layer, key_layer, value_layer, prefill_kwargs)


def _glm_minference_attention_forward(self, hidden_states, attention_mask, rotary_pos_emb, kv_cache=None, use_cache=True):
    if not getattr(self, "_minference_logged", False):
        print(
            f"running glm minference prefill-only layer={getattr(self, '_minference_layer_idx', self.layer_number - 1)}",
            flush=True,
        )
        self._minference_logged = True

    mixed_x_layer = self.query_key_value(hidden_states)

    if self.multi_query_attention:
        query_layer, key_layer, value_layer = mixed_x_layer.split(
            [
                self.num_attention_heads_per_partition * self.hidden_size_per_attention_head,
                self.num_multi_query_groups_per_partition * self.hidden_size_per_attention_head,
                self.num_multi_query_groups_per_partition * self.hidden_size_per_attention_head,
            ],
            dim=-1,
        )
        query_layer = query_layer.view(
            query_layer.size()[:-1]
            + (self.num_attention_heads_per_partition, self.hidden_size_per_attention_head)
        )
        key_layer = key_layer.view(
            key_layer.size()[:-1]
            + (self.num_multi_query_groups_per_partition, self.hidden_size_per_attention_head)
        )
        value_layer = value_layer.view(
            value_layer.size()[:-1]
            + (self.num_multi_query_groups_per_partition, self.hidden_size_per_attention_head)
        )
    else:
        new_tensor_shape = mixed_x_layer.size()[:-1] + (
            self.num_attention_heads_per_partition,
            3 * self.hidden_size_per_attention_head,
        )
        mixed_x_layer = mixed_x_layer.view(*new_tensor_shape)
        query_layer, key_layer, value_layer = torch.split(
            mixed_x_layer,
            self.hidden_size_per_attention_head,
            dim=-1,
        )

    query_layer, key_layer, value_layer = [x.transpose(1, 2) for x in (query_layer, key_layer, value_layer)]

    if rotary_pos_emb is not None:
        query_layer = _glm_apply_rotary_pos_emb(self, query_layer, rotary_pos_emb)
        key_layer = _glm_apply_rotary_pos_emb(self, key_layer, rotary_pos_emb)

    normalized_kv_cache = _normalize_glm_kv_cache(kv_cache)
    is_prefill = normalized_kv_cache is None and query_layer.shape[2] > 1
    if normalized_kv_cache is not None:
        cache_k, cache_v = normalized_kv_cache
        key_layer = torch.cat((cache_k, key_layer), dim=2)
        value_layer = torch.cat((cache_v, value_layer), dim=2)
    if use_cache:
        if normalized_kv_cache is None:
            kv_cache = torch.cat(
                (key_layer.unsqueeze(0).unsqueeze(0), value_layer.unsqueeze(0).unsqueeze(0)),
                dim=1,
            )
        else:
            kv_cache = (key_layer, value_layer)
    else:
        kv_cache = None

    if self.multi_query_attention:
        key_layer = key_layer.unsqueeze(2)
        key_layer = key_layer.expand(
            -1,
            -1,
            self.num_attention_heads_per_partition // self.num_multi_query_groups_per_partition,
            -1,
            -1,
        )
        key_layer = key_layer.contiguous().view(
            key_layer.size()[:1] + (self.num_attention_heads_per_partition,) + key_layer.size()[3:]
        )
        value_layer = value_layer.unsqueeze(2)
        value_layer = value_layer.expand(
            -1,
            -1,
            self.num_attention_heads_per_partition // self.num_multi_query_groups_per_partition,
            -1,
            -1,
        )
        value_layer = value_layer.contiguous().view(
            value_layer.size()[:1] + (self.num_attention_heads_per_partition,) + value_layer.size()[3:]
        )

    if is_prefill:
        context_layer = _glm_minference_context(self, query_layer, key_layer, value_layer, attention_mask)
    else:
        context_layer = _glm_dense_attention(query_layer, key_layer, value_layer, attention_mask)

    context_layer = context_layer.transpose(1, 2).contiguous()
    context_layer = context_layer.reshape(context_layer.size()[:-2] + (self.projection_size,))
    output = self.dense(context_layer)
    return output, kv_cache


def _patch_chatglm_with_minference_prefill(model, default_config_path: str):
    config_path = os.environ.get("MINFERENCE_CONFIG_PATH", default_config_path)
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"MInference config not found: {config_path}")
    import json

    with open(config_path, "r", encoding="utf-8") as f:
        best_pattern = json.load(f)
    attn_forward_config = {
        "best_pattern": best_pattern,
        "starting_layer": int(os.environ.get("MINFERENCE_STARTING_LAYER", "-1")),
        "config_path": config_path,
        "is_search": False,
    }

    layers = getattr(getattr(getattr(model, "transformer", None), "encoder", None), "layers", None)
    if layers is None:
        raise RuntimeError("Expected a ChatGLM model with transformer.encoder.layers")

    patched = 0
    for idx, layer in enumerate(layers):
        attention = getattr(layer, "self_attention", None)
        if attention is None:
            continue
        attention._minference_layer_idx = idx
        attention._minference_num_hidden_layers = len(layers)
        attention._minference_attn_forward_config = attn_forward_config
        attention.forward = MethodType(_glm_minference_attention_forward, attention)
        patched += 1

    if patched == 0:
        raise RuntimeError("No ChatGLM self_attention modules were patched with MInference attention")
    print(f"[MInference-GLM] patched {patched} attention layers with prefill-only MInference.", flush=True)
    return model


class LlamaForCausalLMMInference:
    """Proxy loader that applies the official MInference prefill patch to Llama."""

    @classmethod
    def from_pretrained(cls, model_name, **kwargs):
        kwargs.setdefault("attn_implementation", "flash_attention_2")
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        return _patch_with_minference(model, LLAMA31_MINFERENCE_MODEL_NAME, LLAMA31_MINFERENCE_CONFIG)


class ChatGLMForCausalLMMInference:
    """Proxy loader that applies the official MInference prefill patch to ChatGLM."""

    @classmethod
    def from_pretrained(cls, model_name, **kwargs):
        kwargs.setdefault("attn_implementation", "flash_attention_2")
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        return _patch_chatglm_with_minference_prefill(model, GLM4_MINFERENCE_CONFIG)
