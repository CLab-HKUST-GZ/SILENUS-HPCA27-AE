import os
import sys
from types import MethodType

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM


SPARSE_ATTN_ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2] / "simulator" / "fig14a" / "software" / "research")
XATTENTION_ROOT = os.path.join(SPARSE_ATTN_ROOT, "x-attention")
BLOCK_SPARSE_ATTN_ROOT = os.path.join(SPARSE_ATTN_ROOT, "prism", "Block-Sparse-Attention")
for path in (SPARSE_ATTN_ROOT, XATTENTION_ROOT, BLOCK_SPARSE_ATTN_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

XATTN_STRIDE = int(os.environ.get("XATTN_STRIDE", "16"))
XATTN_THRESHOLD = float(os.environ.get("XATTN_THRESHOLD", "0.9"))
XATTN_BLOCK_SIZE = int(os.environ.get("XATTN_BLOCK_SIZE", "128"))
XATTN_CHUNK_SIZE = int(os.environ.get("XATTN_CHUNK_SIZE", "2048"))
XATTN_STARTING_LAYER = int(os.environ.get("XATTN_STARTING_LAYER", "0"))
XATTN_USE_TRITON = os.environ.get("XATTN_USE_TRITON", "true").lower() not in {"0", "false", "no"}
XATTN_KEEP_SINK = os.environ.get("XATTN_KEEP_SINK", "true").lower() not in {"0", "false", "no"}
XATTN_KEEP_RECENT = os.environ.get("XATTN_KEEP_RECENT", "true").lower() not in {"0", "false", "no"}

GLM_MLP_CHUNK_SIZE = int(os.environ.get("GLM_MLP_CHUNK_SIZE", "1024"))
GLM_MLP_CHUNK_THRESHOLD = int(os.environ.get("GLM_MLP_CHUNK_THRESHOLD", "8192"))
_XATTENTION_PREFILL = None


def _load_xattention_prefill():
    global _XATTENTION_PREFILL
    if _XATTENTION_PREFILL is not None:
        return _XATTENTION_PREFILL
    try:
        from xattn.src.Xattention import Xattention_prefill
    except ModuleNotFoundError as exc:
        if exc.name in {"block_sparse_attn", "block_sparse_attn_cuda"}:
            raise RuntimeError(
                "XAttention requires the block_sparse_attn CUDA extension. "
                "Install the shared environment with bash setup.sh conda before running RULER."
            ) from exc
        raise
    _XATTENTION_PREFILL = Xattention_prefill
    return _XATTENTION_PREFILL


def _xattention_prefill(query_states, key_states, value_states, layer_idx: int):
    if query_states.shape[0] != 1:
        raise RuntimeError("XAttention RULER wrapper requires batch_size=1")
    if layer_idx < XATTN_STARTING_LAYER:
        return F.scaled_dot_product_attention(query_states, key_states, value_states, is_causal=True)
    xattention_prefill = _load_xattention_prefill()
    return xattention_prefill(
        query_states=query_states,
        key_states=key_states,
        value_states=value_states,
        stride=XATTN_STRIDE,
        threshold=XATTN_THRESHOLD,
        block_size=XATTN_BLOCK_SIZE,
        use_triton=XATTN_USE_TRITON,
        causal=True,
        chunk_size=XATTN_CHUNK_SIZE,
        keep_sink=XATTN_KEEP_SINK,
        keep_recent=XATTN_KEEP_RECENT,
    )


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_key_value_heads, seq_len, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch,
        num_key_value_heads,
        n_rep,
        seq_len,
        head_dim,
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, seq_len, head_dim)


def _llama_apply_rotary_pos_emb(attention, query_states, key_states, cos, sin, position_ids):
    original_forward = getattr(attention, "_xattn_original_forward", None)
    if original_forward is None:
        raise RuntimeError("Missing original Llama attention forward for rotary lookup")
    original_func = getattr(original_forward, "__func__", original_forward)
    apply_rotary_pos_emb = original_func.__globals__.get("apply_rotary_pos_emb")
    if apply_rotary_pos_emb is None:
        try:
            from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
        except ImportError as exc:
            raise RuntimeError("Could not find apply_rotary_pos_emb for Llama attention") from exc
    try:
        return apply_rotary_pos_emb(query_states, key_states, cos, sin)
    except TypeError:
        return apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)


def _llama_xattention_forward(
    self,
    hidden_states,
    attention_mask=None,
    position_ids=None,
    past_key_value=None,
    output_attentions=False,
    use_cache=False,
    cache_position=None,
    position_embeddings=None,
    **kwargs,
):
    del attention_mask, output_attentions, use_cache
    if past_key_value is None:
        past_key_value = kwargs.get("past_key_values", kwargs.get("layer_past", None))
    if position_embeddings is None:
        position_embeddings = kwargs.get("position_embeddings")
    if position_embeddings is None:
        rotary_emb = getattr(self, "rotary_emb", None)
        if rotary_emb is None:
            raise RuntimeError("XAttention Llama wrapper requires position_embeddings from HF Llama")

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_proj(hidden_states).view(hidden_shape)
    key_states = self.k_proj(hidden_states).view(hidden_shape)
    value_states = self.v_proj(hidden_states).view(hidden_shape)

    if hasattr(self, "q_norm") and self.q_norm is not None:
        query_states = self.q_norm(query_states)
    if hasattr(self, "k_norm") and self.k_norm is not None:
        key_states = self.k_norm(key_states)

    query_states = query_states.transpose(1, 2)
    key_states = key_states.transpose(1, 2)
    value_states = value_states.transpose(1, 2)

    if position_embeddings is None:
        position_embeddings = rotary_emb(value_states, position_ids)
    cos, sin = position_embeddings
    query_states, key_states = _llama_apply_rotary_pos_emb(
        self,
        query_states,
        key_states,
        cos,
        sin,
        position_ids,
    )

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_value.update(
            key_states,
            value_states,
            self.layer_idx,
            cache_kwargs,
        )

    q_len = query_states.shape[2]
    num_q_heads = query_states.shape[1]
    num_kv_heads = key_states.shape[1]
    if num_q_heads != num_kv_heads:
        key_states = _repeat_kv(key_states, num_q_heads // num_kv_heads)
        value_states = _repeat_kv(value_states, num_q_heads // num_kv_heads)

    if q_len == 1:
        attn_output = F.scaled_dot_product_attention(query_states, key_states, value_states)
    else:
        layer_idx = int(getattr(self, "layer_idx", 0))
        attn_output = _xattention_prefill(query_states, key_states, value_states, layer_idx)

    attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, None


def patch_llama_for_xattention(model):
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise RuntimeError("Expected a Hugging Face Llama-style model with model.layers")

    patched = 0
    for idx, layer in enumerate(layers):
        attention = getattr(layer, "self_attn", None)
        if attention is None:
            continue
        attention.layer_idx = idx
        attention._xattn_original_forward = attention.forward
        attention.forward = MethodType(_llama_xattention_forward, attention)
        patched += 1

    if patched == 0:
        raise RuntimeError("No Llama self_attn modules were patched with XAttention")
    print(
        f"[XAttention-Llama] patched {patched} attention layers; "
        f"starting_layer={XATTN_STARTING_LAYER} stride={XATTN_STRIDE} "
        f"threshold={XATTN_THRESHOLD} block_size={XATTN_BLOCK_SIZE} "
        f"chunk_size={XATTN_CHUNK_SIZE} use_triton={XATTN_USE_TRITON}",
        flush=True,
    )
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


def _glm_xattention_context(attention, query_layer, key_layer, value_layer, attention_mask):
    q_len = query_layer.shape[2]
    if attention_mask is not None or q_len == 1:
        return _glm_dense_attention(query_layer, key_layer, value_layer, attention_mask)
    layer_idx = int(getattr(attention, "_xattn_layer_idx", attention.layer_number - 1))
    return _xattention_prefill(query_layer, key_layer, value_layer, layer_idx)


def _glm_xattention_forward(
    self,
    hidden_states,
    attention_mask,
    rotary_pos_emb,
    kv_cache=None,
    use_cache=True,
):
    if not getattr(self, "_xattn_logged", False):
        layer_idx = int(getattr(self, "_xattn_layer_idx", self.layer_number - 1))
        print(f"running glm xattention layer={layer_idx}", flush=True)
        self._xattn_logged = True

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

    context_layer = _glm_xattention_context(self, query_layer, key_layer, value_layer, attention_mask)
    context_layer = context_layer.transpose(1, 2).contiguous()
    context_layer = context_layer.reshape(context_layer.size()[:-2] + (self.projection_size,))
    output = self.dense(context_layer)
    return output, kv_cache


def _glm_chunked_mlp_forward(self, hidden_states):
    if hidden_states.shape[1] < GLM_MLP_CHUNK_THRESHOLD:
        intermediate = self.dense_h_to_4h(hidden_states)
        intermediate = self.activation_func(intermediate)
        return self.dense_4h_to_h(intermediate)

    chunks = []
    for start in range(0, hidden_states.shape[1], GLM_MLP_CHUNK_SIZE):
        end = min(start + GLM_MLP_CHUNK_SIZE, hidden_states.shape[1])
        intermediate = self.dense_h_to_4h(hidden_states[:, start:end])
        intermediate = self.activation_func(intermediate)
        chunks.append(self.dense_4h_to_h(intermediate))
    return torch.cat(chunks, dim=1)


def patch_chatglm_for_xattention(model):
    layers = getattr(getattr(getattr(model, "transformer", None), "encoder", None), "layers", None)
    if layers is None:
        raise RuntimeError("Expected a ChatGLM model with transformer.encoder.layers")

    attn_count = 0
    mlp_count = 0
    for idx, layer in enumerate(layers):
        attention = getattr(layer, "self_attention", None)
        if attention is not None:
            attention._xattn_layer_idx = idx
            attention.forward = MethodType(_glm_xattention_forward, attention)
            attn_count += 1
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            mlp.forward = MethodType(_glm_chunked_mlp_forward, mlp)
            mlp_count += 1

    if attn_count == 0:
        raise RuntimeError("No ChatGLM self_attention modules were patched with XAttention")
    print(
        f"[XAttention-GLM] patched {attn_count} attention layers and {mlp_count} MLP layers; "
        f"starting_layer={XATTN_STARTING_LAYER} stride={XATTN_STRIDE} "
        f"threshold={XATTN_THRESHOLD} block_size={XATTN_BLOCK_SIZE} "
        f"chunk_size={XATTN_CHUNK_SIZE} use_triton={XATTN_USE_TRITON} "
        f"mlp_chunk_size={GLM_MLP_CHUNK_SIZE} mlp_chunk_threshold={GLM_MLP_CHUNK_THRESHOLD}",
        flush=True,
    )
    return model


class LlamaForCausalLMXAttention:
    """Proxy loader that replaces Llama prefill attention with XAttention."""

    @classmethod
    def from_pretrained(cls, model_name, **kwargs):
        kwargs.setdefault("attn_implementation", "flash_attention_2")
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        return patch_llama_for_xattention(model)


class ChatGLMForCausalLMXAttention:
    """Proxy loader that replaces ChatGLM prefill attention with XAttention."""

    @classmethod
    def from_pretrained(cls, model_name, **kwargs):
        kwargs.setdefault("attn_implementation", "flash_attention_2")
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        return patch_chatglm_for_xattention(model)
