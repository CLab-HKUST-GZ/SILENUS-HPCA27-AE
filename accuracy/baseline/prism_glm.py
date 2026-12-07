import os
import sys
from types import MethodType

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM


SPARSE_ATTN_ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2] / "simulator" / "fig14a" / "software" / "research")
if SPARSE_ATTN_ROOT not in sys.path:
    sys.path.insert(0, SPARSE_ATTN_ROOT)

from prism.prism import (  # noqa: E402
    BLOCK_SIZE,
    HIGH_FREQ_TEMP,
    LOW_FREQ_TEMP,
    prism_block_estimate,
)
from prism.kernels.block_sparse_attn import block_sparse_attention  # noqa: E402


def _glm_apply_rotary_pos_emb(attention, states, rotary_pos_emb):
    apply_rotary_pos_emb = attention.__class__.forward.__globals__["apply_rotary_pos_emb"]
    return apply_rotary_pos_emb(states, rotary_pos_emb)


def _glm_dense_attention(attention, query_layer, key_layer, value_layer, attention_mask):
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


def _glm_prism_context(attention, query_layer, key_layer, value_layer, attention_mask):
    if attention_mask is not None:
        return _glm_dense_attention(attention, query_layer, key_layer, value_layer, attention_mask)

    q_len = query_layer.shape[2]
    kv_len = key_layer.shape[2]
    if q_len == 1 or kv_len == 1:
        return _glm_dense_attention(attention, query_layer, key_layer, value_layer, attention_mask)

    orig_q_len = q_len
    pad_q = (BLOCK_SIZE - (q_len % BLOCK_SIZE)) % BLOCK_SIZE
    pad_kv = (BLOCK_SIZE - (kv_len % BLOCK_SIZE)) % BLOCK_SIZE
    q_for_sparse = F.pad(query_layer, (0, 0, 0, pad_q), value=0.0) if pad_q else query_layer
    k_for_sparse = F.pad(key_layer, (0, 0, 0, pad_kv), value=0.0) if pad_kv else key_layer
    v_for_sparse = F.pad(value_layer, (0, 0, 0, pad_kv), value=0.0) if pad_kv else value_layer

    block_mask = prism_block_estimate(
        q_for_sparse,
        k_for_sparse,
        low_freq_temp=LOW_FREQ_TEMP,
        high_freq_temp=HIGH_FREQ_TEMP,
    )
    context_layer = block_sparse_attention(
        q_for_sparse,
        k_for_sparse,
        v_for_sparse,
        block_mask,
        block_size=BLOCK_SIZE,
        causal=True,
    )
    return context_layer[:, :, :orig_q_len, :]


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


def _glm_prism_attention_forward(self, hidden_states, attention_mask, rotary_pos_emb, kv_cache=None, use_cache=True):
    if not getattr(self, "_prism_logged", False):
        print("running glm prism", flush=True)
        self._prism_logged = True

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

    context_layer = _glm_prism_context(self, query_layer, key_layer, value_layer, attention_mask)
    context_layer = context_layer.transpose(1, 2).contiguous()
    context_layer = context_layer.reshape(context_layer.size()[:-2] + (self.projection_size,))
    output = self.dense(context_layer)
    return output, kv_cache


def _patch_chatglm_attention_with_prism(model):
    layers = getattr(getattr(getattr(model, "transformer", None), "encoder", None), "layers", None)
    if layers is None:
        raise RuntimeError("Expected a ChatGLM model with transformer.encoder.layers")

    patched = 0
    for layer in layers:
        attention = getattr(layer, "self_attention", None)
        if attention is None:
            continue
        attention.forward = MethodType(_glm_prism_attention_forward, attention)
        patched += 1

    if patched == 0:
        raise RuntimeError("No ChatGLM self_attention modules were patched with Prism attention")
    return patched


class ChatGLMForCausalLMPrismOriginal:
    """Proxy loader that replaces ChatGLM self attention with Prism block sparse attention."""

    @classmethod
    def from_pretrained(cls, model_name, **kwargs):
        kwargs.setdefault("attn_implementation", "flash_attention_2")
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        patched = _patch_chatglm_attention_with_prism(model)
        print(f"Patched {patched} ChatGLM attention layers with original Prism attention.", flush=True)
        return model
