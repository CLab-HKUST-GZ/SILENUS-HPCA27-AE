"""PRISM prefill with chunked MLP for GLM LongBench v2 and PG-19."""

from __future__ import annotations

import os
import time
import types
from typing import Optional

import torch
import torch.nn.functional as F

from block_glm import (
    _expand_glm_multi_query_kv,
    _glm_apply_rotary_pos_emb,
    _normalize_glm_kv_cache,
    _split_glm_qkv,
    patch_chatglm_mlp_for_chunked_forward,
)
from prism.prism import BLOCK_SIZE, prism_block_estimate
from prism.kernels.block_sparse_attn import block_sparse_attention


GLM_PRISM_PREFILL_LOGGED = False
GLM_PRISM_DECODE_LOGGED = False


def _dense_attention_fallback(
    query_layer: torch.Tensor,
    key_layer: torch.Tensor,
    value_layer: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    if attention_mask is None and query_layer.shape[2] == key_layer.shape[2]:
        return F.scaled_dot_product_attention(query_layer, key_layer, value_layer, is_causal=True)
    if attention_mask is not None:
        attention_mask = ~attention_mask
    return F.scaled_dot_product_attention(query_layer, key_layer, value_layer, attention_mask)


def _glm_prism_attn_forward(self, hidden_states, attention_mask, rotary_pos_emb, kv_cache=None, use_cache=True):
    global GLM_PRISM_PREFILL_LOGGED, GLM_PRISM_DECODE_LOGGED

    query_layer, key_layer, value_layer = _split_glm_qkv(self, hidden_states, contiguous=False)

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

    expanded_k, expanded_v = _expand_glm_multi_query_kv(self, key_layer, value_layer)
    q_len = query_layer.shape[2]
    kv_len = expanded_k.shape[2]
    use_dense_decode = q_len == 1 and normalized_kv_cache is not None

    if use_dense_decode:
        if not GLM_PRISM_DECODE_LOGGED:
            print(f"[GLM-Prism-dense] q_len={q_len} kv_len={kv_len} using cached dense decode path", flush=True)
            GLM_PRISM_DECODE_LOGGED = True
        context_layer = _dense_attention_fallback(query_layer, expanded_k, expanded_v, attention_mask)
    else:
        if not GLM_PRISM_PREFILL_LOGGED:
            print(
                f"[GLM-Prism-prefill] block_size={BLOCK_SIZE} q_len={q_len} kv_len={kv_len}",
                flush=True,
            )
            GLM_PRISM_PREFILL_LOGGED = True
        layer_idx = int(getattr(self, "_prism_layer_idx", self.layer_number - 1))
        t0 = 0.0
        if os.environ.get("PRISM_LOG_LAYER_TIMING", "0").lower() in {"1", "true", "yes"}:
            if query_layer.is_cuda:
                torch.cuda.synchronize(query_layer.device)
            t0 = time.perf_counter()

        orig_q_len = q_len
        orig_kv_len = kv_len
        pad_q = (BLOCK_SIZE - (orig_q_len % BLOCK_SIZE)) % BLOCK_SIZE
        pad_kv = (BLOCK_SIZE - (orig_kv_len % BLOCK_SIZE)) % BLOCK_SIZE
        if pad_q:
            query_layer = F.pad(query_layer, (0, 0, 0, pad_q), value=0.0)
        if pad_kv:
            expanded_k = F.pad(expanded_k, (0, 0, 0, pad_kv), value=0.0)
            expanded_v = F.pad(expanded_v, (0, 0, 0, pad_kv), value=0.0)

        block_mask = prism_block_estimate(query_layer, expanded_k)
        context_layer = block_sparse_attention(
            query_layer,
            expanded_k,
            expanded_v,
            block_mask,
            block_size=BLOCK_SIZE,
            causal=True,
        )
        if pad_q:
            context_layer = context_layer[:, :, :orig_q_len, :]

        if t0 > 0.0:
            if context_layer.is_cuda:
                torch.cuda.synchronize(context_layer.device)
            elapsed = time.perf_counter() - t0
            print(f"[GLM-Prism-layer] layer={layer_idx} q_len={orig_q_len} elapsed_s={elapsed:.3f}", flush=True)

    context_layer = context_layer.transpose(1, 2).contiguous()
    context_layer = context_layer.reshape(context_layer.size()[:-2] + (self.projection_size,))
    output = self.dense(context_layer)
    return output, kv_cache


def patch_chatglm_for_prism(model):
    global GLM_PRISM_PREFILL_LOGGED, GLM_PRISM_DECODE_LOGGED

    GLM_PRISM_PREFILL_LOGGED = False
    GLM_PRISM_DECODE_LOGGED = False

    layers = getattr(getattr(getattr(model, "transformer", None), "encoder", None), "layers", None)
    if layers is None:
        raise RuntimeError("Expected a ChatGLM model with transformer.encoder.layers")

    patched = 0
    for layer_idx, layer in enumerate(layers):
        attention = getattr(layer, "self_attention", None)
        if attention is None:
            continue
        attention._prism_layer_idx = layer_idx
        attention.forward = types.MethodType(_glm_prism_attn_forward, attention)
        patched += 1

    if patched == 0:
        raise RuntimeError("No ChatGLM self_attention modules were patched with Prism")

    mlp_count = patch_chatglm_mlp_for_chunked_forward(model)
    print(
        f"[GLM-Prism] patched {patched} attention layers and {mlp_count} MLP layers "
        f"(block_size={BLOCK_SIZE})",
        flush=True,
    )
    return model
