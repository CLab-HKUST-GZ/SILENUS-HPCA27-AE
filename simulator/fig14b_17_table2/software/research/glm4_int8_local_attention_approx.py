"""Independent INT8-storage local-attention approximation for GLM long prefills.

This module is deliberately separate from the production sparse patches.  It
stores Q/K/V as per-head INT8 plus fixed PTQ scales, dequantizes only the
sink/local window for BF16 SDPA, and exposes an observer for density sampling.
"""

from __future__ import annotations

import types
from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F

from lowbit_runtime_quant import configure_lowbit_runtime, get_qkv_scale


Observer = Callable[[int, torch.Tensor, torch.Tensor], None]
_OBSERVER: Optional[Observer] = None


def _glm_apply_rotary_pos_emb(attention: Any, states: torch.Tensor, rotary_pos_emb: torch.Tensor) -> torch.Tensor:
    return attention.__class__.forward.__globals__["apply_rotary_pos_emb"](states, rotary_pos_emb)


def _split_glm_qkv(attention: Any, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mixed = attention.query_key_value(hidden_states)
    if attention.multi_query_attention:
        q, k, v = mixed.split([
            attention.num_attention_heads_per_partition * attention.hidden_size_per_attention_head,
            attention.num_multi_query_groups_per_partition * attention.hidden_size_per_attention_head,
            attention.num_multi_query_groups_per_partition * attention.hidden_size_per_attention_head,
        ], dim=-1)
        q = q.view(*q.shape[:-1], attention.num_attention_heads_per_partition, attention.hidden_size_per_attention_head)
        k = k.view(*k.shape[:-1], attention.num_multi_query_groups_per_partition, attention.hidden_size_per_attention_head)
        v = v.view(*v.shape[:-1], attention.num_multi_query_groups_per_partition, attention.hidden_size_per_attention_head)
    else:
        mixed = mixed.view(*mixed.shape[:-1], attention.num_attention_heads_per_partition, 3 * attention.hidden_size_per_attention_head)
        q, k, v = mixed.split(attention.hidden_size_per_attention_head, dim=-1)
    return tuple(x.transpose(1, 2).contiguous() for x in (q, k, v))


def _expand_glm_multi_query_kv(attention: Any, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if not attention.multi_query_attention:
        return key, value
    groups = attention.num_attention_heads_per_partition // attention.num_multi_query_groups_per_partition
    def expand(x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(2).expand(-1, -1, groups, -1, -1).reshape(x.shape[0], attention.num_attention_heads_per_partition, x.shape[2], x.shape[3])
    return expand(key), expand(value)


def _chunked_glm_mlp_forward(self: Any, hidden_states: torch.Tensor) -> torch.Tensor:
    """Run the MLP by token chunks without retaining a list of full outputs."""
    chunk_size = 1024
    output = torch.empty_like(hidden_states)
    for start in range(0, hidden_states.shape[1], chunk_size):
        end = min(start + chunk_size, hidden_states.shape[1])
        x = hidden_states[:, start:end]
        output[:, start:end] = self.dense_4h_to_h(self.activation_func(self.dense_h_to_4h(x)))
    return output


def _chunked_glm_rmsnorm_forward(self: Any, hidden_states: torch.Tensor) -> torch.Tensor:
    """Apply GLM RMSNorm in token chunks to avoid a full-sequence FP32 copy."""
    chunk_size = 1024
    output = torch.empty_like(hidden_states)
    for start in range(0, hidden_states.shape[1], chunk_size):
        end = min(start + chunk_size, hidden_states.shape[1])
        x = hidden_states[:, start:end]
        variance = x.float().pow(2).mean(-1, keepdim=True)
        output[:, start:end] = (self.weight * x * torch.rsqrt(variance + self.eps)).to(x.dtype)
    return output


def set_density_observer(observer: Optional[Observer]) -> None:
    global _OBSERVER
    _OBSERVER = observer


def _quantize(
    x: torch.Tensor,
    name: str,
    layer_idx: int,
    heads: int,
    *,
    chunk_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize by token chunks to avoid a full-sequence FP32 temporary."""
    scale = get_qkv_scale(x, tensor_name=name, layer_idx=layer_idx, full_num_heads=heads)
    packed = torch.empty_like(x, dtype=torch.int8)
    for start in range(0, x.shape[2], chunk_tokens):
        end = min(start + chunk_tokens, x.shape[2])
        packed[:, :, start:end] = torch.round(
            x[:, :, start:end].float() / scale
        ).clamp(-128, 127).to(torch.int8)
    return packed, scale


def _dequant(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (x.float() * scale).to(torch.bfloat16)


def _int8_window_attention(q8: torch.Tensor, k8: torch.Tensor, v8: torch.Tensor, q_scale: torch.Tensor, k_scale: torch.Tensor, v_scale: torch.Tensor, *, chunk_tokens: int, sink_tokens: int, local_tokens: int) -> torch.Tensor:
    """Causal attention over a fixed prefix sink plus a recent local window."""
    _, heads, seq_len, dim = q8.shape
    output = torch.empty((1, heads, seq_len, dim), dtype=torch.bfloat16, device=q8.device)
    for start in range(0, seq_len, chunk_tokens):
        end = min(start + chunk_tokens, seq_len)
        window_start = max(sink_tokens, start - local_tokens + 1)
        # The local region includes current chunk keys; prefix keys are retained.
        key_pos = torch.cat((torch.arange(0, min(sink_tokens, end), device=q8.device), torch.arange(window_start, end, device=q8.device))).unique(sorted=True)
        q = _dequant(q8[:, :, start:end], q_scale)
        k = _dequant(k8.index_select(2, key_pos), k_scale)
        v = _dequant(v8.index_select(2, key_pos), v_scale)
        q_pos = torch.arange(start, end, device=q8.device)
        allowed = key_pos[None, :] <= q_pos[:, None]
        # SDPA bool mask uses True for entries that participate in attention.
        output[:, :, start:end] = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed[None, None], dropout_p=0.0)
        del q, k, v, key_pos, q_pos, allowed
    return output


def _approx_attention_forward(self: Any, hidden_states: torch.Tensor, attention_mask: Any, rotary_pos_emb: torch.Tensor, kv_cache: Any = None, use_cache: bool = False):
    if attention_mask is not None or kv_cache is not None or use_cache:
        raise RuntimeError("The INT8 approximation supports prefill without masks or KV cache only")
    q, k, v = _split_glm_qkv(self, hidden_states)
    q = _glm_apply_rotary_pos_emb(self, q, rotary_pos_emb)
    k = _glm_apply_rotary_pos_emb(self, k, rotary_pos_emb)
    k, v = _expand_glm_multi_query_kv(self, k, v)
    layer_idx = int(self._int8_approx_layer_idx)
    if _OBSERVER is not None:
        _OBSERVER(layer_idx, q, k)
    q8, q_scale = _quantize(q, "q", layer_idx, q.shape[1], chunk_tokens=self._int8_chunk_tokens)
    del q
    k8, k_scale = _quantize(k, "k", layer_idx, k.shape[1], chunk_tokens=self._int8_chunk_tokens)
    del k
    v8, v_scale = _quantize(v, "v", layer_idx, v.shape[1], chunk_tokens=self._int8_chunk_tokens)
    del v
    context = _int8_window_attention(q8, k8, v8, q_scale, k_scale, v_scale, chunk_tokens=self._int8_chunk_tokens, sink_tokens=self._int8_sink_tokens, local_tokens=self._int8_local_tokens)
    del q8, k8, v8, q_scale, k_scale, v_scale
    context = context.transpose(1, 2).contiguous().reshape(hidden_states.shape[0], hidden_states.shape[1], self.projection_size)
    return self.dense(context), None


def patch_glm_int8_local_attention(model: Any, *, fixed_scale_path: str, observer: Optional[Observer], chunk_tokens: int = 1024, sink_tokens: int = 128, local_tokens: int = 4096) -> Any:
    if chunk_tokens < 1 or sink_tokens < 0 or local_tokens < 1:
        raise ValueError("invalid INT8 local-attention window parameters")
    configure_lowbit_runtime(scheme="int8_fixed_ptq_per_head", prob_scheme="int8_fixed_ptq_per_head", fixed_scale_path=fixed_scale_path)
    set_density_observer(observer)
    layers = model.transformer.encoder.layers
    for index, layer in enumerate(layers):
        attention = layer.self_attention
        attention._int8_approx_layer_idx = index
        attention._int8_chunk_tokens = chunk_tokens
        attention._int8_sink_tokens = sink_tokens
        attention._int8_local_tokens = local_tokens
        attention.forward = types.MethodType(_approx_attention_forward, attention)
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            mlp.forward = types.MethodType(_chunked_glm_mlp_forward, mlp)
        for norm_name in ("input_layernorm", "post_attention_layernorm"):
            norm = getattr(layer, norm_name, None)
            if norm is not None and hasattr(norm, "eps"):
                norm.forward = types.MethodType(_chunked_glm_rmsnorm_forward, norm)
    final_norm = getattr(model.transformer, "final_layernorm", None)
    if final_norm is not None and hasattr(final_norm, "eps"):
        final_norm.forward = types.MethodType(_chunked_glm_rmsnorm_forward, final_norm)
    print(f"[GLM-int8-local] patched {len(layers)} layers: chunk={chunk_tokens} sink={sink_tokens} local={local_tokens}", flush=True)
    return model
