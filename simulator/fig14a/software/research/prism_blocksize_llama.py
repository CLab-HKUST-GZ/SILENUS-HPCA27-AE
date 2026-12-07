import copy
import math
import os
import sys
import types
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Optional

import torch
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PRISM_INTERNAL_ROOT = os.path.join(_THIS_DIR, "prism", "prism")
if _PRISM_INTERNAL_ROOT not in sys.path:
    sys.path.insert(0, _PRISM_INTERNAL_ROOT)

_PRISM_KERNELS = None


def _load_prism_kernels():
    global _PRISM_KERNELS
    if _PRISM_KERNELS is None:
        from kernels.block_sparse_attn import block_sparse_attention, block_sparse_attention_torch_naive
        from kernels.prism_estimation import dual_band_softmax_triton, top_p_selection_triton

        _PRISM_KERNELS = {
            "block_sparse_attention": block_sparse_attention,
            "block_sparse_attention_torch_naive": block_sparse_attention_torch_naive,
            "dual_band_softmax_triton": dual_band_softmax_triton,
            "top_p_selection_triton": top_p_selection_triton,
        }
    return _PRISM_KERNELS


ATTENTION_CLASS_NAMES = {
    "LlamaAttention",
    "LlamaFlashAttention2",
    "LlamaSdpaAttention",
}
MLP_CLASS_NAME = "LlamaMLP"


@dataclass
class PrismLlamaRuntimeConfig:
    block_size: int = int(os.environ.get("PRISM_BLOCK_SIZE", os.environ.get("BLOCK_SIZE", 128)))
    low_freq_dim: int = int(os.environ.get("PRISM_LOW_FREQ_DIM", os.environ.get("LOW_FREQ_DIM", 96)))
    high_freq_dim: int = int(os.environ.get("PRISM_HIGH_FREQ_DIM", os.environ.get("HIGH_FREQ_DIM", 64)))
    low_freq_threshold: float = float(os.environ.get("PRISM_LOW_FREQ_THRESHOLD", os.environ.get("LOW_FREQ_THRESHOLD", 0.92)))
    high_freq_threshold: float = float(os.environ.get("PRISM_HIGH_FREQ_THRESHOLD", os.environ.get("HIGH_FREQ_THRESHOLD", 0.92)))
    low_freq_temp: float = float(os.environ.get("PRISM_LOW_FREQ_TEMP", os.environ.get("LOW_FREQ_TEMP", 1.0)))
    high_freq_temp: float = float(os.environ.get("PRISM_HIGH_FREQ_TEMP", os.environ.get("HIGH_FREQ_TEMP", 1.0)))
    force_sink: bool = os.environ.get("PRISM_FORCE_SINK", os.environ.get("FORCE_SINK", "true")).lower() in ("1", "true", "yes")
    force_recent: bool = os.environ.get("PRISM_FORCE_RECENT", os.environ.get("FORCE_RECENT", "true")).lower() in ("1", "true", "yes")
    calibrate: bool = os.environ.get("PRISM_CALIBRATE", os.environ.get("CALIBRATE", "true")).lower() in ("1", "true", "yes")
    use_triton_select: bool = os.environ.get("PRISM_USE_TRITON_SELECT", os.environ.get("USE_TRITON_SELECT", "true")).lower() in ("1", "true", "yes")
    use_triton_logits: bool = os.environ.get("PRISM_USE_TRITON_LOGITS", os.environ.get("USE_TRITON_LOGITS", "true")).lower() in ("1", "true", "yes")
    mlp_chunk_threshold: int = int(os.environ.get("PRISM_MLP_CHUNK_THRESHOLD", 32768))
    mlp_chunk_size: int = int(os.environ.get("PRISM_MLP_CHUNK_SIZE", 8192))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SparsityTracker:
    def __init__(self) -> None:
        self.reset_all()

    def reset_all(self) -> None:
        self.current_records: Optional[list[dict[str, Any]]] = None
        self.current_metadata: dict[str, Any] = {}
        self.sample_summaries: list[dict[str, Any]] = []
        self.last_summary: Optional[dict[str, Any]] = None

    def start_sample(self, metadata: Optional[dict[str, Any]] = None) -> None:
        self.current_records = []
        self.current_metadata = dict(metadata or {})

    def record(self, record: dict[str, Any]) -> None:
        if self.current_records is None:
            return
        self.current_records.append(record)

    def finish_sample(self) -> dict[str, Any]:
        records = self.current_records or []
        summary = self._summarize(records, metadata=self.current_metadata)
        self.last_summary = summary
        self.sample_summaries.append(summary)
        self.current_records = None
        self.current_metadata = {}
        return summary

    def _summarize(self, records: list[dict[str, Any]], metadata: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        metadata = dict(metadata or {})
        total_active = sum(r["active_blocks"] for r in records)
        total_causal = sum(r["causal_blocks"] for r in records)
        density = (total_active / total_causal) if total_causal > 0 else 0.0

        layer_buckets: dict[int, list[float]] = defaultdict(list)
        for r in records:
            if r["causal_blocks"] > 0:
                layer_buckets[int(r["layer_idx"])].append(r["active_blocks"] / r["causal_blocks"])

        return {
            **metadata,
            "num_layer_records": len(records),
            "active_blocks": int(total_active),
            "causal_blocks": int(total_causal),
            "density": float(density),
            "per_layer_density": {
                str(layer_idx): float(sum(vals) / len(vals))
                for layer_idx, vals in sorted(layer_buckets.items())
            },
            "records": copy.deepcopy(records),
        }


_RUNTIME_CONFIG = PrismLlamaRuntimeConfig()
_SPARSITY_TRACKER = SparsityTracker()
_WARNED_TRITON_FALLBACKS: set[tuple[str, int]] = set()


def get_runtime_config() -> PrismLlamaRuntimeConfig:
    return copy.deepcopy(_RUNTIME_CONFIG)


def set_runtime_config(**kwargs) -> PrismLlamaRuntimeConfig:
    global _RUNTIME_CONFIG
    cfg = _RUNTIME_CONFIG.to_dict()
    cfg.update({k: v for k, v in kwargs.items() if v is not None})
    _RUNTIME_CONFIG = PrismLlamaRuntimeConfig(**cfg)
    return get_runtime_config()


def reset_sparsity_tracking() -> None:
    _SPARSITY_TRACKER.reset_all()


def start_sparsity_tracking(metadata: Optional[dict[str, Any]] = None) -> None:
    _SPARSITY_TRACKER.start_sample(metadata=metadata)


def finish_sparsity_tracking() -> dict[str, Any]:
    return _SPARSITY_TRACKER.finish_sample()


def get_last_sparsity_summary() -> Optional[dict[str, Any]]:
    return copy.deepcopy(_SPARSITY_TRACKER.last_summary)


def mean_pool(x: torch.Tensor, block_size: int) -> torch.Tensor:
    bsz, heads, length, dim = x.shape
    if length % block_size != 0:
        raise ValueError(f"mean_pool expects length divisible by block_size, got length={length}, block_size={block_size}")
    num_blocks = length // block_size
    return x.view(bsz, heads, num_blocks, block_size, dim).mean(dim=-2)



def get_low_freq_components(states: torch.Tensor, low_freq_dim: int) -> torch.Tensor:
    head_dim = states.shape[-1]
    half_head = head_dim // 2
    half_low = low_freq_dim // 2
    part1 = states[..., half_head - half_low:half_head]
    part2 = states[..., head_dim - half_low:head_dim]
    return torch.cat([part1, part2], dim=-1)



def get_high_freq_components(states: torch.Tensor, high_freq_dim: int) -> torch.Tensor:
    head_dim = states.shape[-1]
    half_head = head_dim // 2
    half_high = high_freq_dim // 2
    part1 = states[..., :half_high]
    part2 = states[..., half_head:half_head + half_high]
    return torch.cat([part1, part2], dim=-1)



def top_p_select(
    block_attn_scores: torch.Tensor,
    threshold: float | torch.Tensor,
    causal: bool = True,
    topk: Optional[int] = None,
) -> torch.Tensor:
    assert causal is True, "This top-p selector is implemented for causal selection only."

    batch_size, num_heads, q_block_num, kv_block_num = block_attn_scores.shape
    device = block_attn_scores.device
    block_attn_scores = torch.nan_to_num(block_attn_scores, nan=0.0)
    if q_block_num == 0 or kv_block_num == 0:
        return torch.zeros_like(block_attn_scores, dtype=torch.bool, device=device)

    if topk is not None:
        if topk <= 0:
            return torch.zeros_like(block_attn_scores, dtype=torch.bool, device=device)
        k = min(topk, kv_block_num)
        topk_indices = torch.topk(block_attn_scores, k=k, dim=-1, largest=True, sorted=False).indices
        output_block_mask = torch.zeros_like(block_attn_scores, dtype=torch.bool, device=device)
        output_block_mask.scatter_(
            dim=-1,
            index=topk_indices,
            src=torch.ones_like(topk_indices, dtype=torch.bool, device=device),
        )
        return output_block_mask

    sorted_scores, sorted_indices = torch.sort(block_attn_scores, dim=-1, descending=True)
    cumulative_scores = torch.cumsum(sorted_scores, dim=-1)
    if isinstance(threshold, torch.Tensor):
        threshold = threshold.unsqueeze(-1).unsqueeze(-1)
    selected_mask_sorted = (cumulative_scores - sorted_scores) < threshold
    output_block_mask = torch.empty_like(block_attn_scores, dtype=torch.bool, device=device)
    output_block_mask.scatter_(dim=-1, index=sorted_indices, src=selected_mask_sorted)
    return output_block_mask



def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)



def prism_block_estimate_runtime(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    *,
    block_size: int,
    low_freq_dim: int,
    high_freq_dim: int,
    low_freq_threshold: float,
    high_freq_threshold: float,
    low_freq_temp: float,
    high_freq_temp: float,
    calibrate: bool,
    force_sink: bool,
    force_recent: bool,
    use_triton_select: bool,
    use_triton_logits: bool,
) -> torch.Tensor:
    batch_size, num_heads, _, head_dim = query_states.shape
    q_blocks = mean_pool(query_states, block_size)
    k_blocks = mean_pool(key_states, block_size)
    q_high = get_high_freq_components(q_blocks, high_freq_dim)
    q_low = get_low_freq_components(q_blocks, low_freq_dim)
    k_high = get_high_freq_components(k_blocks, high_freq_dim)
    k_low = get_low_freq_components(k_blocks, low_freq_dim)
    num_q_blocks, num_k_blocks = q_blocks.shape[2], k_blocks.shape[2]

    if calibrate:
        eps = 1e-6
        rq = torch.sqrt(torch.mean(q_blocks ** 2, dim=(-2, -1), keepdim=True))
        rk = torch.sqrt(torch.mean(k_blocks ** 2, dim=(-2, -1), keepdim=True))
        rq_h = torch.sqrt(torch.mean(q_high ** 2, dim=(-2, -1), keepdim=True))
        rk_h = torch.sqrt(torch.mean(k_high ** 2, dim=(-2, -1), keepdim=True))
        rq_l = torch.sqrt(torch.mean(q_low ** 2, dim=(-2, -1), keepdim=True))
        rk_l = torch.sqrt(torch.mean(k_low ** 2, dim=(-2, -1), keepdim=True))

        th = math.sqrt(high_freq_dim / head_dim) * (rq_h / rq.clamp(min=eps)) * (rk_h / rk.clamp(min=eps))
        tl = math.sqrt(low_freq_dim / head_dim) * (rq_l / rq.clamp(min=eps)) * (rk_l / rk.clamp(min=eps))
    else:
        th = high_freq_temp
        tl = low_freq_temp

    scale_h = math.sqrt(high_freq_dim) * th
    scale_l = math.sqrt(low_freq_dim) * tl

    if use_triton_select and use_triton_logits and query_states.is_cuda:
        kernels = _load_prism_kernels()
        probs = kernels["dual_band_softmax_triton"](q_high, q_low, k_high, k_low, scale_h, scale_l)
        block_mask = kernels["top_p_selection_triton"](probs, high_freq_threshold, low_freq_threshold)
    elif use_triton_logits and query_states.is_cuda:
        kernels = _load_prism_kernels()
        probs = kernels["dual_band_softmax_triton"](q_high, q_low, k_high, k_low, scale_h, scale_l)
        if high_freq_threshold != low_freq_threshold:
            block_mask_high = top_p_select(probs[:, :, :num_q_blocks, :], high_freq_threshold, causal=True)
            block_mask_low = top_p_select(probs[:, :, num_q_blocks:, :], low_freq_threshold, causal=True)
        else:
            block_mask_high, block_mask_low = top_p_select(probs, high_freq_threshold, causal=True).split(num_q_blocks, dim=2)
        block_mask = block_mask_low | block_mask_high
    else:
        logits = torch.empty((batch_size, num_heads, 2 * num_q_blocks, num_k_blocks), device=query_states.device)
        q_block_indices = torch.arange(num_q_blocks, device=query_states.device).unsqueeze(1)
        kv_block_indices = torch.arange(num_k_blocks, device=query_states.device).unsqueeze(0)
        causal_mask = kv_block_indices <= q_block_indices + (num_k_blocks - num_q_blocks)
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
        logits[:, :, :num_q_blocks, :] = (
            torch.einsum("bhqd,bhkd->bhqk", q_high, k_high) / scale_h
        ).masked_fill(~causal_mask, float("-inf"))
        logits[:, :, num_q_blocks:, :] = (
            torch.einsum("bhqd,bhkd->bhqk", q_low, k_low) / scale_l
        ).masked_fill(~causal_mask, float("-inf"))
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        if high_freq_threshold != low_freq_threshold:
            block_mask_high = top_p_select(probs[:, :, :num_q_blocks, :], high_freq_threshold, causal=True)
            block_mask_low = top_p_select(probs[:, :, num_q_blocks:, :], low_freq_threshold, causal=True)
        else:
            block_mask_high, block_mask_low = top_p_select(probs, high_freq_threshold, causal=True).split(num_q_blocks, dim=2)
        block_mask = block_mask_low | block_mask_high

    if force_sink:
        block_mask[:, :, :, 0] = True
    if force_recent:
        q_block_idx = torch.arange(num_q_blocks, device=block_mask.device)
        kv_block_idx = q_block_idx + (num_k_blocks - num_q_blocks)
        block_mask[:, :, q_block_idx, kv_block_idx] = True

    return block_mask



def _compute_density_stats(block_mask: torch.Tensor) -> dict[str, Any]:
    bsz, heads, num_q_blocks, num_k_blocks = block_mask.shape
    device = block_mask.device
    q_idx = torch.arange(num_q_blocks, device=device).unsqueeze(1)
    k_idx = torch.arange(num_k_blocks, device=device).unsqueeze(0)
    causal_mask = k_idx <= q_idx + (num_k_blocks - num_q_blocks)
    causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
    active_blocks = int((block_mask & causal_mask).sum().item())
    causal_blocks = int(causal_mask.sum().item() * bsz * heads)
    density = float(active_blocks / causal_blocks) if causal_blocks > 0 else 0.0
    return {
        "num_q_blocks": int(num_q_blocks),
        "num_k_blocks": int(num_k_blocks),
        "active_blocks": active_blocks,
        "causal_blocks": causal_blocks,
        "density": density,
    }


def _warn_once(reason: str, block_size: int) -> None:
    key = (reason, block_size)
    if key in _WARNED_TRITON_FALLBACKS:
        return
    _WARNED_TRITON_FALLBACKS.add(key)
    print(f"[PrismBlockSparse] Fallback to torch naive attention: reason={reason}, block_size={block_size}")


def _run_block_sparse_attention(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    block_mask: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    kernels = _load_prism_kernels()

    # Prism's Triton kernel only autotunes tiles >= 32 in the current implementation.
    if block_size < 32:
        _warn_once("block_size_lt_32", block_size)
        return kernels["block_sparse_attention_torch_naive"](
            query_states,
            key_states,
            value_states,
            block_mask,
            block_size=block_size,
            causal=True,
        )

    try:
        return kernels["block_sparse_attention"](
            query_states,
            key_states,
            value_states,
            block_mask,
            block_size=block_size,
            causal=True,
        )
    except Exception as exc:
        msg = str(exc)
        if isinstance(exc, ValueError) or "empty sequence" in msg or "autotune" in msg.lower():
            _warn_once(type(exc).__name__, block_size)
            return kernels["block_sparse_attention_torch_naive"](
                query_states,
                key_states,
                value_states,
                block_mask,
                block_size=block_size,
                causal=True,
            )
        raise



def _chunked_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    cfg = _RUNTIME_CONFIG
    seq_len = x.shape[1] if x.dim() == 3 else x.shape[0]
    if seq_len <= cfg.mlp_chunk_threshold:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    if x.dim() == 3:
        bsz, seq_len, hidden = x.shape
        out = torch.empty(bsz, seq_len, hidden, dtype=x.dtype, device=x.device)
        for start in range(0, seq_len, cfg.mlp_chunk_size):
            end = min(start + cfg.mlp_chunk_size, seq_len)
            xc = x[:, start:end, :]
            out[:, start:end, :] = self.down_proj(self.act_fn(self.gate_proj(xc)) * self.up_proj(xc))
            del xc
    else:
        seq_len, hidden = x.shape
        out = torch.empty(seq_len, hidden, dtype=x.dtype, device=x.device)
        for start in range(0, seq_len, cfg.mlp_chunk_size):
            end = min(start + cfg.mlp_chunk_size, seq_len)
            xc = x[start:end, :]
            out[start:end, :] = self.down_proj(self.act_fn(self.gate_proj(xc)) * self.up_proj(xc))
            del xc
    return out



def prism_block_sparse_attention_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value=None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    past_key_values=None,
    **kwargs,
):
    del attention_mask, position_ids, output_attentions, use_cache, kwargs
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    if past_key_value is None:
        past_key_value = past_key_values

    cfg = _RUNTIME_CONFIG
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
        raise RuntimeError("position_embeddings must be provided for prism block sparse Llama attention")
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

    bsz, num_q_heads, q_len, head_dim = query_states.shape
    _, num_kv_heads, kv_len, _ = key_states.shape
    if num_q_heads != num_kv_heads:
        key_states = repeat_kv(key_states, num_q_heads // num_kv_heads)
        value_states = repeat_kv(value_states, num_q_heads // num_kv_heads)

    if q_len == 1 and past_key_value is not None:
        attn_output = F.scaled_dot_product_attention(query_states, key_states, value_states)
    else:
        orig_q_len = q_len
        orig_kv_len = kv_len
        pad_q = (cfg.block_size - (q_len % cfg.block_size)) % cfg.block_size
        pad_kv = (cfg.block_size - (kv_len % cfg.block_size)) % cfg.block_size

        if pad_q:
            query_states = F.pad(query_states, (0, 0, 0, pad_q), value=0.0)
        if pad_kv:
            key_states = F.pad(key_states, (0, 0, 0, pad_kv), value=0.0)
            value_states = F.pad(value_states, (0, 0, 0, pad_kv), value=0.0)

        block_mask = prism_block_estimate_runtime(
            query_states,
            key_states,
            block_size=cfg.block_size,
            low_freq_dim=cfg.low_freq_dim,
            high_freq_dim=cfg.high_freq_dim,
            low_freq_threshold=cfg.low_freq_threshold,
            high_freq_threshold=cfg.high_freq_threshold,
            low_freq_temp=cfg.low_freq_temp,
            high_freq_temp=cfg.high_freq_temp,
            calibrate=cfg.calibrate,
            force_sink=cfg.force_sink,
            force_recent=cfg.force_recent,
            use_triton_select=cfg.use_triton_select,
            use_triton_logits=cfg.use_triton_logits,
        )
        density_stats = _compute_density_stats(block_mask)
        _SPARSITY_TRACKER.record({
            "layer_idx": int(getattr(self, "layer_idx", -1)),
            "block_size": int(cfg.block_size),
            "orig_q_len": int(orig_q_len),
            "orig_kv_len": int(orig_kv_len),
            "padded_q_len": int(query_states.shape[2]),
            "padded_kv_len": int(key_states.shape[2]),
            **density_stats,
        })

        attn_output = _run_block_sparse_attention(
            query_states,
            key_states,
            value_states,
            block_mask,
            block_size=cfg.block_size,
        )
        if pad_q:
            attn_output = attn_output[:, :, :orig_q_len, :]

    attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, None



def _attach_helpers(model) -> None:
    model.set_prism_runtime_config = set_runtime_config
    model.get_prism_runtime_config = get_runtime_config
    model.start_sparsity_tracking = start_sparsity_tracking
    model.finish_sparsity_tracking = finish_sparsity_tracking
    model.reset_sparsity_tracking = reset_sparsity_tracking
    model.get_last_sparsity_summary = get_last_sparsity_summary



def patch_llama_model_with_prism(
    model,
    *,
    block_size: int = 128,
    low_freq_dim: Optional[int] = None,
    high_freq_dim: Optional[int] = None,
    low_freq_threshold: Optional[float] = None,
    high_freq_threshold: Optional[float] = None,
    low_freq_temp: Optional[float] = None,
    high_freq_temp: Optional[float] = None,
    calibrate: Optional[bool] = None,
    force_sink: Optional[bool] = None,
    force_recent: Optional[bool] = None,
    use_triton_select: Optional[bool] = None,
    use_triton_logits: Optional[bool] = None,
    patch_mlp: bool = True,
):
    set_runtime_config(
        block_size=block_size,
        low_freq_dim=low_freq_dim,
        high_freq_dim=high_freq_dim,
        low_freq_threshold=low_freq_threshold,
        high_freq_threshold=high_freq_threshold,
        low_freq_temp=low_freq_temp,
        high_freq_temp=high_freq_temp,
        calibrate=calibrate,
        force_sink=force_sink,
        force_recent=force_recent,
        use_triton_select=use_triton_select,
        use_triton_logits=use_triton_logits,
    )

    attn_count = 0
    mlp_count = 0
    for _, module in model.named_modules():
        cls_name = module.__class__.__name__
        if cls_name in ATTENTION_CLASS_NAMES:
            if not hasattr(module, "_prism_blocksize_original_forward"):
                module._prism_blocksize_original_forward = module.forward
            module.forward = types.MethodType(prism_block_sparse_attention_forward, module)
            attn_count += 1
        elif patch_mlp and cls_name == MLP_CLASS_NAME:
            if not hasattr(module, "_prism_blocksize_original_forward"):
                module._prism_blocksize_original_forward = module.forward
            module.forward = types.MethodType(_chunked_mlp_forward, module)
            mlp_count += 1

    _attach_helpers(model)
    return {"attention_layers": attn_count, "mlp_layers": mlp_count, "config": get_runtime_config().to_dict()}



def patch_llama_mlp_only(model):
    mlp_count = 0
    for _, module in model.named_modules():
        if module.__class__.__name__ == MLP_CLASS_NAME:
            if not hasattr(module, "_prism_blocksize_original_forward"):
                module._prism_blocksize_original_forward = module.forward
            module.forward = types.MethodType(_chunked_mlp_forward, module)
            mlp_count += 1
    _attach_helpers(model)
    return {"mlp_layers": mlp_count}


def restore_llama_model(model, *, restore_mlp: bool = True):
    attn_count = 0
    mlp_count = 0
    for _, module in model.named_modules():
        cls_name = module.__class__.__name__
        if cls_name in ATTENTION_CLASS_NAMES and hasattr(module, "_prism_blocksize_original_forward"):
            module.forward = module._prism_blocksize_original_forward
            attn_count += 1
        elif restore_mlp and cls_name == MLP_CLASS_NAME and hasattr(module, "_prism_blocksize_original_forward"):
            module.forward = module._prism_blocksize_original_forward
            mlp_count += 1
    _attach_helpers(model)
    return {"attention_layers": attn_count, "mlp_layers": mlp_count}
