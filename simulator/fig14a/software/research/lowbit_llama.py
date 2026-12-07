"""
Low-bit compute variant of the block16 mean-QK dynamic sparse attention path.

This module intentionally does not modify the original
`block_llama.py`.

Design constraints:
  - VS / block selection uses low-bit Q/K for the prediction-side QK scores.
  - Only the formal attention computation path is low-bit.
  - softmax probability-side values are computed in FP16.
  - `P @ V` uses a low-bit approximation of `P` consistent with the selected
    runtime scheme.
  - final attention output is BF16.
"""

import argparse
import functools
import json
import math
import os

# Force unbuffered stdout so SLURM logs appear in real time
print = functools.partial(print, flush=True)
import sys
import types
from typing import Optional

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Import custom_index_compiler from the Qwen3-VL directory
# ---------------------------------------------------------------------------
_qwen_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "VLM", "Qwen3-VL")
if _qwen_dir not in sys.path:
    sys.path.insert(0, _qwen_dir)
import custom_index_compiler

# ---------------------------------------------------------------------------
# Optional: flash_attn for dense fallback
# ---------------------------------------------------------------------------
try:
    from flash_attn import flash_attn_func
except ImportError:
    flash_attn_func = None

# ---------------------------------------------------------------------------
# Triton imports
# ---------------------------------------------------------------------------
import contextlib
import triton
import triton.language as tl

from lowbit_runtime_quant import (
    configure_lowbit_runtime,
    fake_quant_probabilities_torch,
    fake_quant_qkv,
    get_lowbit_runtime_config,
    resolve_fixed_scale_path,
)


# ---------------------------------------------------------------------------
# Compiled VS QK estimation: fuses softmax + vertical sum + slash computation
# ---------------------------------------------------------------------------
@torch.compile(mode="max-autotune-no-cudagraphs", dynamic=True)
def _compiled_vs_scores(qk_vs, sz, bsz, H_vs, ed):
    """Fuse softmax → vertical sum → anti-diag slash sum.

    qk_vs: [bsz, H_vs, sz, seq_len] with causal mask already applied
    Returns: vertical [bsz, H_vs, seq_len], slash [bsz, H_vs, ed]
    """
    p_vs = F.softmax(qk_vs, dim=-1, dtype=torch.float16)
    vertical = p_vs.sum(dim=-2)

    # Anti-diagonal sum without as_strided (compile-friendly).
    # p_pad: [bsz, H_vs, sz, seq_len + sz - 1]
    p_pad = F.pad(p_vs, (sz - 1, 0))
    # Build gather indices: for each anti-diagonal d and row r,
    # the column in p_pad is d + (sz - 1 - r).
    row_offsets = torch.arange(sz - 1, -1, -1, device=qk_vs.device)  # [sz]
    diag_idx = torch.arange(ed, device=qk_vs.device)                 # [ed]
    # col_idx[d, r] = d + (sz - 1 - r)
    col_idx = diag_idx.unsqueeze(1) + row_offsets.unsqueeze(0)        # [ed, sz]
    # gather along last dim and sum over rows
    slash = p_pad[:, :, torch.arange(sz, device=qk_vs.device), col_idx].sum(dim=-1)

    return vertical, slash


VS_SCHEME_B_RECALL_THRESHOLD = 0.92
VS_SCHEME_B_SPARSITY_THRESHOLD = 0.09
VS_SCHEME_B_FRONT_WINDOW = 128
VS_SCHEME_B_TAIL_WINDOW = 256
VS_SCHEME_B_BLOCK_SIZE = 256
VS_SCHEME_B_POST_COMP_TOPK = 1
VS_SCHEME_B_HEAD_CHUNK = 8
SPARSE_BS_LOWMEM_INDEX_GEN = os.environ.get("SPARSE_BS_LOWMEM_INDEX_GEN", "1").lower() not in {"0", "false", "no"}


def _vs_use_original_selection(head_cfg):
    vs_stats = head_cfg.get("vs_stats", {})
    try:
        recall = float(vs_stats.get("recall", float("inf")))
    except (TypeError, ValueError):
        recall = float("inf")
    try:
        sparsity = float(vs_stats.get("sparsity", float("-inf")))
    except (TypeError, ValueError):
        sparsity = float("-inf")
    return (recall <= VS_SCHEME_B_RECALL_THRESHOLD) or (sparsity >= VS_SCHEME_B_SPARSITY_THRESHOLD)


def _build_vs_local_band_mask(seq_len: int, row_positions_abs: torch.Tensor, front_window: int, tail_window: int):
    device = row_positions_abs.device
    col_idx = torch.arange(seq_len, device=device)
    front_mask = col_idx.unsqueeze(0) < min(front_window, seq_len)
    tail_start = torch.clamp(row_positions_abs - (tail_window - 1), min=0)
    tail_mask = col_idx.unsqueeze(0) >= tail_start.unsqueeze(1)
    causal_mask = col_idx.unsqueeze(0) <= row_positions_abs.unsqueeze(1)
    return (front_mask | tail_mask) & causal_mask


def _update_vs_slash_acc(slash_acc: torch.Tensor, delta_rows: torch.Tensor, col_offset: int = 0):
    n_rows, sz, width = delta_rows.shape
    seq_len = slash_acc.shape[1]
    row_idx = torch.arange(sz, device=delta_rows.device).unsqueeze(1)
    col_idx = torch.arange(width, device=delta_rows.device).unsqueeze(0)
    diag_idx = col_offset + row_idx + col_idx
    valid = diag_idx < seq_len
    scatter_idx = diag_idx.masked_fill(~valid, 0).reshape(1, -1).expand(n_rows, -1)
    scatter_val = delta_rows.masked_fill(~valid.unsqueeze(0), 0.0).reshape(n_rows, -1)
    slash_acc.scatter_add_(1, scatter_idx, scatter_val)


def _update_vs_column_slot_summary(
    vertical_sum: torch.Tensor,
    vertical_top_val: torch.Tensor,
    vertical_top_row: torch.Tensor,
    slash_sum: torch.Tensor,
    slash_top_val: torch.Tensor,
    slash_top_row: torch.Tensor,
    weights: torch.Tensor,
    slot_id: int,
    post_comp_topk: int,
):
    _, sz, width = weights.shape
    topk = max(1, min(int(post_comp_topk), sz))
    vertical_sum[:, slot_id, :width] += weights.sum(dim=1)
    block_top_val, block_top_row = torch.topk(weights, k=topk, dim=1)
    current_vtop = vertical_top_val[:, slot_id, :width, :]
    current_vrow = vertical_top_row[:, slot_id, :width, :]
    candidate_vtop = torch.cat([current_vtop, block_top_val.permute(0, 2, 1)], dim=-1)
    candidate_vrow = torch.cat([current_vrow, block_top_row.to(current_vrow.dtype).permute(0, 2, 1)], dim=-1)
    new_vtop, new_vidx = torch.topk(candidate_vtop, k=topk, dim=-1)
    vertical_top_val[:, slot_id, :width, :] = new_vtop
    vertical_top_row[:, slot_id, :width, :] = torch.gather(candidate_vrow, dim=-1, index=new_vidx)

    n_rows = weights.shape[0]
    diag_width = slash_sum.shape[-1]
    row_idx = torch.arange(sz, device=weights.device).unsqueeze(1)
    col_idx = torch.arange(width, device=weights.device).unsqueeze(0)
    diag_idx = row_idx + col_idx
    slash_sum[:, slot_id, :].scatter_add_(
        1,
        diag_idx.reshape(1, -1).expand(n_rows, -1),
        weights.reshape(n_rows, -1),
    )

    slash_values = torch.zeros(n_rows, sz, diag_width, dtype=weights.dtype, device=weights.device)
    slash_values.scatter_(2, diag_idx.unsqueeze(0).expand(n_rows, -1, -1), weights)
    block_stop, block_srow = torch.topk(slash_values, k=topk, dim=1)
    block_stop = block_stop.permute(0, 2, 1)
    block_srow = block_srow.to(slash_top_row.dtype).permute(0, 2, 1)
    current_stop = slash_top_val[:, slot_id, :, :]
    current_srow = slash_top_row[:, slot_id, :, :]
    candidate_stop = torch.cat([current_stop, block_stop], dim=-1)
    candidate_srow = torch.cat([current_srow, block_srow], dim=-1)
    new_stop, new_sidx = torch.topk(candidate_stop, k=topk, dim=-1)
    slash_top_val[:, slot_id, :, :] = new_stop
    slash_top_row[:, slot_id, :, :] = torch.gather(candidate_srow, dim=-1, index=new_sidx)


def _vs_row_slot_contrib(slot_sum: torch.Tensor, slot_top_val: torch.Tensor,
                         slot_top_row: torch.Tensor, sz: int):
    n_rows, width = slot_sum.shape
    rest = (slot_sum - slot_top_val.sum(dim=-1)).clamp_min(0.0) / float(max(sz, 1))
    top_contrib = torch.zeros(n_rows, sz, width, dtype=slot_top_val.dtype, device=slot_top_val.device)
    has_top = torch.zeros(n_rows, sz, width, dtype=slot_top_val.dtype, device=slot_top_val.device)
    valid_top = slot_top_row >= 0
    scatter_row = slot_top_row.clamp_min(0).permute(0, 2, 1)
    scatter_val = slot_top_val.masked_fill(~valid_top, 0.0).permute(0, 2, 1)
    top_contrib.scatter_add_(1, scatter_row, scatter_val)
    has_top.scatter_add_(1, scatter_row, valid_top.to(slot_top_val.dtype).permute(0, 2, 1))
    return torch.where(has_top > 0, top_contrib, rest.unsqueeze(1))


def _apply_vs_column_slot_post_compensation(
    vertical_acc: torch.Tensor,
    slash_acc: torch.Tensor,
    vertical_sum: torch.Tensor,
    vertical_top_val: torch.Tensor,
    vertical_top_row: torch.Tensor,
    slash_sum: torch.Tensor,
    slash_top_val: torch.Tensor,
    slash_top_row: torch.Tensor,
    slot_gamma: torch.Tensor,
    block_size: int,
    sz: int,
    post_comp_topk: int,
):
    num_heads, num_slots, _ = vertical_sum.shape
    seq_len = vertical_acc.shape[1]
    diag_width = slash_sum.shape[-1]

    for slot_id in range(num_slots):
        block_id = slot_id // 2
        block_start = block_id * block_size
        if block_start >= seq_len:
            break
        block_end = min(seq_len, block_start + block_size)
        width = block_end - block_start
        if width <= 0:
            continue

        v_sum = vertical_sum[:, slot_id, :width]
        v_top = vertical_top_val[:, slot_id, :width, :]
        v_row = vertical_top_row[:, slot_id, :width, :]
        delta_ratio = slot_gamma[:, :, slot_id] - 1.0
        v_contrib = _vs_row_slot_contrib(v_sum, v_top, v_row, sz)
        vertical_acc[:, block_start:block_end] += (delta_ratio.unsqueeze(-1) * v_contrib).sum(dim=1)

        effective_diag = min(diag_width, seq_len - block_start)
        if effective_diag <= 0:
            continue
        s_sum = slash_sum[:, slot_id, :effective_diag]
        s_top = slash_top_val[:, slot_id, :effective_diag, :]
        s_row = slash_top_row[:, slot_id, :effective_diag, :]
        s_contrib = _vs_row_slot_contrib(s_sum, s_top, s_row, sz)
        row_idx = torch.arange(sz, device=slash_acc.device).unsqueeze(1)
        diag_idx = torch.arange(effective_diag, device=slash_acc.device).unsqueeze(0)
        valid = (diag_idx >= row_idx) & (diag_idx < (row_idx + width))
        s_delta = (delta_ratio.unsqueeze(-1) * s_contrib * valid.unsqueeze(0)).sum(dim=1)
        slash_acc[:, block_start:block_start + effective_diag] += s_delta


def _scheme_b_vs_scores(qk_vs: torch.Tensor, sz: int, adaptive_block_size: int = VS_SCHEME_B_BLOCK_SIZE,
                        front_window: int = VS_SCHEME_B_FRONT_WINDOW, tail_window: int = VS_SCHEME_B_TAIL_WINDOW,
                        post_comp_topk: int = VS_SCHEME_B_POST_COMP_TOPK):
    if qk_vs.dim() == 4:
        bsz, h_vs, _, seq_len = qk_vs.shape
        vertical, slash = _scheme_b_vs_scores(
            qk_vs.reshape(bsz * h_vs, sz, seq_len),
            sz=sz,
            adaptive_block_size=adaptive_block_size,
            front_window=front_window,
            tail_window=tail_window,
            post_comp_topk=post_comp_topk,
        )
        return vertical.view(bsz, h_vs, seq_len), slash.view(bsz, h_vs, seq_len)

    device = qk_vs.device
    n_rows, _, seq_len = qk_vs.shape
    row_positions_abs = torch.arange(seq_len - sz, seq_len, device=device, dtype=torch.int64)
    local_mask = _build_vs_local_band_mask(seq_len, row_positions_abs, front_window, tail_window)

    base_qk = qk_vs.masked_fill(~local_mask.unsqueeze(0), float("-inf"))
    init_row_max = base_qk.amax(dim=-1)
    init_shifted = (base_qk - init_row_max.unsqueeze(-1)).to(torch.float16)
    init_row_sumexp = torch.exp(init_shifted).sum(dim=-1).clamp_min(1e-30)
    row_max = init_row_max.clone()
    row_sumexp = init_row_sumexp.clone()

    local_weights = torch.exp(init_shifted) / init_row_sumexp.unsqueeze(-1)
    local_weights.masked_fill_(~local_mask.unsqueeze(0), 0.0)

    vertical_acc = local_weights.sum(dim=1)
    slash_acc = torch.zeros(n_rows, seq_len, dtype=local_weights.dtype, device=device)
    _update_vs_slash_acc(slash_acc, local_weights, col_offset=0)

    num_blocks = (seq_len + adaptive_block_size - 1) // adaptive_block_size
    num_slots = num_blocks * 2
    diag_width = adaptive_block_size + sz - 1
    topk = max(1, min(int(post_comp_topk), sz))
    vertical_sum = torch.zeros(n_rows, num_slots, adaptive_block_size, dtype=local_weights.dtype, device=device)
    vertical_top_val = torch.zeros(n_rows, num_slots, adaptive_block_size, topk, dtype=local_weights.dtype, device=device)
    vertical_top_row = torch.full((n_rows, num_slots, adaptive_block_size, topk), -1, dtype=torch.long, device=device)
    slash_sum = torch.zeros(n_rows, num_slots, diag_width, dtype=local_weights.dtype, device=device)
    slash_top_val = torch.zeros(n_rows, num_slots, diag_width, topk, dtype=local_weights.dtype, device=device)
    slash_top_row = torch.full((n_rows, num_slots, diag_width, topk), -1, dtype=torch.long, device=device)
    slot_stage_max = torch.empty(n_rows, sz, num_slots, dtype=local_weights.dtype, device=device)
    slot_stage_sumexp = torch.empty_like(slot_stage_max)

    for block_id in range(num_blocks):
        block_start = block_id * adaptive_block_size
        block_end = min(seq_len, block_start + adaptive_block_size)
        local_slot = block_id * 2
        candidate_slot = local_slot + 1
        _update_vs_column_slot_summary(
            vertical_sum=vertical_sum,
            vertical_top_val=vertical_top_val,
            vertical_top_row=vertical_top_row,
            slash_sum=slash_sum,
            slash_top_val=slash_top_val,
            slash_top_row=slash_top_row,
            weights=local_weights[:, :, block_start:block_end],
            slot_id=local_slot,
            post_comp_topk=topk,
        )
        slot_stage_max[:, :, local_slot] = init_row_max
        slot_stage_sumexp[:, :, local_slot] = init_row_sumexp
        slot_stage_max[:, :, candidate_slot] = init_row_max
        slot_stage_sumexp[:, :, candidate_slot] = init_row_sumexp

    candidate_mask = (~local_mask).unsqueeze(0).expand(n_rows, -1, -1)
    for block_id, block_start in enumerate(range(0, seq_len, adaptive_block_size)):
        block_end = min(seq_len, block_start + adaptive_block_size)
        block_mask = candidate_mask[:, :, block_start:block_end]
        if not block_mask.any():
            continue

        block_qk = qk_vs[:, :, block_start:block_end]
        block_qk_masked = block_qk.masked_fill(~block_mask, float("-inf"))
        block_max = block_qk_masked.amax(dim=-1)
        valid = torch.isfinite(block_max)
        new_row_max = torch.where(valid, torch.maximum(row_max, block_max), row_max)
        exp_old_scale = torch.exp((row_max - new_row_max).to(torch.float16)) * row_sumexp
        block_shifted = (block_qk_masked - new_row_max.unsqueeze(-1)).to(torch.float16)
        exp_block_sum = torch.exp(block_shifted).sum(dim=-1)
        row_sumexp = torch.where(valid, exp_old_scale + exp_block_sum, row_sumexp)
        row_max = torch.where(valid, new_row_max, row_max)

        candidate_slot = block_id * 2 + 1
        slot_stage_max[:, :, candidate_slot] = row_max
        slot_stage_sumexp[:, :, candidate_slot] = row_sumexp
        block_weights = torch.exp((block_qk_masked - row_max.unsqueeze(-1)).to(torch.float16)) / row_sumexp.unsqueeze(-1)
        block_weights.masked_fill_(~block_mask, 0.0)
        vertical_acc[:, block_start:block_end] += block_weights.sum(dim=1)
        _update_vs_slash_acc(slash_acc, block_weights, col_offset=block_start)
        _update_vs_column_slot_summary(
            vertical_sum=vertical_sum,
            vertical_top_val=vertical_top_val,
            vertical_top_row=vertical_top_row,
            slash_sum=slash_sum,
            slash_top_val=slash_top_val,
            slash_top_row=slash_top_row,
            weights=block_weights,
            slot_id=candidate_slot,
            post_comp_topk=topk,
        )

    slot_gamma = torch.exp((slot_stage_max - row_max.unsqueeze(-1)).to(torch.float16)) * slot_stage_sumexp / row_sumexp.unsqueeze(-1).clamp_min(1e-30)
    _apply_vs_column_slot_post_compensation(
        vertical_acc=vertical_acc,
        slash_acc=slash_acc,
        vertical_sum=vertical_sum,
        vertical_top_val=vertical_top_val,
        vertical_top_row=vertical_top_row,
        slash_sum=slash_sum,
        slash_top_val=slash_top_val,
        slash_top_row=slash_top_row,
        slot_gamma=slot_gamma,
        block_size=adaptive_block_size,
        sz=sz,
        post_comp_topk=topk,
    )
    vertical_acc.clamp_min_(0.0)
    slash_acc.clamp_min_(0.0)
    return vertical_acc, slash_acc

# ---------------------------------------------------------------------------
# CUDA event-based latency breakdown (opt-in via --enable_timer)
# ---------------------------------------------------------------------------
ENABLE_TIMER = False
TIMER_LAYER = -1          # -1 = print breakdown for all layers
GLOBAL_PREFILL_EVENTS = []
BS_BLOCK_SIZE = 16
BS_FORCE_FIRST_COL_BLOCKS = 8
BS_FORCE_LAST_COL_BLOCKS = 8
BS_FORCE_LAST_ROWS = 8




class CUDATimer:
    def __init__(self):
        self.events = []

    @contextlib.contextmanager
    def record(self, name):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        yield
        end.record()
        self.events.append((name, start, end))

    def print_breakdown(self, layer_idx):
        torch.cuda.synchronize()
        print(f"\n{'='*55}")
        print(f"Layer {layer_idx} Latency Breakdown (ms)")
        print(f"{'='*55}")
        total = 0
        for name, s, e in self.events:
            t = s.elapsed_time(e)
            total += t
            print(f"{name:<40} | {t:>8.3f} ms")
        print(f"{'-'*55}")
        print(f"{'Total (Measured)':<40} | {total:>8.3f} ms")
        print(f"{'='*55}\n")


class _NoOpTimer:
    """Zero-overhead stand-in when timing is disabled."""
    @contextlib.contextmanager
    def record(self, name):
        yield

    def print_breakdown(self, layer_idx):
        pass

_NOOP_TIMER = _NoOpTimer()
LOWBIT_DECODE = False


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _prob_quant_mode_from_runtime() -> int:
    scheme = get_lowbit_runtime_config().prob_scheme
    if scheme == "int8_fixed_ptq_per_head":
        return 1
    if scheme == "int8_dynamic_per_head":
        return 2
    return 0


@triton.jit
def _triton_round_nearest(x):
    return tl.where(x >= 0, tl.floor(x + 0.5), tl.ceil(x - 0.5))


def _lowbit_dense_attention_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    layer_idx: int,
) -> torch.Tensor:
    full_num_heads = q.shape[1]
    q_low, _ = fake_quant_qkv(
        q,
        tensor_name="q",
        layer_idx=layer_idx,
        full_num_heads=full_num_heads,
        out_dtype=torch.bfloat16,
    )
    k_low, _ = fake_quant_qkv(
        k,
        tensor_name="k",
        layer_idx=layer_idx,
        full_num_heads=full_num_heads,
        out_dtype=torch.bfloat16,
    )
    v_low, _ = fake_quant_qkv(
        v,
        tensor_name="v",
        layer_idx=layer_idx,
        full_num_heads=full_num_heads,
        out_dtype=torch.bfloat16,
    )

    logits = torch.matmul(
        q_low.to(torch.float32),
        k_low.transpose(-1, -2).to(torch.float32),
    ) * (1.0 / math.sqrt(q.shape[-1]))
    causal = torch.tril(
        torch.ones((q.shape[-2], k.shape[-2]), dtype=torch.bool, device=q.device)
    )
    logits = logits.masked_fill(~causal.view(1, 1, q.shape[-2], k.shape[-2]), float("-inf"))
    probs = F.softmax(logits, dim=-1, dtype=torch.float16).to(torch.float32)
    probs_low = fake_quant_probabilities_torch(probs)
    out = torch.matmul(probs_low, v_low.to(torch.float32))
    return out.to(dtype=torch.bfloat16)


def _dense_attention_fallback(query_states: torch.Tensor, key_states: torch.Tensor, value_states: torch.Tensor) -> torch.Tensor:
    if flash_attn_func is not None:
        return flash_attn_func(
            query_states.transpose(1, 2),
            key_states.transpose(1, 2),
            value_states.transpose(1, 2),
            causal=True,
        )
    return F.scaled_dot_product_attention(
        query_states,
        key_states,
        value_states,
        is_causal=True,
    ).transpose(1, 2)


def _pad_qk_blocks(q_head, k_head, block_size):
    bsz, seq_len, head_dim = q_head.shape
    pad_amount = (block_size - (seq_len % block_size)) % block_size
    if pad_amount > 0:
        q_pad = F.pad(q_head, (0, 0, 0, pad_amount))
        k_pad = F.pad(k_head, (0, 0, 0, pad_amount))
    else:
        q_pad, k_pad = q_head, k_head
    seq_len_pad = q_pad.shape[1]
    num_blocks = seq_len_pad // block_size
    q_blocks = q_pad.view(bsz, num_blocks, block_size, head_dim).float()
    k_blocks = k_pad.view(bsz, num_blocks, block_size, head_dim).float()
    q_block_means = q_blocks.mean(dim=2)
    k_block_means = k_blocks.mean(dim=2)
    causal_mask = torch.tril(
        torch.ones((num_blocks, num_blocks), dtype=torch.bool, device=q_head.device)
    ).unsqueeze(0)
    return q_blocks, k_blocks, q_block_means, k_block_means, causal_mask, num_blocks


# ============================================================================
# Triton Kernels (model-agnostic, copied from sparse_attention_flash_time.py)
# ============================================================================

# ---------- Block-level softmax (for BS branch score computation) ----------

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_QB": 4, "BLOCK_KB": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_QB": 8, "BLOCK_KB": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_QB": 4, "BLOCK_KB": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_QB": 8, "BLOCK_KB": 64}, num_warps=8, num_stages=2),
    ],
    key=["K_BLOCKS", "Q_BLOCKS", "HEAD_DIM"],
)
@triton.jit
def _single_band_softmax_kernel(
    Q_ptr, K_ptr, PROBS_ptr,
    stride_q_b, stride_q_h, stride_q_qb, stride_q_d,
    stride_k_b, stride_k_h, stride_k_kb, stride_k_d,
    stride_p_b, stride_p_h, stride_p_qb, stride_p_kb,
    B, H,
    scale_ptr, stride_scale_b, stride_scale_h,
    scale_val,
    USE_SCALE_TENSOR: tl.constexpr,
    Q_BLOCKS: tl.constexpr,
    K_BLOCKS: tl.constexpr,
    BLOCK_QB: tl.constexpr,
    BLOCK_KB: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_qb = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // H
    h = pid_bh - b * H
    if b >= B:
        return

    qb_start = pid_qb * BLOCK_QB
    q_idx = qb_start + tl.arange(0, BLOCK_QB)
    mask_q = q_idx < Q_BLOCKS

    if USE_SCALE_TENSOR:
        scale = tl.load(scale_ptr + b * stride_scale_b + h * stride_scale_h).to(tl.float32)
    else:
        scale = tl.full((), scale_val, tl.float32)

    d = tl.arange(0, BLOCK_D)

    q_ptrs = (
        Q_ptr
        + b * stride_q_b
        + h * stride_q_h
        + q_idx[:, None] * stride_q_qb
        + d[None, :] * stride_q_d
    )
    q = tl.load(q_ptrs, mask=mask_q[:, None] & (d[None, :] < HEAD_DIM), other=0.0)

    offs_k = tl.arange(0, BLOCK_KB)
    shift = K_BLOCKS - Q_BLOCKS
    max_kv = q_idx + shift
    mask_value = tl.full((), -1.0e9, tl.float32)

    m = tl.full((BLOCK_QB,), mask_value, tl.float32)
    l = tl.zeros((BLOCK_QB,), tl.float32)

    for k_start in range(0, K_BLOCKS, BLOCK_KB):
        k_idx = k_start + offs_k
        mask_k = k_idx < K_BLOCKS
        mask_kv = mask_q[:, None] & mask_k[None, :] & (k_idx[None, :] <= max_kv[:, None])

        k_ptrs = (
            K_ptr
            + b * stride_k_b
            + h * stride_k_h
            + k_idx[None, :] * stride_k_kb
            + d[:, None] * stride_k_d
        )
        k = tl.load(k_ptrs, mask=(d[:, None] < HEAD_DIM) & mask_k[None, :], other=0.0)

        logits = tl.dot(q, k).to(tl.float32) / scale
        logits = tl.where(mask_kv, logits, mask_value)

        max_val = tl.maximum(m, tl.max(logits, axis=1))
        exp_val = tl.exp(logits - max_val[:, None])
        exp_val = tl.where(mask_kv, exp_val, 0.0)

        l = l * tl.exp(m - max_val) + tl.sum(exp_val, axis=1)
        m = max_val

    l = tl.maximum(l, 1.0e-9)

    for k_start in range(0, K_BLOCKS, BLOCK_KB):
        k_idx = k_start + offs_k
        mask_k = k_idx < K_BLOCKS
        mask_kv = mask_q[:, None] & mask_k[None, :] & (k_idx[None, :] <= max_kv[:, None])

        k_ptrs = (
            K_ptr
            + b * stride_k_b
            + h * stride_k_h
            + k_idx[None, :] * stride_k_kb
            + d[:, None] * stride_k_d
        )
        k = tl.load(k_ptrs, mask=(d[:, None] < HEAD_DIM) & mask_k[None, :], other=0.0)

        logits = tl.dot(q, k).to(tl.float32) / scale
        logits = tl.where(mask_kv, logits, mask_value)

        p = tl.exp(logits - m[:, None]) / l[:, None]
        p = tl.where(mask_kv, p, 0.0)

        p_ptrs = (
            PROBS_ptr
            + b * stride_p_b
            + h * stride_p_h
            + q_idx[:, None] * stride_p_qb
            + k_idx[None, :] * stride_p_kb
        )
        store_mask = mask_q[:, None] & mask_k[None, :]
        tl.store(p_ptrs, p, mask=store_mask)


def single_band_softmax_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    scale: "torch.Tensor | float",
) -> torch.Tensor:
    if not q.is_cuda:
        raise RuntimeError("single_band_softmax_triton expects CUDA tensors.")
    q = q.contiguous()
    k = k.contiguous()

    bsz, heads, q_blocks, head_dim = q.shape
    _, _, k_blocks, _ = k.shape
    block_d = triton.next_power_of_2(head_dim)

    probs = torch.empty(
        (bsz, heads, q_blocks, k_blocks),
        device=q.device,
        dtype=torch.float32,
    )

    use_scale_tensor = isinstance(scale, torch.Tensor)
    if use_scale_tensor:
        scale_t = scale.to(device=q.device, dtype=torch.float32, non_blocking=True)
        stride_scale_b, stride_scale_h = scale_t.stride()[:2]
        scale_ptr = scale_t
        scale_val = 1.0
    else:
        scale_ptr = q  # Dummy
        stride_scale_b = 0
        stride_scale_h = 0
        scale_val = float(scale)

    grid = lambda META: (triton.cdiv(q_blocks, META["BLOCK_QB"]), bsz * heads)

    _single_band_softmax_kernel[grid](
        q, k, probs,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        probs.stride(0), probs.stride(1), probs.stride(2), probs.stride(3),
        bsz, heads,
        scale_ptr, stride_scale_b, stride_scale_h, scale_val,
        USE_SCALE_TENSOR=use_scale_tensor,
        Q_BLOCKS=q_blocks,
        K_BLOCKS=k_blocks,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
    )
    return probs


# ---------- VS (Vertical-Slash) Triton kernel ----------

@triton.jit
def _triton_mixed_sparse_attn_fwd_kernel(
    Q, K, V, seqlens, sm_scale,
    block_count, block_offset, column_count, column_index,
    Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    Z, H, N_CTX,
    NUM_ROWS, NNZ_S, NNZ_V,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    dtype: tl.constexpr,
    PROB_QUANT_MODE: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)

    seqlen = tl.load(seqlens + off_hz // H)
    if start_m * BLOCK_M >= seqlen:
        return

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)

    qo_offset = (off_hz // H) * stride_qz + (off_hz % H) * stride_qh
    kv_offset = (off_hz // H) * stride_kz + (off_hz % H) * stride_kh

    q_ptrs = Q + qo_offset + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    k_ptrs = K + kv_offset + offs_d[None, :] * stride_kk
    v_ptrs = V + kv_offset + offs_d[None, :] * stride_vk
    o_ptrs = Out + qo_offset + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok

    num_blks = tl.load(block_count + off_hz * NUM_ROWS + start_m)
    blks_ptr = block_offset + (off_hz * NUM_ROWS + start_m) * NNZ_S
    num_cols = tl.load(column_count + off_hz * NUM_ROWS + start_m)
    cols_ptr = column_index + (off_hz * NUM_ROWS + start_m) * NNZ_V

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)

    qk_scale = sm_scale * 1.44269504
    m_mask = offs_m[:, None] < seqlen
    q = tl.load(q_ptrs, mask=m_mask, other=0.0)
    q = (q * qk_scale).to(dtype)

    # --- Loop 1: slash blocks (software pipelining — prefetch next block index) ---
    cur_start_n = tl.load(blks_ptr, mask=(num_blks > 0), other=0)

    for block_index in range(num_blks):
        next_start_n = tl.load(blks_ptr + (block_index + 1), mask=(block_index + 1 < num_blks), other=0)

        start_n = cur_start_n
        cols = start_n + offs_n
        n_mask = cols < seqlen
        k = tl.load(k_ptrs + cols[:, None] * stride_kn, mask=n_mask[:, None], other=0.0)
        v = tl.load(v_ptrs + cols[:, None] * stride_vn, mask=n_mask[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        causal_mask = cols[None, :] <= offs_m[:, None]
        qk = tl.where(m_mask & causal_mask, qk, float("-inf"))

        m_i_new = tl.maximum(m_i, tl.max(qk, 1))
        m_i_new_safe = tl.where(m_i_new == float("-inf"), 0.0, m_i_new)

        alpha = tl.math.exp2(m_i - m_i_new_safe)
        p = tl.math.exp2(qk - m_i_new_safe[:, None])
        p = p.to(tl.float16).to(tl.float32)
        if PROB_QUANT_MODE == 1:
            p = tl.maximum(p, 0.0)
            p = _triton_round_nearest(p * 127.0) * 0.007874015748031496
        elif PROB_QUANT_MODE == 2:
            p = tl.maximum(p, 0.0)
            p_scale = tl.maximum(tl.max(p, 1) / 127.0, 1.0e-8)
            p = _triton_round_nearest(p / p_scale[:, None]) * p_scale[:, None]

        acc *= alpha[:, None]
        acc += tl.dot(p.to(dtype), v, out_dtype=tl.float32)

        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_i_new

        cur_start_n = next_start_n

    # --- Loop 2: scatter-gather vertical columns (prefetch next batch of col indices) ---
    cur_cols = tl.load(cols_ptr + offs_n, mask=(offs_n < num_cols), other=0)

    for start_n in range(0, num_cols, BLOCK_N):
        next_off = start_n + BLOCK_N
        next_n_mask = next_off + offs_n < num_cols
        next_cols = tl.load(cols_ptr + next_off + offs_n, mask=next_n_mask, other=0)

        cols = cur_cols
        n_mask = start_n + offs_n < num_cols
        k = tl.load(k_ptrs + cols[:, None] * stride_kn, mask=n_mask[:, None], other=0.0)
        v = tl.load(v_ptrs + cols[:, None] * stride_vn, mask=n_mask[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        qk = tl.where(m_mask & n_mask[None, :], qk, float("-inf"))

        m_i_new = tl.maximum(m_i, tl.max(qk, 1))
        m_i_new_safe = tl.where(m_i_new == float("-inf"), 0.0, m_i_new)

        alpha = tl.math.exp2(m_i - m_i_new_safe)
        p = tl.math.exp2(qk - m_i_new_safe[:, None])
        p = p.to(tl.float16).to(tl.float32)
        if PROB_QUANT_MODE == 1:
            p = tl.maximum(p, 0.0)
            p = _triton_round_nearest(p * 127.0) * 0.007874015748031496
        elif PROB_QUANT_MODE == 2:
            p = tl.maximum(p, 0.0)
            p_scale = tl.maximum(tl.max(p, 1) / 127.0, 1.0e-8)
            p = _triton_round_nearest(p / p_scale[:, None]) * p_scale[:, None]

        acc *= alpha[:, None]
        acc += tl.dot(p.to(dtype), v, out_dtype=tl.float32)

        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_i_new

        cur_cols = next_cols

    l_i_safe = tl.where(l_i == 0.0, 1.0, l_i)
    acc /= l_i_safe[:, None]
    tl.store(o_ptrs, acc.to(dtype), mask=m_mask)


def _triton_mixed_sparse_attention(
    q, k, v, seqlens,
    block_count, block_offset, column_count, column_index,
    sm_scale, block_size_M=32, block_size_N=32,
    prob_quant_mode=0,
):
    Lq, Lk, Lv = q.shape[-1], k.shape[-1], v.shape[-1]
    assert Lq == Lk and Lk == Lv
    assert Lk in {16, 32, 64, 128}
    o = torch.zeros_like(q)
    grid = (triton.cdiv(q.shape[2], block_size_M), q.shape[0] * q.shape[1], 1)
    dtype = tl.bfloat16 if q.dtype == torch.bfloat16 else tl.float16
    _triton_mixed_sparse_attn_fwd_kernel[grid](
        q, k, v, seqlens, sm_scale,
        block_count, block_offset, column_count, column_index,
        o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        q.shape[0], q.shape[1], q.shape[2],
        block_count.shape[-1], block_offset.shape[-1], column_index.shape[-1],
        BLOCK_M=block_size_M, BLOCK_N=block_size_N,
        BLOCK_DMODEL=Lk,
        dtype=dtype,
        PROB_QUANT_MODE=prob_quant_mode,
        num_warps=4, num_stages=2,
    )
    return o


# ---------- BS Block Scoring Triton kernels (FlashPrefill-style) ----------

@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4, num_stages=2),
        triton.Config({}, num_warps=8, num_stages=2),
    ],
    key=['num_blocks', 'num_heads', 'BLOCK_SIZE', 'MID_DIM'],
)
@triton.jit
def _bs_mean_pool_k_kernel(
    K_ptr, MK_ptr,
    stride_kb, stride_kh, stride_ks, stride_kd,
    stride_mkb, stride_mkh, stride_mkn, stride_mkd,
    num_heads, num_blocks,
    band_begin, half_head,
    BLOCK_SIZE: tl.constexpr,
    MID_DIM: tl.constexpr,    # 64
    BAND_SIZE: tl.constexpr,  # 32
    D_HEAD: tl.constexpr,     # 128
):
    """Mean-pool K mid-freq band into blocks. Grid: (num_blocks, B*H)"""
    block_idx = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1).to(tl.int64)
    b = bh // num_heads
    h = bh % num_heads

    K_base = K_ptr + b * stride_kb + h * stride_kh
    MK_base = MK_ptr + b * stride_mkb + h * stride_mkh

    # Accumulate sum over BLOCK_SIZE tokens in this block
    offs_d = tl.arange(0, BAND_SIZE)
    acc_lo = tl.zeros((BAND_SIZE,), dtype=tl.float32)
    acc_hi = tl.zeros((BAND_SIZE,), dtype=tl.float32)

    start_s = block_idx * BLOCK_SIZE
    for t in range(0, BLOCK_SIZE):
        s = start_s + t
        # Load low band: K[b, h, s, band_begin : band_begin+BAND_SIZE]
        lo = tl.load(K_base + s * stride_ks + (band_begin + offs_d) * stride_kd)
        # Load high band: K[b, h, s, half_head+band_begin : half_head+band_begin+BAND_SIZE]
        hi = tl.load(K_base + s * stride_ks + (half_head + band_begin + offs_d) * stride_kd)
        acc_lo += lo.to(tl.float32)
        acc_hi += hi.to(tl.float32)

    inv_bs = 1.0 / BLOCK_SIZE
    mean_lo = acc_lo * inv_bs
    mean_hi = acc_hi * inv_bs

    # Store: MK[b, h, block_idx, 0:BAND_SIZE] = mean_lo, [BAND_SIZE:MID_DIM] = mean_hi
    tl.store(MK_base + block_idx * stride_mkn + offs_d * stride_mkd, mean_lo.to(MK_ptr.dtype.element_ty))
    tl.store(MK_base + block_idx * stride_mkn + (BAND_SIZE + offs_d) * stride_mkd, mean_hi.to(MK_ptr.dtype.element_ty))


def _bs_get_score_configs():
    configs = []
    for k_tile in [64, 128]:
        for w in [4, 8]:
            configs.append(triton.Config({'K_TILE': k_tile}, num_warps=w, num_stages=2))
    return configs

@triton.autotune(
    configs=_bs_get_score_configs(),
    key=['num_blocks', 'num_heads', 'BLOCK_SIZE', 'MID_DIM'],
)
@triton.jit
def _bs_block_score_kernel(
    Q_ptr, MK_ptr, OUT_ptr,
    stride_qb, stride_qh, stride_qs, stride_qd,
    stride_mkb, stride_mkh, stride_mkn, stride_mkd,
    stride_ob, stride_oh, stride_oq, stride_ok,
    num_heads, num_blocks,
    band_begin, half_head, scale,
    BLOCK_SIZE: tl.constexpr,
    MID_DIM: tl.constexpr,
    BAND_SIZE: tl.constexpr,
    D_HEAD: tl.constexpr,
    K_TILE: tl.constexpr,
):
    """
    Fused block scoring: for each Q-block, compute Q_mid @ K_mean_mid^T,
    apply causal mask, take max over tokens → qk_block[Q_blocks, K_blocks].
    Grid: (num_blocks, B*H)
    """
    q_block_idx = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1).to(tl.int64)
    b = bh // num_heads
    h = bh % num_heads

    Q_base = Q_ptr + b * stride_qb + h * stride_qh
    MK_base = MK_ptr + b * stride_mkb + h * stride_mkh
    OUT_base = OUT_ptr + b * stride_ob + h * stride_oh

    # Load Q mid-freq for this block: [BLOCK_SIZE, MID_DIM]
    # We load the two bands and concatenate in registers
    offs_t = tl.arange(0, BLOCK_SIZE)
    offs_band = tl.arange(0, BAND_SIZE)
    q_start = q_block_idx * BLOCK_SIZE

    # Load low band: Q[b, h, q_start+t, band_begin:band_begin+BAND_SIZE]
    q_lo = tl.load(
        Q_base + (q_start + offs_t[:, None]) * stride_qs + (band_begin + offs_band[None, :]) * stride_qd
    )  # [BLOCK_SIZE, BAND_SIZE]
    # Load high band
    q_hi = tl.load(
        Q_base + (q_start + offs_t[:, None]) * stride_qs + (half_head + band_begin + offs_band[None, :]) * stride_qd
    )  # [BLOCK_SIZE, BAND_SIZE]

    # Tile over K-blocks
    offs_mid = tl.arange(0, MID_DIM)
    for k_start in range(0, num_blocks, K_TILE):
        offs_k = k_start + tl.arange(0, K_TILE)
        k_mask = offs_k < num_blocks

        # Load K_mean: [K_TILE, MID_DIM]
        mk = tl.load(
            MK_base + offs_k[:, None] * stride_mkn + offs_mid[None, :] * stride_mkd,
            mask=k_mask[:, None],
            other=0.0
        )  # [K_TILE, MID_DIM]

        # Split mk into lo and hi parts
        mk_lo = tl.load(
            MK_base + offs_k[:, None] * stride_mkn + offs_band[None, :] * stride_mkd,
            mask=k_mask[:, None],
            other=0.0
        )  # [K_TILE, BAND_SIZE]
        mk_hi = tl.load(
            MK_base + offs_k[:, None] * stride_mkn + (BAND_SIZE + offs_band[None, :]) * stride_mkd,
            mask=k_mask[:, None],
            other=0.0
        )  # [K_TILE, BAND_SIZE]

        # QK = q_lo @ mk_lo^T + q_hi @ mk_hi^T  → [BLOCK_SIZE, K_TILE]
        qk = tl.dot(q_lo, tl.trans(mk_lo)) + tl.dot(q_hi, tl.trans(mk_hi))
        qk = qk * scale

        # Causal mask: q_block_idx < k_block_idx → -inf
        causal = (q_block_idx >= offs_k[None, :])
        qk = tl.where(causal & k_mask[None, :], qk, float('-inf'))

        # Max over BLOCK_SIZE tokens → [K_TILE]
        block_max = tl.max(qk, axis=0)
        block_mean = tl.sum(qk, axis=0) / BLOCK_SIZE
        '''
        # Store
        tl.store(
            OUT_base + q_block_idx * stride_oq + offs_k * stride_ok,
            block_max,
            mask=k_mask
        )
        '''
        tl.store(
            OUT_base + q_block_idx * stride_oq + offs_k * stride_ok,
            block_mean,
            mask=k_mask
        )


def bs_block_score_triton(q_pad, k_pad, bs_block_size, device):
    """
    FlashPrefill-style fused BS block scoring.
    q_pad, k_pad: [B, H, seq_len_pad, D]
    Returns qk_block: [B, H, num_blocks, num_blocks] (float32)
    """
    B, H, seq_len_pad, D = q_pad.shape
    half_head = D // 2
    band_begin = half_head // 3       # 21
    band_size = half_head // 2        # 32
    mid_dim = band_size * 2           # 64
    num_blocks = seq_len_pad // bs_block_size
    scale = 1.0 / math.sqrt(mid_dim)

    # Step 1: Mean-pool K mid-freq into blocks
    mean_k = torch.empty(B, H, num_blocks, mid_dim, dtype=q_pad.dtype, device=device)
    grid_mean = (num_blocks, B * H)
    _bs_mean_pool_k_kernel[grid_mean](
        k_pad, mean_k,
        *k_pad.stride(),
        *mean_k.stride(),
        H, num_blocks,
        band_begin, half_head,
        BLOCK_SIZE=bs_block_size,
        MID_DIM=mid_dim,
        BAND_SIZE=band_size,
        D_HEAD=D,
    )

    # Step 2: Fused block scoring
    qk_block = torch.empty(B, H, num_blocks, num_blocks, dtype=torch.float32, device=device)
    grid_score = (num_blocks, B * H)
    _bs_block_score_kernel[grid_score](
        q_pad, mean_k, qk_block,
        *q_pad.stride(),
        *mean_k.stride(),
        *qk_block.stride(),
        H, num_blocks,
        band_begin, half_head, scale,
        BLOCK_SIZE=bs_block_size,
        MID_DIM=mid_dim,
        BAND_SIZE=band_size,
        D_HEAD=D,
    )

    return qk_block


# ---------- BS (Block Sparse) Triton kernel ----------

def _bs_attn_fwd_configs():
    configs = []
    for w in [4, 8]:
        for s in [2, 3, 4, 5]:
            configs.append(triton.Config({}, num_warps=w, num_stages=s))
    return configs


@triton.autotune(
    configs=_bs_attn_fwd_configs(),
    key=['NUM_ROWS', 'MAX_BLOCKS_PRE_ROW', 'BLOCK_DMODEL'],
)
@triton.jit
def _triton_block_sparse_attn_fwd_kernel(
    Q, K, V, seqlens, sm_scale,
    block_index, row_block_counts,
    Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    H, NUM_ROWS, MAX_BLOCKS_PRE_ROW,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    PROB_QUANT_MODE: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    batch_idx = off_hz // H

    seqlen = tl.load(seqlens + batch_idx)
    if start_m * BLOCK_M >= seqlen:
        return

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)

    qo_offset = batch_idx * stride_qz + (off_hz % H) * stride_qh
    kv_offset = batch_idx * stride_kz + (off_hz % H) * stride_kh

    q_ptrs = Q + qo_offset + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    o_ptrs = Out + qo_offset + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok

    m_mask = offs_m[:, None] < seqlen
    q = tl.load(q_ptrs, mask=m_mask, other=0.0)
    q = (q * sm_scale * 1.44269504).to(K.dtype.element_ty)

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)

    static_causal_mask = tl.arange(0, BLOCK_M)[:, None] >= tl.arange(0, BLOCK_N)[None, :]

    row_idx = off_hz * NUM_ROWS + start_m
    valid_blocks = tl.load(row_block_counts + row_idx)
    blocks_ptr = block_index + row_idx * MAX_BLOCKS_PRE_ROW

    k_base_ptrs = K + kv_offset + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kk
    v_base_ptrs = V + kv_offset + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vk

    # Prefetch first block index before loop (software pipelining)
    real_block_idx = tl.load(blocks_ptr, mask=(valid_blocks > 0), other=0)

    for i in range(valid_blocks):
        # Prefetch next block index — overlaps with current iteration's computation
        next_block_idx = tl.load(blocks_ptr + (i + 1), mask=(i + 1 < valid_blocks), other=0)

        start_n_offs = real_block_idx * BLOCK_N
        cols = start_n_offs + offs_n
        n_mask = cols < seqlen

        k_ptrs = k_base_ptrs + start_n_offs * stride_kn
        v_ptrs = v_base_ptrs + start_n_offs * stride_vn

        k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32)

        if real_block_idx == start_m:
            qk = tl.where(static_causal_mask, qk, float("-inf"))

        qk = tl.where(m_mask & n_mask[None, :], qk, float("-inf"))

        m_i_new = tl.maximum(m_i, tl.max(qk, 1))
        m_i_new_safe = tl.where(m_i_new == float("-inf"), 0.0, m_i_new)

        alpha = tl.math.exp2(m_i - m_i_new_safe)
        p = tl.math.exp2(qk - m_i_new_safe[:, None])
        p = p.to(tl.float16).to(tl.float32)
        if PROB_QUANT_MODE == 1:
            p = tl.maximum(p, 0.0)
            p = _triton_round_nearest(p * 127.0) * 0.007874015748031496
        elif PROB_QUANT_MODE == 2:
            p = tl.maximum(p, 0.0)
            p_scale = tl.maximum(tl.max(p, 1) / 127.0, 1.0e-8)
            p = _triton_round_nearest(p / p_scale[:, None]) * p_scale[:, None]

        acc *= alpha[:, None]
        acc += tl.dot(p.to(V.dtype.element_ty), v, out_dtype=tl.float32)

        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_i_new

        real_block_idx = next_block_idx  # swap prefetched index

    l_i_safe = tl.where(l_i == 0.0, 1.0, l_i)
    acc /= l_i_safe[:, None]
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=m_mask)


def _triton_block_sparse_attention(
    q, k, v, seqlens, block_index, row_block_counts, sm_scale, out,
    block_size_M=64, block_size_N=64,
    prob_quant_mode=0,
):
    B, H, L, D = q.shape
    NUM_ROWS = triton.cdiv(L, block_size_M)
    grid = (NUM_ROWS, B * H, 1)

    _triton_block_sparse_attn_fwd_kernel[grid](
        q, k, v, seqlens, sm_scale,
        block_index, row_block_counts, out,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        H, NUM_ROWS, block_index.shape[-1],
        BLOCK_M=block_size_M, BLOCK_N=block_size_N,
        BLOCK_DMODEL=D,
        PROB_QUANT_MODE=prob_quant_mode,
    )


# ============================================================================
# Sparse prefill: adapted from batched_minference_prefill for Llama 3.1
# ============================================================================

def batched_sparse_prefill(
    q, k, v,
    layer_idx,
    layer_sparse_config,
    block_size_M=32,
    block_size_N=32,
    # VLM parameters (kept for future use, empty defaults for LLM)
    vision_ranges=None,
    text_ranges=None,
    frame_ranges=None,
    frame_size=None,
):
    """Compute sparse attention for one layer during prefill.

    Groups heads into VS and BS lists based on config, then runs the
    appropriate Triton kernel for each group.
    """
    global BS_SPARSITY_STATS
    bsz, num_heads, seq_len, head_dim = q.shape
    device = q.device
    out = torch.empty_like(q)
    
    # Select timer (real or no-op)
    use_timer = ENABLE_TIMER and (TIMER_LAYER < 0 or TIMER_LAYER == layer_idx)
    timer = CUDATimer() if use_timer else _NOOP_TIMER

    if vision_ranges is None:
        vision_ranges = []
    if text_ranges is None:
        text_ranges = []
    if frame_ranges is None:
        frame_ranges = []

    def _get_head_cfg(head_id):
        head_cfg = layer_sparse_config.get(str(head_id), layer_sparse_config.get(head_id, {}))
        if not head_cfg:
            head_cfg = {}
        return head_cfg

    # ----- 1. Group heads by pattern -----
    with timer.record("1. Config: Head Grouping"):
        vs_heads, bs_heads = [], []
        vs_v_sizes, vs_s_sizes = [], []
        vs_use_original_scores = []
        bs_margin_triplets = []

        for head_id in range(num_heads):
            head_cfg = _get_head_cfg(head_id)
            pattern = head_cfg.get("pattern", "block_sparse")

            if pattern == "vertical_and_slash":
                vs_heads.append(head_id)
                sparsity = head_cfg.get("sparsity", 0.05) + 0.015
                vs_v_sizes.append(min( seq_len, int(sparsity * 1 * seq_len)))
                vs_s_sizes.append(min( seq_len, int(sparsity * 1 * seq_len)))
                vs_use_original_scores.append(_vs_use_original_selection(head_cfg))
            else:
                bs_heads.append(head_id)
                dynamic_margin_stats = head_cfg.get("dynamic_margin_stats", {})
                triplet = dynamic_margin_stats.get("dynamic_margin_triplet")
                if triplet is None or len(triplet) != 3:
                    raise ValueError(
                        f"Missing or invalid dynamic_margin_stats.dynamic_margin_triplet "
                        f"for layer={layer_idx} head={head_id}: {triplet!r}"
                    )
                bs_margin_triplets.append(tuple(float(x) for x in triplet))

    # =====================================================================
    # VS branch
    # =====================================================================
    if len(vs_heads) > 0:
        H_vs = len(vs_heads)
        prob_quant_mode = _prob_quant_mode_from_runtime()

        # --- Estimate vertical / slash importance from last 128 rows ---
        with timer.record("2. VS: QK Estimation (Original/Scheme-B)"):
            last_q = min(128, seq_len)
            st = max(0, seq_len - last_q)
            ed = seq_len
            sz = ed - st

            # Lazy slice: st:ed first (free View), then vs_heads (copies only 128 rows)
            q_vs = q[:, :, st:ed, :][:, vs_heads, :, :].contiguous()
            # k needs full seq, but matmul handles strided input — skip .contiguous()
            k_vs = k[:, vs_heads, :, :]
            vs_head_t = torch.tensor(vs_heads, dtype=torch.long, device=device)
            q_vs, _ = fake_quant_qkv(
                q_vs,
                tensor_name="q",
                layer_idx=layer_idx,
                head_indices=vs_head_t,
                full_num_heads=num_heads,
                out_dtype=torch.bfloat16,
            )
            k_vs, _ = fake_quant_qkv(
                k_vs,
                tensor_name="k",
                layer_idx=layer_idx,
                head_indices=vs_head_t,
                full_num_heads=num_heads,
                out_dtype=torch.bfloat16,
            )

            qk_vs = torch.matmul(q_vs, k_vs.transpose(-1, -2)) / math.sqrt(head_dim)

            # Precision causal mask: only the sz×sz bottom-right corner needs masking
            if sz > 0:
                mask = torch.triu(torch.ones(sz, sz, dtype=torch.bool, device=device), diagonal=1)
                qk_vs[..., -sz:].masked_fill_(mask, float('-inf'))

            vertical, slash = _compiled_vs_scores(qk_vs, sz, bsz, H_vs, ed)

            scheme_b_positions = [
                idx for idx, use_original in enumerate(vs_use_original_scores)
                if not use_original
            ]
            if scheme_b_positions:
                scheme_b_t = torch.tensor(scheme_b_positions, dtype=torch.long, device=device)
                for sb_start in range(0, len(scheme_b_positions), VS_SCHEME_B_HEAD_CHUNK):
                    sb_end = min(sb_start + VS_SCHEME_B_HEAD_CHUNK, len(scheme_b_positions))
                    sb_t = scheme_b_t[sb_start:sb_end]
                    vertical_b, slash_b = _scheme_b_vs_scores(qk_vs.index_select(1, sb_t), sz)
                    vertical_b = vertical_b.to(vertical.dtype)
                    slash_b = slash_b.to(slash.dtype)
                    vertical.index_copy_(1, sb_t, vertical_b)
                    slash.index_copy_(1, sb_t, slash_b)
                    del vertical_b, slash_b
                del scheme_b_t

            # Force-keep first 30 columns and last 30 slashes
            vertical[..., :30] = float('inf')
            slash[..., -30:] = float('inf')

            del qk_vs, q_vs, k_vs, vs_head_t

        # --- TopK for each VS head ---
        with timer.record("3. VS: TopK & Sort"):
            max_v = max(vs_v_sizes)
            max_s = max(vs_s_sizes)
            v_idx_padded = torch.full((bsz, H_vs, max_v), 2147483647, dtype=torch.int32, device=device)
            s_idx_padded = torch.full((bsz, H_vs, max_s), -1, dtype=torch.int32, device=device)

            # --- Batched vertical topk ---
            max_v_k = min(max(vs_v_sizes), seq_len)
            v_topk_all = torch.topk(vertical, max_v_k, dim=-1).indices          # [bsz, H_vs, max_v_k]

            # Per-head masking BEFORE sort: topk returns indices ordered by importance,
            # so entries beyond vs_v_sizes[i] are the least important — sentinel them out.
            vs_v_t = torch.tensor(vs_v_sizes, device=device)                    # [H_vs]
            col_range_v = torch.arange(max_v_k, device=device)                  # [max_v_k]
            valid_v_mask = col_range_v.unsqueeze(0) < vs_v_t.unsqueeze(1)       # [H_vs, max_v_k]
            v_topk_all = torch.where(valid_v_mask.unsqueeze(0), v_topk_all,
                                     torch.tensor(2147483647, dtype=torch.int64, device=device))
            v_sorted_all = v_topk_all.sort(dim=-1)[0].to(torch.int32)           # [bsz, H_vs, max_v_k]
            v_idx_padded[:, :, :max_v_k] = v_sorted_all

            # --- Batched slash topk ---
            max_s_k = min(max(vs_s_sizes), seq_len)
            s_topk_all = torch.topk(slash, max_s_k, dim=-1).indices             # [bsz, H_vs, max_s_k]

            # Per-head masking BEFORE transform: mask least important entries
            vs_s_t = torch.tensor(vs_s_sizes, device=device)                    # [H_vs]
            col_range_s = torch.arange(max_s_k, device=device)                  # [max_s_k]
            valid_s_mask = col_range_s.unsqueeze(0) < vs_s_t.unsqueeze(1)       # [H_vs, max_s_k]
            # For slash: transform valid indices, sentinel the rest
            s_diag_all = ((seq_len - 1) - s_topk_all).to(torch.int32)
            s_diag_all = torch.where(valid_s_mask.unsqueeze(0), s_diag_all,
                                     torch.tensor(-1, dtype=torch.int32, device=device))
            s_diag_all = s_diag_all.sort(dim=-1, descending=True)[0]
            s_idx_padded[:, :, :max_s_k] = s_diag_all

            del vertical, slash
            torch.cuda.empty_cache()

        # --- Build indices & run VS kernel in sub-batches to limit memory ---
        # At 131K, block_offset (bsz, H, n_rows, max_block) and column_index
        # (bsz, H, n_rows, max_cols) can be enormous when H is large.
        # Process VS heads in chunks of VS_HEAD_CHUNK to bound peak allocation.
        vs_block_size = 32  # VS kernel tile size
        n_rows = (seq_len + vs_block_size - 1) // vs_block_size
        # For pure LLM (no stair/slash_block modes), max written columns per
        # row equals NNZ_V = max_v.  The *3 multiplier is only needed for VLM
        # frame-shift logic.
        max_cols = max_v
        max_block = seq_len // vs_block_size + 1

        seqlens_t = torch.full((bsz,), seq_len, dtype=torch.int32, device=device)
        frames_t = torch.tensor(frame_ranges or [], dtype=torch.int32, device=device)
        n_frames = max(0, len(frame_ranges) - 1) if frame_ranges else 0

        # For pure LLM: set last_text_range beyond any end_m so no row
        # triggers the "dense fallback" branch in the CUDA kernel.
        # (end_m = start_m + BLOCK_SIZE_M; max end_m = n_rows * BLOCK_SIZE_M)
        last_text_range = text_ranges[-1][0] if text_ranges else (seq_len + vs_block_size)

        VS_HEAD_CHUNK = 11  # process 11 heads at a time (22 heads → 2 iterations)
        for ch_start in range(0, H_vs, VS_HEAD_CHUNK):
            ch_end = min(ch_start + VS_HEAD_CHUNK, H_vs)
            h_sub = ch_end - ch_start
            ch_head_ids = vs_heads[ch_start:ch_end]

            q_ch = q[:, ch_head_ids, :, :].contiguous()
            k_ch = k[:, ch_head_ids, :, :].contiguous()
            v_ch = v[:, ch_head_ids, :, :].contiguous()

            ch_head_t = torch.tensor(ch_head_ids, dtype=torch.long, device=device)
            q_ch_low, _ = fake_quant_qkv(
                q_ch,
                tensor_name="q",
                layer_idx=layer_idx,
                head_indices=ch_head_t,
                full_num_heads=num_heads,
                out_dtype=torch.bfloat16,
            )
            k_ch_low, _ = fake_quant_qkv(
                k_ch,
                tensor_name="k",
                layer_idx=layer_idx,
                head_indices=ch_head_t,
                full_num_heads=num_heads,
                out_dtype=torch.bfloat16,
            )
            v_ch_low, _ = fake_quant_qkv(
                v_ch,
                tensor_name="v",
                layer_idx=layer_idx,
                head_indices=ch_head_t,
                full_num_heads=num_heads,
                out_dtype=torch.bfloat16,
            )

            v_idx_ch = v_idx_padded[:, ch_start:ch_end, :].contiguous()
            s_idx_ch = s_idx_padded[:, ch_start:ch_end, :].contiguous()

            with timer.record(f"4. VS: Index Build (C++ CUDA) [h{ch_start}:{ch_end}]"):
                blk_cnt = torch.zeros((bsz, h_sub, n_rows), dtype=torch.int32, device=device)
                blk_off = torch.zeros((bsz, h_sub, n_rows, max_block), dtype=torch.int32, device=device)
                col_cnt = torch.zeros((bsz, h_sub, n_rows), dtype=torch.int32, device=device)
                col_idx = torch.zeros((bsz, h_sub, n_rows, max_cols), dtype=torch.int32, device=device)

                slash_block_modes_ch = torch.zeros(h_sub, dtype=torch.int32, device=device)
                stair_modes_ch = torch.zeros(h_sub, dtype=torch.int32, device=device)

                blk_cnt, blk_off, col_cnt, col_idx = custom_index_compiler.convert_indexes_forward(
                    seqlens_t.contiguous(), v_idx_ch.contiguous(), s_idx_ch.contiguous(),
                    blk_cnt.contiguous(), blk_off.contiguous(),
                    col_cnt.contiguous(), col_idx.contiguous(),
                    h_sub, n_rows, block_size_M, block_size_N,
                    max_v, max_s, max_cols, max_block,
                    slash_block_modes_ch.contiguous(), stair_modes_ch.contiguous(),
                    frames_t.contiguous(), last_text_range, n_frames, 0,
                )

            with timer.record(f"5. VS: Triton Kernel [h{ch_start}:{ch_end}]"):
                out_ch = _triton_mixed_sparse_attention(
                    q_ch_low, k_ch_low, v_ch_low, seqlens_t,
                    blk_cnt, blk_off, col_cnt, col_idx,
                    1.0 / math.sqrt(head_dim), vs_block_size, vs_block_size,
                    prob_quant_mode=prob_quant_mode,
                )
                out[:, ch_head_ids, :, :] = out_ch

            del q_ch, k_ch, v_ch, q_ch_low, k_ch_low, v_ch_low, ch_head_t, v_idx_ch, s_idx_ch
            del blk_cnt, blk_off, col_cnt, col_idx, out_ch
            del slash_block_modes_ch, stair_modes_ch

        del v_idx_padded, s_idx_padded

    # =====================================================================
    # BS branch (dynamic margin at runtime)
    # =====================================================================
    if len(bs_heads) > 0:
        prob_quant_mode = _prob_quant_mode_from_runtime()
        with timer.record("7. BS: Slice & Pad"):
            q_bs = q[:, bs_heads, :, :].contiguous()
            k_bs = k[:, bs_heads, :, :].contiguous()
            v_bs = v[:, bs_heads, :, :].contiguous()

            bs_block_size = BS_BLOCK_SIZE
            B, H_b, seq_L, D = q_bs.shape

            # Pad to multiple of bs_block_size
            pad_amount = (bs_block_size - (seq_L % bs_block_size)) % bs_block_size
            if pad_amount > 0:
                q_pad = F.pad(q_bs, (0, 0, 0, pad_amount))
                k_pad = F.pad(k_bs, (0, 0, 0, pad_amount))
                v_pad = F.pad(v_bs, (0, 0, 0, pad_amount))
            else:
                q_pad, k_pad, v_pad = q_bs, k_bs, v_bs

            bs_head_t = torch.tensor(bs_heads, dtype=torch.long, device=device)
            q_pad_low, _ = fake_quant_qkv(
                q_pad,
                tensor_name="q",
                layer_idx=layer_idx,
                head_indices=bs_head_t,
                full_num_heads=num_heads,
                out_dtype=torch.bfloat16,
            )
            k_pad_low, _ = fake_quant_qkv(
                k_pad,
                tensor_name="k",
                layer_idx=layer_idx,
                head_indices=bs_head_t,
                full_num_heads=num_heads,
                out_dtype=torch.bfloat16,
            )
            v_pad_low, _ = fake_quant_qkv(
                v_pad,
                tensor_name="v",
                layer_idx=layer_idx,
                head_indices=bs_head_t,
                full_num_heads=num_heads,
                out_dtype=torch.bfloat16,
            )

        with timer.record("8. BS: MeanQ-MeanK Block Scoring"):
            actual_block_num = q_pad.shape[2] // bs_block_size
            seq_idx = torch.arange(actual_block_num, device=device)
            q_block_means = q_pad.view(B, H_b, actual_block_num, bs_block_size, D).float().mean(dim=3)
            k_block_means = k_pad.view(B, H_b, actual_block_num, bs_block_size, D).float().mean(dim=3)
            qk_block = torch.einsum("bhqd,bhkd->bhqk", q_block_means, k_block_means)
            qk_block.mul_(1.0 / math.sqrt(D))
            del q_block_means, k_block_means

        with timer.record("9. BS: Dynamic Margin & Mask"):
            row_idx_b    = seq_idx.unsqueeze(1)                              # [Qb, 1]
            col_idx_b    = seq_idx.unsqueeze(0)                              # [1, Kb]
            causal_mask_bc = (row_idx_b >= col_idx_b).unsqueeze(0).unsqueeze(0)

            # Mean/max over causally-valid K blocks. Mask qk_block in-place to
            # avoid materializing extra full [B, H, N, N] tensors at 128k.
            valid_counts = (seq_idx + 1).view(1, 1, actual_block_num, 1).to(qk_block.dtype)
            qk_block.masked_fill_(~causal_mask_bc, 0.0)
            mean_qk = qk_block.sum(dim=-1, keepdim=True) / valid_counts

            # Max per block row (FlashPrefill: row-wise max of m_i_block)
            qk_block.masked_fill_(~causal_mask_bc, float("-inf"))
            max_qk = qk_block.amax(dim=-1, keepdim=True)
            spread_qk = torch.clamp(max_qk - mean_qk, min=0.0)
            del mean_qk

            triplets_t = torch.tensor(bs_margin_triplets, dtype=qk_block.dtype, device=device)
            margin_base = triplets_t[:, 0].view(1, H_b, 1, 1)
            margin_long = triplets_t[:, 1].view(1, H_b, 1, 1)
            margin_fat = triplets_t[:, 2].view(1, H_b, 1, 1)
            dynamic_margin = (
                margin_base
                + margin_long * torch.clamp(torch.log(valid_counts), min=0.0)
                + margin_fat * spread_qk
            )
            dynamic_keep_mask = (max_qk - qk_block) <= dynamic_margin
            dynamic_keep_mask &= causal_mask_bc
            del max_qk, spread_qk, dynamic_margin, triplets_t

            first_cols = col_idx_b < min(BS_FORCE_FIRST_COL_BLOCKS, actual_block_num)
            dynamic_keep_mask.logical_or_(first_cols.unsqueeze(0).unsqueeze(0) & causal_mask_bc)

            last_causal_cols = col_idx_b >= torch.clamp(row_idx_b - (BS_FORCE_LAST_COL_BLOCKS - 1), min=0)
            dynamic_keep_mask.logical_or_(last_causal_cols.unsqueeze(0).unsqueeze(0) & causal_mask_bc)

            last_rows = row_idx_b >= max(0, actual_block_num - BS_FORCE_LAST_ROWS)
            dynamic_keep_mask.logical_or_(last_rows.unsqueeze(0).unsqueeze(0) & causal_mask_bc)

        with timer.record("10. BS: Index Gen (GPU)"):
            # --- Index generation (GPU-only, no CPU sync) ---
            row_block_counts = dynamic_keep_mask.sum(dim=-1, dtype=torch.int32).contiguous()
            max_blocks_per_row = max(1, int(row_block_counts.max().item()))

            if SPARSE_BS_LOWMEM_INDEX_GEN:
                block_index = torch.full(
                    (B, H_b, actual_block_num, max_blocks_per_row),
                    -1,
                    dtype=torch.int32,
                    device=device,
                )
                col_idx_i32 = seq_idx.to(torch.int32)
                for b_idx in range(B):
                    for h_idx in range(H_b):
                        for row_idx in range(actual_block_num):
                            cols = col_idx_i32[dynamic_keep_mask[b_idx, h_idx, row_idx]]
                            if cols.numel() > 0:
                                block_index[b_idx, h_idx, row_idx, : cols.numel()] = cols
                del qk_block, dynamic_keep_mask
            else:
                dest_idx = dynamic_keep_mask.cumsum(dim=-1, dtype=torch.int32) - 1
                dest_idx.masked_fill_(~dynamic_keep_mask, max_blocks_per_row)
                del qk_block, dynamic_keep_mask

                out_packed = torch.full(
                    (B, H_b, actual_block_num, max_blocks_per_row + 1),
                    -1, dtype=torch.int32, device=device,
                )
                col_indices = col_idx_b.to(torch.int32).expand(B, H_b, actual_block_num, actual_block_num)
                out_packed.scatter_(dim=3, index=dest_idx, src=col_indices)
                block_index = out_packed[..., :max_blocks_per_row].contiguous()

                del dest_idx, out_packed

        # Track sparsity (actual computed blocks / total causal blocks)
        N_blocks = actual_block_num
        total_causal_blocks = N_blocks * (N_blocks + 1) // 2
        actual_blocks = row_block_counts.sum().item()
        density = actual_blocks / (total_causal_blocks * B * H_b) if total_causal_blocks > 0 else 1.0
        if layer_idx not in BS_SPARSITY_STATS:
            BS_SPARSITY_STATS[layer_idx] = []
        BS_SPARSITY_STATS[layer_idx].append(density)

        # --- Run BS Triton kernel ---
        with timer.record("11. BS: Triton Kernel"):
            seqlens_bs = torch.full((B,), seq_L, dtype=torch.int32, device=device)
            out_pad = torch.empty_like(q_pad_low)

            _triton_block_sparse_attention(
                q=q_pad_low, k=k_pad_low, v=v_pad_low,
                seqlens=seqlens_bs,
                block_index=block_index,
                row_block_counts=row_block_counts,
                sm_scale=1.0 / math.sqrt(D),
                out=out_pad,
                block_size_M=bs_block_size,
                block_size_N=bs_block_size,
                prob_quant_mode=prob_quant_mode,
            )

        if pad_amount > 0:
            out[:, bs_heads, :, :] = out_pad[:, :, :seq_L, :]
        else:
            out[:, bs_heads, :, :] = out_pad

    # Print breakdown if timer is active for this layer
    if use_timer:
        timer.print_breakdown(layer_idx)

    return out


# ============================================================================
# Global config state
# ============================================================================
SPARSE_CONFIG_LIST = None   # list[dict] loaded from JSON
STARTING_LAYER = 0
BS_SPARSITY_STATS = {}      # {layer_idx: [density_ratio, ...]}
SPARSE_ATTENTION_LOGGED = False


def _load_sparse_config(config_path):
    """Load the pre-computed sparse config JSON (list of 32 layer dicts)."""
    global SPARSE_CONFIG_LIST
    if SPARSE_CONFIG_LIST is not None:
        return SPARSE_CONFIG_LIST
    with open(config_path, "r") as f:
        raw_config = json.load(f)
    if not isinstance(raw_config, list):
        raise ValueError(f"Expected top-level list in sparse config, got {type(raw_config).__name__}")
    normalized = []
    for layer_idx, layer_cfg in enumerate(raw_config):
        if not isinstance(layer_cfg, dict):
            raise ValueError(
                f"Expected layer config dict at layer {layer_idx}, got {type(layer_cfg).__name__}"
            )
        normalized.append({str(head_id): head_cfg for head_id, head_cfg in layer_cfg.items()})
    SPARSE_CONFIG_LIST = normalized
    print(f"[Config] Loaded sparse config: {len(SPARSE_CONFIG_LIST)} layers from {config_path}")
    return SPARSE_CONFIG_LIST


# ============================================================================
# Monkey-patched LlamaAttention.forward
# ============================================================================

def _sparse_attn_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: "tuple | None" = None,
    attention_mask: "torch.Tensor | None" = None,
    past_key_values=None,
    cache_position: "torch.LongTensor | None" = None,
    **kwargs,
) -> "tuple[torch.Tensor, torch.Tensor | None]":
    """Drop-in replacement for LlamaAttention.forward.

    All QKV projection, RoPE, and KV-cache logic is identical to original.
    The attention computation is replaced with sparse attention for layers
    >= STARTING_LAYER during prefill (q_len > 1).
    """
    global SPARSE_CONFIG_LIST, STARTING_LAYER, SPARSE_ATTENTION_LOGGED

    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    # Defensive: apply QK norms if present (e.g. future models)
    if hasattr(self, "q_norm") and self.q_norm is not None:
        query_states = self.q_norm(query_states)
    if hasattr(self, "k_norm") and self.k_norm is not None:
        key_states = self.k_norm(key_states)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_values is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_values.update(
            key_states, value_states, self.layer_idx, cache_kwargs,
        )

    bsz, num_heads, q_len, head_dim = query_states.shape

    # GQA expansion
    key_states_expanded = repeat_kv(key_states, self.num_key_value_groups)
    value_states_expanded = repeat_kv(value_states, self.num_key_value_groups)

    is_prefill = q_len > 1

    layer_sparse_config = None
    if (
        is_prefill
        and self.layer_idx >= STARTING_LAYER
        and SPARSE_CONFIG_LIST is not None
        and self.layer_idx < len(SPARSE_CONFIG_LIST)
    ):
        layer_sparse_config = SPARSE_CONFIG_LIST[self.layer_idx]

    if is_prefill and layer_sparse_config is not None:
        # ---- SPARSE PREFILL ----
        if ENABLE_TIMER:
            _start_evt = torch.cuda.Event(enable_timing=True)
            _end_evt = torch.cuda.Event(enable_timing=True)
            _start_evt.record()
        if not SPARSE_ATTENTION_LOGGED:
            runtime_cfg = get_lowbit_runtime_config()
            print(f"running block16 sparse attention (lowbit_compute={runtime_cfg.scheme})")
            SPARSE_ATTENTION_LOGGED = True
        attn_output = batched_sparse_prefill(
            query_states,
            key_states_expanded,
            value_states_expanded,
            self.layer_idx,
            layer_sparse_config,
            block_size_M=32,
            block_size_N=32,
        )

        if ENABLE_TIMER:
            _end_evt.record()
            GLOBAL_PREFILL_EVENTS.append((self.layer_idx, _start_evt, _end_evt))

        attn_output = attn_output.transpose(1, 2).contiguous()
    else:
        if not LOWBIT_DECODE:
            attn_output = _dense_attention_fallback(
                query_states,
                key_states_expanded,
                value_states_expanded,
            )
            if not (attn_output.dim() == 4 and attn_output.shape[1] == q_len):
                attn_output = attn_output.contiguous()
        else:
            attn_output = _lowbit_dense_attention_torch(
                query_states,
                key_states_expanded,
                value_states_expanded,
                layer_idx=self.layer_idx,
            ).transpose(1, 2).contiguous()

    # Free large intermediate tensors before o_proj + MLP to reduce peak memory
    del query_states, key_states, value_states
    del key_states_expanded, value_states_expanded
    torch.cuda.empty_cache()

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, None


# ============================================================================
# Chunked MLP forward (reduces peak memory for long sequences)
# ============================================================================

# Threshold (tokens) above which MLP is chunked to avoid OOM.
# At 131K with intermediate_size=14336, each full MLP forward needs ~10.5 GB
# for gate + up + gate*up intermediates.  Chunking to 8192 tokens limits this
# to ~660 MB.
MLP_CHUNK_THRESHOLD = 32768
MLP_CHUNK_SIZE = 8192


def _chunked_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Drop-in replacement for LlamaMLP.forward that chunks along seq dim.

    For sequences <= MLP_CHUNK_THRESHOLD tokens the behaviour is identical
    to the original (single fused call).  For longer sequences the input is
    split into non-overlapping chunks of MLP_CHUNK_SIZE tokens and each
    chunk is processed independently.  This caps peak intermediate memory
    at ~chunk_size * intermediate_size * 2 bytes (bf16) * 3 tensors.
    """
    seq_len = x.shape[1] if x.dim() == 3 else x.shape[0]

    if seq_len <= MLP_CHUNK_THRESHOLD:
        # Short sequence — use original fused path (no overhead)
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    # Long sequence — chunk along the token dimension
    if x.dim() == 3:
        B, S, D = x.shape
        out = torch.empty(B, S, D, dtype=x.dtype, device=x.device)
        for start in range(0, S, MLP_CHUNK_SIZE):
            end = min(start + MLP_CHUNK_SIZE, S)
            xc = x[:, start:end, :]
            out[:, start:end, :] = self.down_proj(
                self.act_fn(self.gate_proj(xc)) * self.up_proj(xc)
            )
            del xc
    else:
        # 2D input [S, D] (unlikely for Llama but handle gracefully)
        S, D = x.shape
        out = torch.empty(S, D, dtype=x.dtype, device=x.device)
        for start in range(0, S, MLP_CHUNK_SIZE):
            end = min(start + MLP_CHUNK_SIZE, S)
            xc = x[start:end, :]
            out[start:end, :] = self.down_proj(
                self.act_fn(self.gate_proj(xc)) * self.up_proj(xc)
            )
            del xc

    return out


# ============================================================================
# Monkey-patch utility
# ============================================================================

def patch_llama_for_sparse_inference(
    model,
    config_path: str,
    starting_layer: int = 0,
    *,
    lowbit_scheme: str = "int8_dynamic_per_head",
    lowbit_prob_scheme: Optional[str] = None,
    fixed_scale_path: Optional[str] = None,
):
    """Patch all LlamaAttention layers to use sparse attention during prefill.

    Also patches LlamaMLP to use chunked forward for long sequences to
    prevent OOM from the large intermediate tensors (gate/up projections).
    """
    global STARTING_LAYER, SPARSE_ATTENTION_LOGGED, LOWBIT_DECODE
    STARTING_LAYER = starting_layer
    SPARSE_ATTENTION_LOGGED = False
    LOWBIT_DECODE = _env_flag("SPARSE_LOWBIT_DECODE", False)
    _load_sparse_config(config_path)
    configure_lowbit_runtime(
        scheme=lowbit_scheme,
        prob_scheme=lowbit_prob_scheme,
        fixed_scale_path=resolve_fixed_scale_path(fixed_scale_path),
    )

    attn_count = 0
    mlp_count = 0
    for name, module in model.named_modules():
        cls_name = module.__class__.__name__
        if cls_name == "LlamaAttention":
            module.forward = types.MethodType(_sparse_attn_forward, module)
            attn_count += 1
        elif cls_name == "LlamaMLP":
            module.forward = types.MethodType(_chunked_mlp_forward, module)
            mlp_count += 1

    print(f"[Patch] Patched {attn_count} LlamaAttention layers for sparse inference")
    print(f"[Patch] Patched {mlp_count} LlamaMLP layers with chunked forward "
          f"(chunk_size={MLP_CHUNK_SIZE}, threshold={MLP_CHUNK_THRESHOLD})")
    print(f"[Patch] starting_layer={starting_layer}: layers 0..{starting_layer - 1} use dense, "
          f"{starting_layer}..{attn_count - 1} use sparse")
    runtime_cfg = get_lowbit_runtime_config()
    print(
        f"[Patch] lowbit_compute_scheme={runtime_cfg.scheme}, "
        f"lowbit_prob_scheme={runtime_cfg.prob_scheme}"
        f"{f', fixed_scale_path={runtime_cfg.fixed_scale_path}' if runtime_cfg.fixed_scale_path else ''}, "
        f"lowbit_decode={LOWBIT_DECODE}"
    )
    return model


def print_bs_sparsity_summary(seq_len=None):
    """Print per-layer density stats for BS branch and clear the tracker."""
    global BS_SPARSITY_STATS
    if not BS_SPARSITY_STATS:
        return
    header = "BS Branch Density (actual_blocks / total_causal_blocks)"
    if seq_len is not None:
        header += f"  [seq_len={seq_len}]"
    print(f"\n{'='*60}")
    print(f"  {header}")
    print(f"{'='*60}")
    print(f"  {'Layer':>6s}  {'Avg Density':>12s}")
    print(f"  {'-'*6}  {'-'*12}")
    all_densities = []
    for layer_idx in sorted(BS_SPARSITY_STATS.keys()):
        avg = sum(BS_SPARSITY_STATS[layer_idx]) / len(BS_SPARSITY_STATS[layer_idx])
        all_densities.append(avg)
        print(f"  {layer_idx:>6d}  {avg:>11.4f}")
    overall = sum(all_densities) / len(all_densities)
    print(f"  {'-'*6}  {'-'*12}")
    print(f"  {'AVG':>6s}  {overall:>11.4f}")
    print(f"{'='*60}")
    BS_SPARSITY_STATS = {}


def print_prefill_latency_summary():
    """Print per-layer prefill latency from CUDA events, then clear."""
    global GLOBAL_PREFILL_EVENTS
    if not GLOBAL_PREFILL_EVENTS:
        return
    torch.cuda.synchronize()

    print(f"\n{'='*65}")
    print(f"  Sparse Prefill Per-Layer Latency (ms)")
    print(f"{'='*65}")

    total_time_ms = 0.0
    for idx, (l_idx, s_evt, e_evt) in enumerate(GLOBAL_PREFILL_EVENTS):
        t_ms = s_evt.elapsed_time(e_evt)
        print(f"  Layer {l_idx:02d}: {t_ms:>8.3f} ms")
        total_time_ms += t_ms

    num_layers = len(GLOBAL_PREFILL_EVENTS)
    avg_time = total_time_ms / num_layers if num_layers > 0 else 0.0

    print(f"  {'-'*60}")
    print(f"  Total: {total_time_ms:.3f} ms  |  Avg per layer: {avg_time:.3f} ms")
    print(f"{'='*65}\n")

    GLOBAL_PREFILL_EVENTS.clear()


# ============================================================================
# PPL Measurement
# ============================================================================

@torch.no_grad()
def measure_ppl(
    model,
    tokenizer,
    dataset_name: str = "emozilla/pg19-test",
    dataset_config: str = "default",
    split: str = "test",
    max_samples: int = 0,
    seq_len: int = 32768,
):
    """Measure perplexity at a fixed context length using PG-19 (or similar).

    Each document (book) in the dataset is tokenized independently.  For each
    book, we extract non-overlapping chunks of exactly `seq_len` tokens and
    run each chunk through the model.  Books shorter than `seq_len` are skipped.
    Cross-entropy loss is accumulated across all chunks from all books.

    Args:
        seq_len: Context length for each evaluation chunk (default 32768).
        max_samples: Max total number of chunks to evaluate (0 = all available).
    """
    from datasets import load_dataset

    print(f"\n{'=' * 60}")
    print(f"PPL Measurement: {dataset_name} ({split})")
    print(f"  seq_len={seq_len}, max_samples={max_samples}")
    print(f"{'=' * 60}")

    ds = load_dataset(dataset_name, dataset_config, split=split)

    device = next(model.parameters()).device

    total_nll = 0.0
    total_tokens = 0
    total_chunks = 0
    books_used = 0

    for doc_idx, item in enumerate(ds):
        text = item.get("text", "")
        if not text.strip():
            continue

        input_ids = tokenizer(text, return_tensors="pt").input_ids  # [1, doc_len]
        doc_len = input_ids.shape[1]

        n_chunks = doc_len // seq_len
        if n_chunks == 0:
            # Book too short for this seq_len, skip
            continue

        books_used += 1
        title = item.get("short_book_title", f"doc_{doc_idx}")

        for i in range(n_chunks):
            begin = i * seq_len
            end = begin + seq_len

            input_chunk = input_ids[:, begin:end].to(device)

            # Run through the model backbone only (skip lm_head) to avoid
            # the 31 GiB logits tensor at 131K seq_len.
            # Then apply lm_head in sub-chunks during CE loss computation.
            model_out = model.model(input_chunk)
            hidden_states = model_out[0]  # [1, seq_len, hidden_dim]
            del model_out

            # Only keep timer events from the last sample (earlier samples
            # include Triton JIT compilation overhead and are not representative).
            if ENABLE_TIMER and total_chunks < (max_samples - 1 if max_samples > 0 else 0):
                torch.cuda.synchronize()
                GLOBAL_PREFILL_EVENTS.clear()

            shift_hidden = hidden_states[:, :-1, :]  # [1, seq_len-1, D]
            shift_labels = input_chunk[:, 1:]         # [1, seq_len-1]
            del hidden_states, input_chunk

            # Compute CE loss in sub-chunks (lm_head + cross_entropy together)
            loss_chunk_size = 1024
            chunk_nll = 0.0
            chunk_tokens = 0
            for ci in range(0, shift_hidden.shape[1], loss_chunk_size):
                ce = ci + loss_chunk_size
                sub_logits = model.lm_head(shift_hidden[:, ci:ce, :]).float()
                sub_labels = shift_labels[:, ci:ce]
                sub_loss = F.cross_entropy(
                    sub_logits.reshape(-1, sub_logits.shape[-1]),
                    sub_labels.reshape(-1),
                    reduction="sum",
                )
                n_valid = sub_labels.numel()
                chunk_nll += sub_loss.item()
                chunk_tokens += n_valid
                del sub_logits, sub_labels, sub_loss

            del shift_hidden, shift_labels

            if chunk_tokens > 0:
                total_nll += chunk_nll
                total_tokens += chunk_tokens

            total_chunks += 1

            # Aggressive cleanup between chunks — critical at 131K where
            # GPU memory is nearly exhausted after each forward pass.
            import gc
            gc.collect()
            torch.cuda.empty_cache()

            if max_samples > 0 and total_chunks >= max_samples:
                break

        running_ppl = math.exp(total_nll / total_tokens) if total_tokens > 0 else float('inf')
        print(f"  Book {doc_idx + 1} '{title}': {n_chunks} chunk(s), "
              f"running PPL={running_ppl:.4f}  ({total_chunks} chunks, {total_tokens} tokens)")

        if max_samples > 0 and total_chunks >= max_samples:
            print(f"  Reached max_samples={max_samples}, stopping.")
            break

    if total_tokens == 0:
        print("  WARNING: no valid tokens for PPL computation! "
              f"All {len(ds)} documents may be shorter than seq_len={seq_len}.")
        return float('inf')

    avg_nll = total_nll / total_tokens
    ppl = math.exp(avg_nll)
    print(f"\n  Final PPL = {ppl:.4f}  "
          f"(seq_len={seq_len}, {total_chunks} chunks from {books_used} books, {total_tokens} tokens)")
    return ppl


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Llama 3.1 8B Sparse Attention Inference + PPL")
    parser.add_argument("--model_path", type=str,
                        default=__import__("os").environ.get("LLAMA_MODEL", "models/llama"))
    parser.add_argument("--config_path", type=str,
                        default=(__import__("os").environ["AE_VENDOR"] + "/" + 'cfg/llama.json'))
    parser.add_argument("--starting_layer", type=int, default=0,
                        help="Layers 0..starting_layer-1 use dense attention")
    parser.add_argument("--dataset", type=str, default="emozilla/pg19-test",
                        help="HuggingFace dataset name for PPL evaluation")
    parser.add_argument("--dataset_config", type=str, default="default")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--max_samples", type=int, default=0,
                        help="Max number of chunks for PPL (0 = all available)")
    parser.add_argument("--seq_len", type=int, nargs="+",
                        default=[4096, 8192, 16384, 32768, 65536],
                        help="Context length(s) per evaluation chunk (non-overlapping). "
                             "Can specify multiple values to test each.")
    parser.add_argument("--dense_baseline", action="store_true",
                        help="If set, run dense attention (no patching) as baseline PPL")
    parser.add_argument("--enable_timer", action="store_true",
                        help="Enable CUDA event-based latency breakdown per sparse prefill layer")
    parser.add_argument("--timer_layer", type=int, default=-1,
                        help="Print breakdown only for this layer (-1 = all sparse layers)")
    args = parser.parse_args()

    # Set timer globals before any model work
    if args.enable_timer:
        global ENABLE_TIMER, TIMER_LAYER
        ENABLE_TIMER = True
        TIMER_LAYER = args.timer_layer
        print(f"[Timer] Latency breakdown enabled (timer_layer={args.timer_layer})")

    print(f"Loading model from {args.model_path} ...")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, local_files_only=True, trust_remote_code=True,
    )

    # Use flash_attention_2 for both modes to avoid the 32 GiB eager causal
    # mask that LlamaModel.forward allocates at long seq_len.  Our monkey-
    # patched _sparse_attn_forward never uses the passed-in attention_mask
    # (sparse branch has its own Triton causal masking, dense fallback uses
    # flash_attn / SDPA with is_causal=True).
    attn_impl = "flash_attention_2"
    if args.dense_baseline:
        print(f"[Dense baseline] Using attn_implementation='{attn_impl}'")
    else:
        print(f"[Sparse mode] Using attn_implementation='{attn_impl}' (for monkey-patching)")

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
        trust_remote_code=True,
        attn_implementation=attn_impl,
    )
    model.eval()

    num_layers = model.config.num_hidden_layers
    num_heads = model.config.num_attention_heads
    num_kv_heads = getattr(model.config, "num_key_value_heads", num_heads)
    print(f"Model loaded: {num_layers} layers, {num_heads} Q heads, {num_kv_heads} KV heads")

    if not args.dense_baseline:
        patch_llama_for_sparse_inference(model, args.config_path, args.starting_layer)
    else:
        print("[Mode] Dense baseline — no sparse patching applied")

    # Measure PPL at each seq_len
    mode = "DENSE BASELINE" if args.dense_baseline else f"SPARSE (starting_layer={args.starting_layer})"
    results = {}

    for sl in args.seq_len:
        print(f"\n{'#' * 60}")
        print(f"# seq_len = {sl}")
        print(f"{'#' * 60}")
        ppl = measure_ppl(
            model, tokenizer,
            dataset_name=args.dataset,
            dataset_config=args.dataset_config,
            split=args.split,
            max_samples=args.max_samples,
            seq_len=sl,
        )
        results[sl] = ppl

        if not args.dense_baseline:
            print_bs_sparsity_summary(seq_len=sl)
            if args.enable_timer:
                print_prefill_latency_summary()

    # Summary table
    print(f"\n{'=' * 60}")
    print(f"  Mode: {mode}")
    print(f"  Dataset: {args.dataset}")
    print(f"{'=' * 60}")
    print(f"  {'seq_len':>10s}  |  {'PPL':>10s}")
    print(f"  {'-' * 10}  |  {'-' * 10}")
    for sl in args.seq_len:
        print(f"  {sl:>10d}  |  {results[sl]:>10.4f}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
