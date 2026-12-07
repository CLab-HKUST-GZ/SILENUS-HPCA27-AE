#!/usr/bin/env python3
"""Measure Qwen3-VL sparse-attention density on long Video-MME samples.

The dense FlashAttention model forward is used only to produce the real Q/K
states.  Each sparse selector is reconstructed in an attention pre-hook, so
this driver neither patches existing inference code nor allocates an LxL token
mask.  Qwen's block16 and VS selection rules intentionally mirror
``sparse_attention_flash_block16_dynamic.py``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

import density_wiki as base
import video_input as videomme


ROOT = Path(__file__).resolve().parent
QWEN_ROOT = ROOT / "VLM" / "Qwen3-VL"
for _path in (str(QWEN_ROOT),):
    if _path not in sys.path:
        sys.path.insert(0, _path)

OUTPUT_ROOT = ROOT / "outputs" / "qwen3vl_videomme_actual_density_xattn095_flex095"
SPARSE_CONFIG = ROOT / "cfg/qwen3vl_videomme_long_block16_meanq_meank_s3_bestcfg_mass_floor_0p92_replaced_new_block_set.json"
MINFERENCE_CONFIG = ROOT / "outputs/minf-long.json"
METHODS = ("prism", "minference", "flexprefill", "xattention", "ours")
DEFAULT_RECORD_INDICES = (900, 1152, 1005)


class StopAfterDensity(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", default=videomme.DEFAULT_MODEL_PATH)
    parser.add_argument("--videomme_tsv", default=videomme.DEFAULT_VIDEOMME_TSV)
    parser.add_argument("--duration", choices=("short", "medium"), default="medium")
    parser.add_argument("--record_indices", nargs="+", type=int, default=list(DEFAULT_RECORD_INDICES))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--sparse_config_path", default=str(SPARSE_CONFIG))
    parser.add_argument("--minference_config_path", default=str(MINFERENCE_CONFIG))
    parser.add_argument("--output_dir", default=str(OUTPUT_ROOT))
    parser.add_argument("--start_layer", type=int, default=0)
    parser.add_argument("--end_layer", type=int, default=None, help="Exclusive layer end.")
    parser.add_argument("--head_chunk", type=int, default=1)
    parser.add_argument("--xattention_threshold", type=float, default=0.95)
    parser.add_argument("--flexprefill_gamma", type=float, default=0.95)
    parser.add_argument("--nframe", type=int, default=1024)
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--target_tokens", type=int, default=129500)
    parser.add_argument("--merge_only", action="store_true")
    return parser.parse_args()


def _causal_elements(seq_len: int) -> int:
    return seq_len * (seq_len + 1) // 2


def _record(layer: int, head: int, method: str, active: int, total: int, **extra: Any) -> dict[str, Any]:
    return base.make_record(layer, head, method, active, total, **extra)


def _block_lengths(seq_len: int, block: int, device: torch.device) -> torch.Tensor:
    nblocks = (seq_len + block - 1) // block
    lengths = torch.full((nblocks,), block, dtype=torch.int64, device=device)
    lengths[-1] = seq_len - block * (nblocks - 1)
    return lengths


def _selected_block_elements(mask: torch.Tensor, block: int, seq_len: int) -> torch.Tensor:
    """Count actual causal token pairs, including a possibly partial last tile."""
    if mask.ndim != 3 or mask.shape[-1] != mask.shape[-2]:
        raise ValueError(f"Expected [heads, blocks, blocks] mask, got {tuple(mask.shape)}")
    nblocks = mask.shape[-1]
    if nblocks != (seq_len + block - 1) // block:
        raise ValueError("Block mask does not match sequence length")
    lengths = _block_lengths(seq_len, block, mask.device)
    lower = torch.tril(mask, diagonal=-1).to(torch.int64)
    lower_weights = lengths[:, None] * lengths[None, :]
    lower_count = (lower * lower_weights).sum(dim=(1, 2), dtype=torch.int64)
    diagonal = torch.diagonal(mask, dim1=1, dim2=2).to(torch.int64)
    diagonal_weight = lengths * (lengths + 1) // 2
    return lower_count + (diagonal * diagonal_weight).sum(dim=1, dtype=torch.int64)


def _streaming_elements(seq_len: int, n_init: int, n_local: int) -> int:
    return base._streaming_elements(seq_len, n_init, n_local)


@torch.no_grad()
def prism_records(q: torch.Tensor, k: torch.Tensor, layer: int) -> list[dict[str, Any]]:
    from prism.prism import prism_block_estimate

    seq_len, block = q.shape[-2], 128
    pad = (-seq_len) % block
    q_est = torch.nn.functional.pad(q, (0, 0, 0, pad)) if pad else q
    k_est = torch.nn.functional.pad(k, (0, 0, 0, pad)) if pad else k
    mask = prism_block_estimate(q_est, k_est, block_size=block).squeeze(0).bool()
    total = _causal_elements(seq_len)
    counts = _selected_block_elements(mask, block, seq_len).cpu().tolist()
    del mask, q_est, k_est
    return [_record(layer, h, "prism", count, total, native_block_size=block) for h, count in enumerate(counts)]


@torch.no_grad()
def xattention_records(q: torch.Tensor, k: torch.Tensor, layer: int, threshold: float) -> list[dict[str, Any]]:
    from baselines.XAttention import xattn_estimate

    seq_len, block = q.shape[-2], 128
    _, mask = xattn_estimate(
        q, k, block_size=block, stride=16, norm=1, threshold=threshold,
        select_mode="inverse", use_triton=True, causal=True, chunk_size=2048,
        kdb=1, keep_sink=True, keep_recent=True,
    )
    nblocks = (seq_len + block - 1) // block
    mask = mask[:, :, :nblocks, :nblocks].squeeze(0).bool()
    total = _causal_elements(seq_len)
    counts = _selected_block_elements(mask, block, seq_len).cpu().tolist()
    del mask
    return [
        _record(layer, h, "xattention", count, total, native_block_size=block, threshold=threshold)
        for h, count in enumerate(counts)
    ]


@torch.no_grad()
def flexprefill_records(q: torch.Tensor, k: torch.Tensor, layer: int, gamma: float) -> list[dict[str, Any]]:
    from baselines.FlexPrefill import get_active_blocks

    seq_len, block = q.shape[-2], 128
    mask = get_active_blocks(
        q.transpose(1, 2), k.transpose(1, 2), k.transpose(1, 2), block,
        gamma, 8, 2147483647, 0.1, False, return_bool=True,
    ).squeeze(0).bool()
    total = _causal_elements(seq_len)
    counts = _selected_block_elements(mask, block, seq_len).cpu().tolist()
    del mask
    return [
        _record(layer, h, "flexprefill", count, total, native_block_size=block, gamma=gamma)
        for h, count in enumerate(counts)
    ]


def _sum_diagonals(qk: torch.Tensor) -> torch.Tensor:
    """Match Qwen's fast_sum_diagonal_matrix: one score per token offset."""
    bsz, heads, rows, cols = qk.shape
    padded = torch.nn.functional.pad(qk, (rows - 1, 0))
    stride_b, stride_h, stride_row, stride_col = padded.stride()
    diagonals = padded.as_strided(
        size=(bsz, heads, cols, rows),
        stride=(stride_b, stride_h, stride_col, stride_row + stride_col),
    )
    return diagonals.sum(dim=-1)


@torch.no_grad()
def _minference_vs_mask(q: torch.Tensor, k: torch.Tensor, vertical_size: int, slash_size: int) -> torch.Tensor:
    """Rebuild MInference's 64-token tile coverage without assuming L % 64 == 0."""
    seq_len, block = q.shape[-2], 64
    nblocks = (seq_len + block - 1) // block
    rows = min(block, seq_len)
    qk = torch.matmul(q[:, :, -rows:].float(), k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
    row_pos = torch.arange(seq_len - rows, seq_len, device=q.device)
    col_pos = torch.arange(seq_len, device=q.device)
    qk.masked_fill_(col_pos[None, None, None, :] > row_pos[None, None, :, None], float("-inf"))
    qk = torch.softmax(qk, dim=-1, dtype=torch.float32)
    vertical = qk.sum(dim=-2)
    vertical[..., :min(30, seq_len)] = float("inf")
    v_idx = torch.topk(vertical, k=min(seq_len, max(30, vertical_size)), dim=-1).indices
    slash_scores = _sum_diagonals(qk)[..., : seq_len - rows + 1]
    slash_scores[..., -min(100, slash_scores.shape[-1]):] = float("inf")
    s_idx = (seq_len - 1) - torch.topk(slash_scores, k=min(slash_scores.shape[-1], max(100, slash_size)), dim=-1).indices
    heads = q.shape[1]
    row_blocks = torch.arange(nblocks, device=q.device).view(nblocks, 1)
    col_blocks = torch.arange(nblocks, device=q.device).view(1, nblocks)
    causal = row_blocks >= col_blocks
    vertical_active = torch.zeros((heads, nblocks), dtype=torch.bool, device=q.device)
    vertical_active.scatter_(1, (v_idx // block).clamp(max=nblocks - 1).reshape(heads, -1), True)
    vertical_mask = vertical_active[:, None, :].expand(-1, nblocks, -1) & causal
    lower = s_idx // block
    upper = (s_idx + block - 1) // block
    offsets = torch.cat((lower, upper), dim=-1).clamp(max=nblocks - 1)
    offset_active = torch.zeros((heads, nblocks), dtype=torch.bool, device=q.device)
    offset_active.scatter_(1, offsets.reshape(heads, -1), True)
    slash_mask = offset_active[:, (row_blocks - col_blocks).clamp_min(0)] & causal
    return vertical_mask | slash_mask


@torch.no_grad()
def minference_records(q: torch.Tensor, k: torch.Tensor, layer: int, profiles: list[dict[str, Any]], head_chunk: int) -> list[dict[str, Any]]:
    seq_len, heads, total = q.shape[-2], q.shape[1], _causal_elements(q.shape[-2])
    profile = profiles[layer] if layer < len(profiles) else {}
    records: list[dict[str, Any]] = []
    for start in range(0, heads, head_chunk):
        for head in range(start, min(heads, start + head_chunk)):
            pattern = profile.get(str(head), ["vertical_and_slash", 1000, 6096, 1.0])
            kind, first, second = str(pattern[0]), int(pattern[1]), int(pattern[2])
            if kind == "stream_llm":
                active = _streaming_elements(seq_len, first, second)
                records.append(_record(layer, head, "minference", active, total, native_block_size=1, pattern=kind))
            elif kind == "vertical_and_slash":
                mask = _minference_vs_mask(q[:, head : head + 1], k[:, head : head + 1], first, second)
                active = int(_selected_block_elements(mask, 64, seq_len)[0].item())
                records.append(_record(layer, head, "minference", active, total, native_block_size=64, pattern=kind))
                del mask
            else:
                raise ValueError(f"Unsupported Qwen MInference pattern {pattern!r}")
        torch.cuda.empty_cache()
    return records


def _block_active_count(keep: torch.Tensor, row_ids: torch.Tensor, lengths: torch.Tensor) -> int:
    """Convert a selected block-row chunk to exact causal token work."""
    cols = torch.arange(keep.shape[-1], device=keep.device)
    row_lengths = lengths[row_ids]
    full = keep & (cols[None, :] < row_ids[:, None])
    active = (full.to(torch.int64) * row_lengths[:, None] * lengths[None, :]).sum(dtype=torch.int64)
    diagonal = keep[torch.arange(keep.shape[0], device=keep.device), row_ids]
    active += (diagonal.to(torch.int64) * (row_lengths * (row_lengths + 1) // 2)).sum(dtype=torch.int64)
    return int(active.item())


def _dynamic_block_records(q: torch.Tensor, k: torch.Tensor, layer: int, heads: list[tuple[int, dict[str, Any]]]) -> list[dict[str, Any]]:
    seq_len, block, total = q.shape[-2], 16, _causal_elements(q.shape[-2])
    nblocks = (seq_len + block - 1) // block
    pad = nblocks * block - seq_len
    q_pad = torch.nn.functional.pad(q, (0, 0, 0, pad)) if pad else q
    k_pad = torch.nn.functional.pad(k, (0, 0, 0, pad)) if pad else k
    lengths = _block_lengths(seq_len, block, q.device)
    col_ids = torch.arange(nblocks, device=q.device)
    result: list[dict[str, Any]] = []
    for head, cfg in heads:
        triplet = cfg.get("dynamic_margin_stats", {}).get("dynamic_margin_triplet")
        if not isinstance(triplet, list) or len(triplet) != 3:
            raise ValueError(f"Missing dynamic margin triplet at layer={layer} head={head}")
        qb = q_pad[:, head : head + 1].view(1, 1, nblocks, block, q.shape[-1]).float().mean(dim=3)
        kb = k_pad[:, head : head + 1].view(1, 1, nblocks, block, q.shape[-1]).float().mean(dim=3)
        base_margin, long_margin, fat_margin = (float(x) for x in triplet)
        active = 0
        for start in range(0, nblocks, 256):
            end = min(nblocks, start + 256)
            rows = col_ids[start:end]
            score = torch.matmul(qb[:, :, start:end], kb.transpose(-1, -2)).squeeze(0).squeeze(0) / math.sqrt(q.shape[-1])
            causal = col_ids[None, :] <= rows[:, None]
            mean = score.masked_fill(~causal, 0).sum(dim=-1, keepdim=True) / (rows[:, None] + 1).to(score.dtype)
            masked = score.masked_fill(~causal, float("-inf"))
            max_score = masked.amax(dim=-1, keepdim=True)
            margin = base_margin + long_margin * torch.log((rows[:, None] + 1).to(score.dtype)).clamp_min(0) + fat_margin * (max_score - mean).clamp_min(0)
            keep = ((max_score - masked) <= margin) & causal
            keep |= ((col_ids[None, :] < 1) & causal)
            keep |= ((col_ids[None, :] >= (rows[:, None] - 2).clamp_min(0)) & causal)
            keep |= ((rows[:, None] >= nblocks - 1) & causal)
            active += _block_active_count(keep, rows, lengths)
            del score, causal, mean, masked, max_score, margin, keep
        result.append(_record(layer, head, "ours", active, total, native_block_size=16, head_kind="block"))
        del qb, kb
        torch.cuda.empty_cache()
    del q_pad, k_pad
    return result


def _legacy_block_records(q: torch.Tensor, k: torch.Tensor, layer: int, heads: list[int]) -> list[dict[str, Any]]:
    """Count native 64-token blocks for coarse-block profile heads."""
    if not heads:
        return []
    seq_len, block, total = q.shape[-2], 64, _causal_elements(q.shape[-2])
    nblocks = (seq_len + block - 1) // block
    pad = nblocks * block - seq_len
    q_pad = torch.nn.functional.pad(q[:, heads], (0, 0, 0, pad)) if pad else q[:, heads]
    k_pad = torch.nn.functional.pad(k[:, heads], (0, 0, 0, pad)) if pad else k[:, heads]
    qb = q_pad.view(1, len(heads), nblocks, block, q.shape[-1]).float().mean(dim=3)
    kb = k_pad.view(1, len(heads), nblocks, block, q.shape[-1]).float().mean(dim=3)
    scores = torch.matmul(qb, kb.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    ids = torch.arange(nblocks, device=q.device)
    causal = ids[:, None] >= ids[None, :]
    valid = (ids + 1).view(1, 1, nblocks, 1).to(scores.dtype)
    scores.masked_fill_(~causal.view(1, 1, nblocks, nblocks), 0.0)
    mean = scores.sum(dim=-1, keepdim=True) / valid
    scores.masked_fill_(~causal.view(1, 1, nblocks, nblocks), float("-inf"))
    max_score = scores.amax(dim=-1, keepdim=True)
    margin = 2.0 + 0.05 * torch.log(320.0 * valid) * (max_score - mean).clamp_min(0.0)
    margin.clamp_(max=15.0)
    keep = (max_score - scores) <= margin
    keep |= (ids[None, :] == 0)
    keep |= ((ids[:, None] - ids[None, :] >= 0) & (ids[:, None] - ids[None, :] <= 2)).view(1, 1, nblocks, nblocks)
    keep &= causal.view(1, 1, nblocks, nblocks)
    counts = _selected_block_elements(keep.squeeze(0), block, seq_len).cpu().tolist()
    del q_pad, k_pad, qb, kb, scores, mean, max_score, margin, keep
    return [
        _record(layer, head, "ours", count, total, native_block_size=block, head_kind="legacy_block")
        for head, count in zip(heads, counts)
    ]


def _unique_sorted(values: torch.Tensor, descending: bool = False) -> np.ndarray:
    values = torch.unique(values).sort(descending=descending).values
    return values.detach().cpu().numpy().astype(np.int64, copy=False)


@torch.no_grad()
def _qwen_vs_records(
    q: torch.Tensor,
    k: torch.Tensor,
    layer: int,
    heads: list[tuple[int, dict[str, Any]]],
    text_ranges: list[tuple[int, int]],
    frame_ranges: list[tuple[int, int]],
    frame_size: int,
) -> list[dict[str, Any]]:
    """Select Qwen VS lists exactly, then count their unexpanded token union."""
    if not heads:
        return []
    seq_len, total = q.shape[-2], _causal_elements(q.shape[-2])
    ids = [head for head, _ in heads]
    cfgs = [cfg for _, cfg in heads]
    hcount = len(ids)
    q_vs, k_vs = q[:, ids], k[:, ids]
    last_q = min(256, int(frame_size) if frame_size > 0 else seq_len)
    if len(text_ranges) > 5:
        center = int(text_ranges[-5][0]) + int(frame_size // 2)
        sample_start = max(0, center - max(1, last_q // 2))
        sample_end = min(seq_len, sample_start + last_q)
        sample_q = q_vs[:, :, sample_start:sample_end]
    elif frame_ranges:
        sample_end = min(seq_len, int(frame_ranges[-1][1]))
        sample_start = max(0, sample_end - last_q)
        sample_q = q_vs[:, :, sample_start:sample_end]
    else:
        sample_q = q_vs[:, :, max(0, seq_len - last_q):]

    # The native implementation applies its causal triangle relative to the
    # sampled row count, even when the sampled vision frame is not final.
    sample_rows = sample_q.shape[-2]
    qk = torch.matmul(sample_q, k_vs.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    sample_causal = torch.ones((sample_rows, seq_len), dtype=torch.bool, device=q.device).tril(diagonal=seq_len - sample_rows)
    qk = torch.where(sample_causal, qk, torch.tensor(-10000.0, dtype=qk.dtype, device=q.device))
    qk = torch.softmax(qk, dim=-1, dtype=torch.float32)
    vertical = qk.sum(dim=-2)
    vertical[..., :min(30, seq_len)] = float("inf")
    slash = _sum_diagonals(qk)
    slash[..., -min(30, seq_len):] = float("inf")

    if text_ranges:
        text_start, text_end = (int(text_ranges[-1][0]), int(text_ranges[-1][1]))
    else:
        text_start, text_end = max(0, seq_len - 1), seq_len
    text_q = q_vs[:, :, text_start:text_end]
    text_rows = max(1, text_q.shape[-2])
    qk_text = torch.matmul(text_q, k_vs.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    text_causal = torch.ones((text_rows, seq_len), dtype=torch.bool, device=q.device).tril(diagonal=seq_len - text_rows)
    qk_text = torch.where(text_causal, qk_text, torch.tensor(-10000.0, dtype=qk_text.dtype, device=q.device))
    qk_text = torch.softmax(qk_text, dim=-1, dtype=torch.float32)
    vertical_text = qk_text.sum(dim=-2)
    vertical_text[..., :min(30, seq_len)] = float("inf")
    slash_text = _sum_diagonals(qk_text)
    slash_text[..., -min(30, seq_len):] = float("inf")

    all_text = None
    records: list[dict[str, Any]] = []
    for local, (head, cfg) in enumerate(zip(ids, cfgs)):
        sparse_degree = float(cfg.get("sparse_degree", 0.3) or 0.3)
        size = min(min(8192, seq_len), int(sparse_degree * 2 * seq_len))
        size = max(1, size)
        vertical_mode = int(cfg.get("vertical_mode", 0) or 0)
        slash_mode = int(cfg.get("slash_mode", 0) or 0)
        grid_vertical_mode = int(cfg.get("grid_vertical_mode", 0) or 0)
        if grid_vertical_mode == 1:
            if all_text is None:
                pieces = [torch.arange(int(start), int(end), dtype=torch.long, device=q.device) for start, end in text_ranges]
                all_text = torch.cat(pieces) if pieces else torch.empty(0, dtype=torch.long, device=q.device)
            vertical_indices = _unique_sorted(all_text[:size])
        elif vertical_mode == 1:
            selected = torch.cat((
                torch.topk(vertical[:, local], k=size).indices,
                torch.topk(vertical_text[:, local], k=size).indices,
            ))
            vertical_indices = _unique_sorted(selected)
        else:
            vertical_indices = np.arange(min(64, seq_len), dtype=np.int64)

        if slash_mode == 1:
            selected = torch.cat((
                torch.topk(slash[:, local], k=size).indices,
                torch.topk(slash_text[:, local], k=size).indices,
            ))
            # Native lists store offsets in descending order after converting
            # diagonal-score indices to q-k offsets.
            slash_indices = _unique_sorted((seq_len - 1) - selected, descending=True)
        else:
            slash_indices = np.arange(seq_len - 1, max(-1, seq_len - 65), -1, dtype=np.int64)

        active = base.vs_ref.vs_mask_selected_count(vertical_indices, slash_indices, seq_len)
        records.append(_record(
            layer, head, "ours", active, total, native_block_size=1,
            head_kind="vertical_slash", no_tile_expansion=True,
            vertical_count=int(vertical_indices.size), slash_count=int(slash_indices.size),
        ))
    del q_vs, k_vs, sample_q, qk, vertical, slash, text_q, qk_text, vertical_text, slash_text
    return records


def _split_ours_heads(layer_cfg: dict[str, Any]) -> tuple[list[tuple[int, dict[str, Any]]], list[tuple[int, dict[str, Any]]], list[int]]:
    dynamic, vs, legacy = [], [], []
    for key, cfg in layer_cfg.items():
        head = int(key)
        vertical_padding = cfg.get("vertical_padding")
        hline = int(cfg.get("hline_mode", 0) or 0)
        if vertical_padding == "block":
            dynamic.append((head, cfg))
        elif vertical_padding != "block_ref" and hline != 1:
            vs.append((head, cfg))
        else:
            legacy.append(head)
    return dynamic, vs, legacy


def ours_records(
    q: torch.Tensor,
    k: torch.Tensor,
    layer: int,
    layer_cfg: dict[str, Any],
    text_ranges: list[tuple[int, int]],
    frame_ranges: list[tuple[int, int]],
    frame_size: int,
) -> list[dict[str, Any]]:
    dynamic, vs, legacy = _split_ours_heads(layer_cfg)
    records = _dynamic_block_records(q, k, layer, dynamic)
    records.extend(_qwen_vs_records(q, k, layer, vs, text_ranges, frame_ranges, frame_size))
    records.extend(_legacy_block_records(q, k, layer, legacy))
    return records


def _project_qk(attn: Any, hidden: torch.Tensor, kwargs: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    from qwen3vl_sparse_adapters import _num_kv_groups, get_qwen3vl_repeat_kv, get_qwen3vl_rotary_fn

    position_embeddings = kwargs.get("position_embeddings")
    if position_embeddings is None:
        raise RuntimeError("Qwen3-VL attention hook requires position_embeddings")
    shape = (*hidden.shape[:-1], -1, attn.head_dim)
    q = attn.q_proj(hidden).view(shape)
    k = attn.k_proj(hidden).view(shape)
    if getattr(attn, "q_norm", None) is not None:
        q = attn.q_norm(q)
    if getattr(attn, "k_norm", None) is not None:
        k = attn.k_norm(k)
    q, k = q.transpose(1, 2), k.transpose(1, 2)
    q, k = get_qwen3vl_rotary_fn()(q, k, position_embeddings[0], position_embeddings[1])
    k = get_qwen3vl_repeat_kv()(k, _num_kv_groups(attn, q.shape[1], k.shape[1]))
    return q.contiguous(), k.contiguous()


class DensityCollector:
    def __init__(self, args: argparse.Namespace, config: list[dict[str, Any]], profiles: list[dict[str, Any]], sample: videomme.PreprocessedSample, stop_layer: int):
        self.args = args
        self.config = config
        self.profiles = profiles
        self.sample = sample
        self.stop_layer = stop_layer
        self.records: list[dict[str, Any]] = []

    def hook(self, layer: int):
        def callback(module: Any, call_args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hidden = kwargs.get("hidden_states")
            if hidden is None:
                hidden = call_args[0]
            with torch.no_grad():
                q, k = _project_qk(module, hidden, kwargs)
                print(f"[Density] record={self.sample.record['index']} layer={layer} methods={','.join(self.args.methods)}", flush=True)
                if "prism" in self.args.methods:
                    self.records.extend(prism_records(q, k, layer))
                if "minference" in self.args.methods:
                    self.records.extend(minference_records(q, k, layer, self.profiles, self.args.head_chunk))
                if "flexprefill" in self.args.methods:
                    self.records.extend(flexprefill_records(q, k, layer, self.args.flexprefill_gamma))
                if "xattention" in self.args.methods:
                    self.records.extend(xattention_records(q, k, layer, self.args.xattention_threshold))
                if "ours" in self.args.methods:
                    self.records.extend(ours_records(
                        q, k, layer, self.config[layer], self.sample.text_ranges,
                        self.sample.frame_ranges, self.sample.frame_size,
                    ))
                del q, k
                torch.cuda.empty_cache()
            if layer == self.stop_layer:
                raise StopAfterDensity()
        return callback


def _move_inputs(inputs: Any, device: torch.device, dtype: torch.dtype | None) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in inputs.items():
        if torch.is_tensor(value):
            value = value.to(device)
            if dtype is not None and torch.is_floating_point(value):
                value = value.to(dtype=dtype)
        moved[key] = value
    return moved


def _load_model(args: argparse.Namespace) -> tuple[Any, Any, list[Any]]:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map={"": 0},
        local_files_only=True, trust_remote_code=True, attn_implementation="flash_attention_2",
    )
    model.eval()
    videomme.patch_visual_fastpath(model)
    videomme.patch_decode_rope(model)
    videomme.patch_language_mlp_chunk(model)
    videomme.patch_language_norm_chunk(model)
    return model, processor, videomme.get_language_layers(model)


def _select_records(args: argparse.Namespace) -> tuple[str, list[dict[str, Any]]]:
    data_root, all_records = videomme.load_videomme_records(args.videomme_tsv)
    selected_by_index = {int(record["index"]): record for record in all_records if record.get("duration") == args.duration}
    missing = [index for index in args.record_indices if index not in selected_by_index]
    if missing:
        raise ValueError(f"Requested non-{args.duration} Video-MME records: {missing}")
    return data_root, [selected_by_index[index] for index in args.record_indices]


def summarize(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    return base.summarize(records)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    base.write_json(path, payload)


def merge(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    files = sorted(p for p in out_dir.glob("sample_*.json") if p.name != "summary.json")
    payloads = [json.loads(path.read_text()) for path in files]
    records = [record for payload in payloads for record in payload["records"]]
    per_sample: dict[int, list[dict[str, Any]]] = {}
    for payload in payloads:
        index = int(payload["metadata"]["record_index"])
        per_sample.setdefault(index, []).extend(payload["records"])
    write_json(out_dir / "summary.json", {
        "metadata": {"source_files": [str(path) for path in files]},
        "overall": summarize(records),
        "per_sample": [
            {"record_index": index, "summary": summarize(sample_records)}
            for index, sample_records in sorted(per_sample.items())
        ],
    })


def main() -> None:
    args = parse_args()
    if args.merge_only:
        merge(args)
        return
    if args.head_chunk < 1:
        raise ValueError("--head_chunk must be >= 1")
    config = json.loads(Path(args.sparse_config_path).read_text())
    profiles = json.loads(Path(args.minference_config_path).read_text())
    model, processor, layers = _load_model(args)
    end_layer = len(layers) if args.end_layer is None else min(args.end_layer, len(layers))
    if not (0 <= args.start_layer < end_layer):
        raise ValueError(f"Invalid layer range [{args.start_layer}, {end_layer})")
    data_root, records = _select_records(args)
    device = next(model.parameters()).device
    for position, record in enumerate(records):
        sample = videomme.preprocess_one(processor, data_root, position, record, args)
        if sample.error is not None or sample.inputs is None:
            raise RuntimeError(f"Preprocess record={record['index']} failed: {sample.error}\n{sample.traceback}")
        print(f"[Sample] record={record['index']} seq_len={sample.seq_len} preprocess={sample.preprocess_s:.2f}s", flush=True)
        collector = DensityCollector(args, config, profiles, sample, end_layer - 1)
        handles = [
            layer.self_attn.register_forward_pre_hook(collector.hook(layer_idx), with_kwargs=True)
            for layer_idx, layer in enumerate(layers) if args.start_layer <= layer_idx < end_layer
        ]
        try:
            inputs = _move_inputs(sample.inputs, device, getattr(model, "dtype", None))
            with torch.inference_mode():
                model(**inputs, use_cache=False)
        except StopAfterDensity:
            print(f"[Stop] completed layers [{args.start_layer}, {end_layer})", flush=True)
        finally:
            for handle in handles:
                handle.remove()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        method_label = "-".join(sorted(args.methods))
        write_json(Path(args.output_dir) / f"sample_{record['index']}_{method_label}_layers_{args.start_layer:03d}_{end_layer - 1:03d}.json", {
            "metadata": {
                "model_type": "qwen3_vl",
                "record_index": int(record["index"]),
                "video": record.get("video"),
                "duration": args.duration,
                "seq_len": sample.seq_len,
                "layers": [args.start_layer, end_layer],
                "methods": args.methods,
                "sparse_config_path": args.sparse_config_path,
                "minference_config_path": args.minference_config_path,
                "xattention_threshold": args.xattention_threshold,
                "flexprefill_gamma": args.flexprefill_gamma,
                "ours_vs_density_source": "original_vertical_slash_lists_no_tile_expansion",
                "vision_ranges": sample.vision_ranges,
                "text_ranges": sample.text_ranges,
                "frame_ranges": sample.frame_ranges,
                "frame_size": sample.frame_size,
            },
            "records": collector.records,
            "summary": summarize(collector.records),
        })
    merge(args)


if __name__ == "__main__":
    main()
