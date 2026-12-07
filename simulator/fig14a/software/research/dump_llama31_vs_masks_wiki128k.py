#!/usr/bin/env python3
"""Dump 0/1 vertical/slash masks for random Llama 3.1 VS heads on Wiki input."""

import argparse
import csv
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F


DEFAULT_MODEL_PATH = "models/llama"
DEFAULT_CONFIG_PATH = (
    f"{__import__('os').environ['AE_VENDOR']}/cfg/"
    "llama.json"
)
DEFAULT_OUTPUT_DIR = f"{__import__('os').environ['AE_VENDOR']}/outputs/vs_masks_wiki128k_debug"

VS_SCHEME_B_RECALL_THRESHOLD = 0.92
VS_SCHEME_B_SPARSITY_THRESHOLD = 0.09
VS_SCHEME_B_FRONT_WINDOW = 128
VS_SCHEME_B_TAIL_WINDOW = 256
VS_SCHEME_B_BLOCK_SIZE = 256
VS_SCHEME_B_POST_COMP_TOPK = 1


class StopAfterSelectedLayers(RuntimeError):
    pass


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--config_path", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dataset", default="wikitext")
    parser.add_argument("--dataset_config", default="wikitext-2-raw-v1")
    parser.add_argument("--split", default="test")
    parser.add_argument("--dataset_cache_dir", default=None)
    parser.add_argument("--seq_len", type=int, default=131072)
    parser.add_argument("--sample_index", type=int, default=0)
    parser.add_argument("--num_heads", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--row_count", type=int, default=128)
    parser.add_argument("--force_keep_count", type=int, default=30)
    parser.add_argument("--sparsity_extra", type=float, default=0.015)
    parser.add_argument("--head_group_size", type=int, default=2)
    parser.add_argument("--attn_implementation", default="flash_attention_2")
    parser.add_argument(
        "--no_stop_after_last_selected_layer",
        action="store_true",
        help="Run all layers instead of stopping after the last selected layer hook has dumped masks.",
    )
    return parser.parse_args()


def resolve_apply_rotary(module):
    try:
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    except ImportError:
        apply_rotary_pos_emb = module.forward.__globals__.get("apply_rotary_pos_emb")
        if apply_rotary_pos_emb is None:
            raise RuntimeError("Cannot resolve apply_rotary_pos_emb for Llama attention")
    return apply_rotary_pos_emb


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


def _vs_row_slot_contrib(slot_sum: torch.Tensor, slot_top_val: torch.Tensor, slot_top_row: torch.Tensor, sz: int):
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
    del post_comp_topk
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

    del num_heads


def _scheme_b_vs_scores(
    qk_vs: torch.Tensor,
    sz: int,
    adaptive_block_size: int = VS_SCHEME_B_BLOCK_SIZE,
    front_window: int = VS_SCHEME_B_FRONT_WINDOW,
    tail_window: int = VS_SCHEME_B_TAIL_WINDOW,
    post_comp_topk: int = VS_SCHEME_B_POST_COMP_TOPK,
):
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
    qk_vs = qk_vs.float()
    row_positions_abs = torch.arange(seq_len - sz, seq_len, device=device, dtype=torch.int64)
    local_mask = _build_vs_local_band_mask(seq_len, row_positions_abs, front_window, tail_window)

    base_qk = qk_vs.masked_fill(~local_mask.unsqueeze(0), float("-inf"))
    init_row_max = base_qk.amax(dim=-1)
    init_row_sumexp = torch.exp(base_qk - init_row_max.unsqueeze(-1)).sum(dim=-1).clamp_min(1e-30)
    row_max = init_row_max.clone()
    row_sumexp = init_row_sumexp.clone()

    local_weights = torch.exp(base_qk - init_row_max.unsqueeze(-1)) / init_row_sumexp.unsqueeze(-1)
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
        exp_old_scale = torch.exp(row_max - new_row_max) * row_sumexp
        exp_block_sum = torch.exp(block_qk_masked - new_row_max.unsqueeze(-1)).sum(dim=-1)
        row_sumexp = torch.where(valid, exp_old_scale + exp_block_sum, row_sumexp)
        row_max = torch.where(valid, new_row_max, row_max)

        candidate_slot = block_id * 2 + 1
        slot_stage_max[:, :, candidate_slot] = row_max
        slot_stage_sumexp[:, :, candidate_slot] = row_sumexp
        block_weights = torch.exp(block_qk_masked - row_max.unsqueeze(-1)) / row_sumexp.unsqueeze(-1)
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

    slot_gamma = torch.exp(slot_stage_max - row_max.unsqueeze(-1)) * slot_stage_sumexp / row_sumexp.unsqueeze(-1).clamp_min(1e-30)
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


def compute_vertical_and_slash_from_qk(qk_vs: torch.Tensor, sz: int, seq_len: int):
    weights = F.softmax(qk_vs, dim=-1, dtype=torch.float32)
    vertical = weights.sum(dim=-2)
    p_pad = F.pad(weights, (sz - 1, 0))
    row_offsets = torch.arange(sz - 1, -1, -1, device=weights.device)
    diag_idx = torch.arange(seq_len, device=weights.device)
    col_idx = diag_idx.unsqueeze(1) + row_offsets.unsqueeze(0)
    slash = p_pad[:, :, torch.arange(sz, device=weights.device), col_idx].sum(dim=-1)
    return vertical, slash


def load_config(config_path: str):
    with open(config_path, "r") as f:
        config = json.load(f)
    if not isinstance(config, list):
        raise ValueError(f"Expected sparse config to be a list of layers: {config_path}")
    return config


def select_random_vs_heads(config, num_heads: int, seed: int):
    candidates = []
    for layer_idx, layer_cfg in enumerate(config):
        for head_key, head_cfg in layer_cfg.items():
            if head_cfg.get("pattern") != "vertical_and_slash":
                continue
            candidates.append((int(layer_idx), int(head_key), head_cfg))

    if len(candidates) < num_heads:
        raise RuntimeError(f"Only found {len(candidates)} vertical_and_slash heads, cannot sample {num_heads}.")

    rng = random.Random(seed)
    selected = rng.sample(candidates, num_heads)
    selected.sort(key=lambda item: (item[0], item[1]))
    return selected, candidates


def select_wiki_chunk(tokenizer, args):
    from datasets import load_dataset

    dataset = load_dataset(
        args.dataset,
        args.dataset_config,
        split=args.split,
        cache_dir=args.dataset_cache_dir,
    )

    target_begin = args.sample_index * args.seq_len
    target_end = target_begin + args.seq_len
    texts = []
    token_count = 0
    docs_used = 0
    for item in dataset:
        text = item.get("text", "")
        if not text or not text.strip():
            continue
        texts.append(text)
        docs_used += 1
        if docs_used == 1 or docs_used % 32 == 0:
            token_count = int(tokenizer("\n\n".join(texts), return_tensors="pt").input_ids.shape[1])
            if token_count >= target_end:
                break

    if token_count < target_end:
        token_count = int(tokenizer("\n\n".join(texts), return_tensors="pt").input_ids.shape[1])

    if token_count < target_end:
        raise RuntimeError(
            f"Not enough tokens in {args.dataset}/{args.dataset_config}/{args.split}: "
            f"need {target_end}, got {token_count}."
        )

    all_ids = tokenizer("\n\n".join(texts), return_tensors="pt").input_ids
    input_ids = all_ids[:, target_begin:target_end].contiguous()
    return input_ids, {
        "dataset": args.dataset,
        "dataset_config": args.dataset_config,
        "split": args.split,
        "sample_index": int(args.sample_index),
        "seq_len": int(args.seq_len),
        "token_begin": int(target_begin),
        "token_end": int(target_end),
        "source_docs_joined": int(docs_used),
        "joined_token_count": int(all_ids.shape[1]),
    }


def group_selected_heads(selected):
    grouped: Dict[int, List[Tuple[int, dict]]] = {}
    for layer_idx, head_idx, head_cfg in selected:
        grouped.setdefault(layer_idx, []).append((head_idx, head_cfg))
    for layer_idx in grouped:
        grouped[layer_idx].sort(key=lambda item: item[0])
    return grouped


def compute_lists_for_scores(
    vertical: torch.Tensor,
    slash: torch.Tensor,
    head_items: Sequence[Tuple[int, dict]],
    seq_len: int,
    force_keep_count: int,
    sparsity_extra: float,
):
    vertical[..., : min(force_keep_count, seq_len)] = float("inf")
    slash[..., max(0, seq_len - force_keep_count):] = float("inf")

    results = []
    for local_idx, (head_idx, head_cfg) in enumerate(head_items):
        sparsity = float(head_cfg.get("sparsity", 0.05)) + float(sparsity_extra)
        k = max(1, min(seq_len, int(sparsity * seq_len)))

        v_idx = torch.topk(vertical[0, local_idx], k=k, dim=-1).indices.sort(dim=-1)[0].to(torch.int64).cpu()
        raw_s_idx = torch.topk(slash[0, local_idx], k=k, dim=-1).indices
        s_idx = ((seq_len - 1) - raw_s_idx).sort(dim=-1, descending=True)[0].to(torch.int64).cpu()
        results.append(
            {
                "head_idx": int(head_idx),
                "k": int(k),
                "sparsity_with_extra": float(sparsity),
                "use_original_selection": bool(_vs_use_original_selection(head_cfg)),
                "vertical_list": v_idx,
                "slash_list": s_idx,
            }
        )
    return results


class MaskCollector:
    def __init__(self, selected, grouped, args, model_config):
        self.selected = selected
        self.grouped = grouped
        self.args = args
        self.model_config = model_config
        self.max_selected_layer = max(grouped)
        self.records = []

    def make_hook(self, layer_idx: int):
        head_items = self.grouped[layer_idx]

        def hook(module, call_args, kwargs, output):
            del call_args, output
            hidden_states = kwargs["hidden_states"]
            if hidden_states.ndim != 3:
                raise RuntimeError(f"Expected hidden_states [B, L, D], got shape {tuple(hidden_states.shape)}")
            if hidden_states.shape[0] != 1:
                raise RuntimeError("This dump script expects batch size 1.")

            q_len = int(hidden_states.shape[1])
            if q_len != self.args.seq_len:
                raise RuntimeError(f"Expected q_len={self.args.seq_len}, got {q_len}")

            num_heads = int(self.model_config.num_attention_heads)
            num_kv_heads = int(getattr(self.model_config, "num_key_value_heads", num_heads))
            num_kv_groups = num_heads // num_kv_heads
            head_dim = int(getattr(self.model_config, "head_dim", self.model_config.hidden_size // num_heads))
            device = hidden_states.device
            sz = min(int(self.args.row_count), q_len)
            st = q_len - sz

            apply_rotary_pos_emb = resolve_apply_rotary(module)
            input_shape = hidden_states.shape[:-1]
            q_shape = (*input_shape, num_heads, head_dim)
            kv_shape = (*input_shape, num_kv_heads, head_dim)

            with torch.no_grad():
                query_all = module.q_proj(hidden_states).view(q_shape).transpose(1, 2).squeeze(0)
                key_all = module.k_proj(hidden_states).view(kv_shape).transpose(1, 2).squeeze(0)

                cos, sin = kwargs["position_embeddings"]
                query_all, key_all = apply_rotary_pos_emb(query_all.unsqueeze(0), key_all.unsqueeze(0), cos, sin)
                query_all = query_all.squeeze(0)
                key_all = key_all.squeeze(0)

                corner_mask = torch.triu(torch.ones(sz, sz, dtype=torch.bool, device=device), diagonal=1)
                print(f"[layer {layer_idx}] dumping {len(head_items)} selected VS head(s)")

                for start in range(0, len(head_items), self.args.head_group_size):
                    chunk_items = head_items[start:start + self.args.head_group_size]
                    head_chunk = [head_idx for head_idx, _ in chunk_items]
                    head_index_t = torch.tensor(head_chunk, dtype=torch.long, device=device)
                    kv_index_t = torch.tensor(
                        [head_idx // num_kv_groups for head_idx in head_chunk],
                        dtype=torch.long,
                        device=device,
                    )

                    q_vs = query_all.index_select(0, head_index_t)[:, st:q_len, :].to(torch.float32)
                    k_vs = key_all.index_select(0, kv_index_t).to(torch.float32)
                    qk_vs = torch.matmul(q_vs, k_vs.transpose(-1, -2)) / math.sqrt(head_dim)
                    qk_vs[..., -sz:].masked_fill_(corner_mask, float("-inf"))
                    qk_vs_batched = qk_vs.unsqueeze(0)

                    vertical, slash = compute_vertical_and_slash_from_qk(qk_vs_batched, sz=sz, seq_len=q_len)
                    scheme_b_positions = [
                        local_idx
                        for local_idx, (_, head_cfg) in enumerate(chunk_items)
                        if not _vs_use_original_selection(head_cfg)
                    ]
                    for local_idx in scheme_b_positions:
                        v_b, s_b = _scheme_b_vs_scores(qk_vs[local_idx:local_idx + 1], sz=sz)
                        vertical[:, local_idx, :] = v_b.unsqueeze(0)
                        slash[:, local_idx, :] = s_b.unsqueeze(0)
                        del v_b, s_b

                    chunk_results = compute_lists_for_scores(
                        vertical=vertical,
                        slash=slash,
                        head_items=chunk_items,
                        seq_len=q_len,
                        force_keep_count=int(self.args.force_keep_count),
                        sparsity_extra=float(self.args.sparsity_extra),
                    )
                    for item in chunk_results:
                        item["layer_idx"] = int(layer_idx)
                        self.records.append(item)
                        print(
                            f"  saved indices for layer={layer_idx} head={item['head_idx']} "
                            f"k={item['k']} scheme={'original' if item['use_original_selection'] else 'scheme_b'}"
                        )

                    del head_index_t, kv_index_t, q_vs, k_vs, qk_vs, qk_vs_batched, vertical, slash
                    torch.cuda.empty_cache()

                del query_all, key_all
                torch.cuda.empty_cache()

            if (not self.args.no_stop_after_last_selected_layer) and layer_idx == self.max_selected_layer:
                raise StopAfterSelectedLayers()

        return hook


def build_masks(records, seq_len: int):
    records = sorted(records, key=lambda item: (item["layer_idx"], item["head_idx"]))
    vertical_masks = torch.zeros((len(records), seq_len), dtype=torch.uint8)
    slash_masks = torch.zeros((len(records), seq_len), dtype=torch.uint8)

    for row_idx, item in enumerate(records):
        vertical_masks[row_idx, item["vertical_list"]] = 1
        slash_masks[row_idx, item["slash_list"]] = 1

    return records, vertical_masks, slash_masks


def write_outputs(output_dir: Path, args, chunk_meta, selected, candidates, records, vertical_masks, slash_masks):
    output_dir.mkdir(parents=True, exist_ok=True)
    pt_path = output_dir / "selected_vs_masks.pt"
    json_path = output_dir / "metadata.json"
    csv_path = output_dir / "selected_heads.csv"

    selected_heads = [
        {
            "layer_idx": int(item["layer_idx"]),
            "head_idx": int(item["head_idx"]),
            "k": int(item["k"]),
            "sparsity_with_extra": float(item["sparsity_with_extra"]),
            "use_original_selection": bool(item["use_original_selection"]),
        }
        for item in records
    ]

    torch.save(
        {
            "vertical_masks": vertical_masks,
            "slash_masks": slash_masks,
            "vertical_lists": [item["vertical_list"] for item in records],
            "slash_lists": [item["slash_list"] for item in records],
            "selected_heads": selected_heads,
            "seq_len": int(args.seq_len),
        },
        pt_path,
    )

    metadata = {
        "model_path": args.model_path,
        "config_path": args.config_path,
        "dataset": args.dataset,
        "dataset_config": args.dataset_config,
        "split": args.split,
        "seq_len": int(args.seq_len),
        "sample_index": int(args.sample_index),
        "num_heads_requested": int(args.num_heads),
        "seed": int(args.seed),
        "row_count": int(args.row_count),
        "force_keep_count": int(args.force_keep_count),
        "sparsity_extra": float(args.sparsity_extra),
        "head_group_size": int(args.head_group_size),
        "attn_implementation": args.attn_implementation,
        "num_vs_candidates": int(len(candidates)),
        "chunk_meta": chunk_meta,
        "selected_heads": selected_heads,
        "pt_path": str(pt_path),
        "csv_path": str(csv_path),
    }
    with json_path.open("w") as f:
        json.dump(metadata, f, indent=2)

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "row",
                "layer_idx",
                "head_idx",
                "k",
                "sparsity_with_extra",
                "use_original_selection",
                "vertical_ones",
                "slash_ones",
            ],
        )
        writer.writeheader()
        for row_idx, item in enumerate(records):
            writer.writerow(
                {
                    "row": row_idx,
                    "layer_idx": item["layer_idx"],
                    "head_idx": item["head_idx"],
                    "k": item["k"],
                    "sparsity_with_extra": item["sparsity_with_extra"],
                    "use_original_selection": item["use_original_selection"],
                    "vertical_ones": int(vertical_masks[row_idx].sum().item()),
                    "slash_ones": int(slash_masks[row_idx].sum().item()),
                }
            )

    print(f"Saved masks: {pt_path}")
    print(f"Saved metadata: {json_path}")
    print(f"Saved selected-head CSV: {csv_path}")


def main():
    args = parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.head_group_size < 1:
        raise ValueError("--head_group_size must be >= 1")

    output_dir = Path(args.output_dir)
    config = load_config(args.config_path)
    selected, candidates = select_random_vs_heads(config, args.num_heads, args.seed)
    grouped = group_selected_heads(selected)
    print(f"Found {len(candidates)} VS candidate heads; selected {len(selected)} with seed={args.seed}")
    for layer_idx, head_idx, head_cfg in selected:
        print(
            f"  selected layer={layer_idx} head={head_idx} "
            f"sparsity={float(head_cfg.get('sparsity', 0.05)):.6f} "
            f"scheme={'original' if _vs_use_original_selection(head_cfg) else 'scheme_b'}"
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=True)
    input_ids, chunk_meta = select_wiki_chunk(tokenizer, args)
    print(
        f"Selected Wiki chunk sample_index={args.sample_index}, seq_len={args.seq_len}, "
        f"docs_joined={chunk_meta['source_docs_joined']}"
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
        trust_remote_code=True,
        attn_implementation=args.attn_implementation,
    )
    model.eval()

    input_ids = input_ids.to(model.model.embed_tokens.weight.device)
    collector = MaskCollector(selected=selected, grouped=grouped, args=args, model_config=model.config)
    handles = []
    try:
        for layer_idx in sorted(grouped):
            handle = model.model.layers[layer_idx].self_attn.register_forward_hook(
                collector.make_hook(layer_idx),
                with_kwargs=True,
            )
            handles.append(handle)

        with torch.no_grad():
            _ = model.model(input_ids, use_cache=False)
    except StopAfterSelectedLayers:
        print("Stopped forward after the last selected layer to save time and memory.")
    finally:
        for handle in handles:
            handle.remove()
        torch.cuda.empty_cache()

    if len(collector.records) != args.num_heads:
        raise RuntimeError(f"Expected {args.num_heads} dumped heads, got {len(collector.records)}")

    records, vertical_masks, slash_masks = build_masks(collector.records, args.seq_len)
    for row_idx, item in enumerate(records):
        v_sum = int(vertical_masks[row_idx].sum().item())
        s_sum = int(slash_masks[row_idx].sum().item())
        if v_sum != item["k"] or s_sum != item["k"]:
            raise RuntimeError(
                f"Mask/list mismatch for layer={item['layer_idx']} head={item['head_idx']}: "
                f"k={item['k']} vertical_sum={v_sum} slash_sum={s_sum}"
            )

    write_outputs(
        output_dir=output_dir,
        args=args,
        chunk_meta=chunk_meta,
        selected=selected,
        candidates=candidates,
        records=records,
        vertical_masks=vertical_masks,
        slash_masks=slash_masks,
    )


if __name__ == "__main__":
    main()
