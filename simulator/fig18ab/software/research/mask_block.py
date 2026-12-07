#!/usr/bin/env python3
"""Online block-head mask redundancy analysis for WikiText 128k chunks."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import torch.nn.functional as F

import head_lists as dump_ref
StopAfterDump = dump_ref.StopAfterDump


DEFAULT_OUTPUT_DIR = (__import__("os").environ["AE_VENDOR"] + "/" + 'outputs/block_head_mask_redundancy_wiki128k_debug')
Q_BLOCKS_PER_GROUP = 8
K_BLOCKS_PER_GROUP = 128
BLOCK_SIZE = 16

CLASS_NAMES = [
    "dense",
    "R2",
    "R3",
    "R4",
    "R5",
    "R6",
    "L2",
    "L3",
    "L4",
    "L5",
    "L6",
    "all_zero",
]
CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_type", choices=("llama", "glm"), required=True)
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--config_path", default=None)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dataset", default="wikitext")
    parser.add_argument("--dataset_config", default="wikitext-2-raw-v1")
    parser.add_argument("--split", default="train")
    parser.add_argument("--dataset_cache_dir", default=None)
    parser.add_argument("--seq_len", type=int, default=131072)
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--start_sample_index", type=int, default=0)
    parser.add_argument("--block_head_chunk", type=int, default=2)
    parser.add_argument("--attn_implementation", default="flash_attention_2")
    parser.add_argument(
        "--forward_mode",
        choices=("flash", "sparse"),
        default="flash",
        help="Use FlashAttention forward for hidden states, or patch model with existing sparse forward.",
    )
    parser.add_argument("--hf_cache_root", default=None)
    parser.add_argument("--start_layer", type=int, default=0)
    parser.add_argument("--max_layers", type=int, default=None)
    parser.add_argument("--stop_after_dump", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def _configure_hf_cache(path: str | None):
    if not path:
        return
    root = Path(path).resolve()
    for child in (root, root / "hub", root / "modules", root / "transformers"):
        child.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(root)
    os.environ["HF_HUB_CACHE"] = str(root / "hub")
    os.environ["HF_MODULES_CACHE"] = str(root / "modules")
    os.environ["TRANSFORMERS_CACHE"] = str(root / "transformers")


def _edge_zero_counts(mask: int) -> Tuple[int, int]:
    left_zeros = 0
    for group in range(Q_BLOCKS_PER_GROUP):
        if mask & (1 << group):
            break
        left_zeros += 1

    right_zeros = 0
    for group in range(Q_BLOCKS_PER_GROUP - 1, -1, -1):
        if mask & (1 << group):
            break
        right_zeros += 1
    return left_zeros, right_zeros


def _build_mask_lookup():
    popcount = np.array([int(mask).bit_count() for mask in range(256)], dtype=np.uint8)
    class_index = np.empty(256, dtype=np.uint8)
    filled_ones = np.empty(256, dtype=np.uint8)

    for mask in range(256):
        if mask == 0:
            class_index[mask] = CLASS_TO_INDEX["all_zero"]
            filled_ones[mask] = 0
            continue

        left_zeros, right_zeros = _edge_zero_counts(mask)
        if left_zeros <= 1 and right_zeros <= 1:
            class_index[mask] = CLASS_TO_INDEX["dense"]
            filled_ones[mask] = 8
        elif right_zeros >= left_zeros:
            bucket = min(right_zeros, 6)
            class_index[mask] = CLASS_TO_INDEX[f"R{bucket}"]
            filled_ones[mask] = 8 - right_zeros
        else:
            bucket = min(left_zeros, 6)
            class_index[mask] = CLASS_TO_INDEX[f"L{bucket}"]
            filled_ones[mask] = 8 - left_zeros

    return {
        "popcount": popcount,
        "class_index": class_index,
        "filled_ones": filled_ones,
    }


MASK_LOOKUP = _build_mask_lookup()


def _filter_layers(heads_by_layer, start_layer: int, max_layers: int | None):
    if max_layers is None:
        return {layer: heads for layer, heads in heads_by_layer.items() if layer >= start_layer}
    return {
        layer: heads
        for layer, heads in heads_by_layer.items()
        if start_layer <= layer < max_layers
    }


def _class_name(index: int) -> str:
    return CLASS_NAMES[int(index)]


def _summarize_grouped_masks(mask_2d: np.ndarray) -> dict:
    mask_2d = np.asarray(mask_2d, dtype=np.bool_)
    if mask_2d.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape={mask_2d.shape}")

    rows, cols = mask_2d.shape
    if rows % Q_BLOCKS_PER_GROUP != 0 or cols % K_BLOCKS_PER_GROUP != 0:
        raise ValueError(
            f"Mask shape must be divisible by {Q_BLOCKS_PER_GROUP} and {K_BLOCKS_PER_GROUP}, got {mask_2d.shape}"
        )

    q_groups = rows // Q_BLOCKS_PER_GROUP
    k_groups = cols // K_BLOCKS_PER_GROUP
    groups = mask_2d.reshape(q_groups, Q_BLOCKS_PER_GROUP, k_groups, K_BLOCKS_PER_GROUP).transpose(0, 2, 1, 3)
    packed = np.packbits(groups.transpose(0, 1, 3, 2), axis=3, bitorder="little")[:, :, :, 0]
    mask8 = packed.reshape(-1)

    class_ids = MASK_LOOKUP["class_index"][mask8]
    orig_ones = MASK_LOOKUP["popcount"][mask8].astype(np.int64, copy=False)
    filled_ones = MASK_LOOKUP["filled_ones"][mask8].astype(np.int64, copy=False)

    num_groups = int(q_groups * k_groups)
    group_ids = np.repeat(np.arange(num_groups, dtype=np.int32), K_BLOCKS_PER_GROUP)
    group_hist = np.bincount(
        group_ids * len(CLASS_NAMES) + class_ids.astype(np.int32, copy=False),
        minlength=num_groups * len(CLASS_NAMES),
    ).reshape(num_groups, len(CLASS_NAMES))
    group_prop = group_hist / K_BLOCKS_PER_GROUP
    group_avg = group_prop.mean(axis=0)

    block_hist = np.bincount(class_ids, minlength=len(CLASS_NAMES))
    block_avg = block_hist / float(mask8.size)

    causal_total = rows * (rows + 1) // 2
    original_selected = int(orig_ones.sum())
    filled_selected = int(filled_ones.sum())
    original_density = original_selected / causal_total if causal_total else 1.0
    filled_density = filled_selected / causal_total if causal_total else 1.0

    return {
        "q_blocks": int(rows),
        "k_blocks": int(cols),
        "group_rows": int(q_groups),
        "group_cols": int(k_groups),
        "group_count": int(num_groups),
        "block_count": int(mask8.size),
        "causal_total": int(causal_total),
        "original_selected": int(original_selected),
        "filled_selected": int(filled_selected),
        "original_density": float(original_density),
        "filled_density": float(filled_density),
        "redundancy_density": float(filled_density - original_density),
        "group_avg": {name: float(group_avg[idx]) for idx, name in enumerate(CLASS_NAMES)},
        "block_avg": {name: float(block_avg[idx]) for idx, name in enumerate(CLASS_NAMES)},
        "group_hist": {name: int(group_hist[:, idx].sum()) for idx, name in enumerate(CLASS_NAMES)},
        "block_hist": {name: int(block_hist[idx]) for idx, name in enumerate(CLASS_NAMES)},
    }


def _triplet_from_cfg(layer_idx: int, head_idx: int, head_cfg: dict):
    dm = head_cfg.get("dynamic_margin_stats", {})
    triplet = dm.get("dynamic_margin_triplet")
    if triplet is None or len(triplet) != 3:
        raise ValueError(
            f"Missing dynamic_margin_stats.dynamic_margin_triplet for layer={layer_idx} head={head_idx}: {triplet!r}"
        )
    return tuple(float(x) for x in triplet)


def _repeat_glm_kv_for_mqa(kv: torch.Tensor, num_attention_heads: int) -> torch.Tensor:
    bsz, num_kv_heads, seq_len, head_dim = kv.shape
    if num_kv_heads == num_attention_heads:
        return kv
    if num_attention_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_attention_heads={num_attention_heads} is not divisible by num_kv_heads={num_kv_heads}"
        )
    repeat_factor = num_attention_heads // num_kv_heads
    kv = kv.unsqueeze(2).expand(bsz, num_kv_heads, repeat_factor, seq_len, head_dim)
    return kv.reshape(bsz, num_attention_heads, seq_len, head_dim)


def _glm_remote_module(attention):
    module = sys.modules.get(attention.__class__.__module__)
    if module is None:
        raise RuntimeError(f"Cannot resolve GLM module for {attention.__class__.__module__}")
    return module


def _glm_project_qkv(attention, hidden_states, rotary_pos_emb, kv_cache=None, use_cache=False):
    mixed_x_layer = attention.query_key_value(hidden_states)
    if attention.multi_query_attention:
        query_layer, key_layer, value_layer = mixed_x_layer.split(
            [
                attention.num_attention_heads_per_partition * attention.hidden_size_per_attention_head,
                attention.num_multi_query_groups_per_partition * attention.hidden_size_per_attention_head,
                attention.num_multi_query_groups_per_partition * attention.hidden_size_per_attention_head,
            ],
            dim=-1,
        )
        query_layer = query_layer.view(
            query_layer.size()[:-1]
            + (attention.num_attention_heads_per_partition, attention.hidden_size_per_attention_head)
        )
        key_layer = key_layer.view(
            key_layer.size()[:-1]
            + (attention.num_multi_query_groups_per_partition, attention.hidden_size_per_attention_head)
        )
        value_layer = value_layer.view(
            value_layer.size()[:-1]
            + (attention.num_multi_query_groups_per_partition, attention.hidden_size_per_attention_head)
        )
    else:
        new_tensor_shape = mixed_x_layer.size()[:-1] + (
            attention.num_attention_heads_per_partition,
            3 * attention.hidden_size_per_attention_head,
        )
        mixed_x_layer = mixed_x_layer.view(*new_tensor_shape)
        query_layer, key_layer, value_layer = mixed_x_layer.split(attention.hidden_size_per_attention_head, dim=-1)

    query_layer, key_layer, value_layer = [x.transpose(1, 2).contiguous() for x in (query_layer, key_layer, value_layer)]

    if rotary_pos_emb is not None:
        rotary_fn = getattr(_glm_remote_module(attention), "apply_rotary_pos_emb", None)
        if rotary_fn is None:
            raise RuntimeError("GLM remote module does not expose apply_rotary_pos_emb")
        query_layer = rotary_fn(query_layer, rotary_pos_emb)
        key_layer = rotary_fn(key_layer, rotary_pos_emb)

    if kv_cache is not None:
        raise RuntimeError("This analysis script only supports prefill without kv_cache.")
    if use_cache:
        use_cache = False

    if attention.multi_query_attention and key_layer.shape[1] != attention.num_attention_heads_per_partition:
        key_layer = _repeat_glm_kv_for_mqa(key_layer, attention.num_attention_heads_per_partition)
        value_layer = _repeat_glm_kv_for_mqa(value_layer, attention.num_attention_heads_per_partition)

    return query_layer.contiguous(), key_layer.contiguous(), value_layer.contiguous()


@torch.no_grad()
def _summarize_block_heads_for_chunk(
    q: torch.Tensor,
    k: torch.Tensor,
    layer_idx: int,
    head_items: Sequence[Tuple[int, dict]],
    block_head_chunk: int,
):
    if not head_items:
        return []
    if q.shape[0] != 1:
        raise RuntimeError(f"Expected batch size 1, got q shape={tuple(q.shape)}")

    device = q.device
    _, _, seq_len, head_dim = q.shape
    pad_amount = (BLOCK_SIZE - (seq_len % BLOCK_SIZE)) % BLOCK_SIZE
    seq_idx = None
    row_idx_b = None
    col_idx_b = None
    causal_mask_bc = None

    records = []
    for start in range(0, len(head_items), block_head_chunk):
        chunk = list(head_items[start:start + block_head_chunk])
        head_ids = [head_idx for head_idx, _ in chunk]
        triplets = [_triplet_from_cfg(layer_idx, head_idx, cfg) for head_idx, cfg in chunk]
        head_t = torch.tensor(head_ids, dtype=torch.long, device=device)

        q_bs = q.index_select(1, head_t).contiguous()
        k_bs = k.index_select(1, head_t).contiguous()
        if pad_amount > 0:
            q_pad = F.pad(q_bs, (0, 0, 0, pad_amount))
            k_pad = F.pad(k_bs, (0, 0, 0, pad_amount))
        else:
            q_pad, k_pad = q_bs, k_bs

        bsz, h_b, seq_l_pad, d_head = q_pad.shape
        actual_block_num = seq_l_pad // BLOCK_SIZE
        if seq_idx is None or seq_idx.numel() != actual_block_num:
            seq_idx = torch.arange(actual_block_num, device=device)
            row_idx_b = seq_idx.unsqueeze(1)
            col_idx_b = seq_idx.unsqueeze(0)
            causal_mask_bc = (row_idx_b >= col_idx_b).unsqueeze(0).unsqueeze(0)

        q_block_means = q_pad.view(bsz, h_b, actual_block_num, BLOCK_SIZE, d_head).float().mean(dim=3)
        k_block_means = k_pad.view(bsz, h_b, actual_block_num, BLOCK_SIZE, d_head).float().mean(dim=3)
        qk_block = torch.einsum("bhqd,bhkd->bhqk", q_block_means, k_block_means)
        qk_block = qk_block * (1.0 / math.sqrt(d_head))
        del q_block_means, k_block_means

        valid_counts = (seq_idx + 1).view(1, 1, actual_block_num, 1).to(qk_block.dtype)
        qk_for_mean = qk_block.masked_fill(~causal_mask_bc, 0.0)
        mean_qk = qk_for_mean.sum(dim=-1, keepdim=True) / valid_counts
        qk_masked = qk_block.masked_fill(~causal_mask_bc, float("-inf"))
        max_qk = qk_masked.amax(dim=-1, keepdim=True)
        spread_qk = torch.clamp(max_qk - mean_qk, min=0.0)
        triplets_t = torch.tensor(triplets, dtype=qk_block.dtype, device=device)
        margin_base = triplets_t[:, 0].view(1, h_b, 1, 1)
        margin_long = triplets_t[:, 1].view(1, h_b, 1, 1)
        margin_fat = triplets_t[:, 2].view(1, h_b, 1, 1)
        dynamic_margin = (
            margin_base
            + margin_long * torch.clamp(torch.log(valid_counts), min=0.0)
            + margin_fat * spread_qk
        )
        keep = (max_qk - qk_masked) <= dynamic_margin
        keep &= causal_mask_bc

        first_cols = col_idx_b < min(Q_BLOCKS_PER_GROUP, actual_block_num)
        keep.logical_or_(first_cols.unsqueeze(0).unsqueeze(0) & causal_mask_bc)
        last_causal_cols = col_idx_b >= torch.clamp(row_idx_b - (Q_BLOCKS_PER_GROUP - 1), min=0)
        keep.logical_or_(last_causal_cols.unsqueeze(0).unsqueeze(0) & causal_mask_bc)
        last_rows = row_idx_b >= max(0, actual_block_num - Q_BLOCKS_PER_GROUP)
        keep.logical_or_(last_rows.unsqueeze(0).unsqueeze(0) & causal_mask_bc)

        keep_cpu = keep[0].detach().cpu().numpy().astype(np.bool_, copy=False)
        for local_idx, (head_idx, head_cfg) in enumerate(chunk):
            head_mask = keep_cpu[local_idx]
            stats = _summarize_grouped_masks(head_mask)
            stats.update(
                {
                    "layer_idx": int(layer_idx),
                    "head_idx": int(head_idx),
                    "selected_cfg": head_cfg.get("dynamic_margin_stats", {}).get("selected_cfg"),
                    "dynamic_margin_triplet": [float(x) for x in triplets[local_idx]],
                }
            )
            records.append(stats)

        del q_bs, k_bs, q_pad, k_pad, qk_block, qk_for_mean, qk_masked
        del mean_qk, max_qk, spread_qk, dynamic_margin, keep, triplets_t
        torch.cuda.empty_cache()

    return records


class LlamaBlockHeadCollector:
    def __init__(self, block_by_layer, args, model_config):
        self.block_by_layer = block_by_layer
        self.args = args
        self.model_config = model_config
        self.records = []
        self.target_layers = sorted(block_by_layer)
        self.max_layer = max(self.target_layers) if self.target_layers else -1

    def make_hook(self, layer_idx: int):
        def hook(module, call_args, kwargs):
            hidden_states = kwargs.get("hidden_states")
            if hidden_states is None:
                hidden_states = call_args[0]
            if hidden_states.shape[0] != 1:
                raise RuntimeError("Only batch size 1 is supported.")
            q_len = int(hidden_states.shape[1])
            num_heads = int(self.model_config.num_attention_heads)
            num_kv_heads = int(getattr(self.model_config, "num_key_value_heads", num_heads))
            num_kv_groups = num_heads // num_kv_heads
            head_dim = int(getattr(self.model_config, "head_dim", self.model_config.hidden_size // num_heads))
            apply_rotary_pos_emb = dump_ref.vs_ref.resolve_apply_rotary(module)
            input_shape = hidden_states.shape[:-1]
            q_shape = (*input_shape, num_heads, head_dim)
            kv_shape = (*input_shape, num_kv_heads, head_dim)

            print(f"[Llama] layer={layer_idx} q_len={q_len}", flush=True)
            with torch.no_grad():
                q_all = module.q_proj(hidden_states).view(q_shape).transpose(1, 2)
                k_all = module.k_proj(hidden_states).view(kv_shape).transpose(1, 2)
                position_embeddings = kwargs.get("position_embeddings")
                if position_embeddings is None:
                    if len(call_args) > 1:
                        position_embeddings = call_args[1]
                    else:
                        raise RuntimeError("Missing Llama position_embeddings in attention pre-hook.")
                cos, sin = position_embeddings
                q_all, k_all = apply_rotary_pos_emb(q_all, k_all, cos, sin)
                if num_kv_groups != 1:
                    k_all = k_all[:, :, None, :, :].expand(
                        -1, -1, num_kv_groups, -1, -1
                    ).reshape(1, num_heads, q_len, head_dim)

                self.records.extend(
                    _summarize_block_heads_for_chunk(
                        q_all,
                        k_all,
                        layer_idx,
                        self.block_by_layer.get(layer_idx, []),
                        int(self.args.block_head_chunk),
                    )
                )
                del q_all, k_all
                torch.cuda.empty_cache()

            if self.args.stop_after_dump and layer_idx == self.max_layer:
                raise StopAfterDump()

        return hook


class GlmBlockHeadCollector:
    def __init__(self, block_by_layer, args):
        self.block_by_layer = block_by_layer
        self.args = args
        self.records = []
        self.target_layers = sorted(block_by_layer)
        self.max_layer = max(self.target_layers) if self.target_layers else -1

    def make_hook(self, layer_idx: int):
        def hook(module, call_args, kwargs):
            hidden_states = kwargs.get("hidden_states")
            attention_mask = kwargs.get("attention_mask")
            rotary_pos_emb = kwargs.get("rotary_pos_emb")
            kv_cache = kwargs.get("kv_cache", None)
            use_cache = kwargs.get("use_cache", True)
            if hidden_states is None:
                hidden_states = call_args[0]
            if attention_mask is None and len(call_args) > 1:
                attention_mask = call_args[1]
            if rotary_pos_emb is None and len(call_args) > 2:
                rotary_pos_emb = call_args[2]
            del attention_mask
            if hidden_states.shape[0] != 1:
                raise RuntimeError("Only batch size 1 is supported.")

            print(f"[GLM] layer={layer_idx} q_len={int(hidden_states.shape[1])}", flush=True)
            with torch.no_grad():
                q_all, k_all, _ = _glm_project_qkv(
                    module,
                    hidden_states,
                    rotary_pos_emb,
                    kv_cache,
                    use_cache,
                )
                self.records.extend(
                    _summarize_block_heads_for_chunk(
                        q_all,
                        k_all,
                        layer_idx,
                        self.block_by_layer.get(layer_idx, []),
                        int(self.args.block_head_chunk),
                    )
                )
                del q_all, k_all
                torch.cuda.empty_cache()

            if self.args.stop_after_dump and layer_idx == self.max_layer:
                raise StopAfterDump()

        return hook


def _load_model_and_tokenizer(args):
    model, tokenizer, model_path = dump_ref.load_model_and_tokenizer(args)
    if args.forward_mode == "sparse":
        model = dump_ref.apply_sparse_forward_patch(model, args, args.config_path)
    else:
        model = dump_ref.apply_flash_forward_memory_patches(model, args)
    return model, tokenizer, model_path


def _select_layers(model, args):
    if args.model_type == "llama":
        layers = dump_ref.get_llama_layers(model)
        num_layers = int(model.config.num_hidden_layers)
        num_heads = int(model.config.num_attention_heads)
    else:
        layers = dump_ref.get_glm_layers(model)
        transformer = model.transformer
        num_layers = int(getattr(transformer, "num_layers", getattr(model.config, "num_layers")))
        num_heads = int(getattr(transformer, "num_attention_heads", getattr(model.config, "num_attention_heads")))
    return layers, num_layers, num_heads


def _summarize_records(records: List[dict]) -> dict:
    if not records:
        zero = {name: 0.0 for name in CLASS_NAMES}
        return {
            "head_count": 0,
            "group_avg": zero,
            "block_avg": zero,
            "original_density": 0.0,
            "filled_density": 0.0,
            "redundancy_density": 0.0,
            "original_selected": 0,
            "filled_selected": 0,
            "causal_total": 0,
        }

    head_count = len(records)
    group_sum = np.zeros(len(CLASS_NAMES), dtype=np.float64)
    block_sum = np.zeros(len(CLASS_NAMES), dtype=np.float64)
    original_selected = 0
    filled_selected = 0
    causal_total = 0
    original_density_sum = 0.0
    filled_density_sum = 0.0

    for rec in records:
        group_sum += np.array([rec["group_avg"][name] for name in CLASS_NAMES], dtype=np.float64)
        block_sum += np.array([rec["block_avg"][name] for name in CLASS_NAMES], dtype=np.float64)
        original_selected += int(rec["original_selected"])
        filled_selected += int(rec["filled_selected"])
        causal_total += int(rec["causal_total"])
        original_density_sum += float(rec["original_density"])
        filled_density_sum += float(rec["filled_density"])

    return {
        "head_count": int(head_count),
        "group_avg": {name: float(group_sum[idx] / head_count) for idx, name in enumerate(CLASS_NAMES)},
        "block_avg": {name: float(block_sum[idx] / head_count) for idx, name in enumerate(CLASS_NAMES)},
        "original_density": float(original_density_sum / head_count),
        "filled_density": float(filled_density_sum / head_count),
        "redundancy_density": float((filled_density_sum - original_density_sum) / head_count),
        "original_selected": int(original_selected),
        "filled_selected": int(filled_selected),
        "causal_total": int(causal_total),
    }


def _write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[Write] {path}", flush=True)


def _run_sample(args, model, tokenizer, model_path, config, layers, block_by_layer, input_ids, chunk_meta):
    if args.model_type == "llama":
        collector = LlamaBlockHeadCollector(block_by_layer, args, model.config)
        handles = [
            layers[layer_idx].self_attn.register_forward_pre_hook(
                collector.make_hook(layer_idx),
                with_kwargs=True,
            )
            for layer_idx in collector.target_layers
        ]
    else:
        collector = GlmBlockHeadCollector(block_by_layer, args)
        handles = [
            layers[layer_idx].self_attention.register_forward_pre_hook(
                collector.make_hook(layer_idx),
                with_kwargs=True,
            )
            for layer_idx in collector.target_layers
        ]

    try:
        with torch.no_grad():
            if args.model_type == "llama":
                _ = model.model(input_ids, use_cache=False)
            else:
                _ = model(input_ids, use_cache=False)
    except StopAfterDump:
        print("[Stop] dumped last configured layer", flush=True)
    finally:
        for handle in handles:
            handle.remove()
        torch.cuda.empty_cache()

    per_head = sorted(collector.records, key=lambda x: (x["layer_idx"], x["head_idx"]))
    payload = {
        "metadata": {
            "model_type": args.model_type,
            "model_path": model_path,
            "config_path": args.config_path,
            "dataset": args.dataset,
            "dataset_config": args.dataset_config,
            "split": args.split,
            "sample_index": int(chunk_meta["sample_index"]),
            "token_begin": int(chunk_meta["token_begin"]),
            "token_end": int(chunk_meta["token_end"]),
            "seq_len": int(args.seq_len),
            "block_size": int(BLOCK_SIZE),
            "q_blocks_per_group": int(Q_BLOCKS_PER_GROUP),
            "k_blocks_per_group": int(K_BLOCKS_PER_GROUP),
            "block_head_chunk": int(args.block_head_chunk),
            "forward_mode": args.forward_mode,
            "start_layer": int(args.start_layer),
            "max_layers": None if args.max_layers is None else int(args.max_layers),
            "chunk_meta": chunk_meta,
            "num_block_heads": int(len(per_head)),
        },
        "heads": per_head,
        "summary": _summarize_records(per_head),
    }
    return payload


def main():
    args = parse_args()
    _configure_hf_cache(args.hf_cache_root)
    if args.block_head_chunk < 1:
        raise ValueError("block_head_chunk must be >= 1")
    if args.start_layer < 0:
        raise ValueError("start_layer must be >= 0")
    if args.max_layers is not None and args.max_layers <= args.start_layer:
        raise ValueError("max_layers must be greater than start_layer")

    model_path_default = dump_ref.DEFAULT_LLAMA_MODEL if args.model_type == "llama" else dump_ref.DEFAULT_GLM_MODEL
    config_path_default = dump_ref.DEFAULT_LLAMA_CONFIG if args.model_type == "llama" else dump_ref.DEFAULT_GLM_CONFIG
    model_path = args.model_path or model_path_default
    config_path = args.config_path or config_path_default

    print(f"[Config] model_type={args.model_type}", flush=True)
    print(f"[Config] model_path={model_path}", flush=True)
    print(f"[Config] config_path={config_path}", flush=True)
    print(f"[Config] forward_mode={args.forward_mode} attn_implementation={args.attn_implementation}", flush=True)
    print(f"[Config] layer_range=[{args.start_layer}, {args.max_layers})", flush=True)

    config = dump_ref.load_config(config_path)
    model, tokenizer, model_path = _load_model_and_tokenizer(args)
    layers, num_layers, num_heads = _select_layers(model, args)
    all_block_by_layer, _ = dump_ref.split_heads(config, num_layers, num_heads)
    block_by_layer = _filter_layers(all_block_by_layer, int(args.start_layer), args.max_layers)
    print(
        f"[Heads] layers={num_layers} heads={num_heads} block={sum(len(v) for v in block_by_layer.values())}",
        flush=True,
    )

    chunks = dump_ref.select_wiki_chunks(tokenizer, args)
    out_dir = Path(args.output_dir) / args.model_type
    out_dir.mkdir(parents=True, exist_ok=True)
    all_payloads = []
    for sample_index, input_ids, chunk_meta in chunks:
        print(f"[Sample] start sample={sample_index}", flush=True)
        input_ids = input_ids.to(next(model.parameters()).device)
        payload = _run_sample(args, model, tokenizer, model_path, config, layers, block_by_layer, input_ids, chunk_meta)
        out_path = out_dir / f"sample_{int(sample_index):03d}.json"
        _write_json(out_path, payload)
        all_payloads.append(payload)
        del input_ids
        torch.cuda.empty_cache()

    summary = {
        "metadata": {
            "model_type": args.model_type,
            "model_path": model_path,
            "config_path": config_path,
            "dataset": args.dataset,
            "dataset_config": args.dataset_config,
            "split": args.split,
            "seq_len": int(args.seq_len),
            "num_samples": int(args.num_samples),
            "start_sample_index": int(args.start_sample_index),
            "block_size": int(BLOCK_SIZE),
            "q_blocks_per_group": int(Q_BLOCKS_PER_GROUP),
            "k_blocks_per_group": int(K_BLOCKS_PER_GROUP),
            "forward_mode": args.forward_mode,
            "start_layer": int(args.start_layer),
            "max_layers": None if args.max_layers is None else int(args.max_layers),
            "block_head_chunk": int(args.block_head_chunk),
        },
        "samples": [
            {
                "sample_index": int(payload["metadata"]["sample_index"]),
                "token_begin": int(payload["metadata"]["token_begin"]),
                "token_end": int(payload["metadata"]["token_end"]),
                "num_block_heads": int(payload["metadata"]["num_block_heads"]),
                "summary": payload["summary"],
            }
            for payload in all_payloads
        ],
        "overall": _summarize_records([head for payload in all_payloads for head in payload["heads"]]),
    }
    _write_json(out_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
