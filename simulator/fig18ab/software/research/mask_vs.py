#!/usr/bin/env python3
"""Online token-mask density analysis after filling multi-item VS slash windows."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import List, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

import analyze_vs_slash_window_distribution_wiki128k as window_ref
import head_lists as dump_ref


DEFAULT_OUTPUT_DIR = (__import__("os").environ["AE_VENDOR"] + "/" + 'outputs/vs_slash_fill_density_wiki128k_debug')
WINDOW_SIZE = 128
TILE_SIZE = 128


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
    parser.add_argument("--vs_head_chunk", type=int, default=2)
    parser.add_argument("--attn_implementation", default="flash_attention_2")
    parser.add_argument("--forward_mode", choices=("flash", "sparse"), default="flash")
    parser.add_argument("--hf_cache_root", default=None)
    parser.add_argument("--start_layer", type=int, default=0)
    parser.add_argument("--max_layers", type=int, default=None)
    parser.add_argument("--stop_after_dump", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--slash_completion",
        choices=("multi_window_fill", "tile128"),
        default="multi_window_fill",
        help="Fill multi-item offset windows, or expand slash lines to 128x128 causal tiles.",
    )
    return parser.parse_args()


def fill_multi_item_windows(slash_indices: np.ndarray, seq_len: int) -> tuple[np.ndarray, int, int]:
    """Keep singleton windows and fill every other greedy [x-127, x] window."""
    values = np.asarray(slash_indices, dtype=np.int64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("slash_indices must be a non-empty 1D array")
    if np.any(values < 0) or np.any(values >= seq_len):
        raise ValueError("slash_indices contains an out-of-range offset")
    if np.any(values[:-1] <= values[1:]):
        raise ValueError("slash_indices must be strictly descending")

    filled_parts = []
    singleton_windows = 0
    filled_windows = 0
    start = 0
    while start < values.size:
        upper = int(values[start])
        lower = max(0, upper - (WINDOW_SIZE - 1))
        end = start + int(np.searchsorted(-values[start:], -lower, side="right"))
        count = end - start
        if count == 1:
            filled_parts.append(values[start:end])
            singleton_windows += 1
        else:
            filled_parts.append(np.arange(upper, lower - 1, -1, dtype=np.int64))
            filled_windows += 1
        start = end

    filled = np.concatenate(filled_parts)
    if np.any(filled[:-1] <= filled[1:]) or np.any(filled < 0) or np.any(filled >= seq_len):
        raise RuntimeError("Filled slash list is not strictly descending and valid")
    if not np.all(np.isin(values, filled, assume_unique=True)):
        raise RuntimeError("Filled slash list lost an original offset")
    return filled, singleton_windows, filled_windows


def vs_mask_selected_count(vertical_indices: np.ndarray, slash_indices: np.ndarray, seq_len: int) -> int:
    """Count causal pairs selected by vertical columns or slash offsets exactly."""
    vertical = np.asarray(vertical_indices, dtype=np.int64)
    slash = np.asarray(slash_indices, dtype=np.int64)
    if vertical.ndim != 1 or slash.ndim != 1:
        raise ValueError("vertical_indices and slash_indices must be 1D")
    if np.any(vertical < 0) or np.any(vertical >= seq_len) or np.any(slash < 0) or np.any(slash >= seq_len):
        raise ValueError("VS indices must be within sequence range")
    if np.unique(vertical).size != vertical.size or np.unique(slash).size != slash.size:
        raise ValueError("VS indices must be unique")

    vertical_count = int(np.sum(seq_len - vertical, dtype=np.int64))
    slash_count = int(np.sum(seq_len - slash, dtype=np.int64))
    # A vertical key v overlaps slash offset d at exactly q=v+d when q < L.
    slash_ascending = np.sort(slash)
    overlap_count = int(np.searchsorted(slash_ascending, seq_len - vertical, side="left").sum(dtype=np.int64))
    selected = vertical_count + slash_count - overlap_count
    causal_total = seq_len * (seq_len + 1) // 2
    if selected < 0 or selected > causal_total:
        raise RuntimeError(f"Invalid selected count {selected} for seq_len={seq_len}")
    return selected


def vs_mask_selected_count_with_slash_tiles(
    vertical_indices: np.ndarray,
    slash_indices: np.ndarray,
    seq_len: int,
    tile_size: int = TILE_SIZE,
) -> tuple[int, int]:
    """Count V-token columns union exact 128x128 tiles crossed by slash lines."""
    if seq_len % tile_size != 0:
        raise ValueError("This analysis requires seq_len divisible by tile_size")
    vertical = np.asarray(vertical_indices, dtype=np.int64)
    slash = np.asarray(slash_indices, dtype=np.int64)
    if vertical.ndim != 1 or slash.ndim != 1:
        raise ValueError("vertical_indices and slash_indices must be 1D")
    if np.any(vertical < 0) or np.any(vertical >= seq_len) or np.any(slash < 0) or np.any(slash >= seq_len):
        raise ValueError("VS indices must be within sequence range")
    if np.unique(vertical).size != vertical.size or np.unique(slash).size != slash.size:
        raise ValueError("VS indices must be unique")

    num_blocks = seq_len // tile_size
    # A line q-k=d intersects block diagonals floor(d/B), and ceil(d/B)
    # unless d is exactly aligned to a tile diagonal.
    lower_diagonals = slash // tile_size
    upper_diagonals = (slash + tile_size - 1) // tile_size
    active_diagonals = np.unique(np.concatenate((lower_diagonals, upper_diagonals)))
    active_diagonals = active_diagonals[(active_diagonals >= 0) & (active_diagonals < num_blocks)]
    diagonal_active = np.zeros(num_blocks, dtype=np.bool_)
    diagonal_active[active_diagonals] = True
    vertical_blocks = vertical // tile_size

    selected = 0
    active_tile_count = 0
    diagonal_tile_tokens = tile_size * (tile_size + 1) // 2
    for q_block in range(num_blocks):
        active_key_blocks = np.zeros(num_blocks, dtype=np.bool_)
        valid_diagonals = active_diagonals[active_diagonals <= q_block]
        active_key_blocks[q_block - valid_diagonals] = True
        lower_tile_count = int(active_key_blocks[:q_block].sum())
        active_tile_count += lower_tile_count + int(active_key_blocks[q_block])
        # Full lower tiles plus the causal half of an active diagonal tile.
        selected += lower_tile_count * tile_size * tile_size
        if active_key_blocks[q_block]:
            selected += diagonal_tile_tokens

        # Add vertical token columns that are outside all slash-active K tiles.
        uncovered_vertical = vertical[~active_key_blocks[vertical_blocks]]
        q_start = q_block * tile_size
        q_end = q_start + tile_size - 1
        selected += int(np.maximum(0, q_end - np.maximum(q_start, uncovered_vertical) + 1).sum(dtype=np.int64))

    causal_total = seq_len * (seq_len + 1) // 2
    if selected < 0 or selected > causal_total:
        raise RuntimeError(f"Invalid tile-completed selected count {selected} for seq_len={seq_len}")
    return int(selected), int(active_tile_count)


def _density_record(layer_idx: int, head_idx: int, head_cfg: dict, vertical: torch.Tensor, slash: torch.Tensor, seq_len: int, slash_completion: str):
    sparsity = float(head_cfg.get("sparsity", 0.05)) + float(dump_ref.VS_SPARSITY_EXTRA)
    k = max(1, min(seq_len, int(sparsity * seq_len)))
    vertical_indices = torch.topk(vertical, k=k, dim=-1).indices.sort(dim=-1)[0].cpu().numpy().astype(np.int64)
    raw_slash = torch.topk(slash, k=k, dim=-1).indices
    slash_indices = ((seq_len - 1) - raw_slash).sort(dim=-1, descending=True)[0].cpu().numpy().astype(np.int64)
    causal_total = seq_len * (seq_len + 1) // 2
    original_selected = vs_mask_selected_count(vertical_indices, slash_indices, seq_len)
    if slash_completion == "multi_window_fill":
        filled_slash, singleton_windows, filled_windows = fill_multi_item_windows(slash_indices, seq_len)
        filled_selected = vs_mask_selected_count(vertical_indices, filled_slash, seq_len)
        filled_slash_count = int(filled_slash.size)
        active_tile_count = 0
    elif slash_completion == "tile128":
        filled_selected, active_tile_count = vs_mask_selected_count_with_slash_tiles(vertical_indices, slash_indices, seq_len)
        singleton_windows = 0
        filled_windows = 0
        filled_slash_count = int(slash_indices.size)
    else:
        raise ValueError(f"Unsupported slash_completion={slash_completion}")
    if filled_selected < original_selected:
        raise RuntimeError("Filling slash windows reduced selected mask elements")
    return {
        "layer_idx": int(layer_idx),
        "head_idx": int(head_idx),
        "k": int(k),
        "sparsity_with_extra": float(sparsity),
        "use_original_selection": bool(dump_ref.vs_ref._vs_use_original_selection(head_cfg)),
        "original_slash_count": int(slash_indices.size),
        "filled_slash_count": filled_slash_count,
        "added_slash_count": int(filled_slash_count - slash_indices.size),
        "singleton_window_count": int(singleton_windows),
        "filled_window_count": int(filled_windows),
        "active_slash_tile_count": int(active_tile_count),
        "causal_total": int(causal_total),
        "original_selected": int(original_selected),
        "filled_selected": int(filled_selected),
        "original_density": float(original_selected / causal_total),
        "filled_density": float(filled_selected / causal_total),
        "redundancy_density": float((filled_selected - original_selected) / causal_total),
    }


@torch.no_grad()
def compute_vs_density_records(q, k, layer_idx: int, head_items: Sequence[Tuple[int, dict]], vs_head_chunk: int, slash_completion: str):
    if not head_items:
        return []
    if q.shape[0] != 1:
        raise RuntimeError(f"Expected batch size 1, got q shape={tuple(q.shape)}")
    records = []
    device = q.device
    _, _, seq_len, head_dim = q.shape
    score_rows = min(dump_ref.VS_ROW_COUNT, seq_len)
    score_start = seq_len - score_rows
    corner_mask = torch.triu(torch.ones(score_rows, score_rows, dtype=torch.bool, device=device), diagonal=1)

    for start in range(0, len(head_items), vs_head_chunk):
        chunk = list(head_items[start:start + vs_head_chunk])
        head_t = torch.tensor([head_idx for head_idx, _ in chunk], dtype=torch.long, device=device)
        q_vs = q.index_select(1, head_t)[:, :, score_start:seq_len, :].to(torch.float32)
        k_vs = k.index_select(1, head_t).to(torch.float32)
        qk_vs = torch.matmul(q_vs, k_vs.transpose(-1, -2)) / math.sqrt(head_dim)
        qk_vs[..., -score_rows:].masked_fill_(corner_mask, float("-inf"))
        vertical, slash = dump_ref.vs_ref.compute_vertical_and_slash_from_qk(qk_vs, sz=score_rows, seq_len=seq_len)

        for local_idx, (_, head_cfg) in enumerate(chunk):
            if not dump_ref.vs_ref._vs_use_original_selection(head_cfg):
                vertical_b, slash_b = dump_ref.vs_ref._scheme_b_vs_scores(qk_vs[:, local_idx:local_idx + 1], sz=score_rows)
                vertical[:, local_idx:local_idx + 1, :] = vertical_b
                slash[:, local_idx:local_idx + 1, :] = slash_b
                del vertical_b, slash_b

        vertical[..., : min(dump_ref.VS_FORCE_KEEP_COUNT, seq_len)] = float("inf")
        slash[..., max(0, seq_len - dump_ref.VS_FORCE_KEEP_COUNT):] = float("inf")
        for local_idx, (head_idx, head_cfg) in enumerate(chunk):
            records.append(
                _density_record(layer_idx, head_idx, head_cfg, vertical[0, local_idx], slash[0, local_idx], seq_len, slash_completion)
            )

        del q_vs, k_vs, qk_vs, vertical, slash
        torch.cuda.empty_cache()
    return records


class LlamaDensityCollector:
    def __init__(self, vs_by_layer, args, model_config):
        self.vs_by_layer = vs_by_layer
        self.args = args
        self.model_config = model_config
        self.records = []
        self.target_layers = sorted(vs_by_layer)
        self.max_layer = max(self.target_layers) if self.target_layers else -1

    def make_hook(self, layer_idx: int):
        def hook(module, call_args, kwargs, output):
            del output
            hidden_states = kwargs["hidden_states"]
            if hidden_states.shape[0] != 1:
                raise RuntimeError("Only batch size 1 is supported.")
            q_len = int(hidden_states.shape[1])
            num_heads = int(self.model_config.num_attention_heads)
            num_kv_heads = int(getattr(self.model_config, "num_key_value_heads", num_heads))
            num_kv_groups = num_heads // num_kv_heads
            head_dim = int(getattr(self.model_config, "head_dim", self.model_config.hidden_size // num_heads))
            apply_rotary = dump_ref.vs_ref.resolve_apply_rotary(module)
            q_shape = (*hidden_states.shape[:-1], num_heads, head_dim)
            kv_shape = (*hidden_states.shape[:-1], num_kv_heads, head_dim)
            print(f"[Llama] layer={layer_idx} q_len={q_len}", flush=True)
            with torch.no_grad():
                q_all = module.q_proj(hidden_states).view(q_shape).transpose(1, 2)
                k_all = module.k_proj(hidden_states).view(kv_shape).transpose(1, 2)
                position_embeddings = kwargs.get("position_embeddings")
                if position_embeddings is None and len(call_args) > 1:
                    position_embeddings = call_args[1]
                if position_embeddings is None:
                    raise RuntimeError("Missing Llama position_embeddings in attention hook.")
                q_all, k_all = apply_rotary(q_all, k_all, *position_embeddings)
                if num_kv_groups != 1:
                    k_all = k_all[:, :, None, :, :].expand(-1, -1, num_kv_groups, -1, -1).reshape(
                        1, num_heads, q_len, head_dim
                    )
                self.records.extend(
                    compute_vs_density_records(q_all, k_all, layer_idx, self.vs_by_layer[layer_idx], self.args.vs_head_chunk, self.args.slash_completion)
                )
                del q_all, k_all
                torch.cuda.empty_cache()
            if self.args.stop_after_dump and layer_idx == self.max_layer:
                raise dump_ref.StopAfterDump()
        return hook


class GlmDensityCollector:
    def __init__(self, vs_by_layer, args):
        self.vs_by_layer = vs_by_layer
        self.args = args
        self.records = []
        self.target_layers = sorted(vs_by_layer)
        self.max_layer = max(self.target_layers) if self.target_layers else -1

    def make_hook(self, layer_idx: int):
        def hook(module, call_args, kwargs):
            hidden_states = kwargs.get("hidden_states", call_args[0])
            rotary_pos_emb = kwargs.get("rotary_pos_emb", call_args[2] if len(call_args) > 2 else None)
            kv_cache = kwargs.get("kv_cache", None)
            use_cache = kwargs.get("use_cache", True)
            if hidden_states.shape[0] != 1:
                raise RuntimeError("Only batch size 1 is supported.")
            print(f"[GLM] layer={layer_idx} q_len={int(hidden_states.shape[1])}", flush=True)
            with torch.no_grad():
                q_all, k_all, _ = dump_ref._glm_project_qkv(module, hidden_states, rotary_pos_emb, kv_cache, use_cache)
                self.records.extend(
                    compute_vs_density_records(q_all, k_all, layer_idx, self.vs_by_layer[layer_idx], self.args.vs_head_chunk, self.args.slash_completion)
                )
                del q_all, k_all
                torch.cuda.empty_cache()
            if self.args.stop_after_dump and layer_idx == self.max_layer:
                raise dump_ref.StopAfterDump()
        return hook


def summarize_records(records: List[dict]) -> dict:
    fields = ("original_density", "filled_density", "redundancy_density")
    if not records:
        return {"head_count": 0, "original_selected": 0, "filled_selected": 0, "causal_total": 0, **{field: 0.0 for field in fields}}
    original_selected = sum(int(record["original_selected"]) for record in records)
    filled_selected = sum(int(record["filled_selected"]) for record in records)
    causal_total = sum(int(record["causal_total"]) for record in records)
    result = {
        "head_count": len(records),
        "original_selected": original_selected,
        "filled_selected": filled_selected,
        "causal_total": causal_total,
        "added_slash_count": sum(int(record["added_slash_count"]) for record in records),
        "singleton_window_count": sum(int(record["singleton_window_count"]) for record in records),
        "filled_window_count": sum(int(record["filled_window_count"]) for record in records),
        "active_slash_tile_count": sum(int(record["active_slash_tile_count"]) for record in records),
        "global_original_density": float(original_selected / causal_total),
        "global_filled_density": float(filled_selected / causal_total),
        "global_redundancy_density": float((filled_selected - original_selected) / causal_total),
    }
    result.update({field: float(sum(float(record[field]) for record in records) / len(records)) for field in fields})
    return result


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"[Write] {path}", flush=True)


def run_sample(args, model, model_path, layers, vs_by_layer, input_ids, chunk_meta):
    if args.model_type == "llama":
        collector = LlamaDensityCollector(vs_by_layer, args, model.config)
        handles = [layers[layer].self_attn.register_forward_hook(collector.make_hook(layer), with_kwargs=True) for layer in collector.target_layers]
    else:
        collector = GlmDensityCollector(vs_by_layer, args)
        handles = [layers[layer].self_attention.register_forward_pre_hook(collector.make_hook(layer), with_kwargs=True) for layer in collector.target_layers]
    try:
        with torch.no_grad():
            if args.model_type == "llama":
                _ = model.model(input_ids, use_cache=False)
            else:
                _ = model(input_ids, use_cache=False)
    except dump_ref.StopAfterDump:
        print("[Stop] analyzed last configured layer", flush=True)
    finally:
        for handle in handles:
            handle.remove()
        torch.cuda.empty_cache()
    records = sorted(collector.records, key=lambda item: (item["layer_idx"], item["head_idx"]))
    return {
        "metadata": {
            "model_type": args.model_type, "model_path": model_path, "config_path": args.config_path,
            "dataset": args.dataset, "dataset_config": args.dataset_config, "split": args.split,
            "sample_index": int(chunk_meta["sample_index"]), "seq_len": int(args.seq_len),
            "window_size": WINDOW_SIZE, "tile_size": TILE_SIZE, "slash_completion": args.slash_completion, "forward_mode": args.forward_mode,
            "start_layer": int(args.start_layer), "max_layers": args.max_layers,
            "num_vertical_slash_heads": len(records), "chunk_meta": chunk_meta,
        },
        "heads": records, "summary": summarize_records(records),
    }


def main():
    args = parse_args()
    window_ref._configure_hf_cache(args.hf_cache_root)
    if args.vs_head_chunk < 1:
        raise ValueError("vs_head_chunk must be >= 1")
    if args.max_layers is not None and args.max_layers <= args.start_layer:
        raise ValueError("max_layers must be greater than start_layer")
    model_path = args.model_path or (dump_ref.DEFAULT_LLAMA_MODEL if args.model_type == "llama" else dump_ref.DEFAULT_GLM_MODEL)
    config_path = args.config_path or (dump_ref.DEFAULT_LLAMA_CONFIG if args.model_type == "llama" else dump_ref.DEFAULT_GLM_CONFIG)
    args.config_path = config_path
    config = dump_ref.load_config(config_path)
    model, tokenizer, model_path = dump_ref.load_model_and_tokenizer(args)
    model = dump_ref.apply_sparse_forward_patch(model, args, config_path) if args.forward_mode == "sparse" else dump_ref.apply_flash_forward_memory_patches(model, args)
    if args.model_type == "llama":
        layers, num_layers, num_heads = dump_ref.get_llama_layers(model), int(model.config.num_hidden_layers), int(model.config.num_attention_heads)
    else:
        layers = dump_ref.get_glm_layers(model)
        num_layers = int(getattr(model.transformer, "num_layers", model.config.num_layers))
        num_heads = int(getattr(model.transformer, "num_attention_heads", model.config.num_attention_heads))
    _, all_vs_by_layer = dump_ref.split_heads(config, num_layers, num_heads)
    vs_by_layer = window_ref._filter_layers(all_vs_by_layer, args.start_layer, args.max_layers)
    print(f"[Heads] layers={num_layers} heads={num_heads} vs={sum(len(v) for v in vs_by_layer.values())}", flush=True)
    out_dir = Path(args.output_dir) / args.model_type
    payloads = []
    target_device = next(model.parameters()).device
    for sample_index, input_ids, chunk_meta in dump_ref.select_wiki_chunks(tokenizer, args):
        print(f"[Sample] start sample={sample_index}", flush=True)
        payload = run_sample(args, model, model_path, layers, vs_by_layer, input_ids.to(target_device), chunk_meta)
        write_json(out_dir / f"sample_{sample_index:03d}.json", payload)
        payloads.append(payload)
        del input_ids
        torch.cuda.empty_cache()
    summary = {
        "metadata": {"model_type": args.model_type, "model_path": model_path, "config_path": config_path,
                     "dataset": args.dataset, "dataset_config": args.dataset_config, "split": args.split,
                     "seq_len": args.seq_len, "num_samples": args.num_samples, "window_size": WINDOW_SIZE, "tile_size": TILE_SIZE,
                     "slash_completion": args.slash_completion,
                     "forward_mode": args.forward_mode, "start_layer": args.start_layer, "max_layers": args.max_layers},
        "samples": [{"sample_index": p["metadata"]["sample_index"], "summary": p["summary"]} for p in payloads],
        "overall": summarize_records([head for payload in payloads for head in payload["heads"]]),
    }
    write_json(out_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
