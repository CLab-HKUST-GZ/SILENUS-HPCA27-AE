#!/usr/bin/env python3
"""Online VS slash-list 128-position window occupancy analysis for WikiText."""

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

import head_lists as dump_ref


DEFAULT_OUTPUT_DIR = (__import__("os").environ["AE_VENDOR"] + "/" + 'outputs/vs_slash_window_distribution_wiki128k_debug')
WINDOW_SIZE = 128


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


def _filter_layers(heads_by_layer, start_layer: int, max_layers: int | None):
    if max_layers is None:
        return {layer: heads for layer, heads in heads_by_layer.items() if layer >= start_layer}
    return {
        layer: heads
        for layer, heads in heads_by_layer.items()
        if start_layer <= layer < max_layers
    }


def slash_window_histogram(slash_indices: np.ndarray) -> np.ndarray:
    """Bucket a descending slash list into disjoint [x-127, x] windows."""
    values = np.asarray(slash_indices, dtype=np.int64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("slash_indices must be a non-empty 1D array")
    if np.any(values[:-1] < values[1:]) or np.any(values[:-1] == values[1:]):
        raise ValueError("slash_indices must be strictly descending")

    hist = np.zeros(WINDOW_SIZE, dtype=np.int64)
    start = 0
    while start < values.size:
        lower_bound = values[start] - (WINDOW_SIZE - 1)
        # -values[start:] is ascending; exclude the already consumed prefix.
        end = start + int(np.searchsorted(-values[start:], -lower_bound, side="right"))
        count = end - start
        if count < 1 or count > WINDOW_SIZE:
            raise RuntimeError(f"Invalid window occupancy {count}")
        hist[count - 1] += 1
        start = end

    if int(hist.sum()) < 1 or int(np.dot(hist, np.arange(1, WINDOW_SIZE + 1))) != values.size:
        raise RuntimeError("Slash window histogram did not preserve list length")
    return hist


@torch.no_grad()
def compute_vs_window_records(
    q: torch.Tensor,
    k: torch.Tensor,
    layer_idx: int,
    head_items: Sequence[Tuple[int, dict]],
    vs_head_chunk: int,
):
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
        head_ids = [head_idx for head_idx, _ in chunk]
        head_t = torch.tensor(head_ids, dtype=torch.long, device=device)
        q_vs = q.index_select(1, head_t)[:, :, score_start:seq_len, :].to(torch.float32)
        k_vs = k.index_select(1, head_t).to(torch.float32)
        qk_vs = torch.matmul(q_vs, k_vs.transpose(-1, -2)) / math.sqrt(head_dim)
        qk_vs[..., -score_rows:].masked_fill_(corner_mask, float("-inf"))

        vertical, slash = dump_ref.vs_ref.compute_vertical_and_slash_from_qk(
            qk_vs, sz=score_rows, seq_len=seq_len
        )
        scheme_b_positions = [
            local_idx
            for local_idx, (_, head_cfg) in enumerate(chunk)
            if not dump_ref.vs_ref._vs_use_original_selection(head_cfg)
        ]
        for local_idx in scheme_b_positions:
            _, slash_b = dump_ref.vs_ref._scheme_b_vs_scores(
                qk_vs[:, local_idx:local_idx + 1], sz=score_rows
            )
            slash[:, local_idx:local_idx + 1, :] = slash_b
            del slash_b

        slash[..., max(0, seq_len - dump_ref.VS_FORCE_KEEP_COUNT):] = float("inf")
        for local_idx, (head_idx, head_cfg) in enumerate(chunk):
            sparsity = float(head_cfg.get("sparsity", 0.05)) + float(dump_ref.VS_SPARSITY_EXTRA)
            selected_count = max(1, min(seq_len, int(sparsity * seq_len)))
            raw_indices = torch.topk(slash[0, local_idx], k=selected_count, dim=-1).indices
            # This exactly matches the sparse implementation's slash-list coordinate and order.
            slash_indices = ((seq_len - 1) - raw_indices).sort(dim=-1, descending=True)[0]
            histogram = slash_window_histogram(slash_indices.cpu().numpy())
            records.append(
                {
                    "layer_idx": int(layer_idx),
                    "head_idx": int(head_idx),
                    "k": int(selected_count),
                    "sparsity_with_extra": float(sparsity),
                    "use_original_selection": bool(dump_ref.vs_ref._vs_use_original_selection(head_cfg)),
                    "window_count": int(histogram.sum()),
                    "window_occupancy_histogram": histogram.tolist(),
                }
            )

        del q_vs, k_vs, qk_vs, vertical, slash
        torch.cuda.empty_cache()
    return records


class LlamaVsCollector:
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
            input_shape = hidden_states.shape[:-1]
            q_shape = (*input_shape, num_heads, head_dim)
            kv_shape = (*input_shape, num_kv_heads, head_dim)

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
                    compute_vs_window_records(q_all, k_all, layer_idx, self.vs_by_layer[layer_idx], self.args.vs_head_chunk)
                )
                del q_all, k_all
                torch.cuda.empty_cache()
            if self.args.stop_after_dump and layer_idx == self.max_layer:
                raise dump_ref.StopAfterDump()
        return hook


class GlmVsCollector:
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
                    compute_vs_window_records(q_all, k_all, layer_idx, self.vs_by_layer[layer_idx], self.args.vs_head_chunk)
                )
                del q_all, k_all
                torch.cuda.empty_cache()
            if self.args.stop_after_dump and layer_idx == self.max_layer:
                raise dump_ref.StopAfterDump()
        return hook


def summarize_records(records: List[dict]) -> dict:
    zero_hist = np.zeros(WINDOW_SIZE, dtype=np.int64)
    if not records:
        return {
            "head_count": 0,
            "list_item_count": 0,
            "window_count": 0,
            "window_weighted_histogram": zero_hist.tolist(),
            "window_weighted_distribution": zero_hist.astype(float).tolist(),
            "head_weighted_distribution": zero_hist.astype(float).tolist(),
        }

    hist = np.zeros(WINDOW_SIZE, dtype=np.int64)
    head_distribution_sum = np.zeros(WINDOW_SIZE, dtype=np.float64)
    list_item_count = 0
    for record in records:
        record_hist = np.asarray(record["window_occupancy_histogram"], dtype=np.int64)
        windows = int(record_hist.sum())
        k = int(record["k"])
        if windows != int(record["window_count"]):
            raise RuntimeError("Stored window count does not match histogram")
        if int(np.dot(record_hist, np.arange(1, WINDOW_SIZE + 1))) != k:
            raise RuntimeError("Stored histogram does not match slash-list length")
        hist += record_hist
        head_distribution_sum += record_hist / windows
        list_item_count += k

    window_count = int(hist.sum())
    return {
        "head_count": int(len(records)),
        "list_item_count": int(list_item_count),
        "window_count": window_count,
        "window_weighted_histogram": hist.tolist(),
        "window_weighted_distribution": (hist / window_count).tolist(),
        "head_weighted_distribution": (head_distribution_sum / len(records)).tolist(),
    }


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"[Write] {path}", flush=True)


def run_sample(args, model, model_path, layers, vs_by_layer, input_ids, chunk_meta):
    if args.model_type == "llama":
        collector = LlamaVsCollector(vs_by_layer, args, model.config)
        handles = [
            layers[layer_idx].self_attn.register_forward_hook(collector.make_hook(layer_idx), with_kwargs=True)
            for layer_idx in collector.target_layers
        ]
    else:
        collector = GlmVsCollector(vs_by_layer, args)
        handles = [
            layers[layer_idx].self_attention.register_forward_pre_hook(collector.make_hook(layer_idx), with_kwargs=True)
            for layer_idx in collector.target_layers
        ]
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
            "model_type": args.model_type,
            "model_path": model_path,
            "config_path": args.config_path,
            "dataset": args.dataset,
            "dataset_config": args.dataset_config,
            "split": args.split,
            "sample_index": int(chunk_meta["sample_index"]),
            "seq_len": int(args.seq_len),
            "window_size": WINDOW_SIZE,
            "forward_mode": args.forward_mode,
            "start_layer": int(args.start_layer),
            "max_layers": None if args.max_layers is None else int(args.max_layers),
            "num_vertical_slash_heads": len(records),
            "chunk_meta": chunk_meta,
        },
        "heads": records,
        "summary": summarize_records(records),
    }


def main():
    args = parse_args()
    _configure_hf_cache(args.hf_cache_root)
    if args.vs_head_chunk < 1:
        raise ValueError("vs_head_chunk must be >= 1")
    if args.max_layers is not None and args.max_layers <= args.start_layer:
        raise ValueError("max_layers must be greater than start_layer")

    model_path = args.model_path or (dump_ref.DEFAULT_LLAMA_MODEL if args.model_type == "llama" else dump_ref.DEFAULT_GLM_MODEL)
    config_path = args.config_path or (dump_ref.DEFAULT_LLAMA_CONFIG if args.model_type == "llama" else dump_ref.DEFAULT_GLM_CONFIG)
    args.config_path = config_path
    config = dump_ref.load_config(config_path)
    model, tokenizer, model_path = dump_ref.load_model_and_tokenizer(args)
    if args.forward_mode == "sparse":
        model = dump_ref.apply_sparse_forward_patch(model, args, config_path)
    else:
        model = dump_ref.apply_flash_forward_memory_patches(model, args)

    if args.model_type == "llama":
        layers = dump_ref.get_llama_layers(model)
        num_layers = int(model.config.num_hidden_layers)
        num_heads = int(model.config.num_attention_heads)
    else:
        layers = dump_ref.get_glm_layers(model)
        num_layers = int(getattr(model.transformer, "num_layers", model.config.num_layers))
        num_heads = int(getattr(model.transformer, "num_attention_heads", model.config.num_attention_heads))
    _, all_vs_by_layer = dump_ref.split_heads(config, num_layers, num_heads)
    vs_by_layer = _filter_layers(all_vs_by_layer, args.start_layer, args.max_layers)
    print(f"[Heads] layers={num_layers} heads={num_heads} vs={sum(len(v) for v in vs_by_layer.values())}", flush=True)

    out_dir = Path(args.output_dir) / args.model_type
    chunks = dump_ref.select_wiki_chunks(tokenizer, args)
    payloads = []
    target_device = next(model.parameters()).device
    for sample_index, input_ids, chunk_meta in chunks:
        print(f"[Sample] start sample={sample_index}", flush=True)
        payload = run_sample(args, model, model_path, layers, vs_by_layer, input_ids.to(target_device), chunk_meta)
        write_json(out_dir / f"sample_{sample_index:03d}.json", payload)
        payloads.append(payload)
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
            "seq_len": args.seq_len,
            "num_samples": args.num_samples,
            "window_size": WINDOW_SIZE,
            "forward_mode": args.forward_mode,
            "start_layer": args.start_layer,
            "max_layers": args.max_layers,
        },
        "samples": [
            {"sample_index": p["metadata"]["sample_index"], "summary": p["summary"]}
            for p in payloads
        ],
        "overall": summarize_records([head for payload in payloads for head in payload["heads"]]),
    }
    write_json(out_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
