#!/usr/bin/env python3
"""Measure five native sparse selectors on five RULER 128k NIAH samples.

This standalone driver reuses the WikiText collector's selection functions but
reads individual RULER prompts.  It matches the existing RULER analysis
convention: tokenize each ``question`` and use its first 130560 tokens.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

import density_wiki as base
import head_lists as sparse_ref


ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "outputs" / "baseline_actual_density_ruler128k"
RULER_JSONL = {
    "llama": ROOT / "FlashPrefill/official_ruler_v1ns/data/ruler/llama31_8b_v1ns_131072/niah_multikey_3/test.jsonl",
    "glm": ROOT / "FlashPrefill/official_ruler_v1ns/data_glm/ruler/glm4_9b_chat_1m_v1ns_131072/niah_multikey_3/test.jsonl",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_type", choices=("llama", "glm"), required=True)
    parser.add_argument("--methods", nargs="+", choices=base.METHODS, default=list(base.METHODS))
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--output_dir", default=str(OUTPUT_ROOT))
    parser.add_argument("--jsonl_path", default=None)
    parser.add_argument("--text_key", default="question")
    parser.add_argument("--seq_len", type=int, default=130560)
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--start_sample_index", type=int, default=0)
    parser.add_argument("--start_layer", type=int, default=0)
    parser.add_argument("--end_layer", type=int, default=None, help="Exclusive layer end.")
    parser.add_argument("--head_chunk", type=int, default=1)
    parser.add_argument("--xattention_threshold", type=float, default=0.9)
    parser.add_argument("--flexprefill_gamma", type=float, default=0.9)
    parser.add_argument(
        "--ours_vs_density_source",
        choices=("actual", "config"),
        default="actual",
        help="Use reconstructed VS masks or config vs_stats.sparsity for our VS heads.",
    )
    parser.add_argument("--merge_only", action="store_true")
    return parser.parse_args()


def select_ruler_samples(tokenizer: Any, args: argparse.Namespace):
    path = Path(args.jsonl_path or RULER_JSONL[args.model_type])
    if not path.is_file():
        raise FileNotFoundError(path)
    first = int(args.start_sample_index)
    last = first + int(args.num_samples)
    selected = []
    with path.open(encoding="utf-8") as handle:
        for row_index, line in enumerate(handle):
            if row_index < first:
                continue
            if len(selected) >= args.num_samples:
                break
            row = json.loads(line)
            text = row.get(args.text_key, "")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Invalid {args.text_key!r} at RULER row {row_index}")
            ids = tokenizer(text, return_tensors="pt").input_ids
            token_count = int(ids.shape[1])
            if token_count < args.seq_len:
                print(
                    f"[Skip] RULER row={row_index} tokens={token_count} < seq_len={args.seq_len}",
                    flush=True,
                )
                continue
            sample_ids = ids[:, : args.seq_len].contiguous()
            meta = {
                "dataset": "ruler",
                "task": "niah_multikey_3",
                "jsonl_path": str(path),
                "text_key": args.text_key,
                "row_index": row_index,
                "ruler_index": row.get("index"),
                "ruler_declared_length": row.get("length"),
                "tokenized_length": token_count,
                "seq_len": args.seq_len,
                "truncated_to_seq_len": token_count != args.seq_len,
            }
            selected.append((row_index, sample_ids, meta))
    if len(selected) != args.num_samples:
        raise RuntimeError(f"Requested {args.num_samples} eligible rows from {path}, found {len(selected)}")
    return selected


def merge(args: argparse.Namespace) -> None:
    base.merge(args)


def install_baseline_overrides(args: argparse.Namespace) -> None:
    """Install runtime-tunable baseline selectors without changing their source."""
    @torch.no_grad()
    def xattention_records(q: torch.Tensor, k: torch.Tensor, layer: int):
        from baselines.XAttention import xattn_estimate

        _, mask = xattn_estimate(
            q, k, block_size=128, stride=16, norm=1,
            threshold=args.xattention_threshold, select_mode="inverse",
            use_triton=True, causal=True, chunk_size=2048, kdb=1,
            keep_sink=True, keep_recent=True,
        )
        mask = mask[:, :, : q.shape[-2] // 128, : k.shape[-2] // 128].squeeze(0).bool()
        total = base.causal_elements(q.shape[-2])
        counts = base.block_mask_elements(mask, 128, q.shape[-2]).cpu().tolist()
        return [
            base.make_record(layer, head, "xattention", count, total, native_block_size=128,
                             threshold=args.xattention_threshold)
            for head, count in enumerate(counts)
        ]

    @torch.no_grad()
    def flexprefill_records(q: torch.Tensor, k: torch.Tensor, layer: int):
        from baselines.FlexPrefill import get_active_blocks

        seq_len = q.shape[-2]
        mask = get_active_blocks(
            q.transpose(1, 2), k.transpose(1, 2), k.transpose(1, 2), 128,
            args.flexprefill_gamma, 8, 2147483647, 0.1, False, return_bool=True,
        ).squeeze(0).bool()
        total = base.causal_elements(seq_len)
        counts = base.block_mask_elements(mask, 128, seq_len).cpu().tolist()
        return [
            base.make_record(layer, head, "flexprefill", count, total, native_block_size=128,
                             gamma=args.flexprefill_gamma)
            for head, count in enumerate(counts)
        ]

    base.xattention_records = xattention_records
    base.flexprefill_records = flexprefill_records


def apply_ours_vs_config_density(records: list[dict[str, Any]], config: list[dict[str, Any]]) -> None:
    """Replace only VS density with the config's search-time reconstructed mask density."""
    for record in records:
        if record["method"] != "ours" or record.get("head_kind") != "vertical_slash":
            continue
        cfg = config[record["layer_idx"]][str(record["head_idx"])]
        density = float(cfg["vs_stats"]["sparsity"])
        record["runtime_density"] = record["density"]
        record["density_source"] = "config_vs_stats.sparsity"
        record["active_compute_elements"] = int(round(density * record["causal_elements"]))
        record["density"] = density


def main() -> None:
    args = parse_args()
    if args.merge_only:
        merge(args)
        return
    if args.seq_len <= 0 or args.seq_len % 128:
        raise ValueError("--seq_len must be positive and divisible by 128")
    if args.head_chunk < 1:
        raise ValueError("--head_chunk must be >= 1")

    config = json.loads(base.SPARSE_CONFIGS[args.model_type].read_text())
    profiles = json.loads(base.MINFERENCE_CONFIGS[args.model_type].read_text())
    install_baseline_overrides(args)
    model, tokenizer, layers, path = base.load_model(args)
    end = len(layers) if args.end_layer is None else min(args.end_layer, len(layers))
    if not (0 <= args.start_layer < end):
        raise ValueError(f"Invalid layer range [{args.start_layer}, {end})")

    collector = base.DensityCollector(args, args.model_type, config, profiles, end - 1)
    handles = []
    for layer in range(args.start_layer, end):
        attn = layers[layer].self_attention if args.model_type == "glm" else layers[layer].self_attn
        handles.append(attn.register_forward_pre_hook(collector.hook(layer), with_kwargs=True))

    device = next(model.parameters()).device
    out_dir = Path(args.output_dir) / args.model_type
    try:
        for index, input_ids, meta in select_ruler_samples(tokenizer, args):
            before = len(collector.records)
            try:
                with torch.inference_mode():
                    if args.model_type == "llama":
                        model.model(input_ids.to(device), use_cache=False)
                    else:
                        model(input_ids.to(device), use_cache=False)
            except sparse_ref.StopAfterDump:
                print(f"[Stop] finished density collection through layer {end - 1}", flush=True)
            records, collector.records = collector.records[before:], collector.records[:before]
            if args.ours_vs_density_source == "config":
                apply_ours_vs_config_density(records, config)
            method_label = "-".join(sorted(args.methods))
            base.write_json(
                out_dir / f"sample_{index:03d}_{method_label}_layers_{args.start_layer:03d}_{end - 1:03d}.json",
                {
                    "metadata": {
                        "model_type": args.model_type,
                        "model_path": path,
                        "sample_index": index,
                        "chunk_meta": meta,
                        "seq_len": args.seq_len,
                        "layers": [args.start_layer, end],
                        "methods": args.methods,
                        "xattention_threshold": args.xattention_threshold,
                        "flexprefill_gamma": args.flexprefill_gamma,
                        "ours_vs_density_source": args.ours_vs_density_source,
                    },
                    "records": records,
                    "summary": base.summarize(records),
                },
            )
            torch.cuda.empty_cache()
    finally:
        for handle in handles:
            handle.remove()
    merge(args)


if __name__ == "__main__":
    main()
