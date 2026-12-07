#!/usr/bin/env python3
"""Collect one-sample 1M density for our block16/VS sparse configuration.

This new driver never invokes an implementation which materializes a global
block-score or index tensor.  Block selection is counted row-chunk by
row-chunk; VS heads use the previously agreed search-config density.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

import density_wiki as reference
import head_lists as sparse_ref


ROOT = Path(__file__).resolve().parent
MODEL_PATHS = {
    "llama": __import__("os").environ.get("LLAMA_MODEL", "models/llama"),
    "glm": __import__("os").environ.get("GLM_MODEL", "models/glm"),
}
CONFIG_PATHS = {
    "llama": ROOT / "cfg/llama.json",
    "glm": ROOT / "cfg/glm.json",
}
DEFAULT_MARGIN_LOG_MAX_BLOCKS = 8_192


def causal_elements(seq_len: int) -> int:
    return seq_len * (seq_len + 1) // 2


@torch.no_grad()
def count_block_head(
    q: torch.Tensor,
    k: torch.Tensor,
    triplet: tuple[float, float, float],
    row_chunk: int,
    margin_log_max_blocks: int,
) -> int:
    """Exactly count block16 selection without retaining an N-by-N score."""
    block, dim, seq_len = 16, q.shape[-1], q.shape[-2]
    if seq_len % block:
        raise ValueError("The 1M collector requires a block16-aligned sequence")
    n = seq_len // block
    qb = q.view(n, block, dim).float().mean(dim=1)
    kb = k.view(n, block, dim).float().mean(dim=1)
    columns = torch.arange(n, device=q.device)
    base, long, fat = triplet
    active = 0
    for start in range(0, n, row_chunk):
        end = min(n, start + row_chunk)
        rows = torch.arange(start, end, device=q.device)
        scores = qb[start:end] @ kb.transpose(0, 1) / math.sqrt(dim)
        causal = columns[None, :] <= rows[:, None]
        valid = (rows + 1).to(scores.dtype).unsqueeze(-1)
        margin_valid = valid.clamp(max=margin_log_max_blocks)
        mean = scores.masked_fill(~causal, 0).sum(-1, keepdim=True) / valid
        masked = scores.masked_fill(~causal, float("-inf"))
        maximum = masked.amax(-1, keepdim=True)
        margin = base + long * torch.log(margin_valid).clamp_min(0) + fat * (maximum - mean).clamp_min(0)
        keep = (maximum - masked <= margin) & causal
        keep |= (columns[None, :] < 8) & causal
        keep |= (columns[None, :] >= (rows[:, None] - 7).clamp_min(0)) & causal
        keep |= (rows[:, None] >= n - 8) & causal
        counts = keep.sum(-1, dtype=torch.int64)
        diagonal = keep[torch.arange(end - start, device=q.device), rows].to(torch.int64)
        active += int(((counts - diagonal).sum() * block * block + diagonal.sum(dtype=torch.int64) * block * (block + 1) // 2).item())
        del scores, causal, mean, masked, maximum, margin, keep, counts, diagonal
    return active


@torch.no_grad()
def estimate_block_head_density(
    q: torch.Tensor,
    k: torch.Tensor,
    triplet: tuple[float, float, float],
    *,
    sample_stride: int,
    seed: int,
    margin_log_max_blocks: int,
) -> tuple[int, float, int]:
    """Estimate full block-mask work from one randomized Q-block per stratum."""
    block, dim, seq_len = 16, q.shape[-1], q.shape[-2]
    n = seq_len // block
    generator = random.Random(seed)
    samples: list[tuple[int, int]] = []
    for start in range(0, n, sample_stride):
        stop = min(n, start + sample_stride)
        samples.append((start + generator.randrange(stop - start), stop - start))
    qb = q.view(n, block, dim).float().mean(dim=1)
    kb = k.view(n, block, dim).float().mean(dim=1)
    columns = torch.arange(n, device=q.device)
    base, long, fat = triplet
    weighted_active = 0.0
    weighted_values: list[float] = []
    for row, weight in samples:
        scores = qb[row:row + 1] @ kb.transpose(0, 1) / math.sqrt(dim)
        causal = columns <= row
        valid = torch.tensor(float(row + 1), device=q.device)
        margin_valid = valid.clamp(max=margin_log_max_blocks)
        mean = scores[:, :row + 1].sum(dim=-1, keepdim=True) / valid
        masked = scores.masked_fill(~causal[None], float("-inf"))
        maximum = masked.amax(dim=-1, keepdim=True)
        margin = base + long * torch.log(margin_valid).clamp_min(0) + fat * (maximum - mean).clamp_min(0)
        keep = (maximum - masked <= margin) & causal[None]
        keep |= (columns[None] < 8) & causal[None]
        # Forced local/tail blocks must remain within the causal prefix.
        keep |= (columns[None] >= max(0, row - 7)) & causal[None]
        keep |= (row >= n - 8) & causal[None]
        count = int(keep.sum().item())
        diagonal = int(keep[0, row].item())
        value = (count - diagonal) * block * block + diagonal * block * (block + 1) // 2
        weighted_active += weight * value
        weighted_values.append(float(weight * value))
        del scores, causal, mean, masked, maximum, margin, keep
    # Bootstrap the weighted per-stratum counts to estimate sampling uncertainty.
    bootstrap = random.Random(seed ^ 0x9E3779B9)
    totals = [sum(bootstrap.choice(weighted_values) for _ in weighted_values) for _ in range(200)]
    totals.sort()
    ci_half = (totals[194] - totals[5]) / 2.0 / causal_elements(seq_len)
    return int(round(weighted_active)), ci_half, len(samples)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODEL_PATHS), required=True)
    parser.add_argument("--jsonl-path", required=True)
    parser.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help="Optional block16-aligned analysis length; defaults to the usable prompt prefix.",
    )
    parser.add_argument("--sample-stride", type=int, default=128)
    parser.add_argument("--sample-seed", type=int, default=1234)
    parser.add_argument(
        "--margin-log-max-blocks",
        type=int,
        default=DEFAULT_MARGIN_LOG_MAX_BLOCKS,
        help="Cap the dynamic-margin log(valid-blocks) term at the 128k search block count.",
    )
    parser.add_argument("--int8-scale-path", default=str(ROOT / "outputs/glm-int8.pt"))
    parser.add_argument("--attention-chunk-tokens", type=int, default=1024)
    parser.add_argument("--attention-sink-tokens", type=int, default=128)
    parser.add_argument("--attention-local-tokens", type=int, default=512)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Validate data/config and print planned work only.")
    return parser.parse_args()


def load_prompt(path: Path) -> str:
    with path.open(encoding="utf-8") as handle:
        row = json.loads(next(line for line in handle if line.strip()))
    prompt = row.get("question")
    if not isinstance(prompt, str) or not prompt:
        raise ValueError(f"{path} has no nonempty question field")
    return prompt


def write_checkpoint(path: Path, metadata: dict[str, Any], records: list[dict[str, Any]]) -> None:
    by_kind: dict[str, list[dict[str, Any]]] = {"block": [], "vertical_slash": []}
    for record in records:
        by_kind[record["head_kind"]].append(record)

    def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        active = sum(int(item["active_compute_elements"]) for item in items)
        total = sum(int(item["causal_elements"]) for item in items)
        return {"records": len(items), "active_compute_elements": active, "causal_elements": total, "weighted_density": active / total if total else 0.0}

    payload = {"metadata": metadata, "records": records, "summary": {"overall": summarize(records), "block": summarize(by_kind["block"]), "vertical_slash": summarize(by_kind["vertical_slash"])}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class GLMCollector:
    """Observe approximate-forward Q/K and estimate selection density online."""

    def __init__(self, config: list[dict[str, Any]], sample_stride: int, sample_seed: int, margin_log_max_blocks: int, checkpoint: Path, metadata: dict[str, Any]):
        self.config = config
        self.blocks, self.vs = sparse_ref.split_heads(config, len(config), 32)
        self.sample_stride = sample_stride
        self.sample_seed = sample_seed
        self.margin_log_max_blocks = margin_log_max_blocks
        self.checkpoint = checkpoint
        self.metadata = metadata
        self.records: list[dict[str, Any]] = []

    def observe(self, layer_idx: int, q: torch.Tensor, k: torch.Tensor) -> None:
        seq_len, total = q.shape[-2], causal_elements(q.shape[-2])
        if seq_len != self.metadata["seq_len"]:
            raise RuntimeError(f"Layer {layer_idx}: expected {self.metadata['seq_len']} tokens, got {seq_len}")
        layer_records: list[dict[str, Any]] = []
        for head, cfg in self.blocks.get(layer_idx, []):
            active, ci_half, sampled_rows = estimate_block_head_density(q[0, head], k[0, head], sparse_ref._triplet_from_cfg(layer_idx, head, cfg), sample_stride=self.sample_stride, seed=self.sample_seed + layer_idx * 1009 + head, margin_log_max_blocks=self.margin_log_max_blocks)
            layer_records.append({"layer_idx": layer_idx, "head_idx": head, "method": "ours", "head_kind": "block", "native_block_size": 16, "active_compute_elements": active, "causal_elements": total, "density": active / total, "sample_stride_blocks": self.sample_stride, "sampled_q_blocks": sampled_rows, "sampling_ci95_halfwidth": ci_half})
        for head, cfg in self.vs.get(layer_idx, []):
            density = float(cfg["vs_stats"]["sparsity"])
            active = int(round(density * total))
            layer_records.append({"layer_idx": layer_idx, "head_idx": head, "method": "ours", "head_kind": "vertical_slash", "native_block_size": 1, "active_compute_elements": active, "causal_elements": total, "density": density, "density_source": "config_vs_stats.sparsity", "no_tile_expansion": True})
        self.records.extend(layer_records)
        self.metadata["completed_layers"] = sorted({int(r["layer_idx"]) for r in self.records})
        write_checkpoint(self.checkpoint, self.metadata, self.records)
        print(f"[Density] completed layer={layer_idx} records={len(layer_records)}", flush=True)


def main() -> None:
    args = parse_args()
    if args.seq_len is not None and (args.seq_len <= 0 or args.seq_len % 16):
        raise ValueError("--seq-len must be positive and block16-aligned")
    if args.sample_stride < 1:
        raise ValueError("--sample-stride must be >= 1")
    if args.margin_log_max_blocks < 1:
        raise ValueError("--margin-log-max-blocks must be >= 1")
    config = json.loads(CONFIG_PATHS[args.model].read_text())
    blocks, vs = sparse_ref.split_heads(config, len(config), 32)
    expected_layers = 32 if args.model == "llama" else 40
    print(f"[Plan] model={args.model} layers={expected_layers} block_heads={sum(map(len, blocks.values()))} vs_heads={sum(map(len, vs.values()))}")
    prompt = load_prompt(Path(args.jsonl_path))
    if args.dry_run:
        print(f"[Plan] prompt_chars={len(prompt)} config={CONFIG_PATHS[args.model]}")
        return

    loader_args = SimpleNamespace(
        model_type="glm", model_path=MODEL_PATHS["glm"], attn_implementation="flash_attention_2", forward_mode="flash"
    )
    model, tokenizer, layers, model_path = reference.load_model(loader_args)
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    tokenized_length = int(ids.shape[1])
    effective_seq_len = args.seq_len or (tokenized_length // 16) * 16
    if effective_seq_len > tokenized_length:
        raise RuntimeError(
            f"Tokenized RULER prompt has {tokenized_length} tokens, below requested {effective_seq_len}"
        )
    if effective_seq_len <= 0:
        raise RuntimeError("Tokenized RULER prompt has no block16-aligned tokens")
    print(f"[Input] tokenized={tokenized_length} analysis_seq_len={effective_seq_len}", flush=True)
    ids = ids[:, :effective_seq_len].contiguous().to(next(model.parameters()).device)
    out_dir = Path(args.output_dir or ROOT / "outputs/ours_actual_density_ruler1m/glm")
    checkpoint = out_dir / "sample_000.json"
    metadata = {"model_type": "glm", "model_path": model_path, "config_path": str(CONFIG_PATHS["glm"]), "jsonl_path": str(args.jsonl_path), "seq_len": effective_seq_len, "tokenized_prompt_len": tokenized_length, "requested_seq_len": args.seq_len, "block_density_source": "runtime_stratified_sample_meanq_meank_dynamic_margin_capped_at_128k", "margin_log_max_blocks": args.margin_log_max_blocks, "vs_density_source": "config_vs_stats.sparsity", "sample_stride_blocks": args.sample_stride, "sample_seed": args.sample_seed, "int8_scale_path": args.int8_scale_path, "approx_attention": {"chunk_tokens": args.attention_chunk_tokens, "sink_tokens": args.attention_sink_tokens, "local_tokens": args.attention_local_tokens}, "completed_layers": []}
    collector = GLMCollector(config, args.sample_stride, args.sample_seed, args.margin_log_max_blocks, checkpoint, metadata)
    from glm4_int8_local_attention_approx import patch_glm_int8_local_attention
    model = patch_glm_int8_local_attention(model, fixed_scale_path=args.int8_scale_path, observer=collector.observe, chunk_tokens=args.attention_chunk_tokens, sink_tokens=args.attention_sink_tokens, local_tokens=args.attention_local_tokens)
    try:
        with torch.inference_mode():
            model(ids, use_cache=False)
    finally:
        from glm4_int8_local_attention_approx import set_density_observer
        set_density_observer(None)
    expected = len(layers) * 32
    if len(collector.records) != expected:
        raise RuntimeError(f"Collected {len(collector.records)} records; expected {expected}")
    metadata["completed_layers"] = list(range(len(layers)))
    write_checkpoint(checkpoint, metadata, collector.records)
    print(f"[Done] {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
