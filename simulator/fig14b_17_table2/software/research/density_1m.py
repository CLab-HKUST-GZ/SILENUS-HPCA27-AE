"""Estimate GLM Block and V/S density for the 1M prediction replay."""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

import head_lists as sparse_ref


ROOT = Path(__file__).resolve().parent
MODEL_PATH = os.environ.get("GLM_MODEL", "models/glm")
CONFIG_PATH = ROOT / "cfg/glm.json"


def load_glm_model(model_path):
    args = SimpleNamespace(model_type="glm", model_path=model_path, attn_implementation="flash_attention_2")
    model, _, _ = sparse_ref.load_model_and_tokenizer(args)
    model = sparse_ref.apply_flash_forward_memory_patches(model, args)
    return model, sparse_ref.get_glm_layers(model)


def causal_elements(seq_len: int) -> int:
    return seq_len * (seq_len + 1) // 2


@torch.no_grad()
def estimate_block_head_density(
    q: torch.Tensor,
    k: torch.Tensor,
    triplet: tuple[float, float, float],
    *,
    sample_stride: int,
    seed: int,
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
        mean = scores[:, :row + 1].sum(dim=-1, keepdim=True) / valid
        masked = scores.masked_fill(~causal[None], float("-inf"))
        maximum = masked.amax(dim=-1, keepdim=True)
        margin = base + long * torch.log(valid).clamp_min(0) + fat * (maximum - mean).clamp_min(0)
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

    def __init__(self, config: list[dict[str, Any]], sample_stride: int, sample_seed: int, checkpoint: Path, metadata: dict[str, Any]):
        self.config = config
        self.blocks, self.vs = sparse_ref.split_heads(config, len(config), 32)
        self.sample_stride = sample_stride
        self.sample_seed = sample_seed
        self.checkpoint = checkpoint
        self.metadata = metadata
        self.records: list[dict[str, Any]] = []

    def observe(self, layer_idx: int, q: torch.Tensor, k: torch.Tensor) -> None:
        seq_len, total = q.shape[-2], causal_elements(q.shape[-2])
        if seq_len != self.metadata["seq_len"]:
            raise RuntimeError(f"Layer {layer_idx}: expected {self.metadata['seq_len']} tokens, got {seq_len}")
        layer_records: list[dict[str, Any]] = []
        for head, cfg in self.blocks.get(layer_idx, []):
            active, ci_half, sampled_rows = estimate_block_head_density(q[0, head], k[0, head], sparse_ref._triplet_from_cfg(layer_idx, head, cfg), sample_stride=self.sample_stride, seed=self.sample_seed + layer_idx * 1009 + head)
            layer_records.append({"layer_idx": layer_idx, "head_idx": head, "method": "ours", "head_kind": "block", "native_block_size": 16, "active_compute_elements": active, "causal_elements": total, "density": active / total, "sample_stride_blocks": self.sample_stride, "sampled_q_blocks": sampled_rows, "sampling_ci95_halfwidth": ci_half})
        for head, cfg in self.vs.get(layer_idx, []):
            density = float(cfg["vs_stats"]["sparsity"])
            active = int(round(density * total))
            layer_records.append({"layer_idx": layer_idx, "head_idx": head, "method": "ours", "head_kind": "vertical_slash", "native_block_size": 1, "active_compute_elements": active, "causal_elements": total, "density": density, "density_source": "config_vs_stats.sparsity", "no_tile_expansion": True})
        self.records.extend(layer_records)
        self.metadata["completed_layers"] = sorted({int(r["layer_idx"]) for r in self.records})
        write_checkpoint(self.checkpoint, self.metadata, self.records)
        print(f"[Density] completed layer={layer_idx} records={len(layer_records)}", flush=True)
