"""Count the selected attention work for the bundled RULER inputs."""

from __future__ import annotations

import argparse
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

import mask_vs as vs_ref
import head_lists as sparse_ref


ROOT = Path(__file__).resolve().parent
PRISM_ROOT = ROOT / "prism"
BLOCK_SPARSE_ROOT = PRISM_ROOT / "Block-Sparse-Attention"
for _path in (str(PRISM_ROOT), str(BLOCK_SPARSE_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)
MINFERENCE_CONFIGS = {
    "llama": ROOT / "MInference/minference/configs/llama-128k.json",
    "glm": ROOT / "MInference/minference/configs/glm-1m.json",
    "qwen3_vl": ROOT / "outputs/minf-long.json",
}
def causal_elements(seq_len: int) -> int:
    return seq_len * (seq_len + 1) // 2


def block_mask_elements(mask: torch.Tensor, block_size: int, seq_len: int) -> torch.Tensor:
    """Count causal token pairs represented by a lower-triangular block mask."""
    if mask.ndim != 3:
        raise ValueError(f"Expected [heads,q_blocks,k_blocks], got {tuple(mask.shape)}")
    heads, q_blocks, k_blocks = mask.shape
    if q_blocks != k_blocks or seq_len % block_size:
        raise ValueError("Only square, exactly divisible prefill masks are supported")
    if q_blocks != seq_len // block_size:
        raise ValueError("Block mask dimensions do not match seq_len")
    lower = torch.tril(mask, diagonal=-1).sum(dim=(1, 2), dtype=torch.int64)
    diagonal = torch.diagonal(mask, dim1=1, dim2=2).sum(dim=1, dtype=torch.int64)
    return lower * (block_size * block_size) + diagonal * (block_size * (block_size + 1) // 2)


def make_record(layer: int, head: int, method: str, active: int, total: int, **extra: Any) -> dict[str, Any]:
    if active < 0 or active > total:
        raise RuntimeError(f"Invalid density count for {method} L{layer} H{head}: {active}/{total}")
    return {
        "layer_idx": layer,
        "head_idx": head,
        "method": method,
        "active_compute_elements": int(active),
        "causal_elements": int(total),
        "density": float(active / total),
        **extra,
    }


def repeat_kv(k: torch.Tensor, q_heads: int) -> torch.Tensor:
    if k.shape[1] == q_heads:
        return k
    if q_heads % k.shape[1]:
        raise ValueError("q_heads must divide kv_heads")
    groups = q_heads // k.shape[1]
    return k[:, :, None, :, :].expand(-1, -1, groups, -1, -1).reshape(k.shape[0], q_heads, k.shape[2], k.shape[3])


@torch.no_grad()
def prism_records(q: torch.Tensor, k: torch.Tensor, layer: int) -> list[dict[str, Any]]:
    from prism.prism import prism_block_estimate

    mask = prism_block_estimate(q, k, block_size=128).squeeze(0).bool()
    total = causal_elements(q.shape[-2])
    counts = block_mask_elements(mask, 128, q.shape[-2]).cpu().tolist()
    return [make_record(layer, h, "prism", count, total, native_block_size=128) for h, count in enumerate(counts)]


@torch.no_grad()
def xattention_records(q: torch.Tensor, k: torch.Tensor, layer: int, threshold: float):
    from baselines.XAttention import xattn_estimate

    _, mask = xattn_estimate(
        q, k, block_size=128, stride=16, norm=1,
        threshold=threshold, select_mode="inverse",
        use_triton=True, causal=True, chunk_size=2048, kdb=1,
        keep_sink=True, keep_recent=True,
    )
    mask = mask[:, :, : q.shape[-2] // 128, : k.shape[-2] // 128].squeeze(0).bool()
    total = causal_elements(q.shape[-2])
    counts = block_mask_elements(mask, 128, q.shape[-2]).cpu().tolist()
    return [
        make_record(layer, head, "xattention", count, total, native_block_size=128,
                         threshold=threshold)
        for head, count in enumerate(counts)
    ]

def _sum_diagonals(qk: torch.Tensor) -> torch.Tensor:
    """Match MInference's slash scoring without allocating an LxL tensor."""
    b, h, rows, cols = qk.shape
    zeros = torch.zeros((b, h, rows, rows), dtype=qk.dtype, device=qk.device)
    padded = torch.cat((zeros, qk, zeros), dim=-1)
    return padded.as_strided(
        (b, h, rows, rows + cols),
        (padded.stride(0), padded.stride(1), padded.stride(2) + padded.stride(3), padded.stride(3)),
    ).sum(dim=-2)[..., 1:]


def _minference_vs_mask(q: torch.Tensor, k: torch.Tensor, vertical_size: int, slash_size: int) -> torch.Tensor:
    """Rebuild the 64x64 native tile coverage of MInference VS attention."""
    seq_len = q.shape[-2]
    block = 64
    nblocks = seq_len // block
    last_q = min(64, seq_len)
    qk = torch.matmul(q[:, :, -last_q:].float(), k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
    row_pos = torch.arange(seq_len - last_q, seq_len, device=q.device)
    col_pos = torch.arange(seq_len, device=q.device)
    qk.masked_fill_(col_pos[None, None, None, :] > row_pos[None, None, :, None], float("-inf"))
    qk = torch.softmax(qk, dim=-1, dtype=torch.float32)
    vertical = qk.sum(dim=-2)
    vertical[..., :30] = float("inf")
    v_idx = torch.topk(vertical, k=min(seq_len, max(30, vertical_size)), dim=-1).indices
    slash_scores = _sum_diagonals(qk)[..., : seq_len - last_q + 1]
    slash_scores[..., -100:] = float("inf")
    s_idx = (seq_len - 1) - torch.topk(slash_scores, k=min(slash_scores.shape[-1], max(100, slash_size)), dim=-1).indices
    del qk, vertical, slash_scores

    # The native 64x64 kernel computes tiles touched by selected vertical columns
    # and selected token diagonals. A diagonal may cross two block diagonals.
    h = q.shape[1]
    rows = torch.arange(nblocks, device=q.device).view(nblocks, 1)
    cols = torch.arange(nblocks, device=q.device).view(1, nblocks)
    causal = rows >= cols
    vblocks = v_idx // block
    vertical_active = torch.zeros((h, nblocks), dtype=torch.bool, device=q.device)
    vertical_active.scatter_(1, vblocks.reshape(h, -1), True)
    vertical_mask = vertical_active[:, None, :].expand(-1, nblocks, -1) & causal
    lower_diag = s_idx // block
    upper_diag = (s_idx + block - 1) // block
    offsets = torch.cat((lower_diag, upper_diag), dim=-1)
    offset_active = torch.zeros((h, nblocks), dtype=torch.bool, device=q.device)
    offset_active.scatter_(1, offsets.clamp(max=nblocks - 1).reshape(h, -1), True)
    slash_mask = offset_active[:, (rows - cols).clamp_min(0)] & causal
    return vertical_mask | slash_mask


def _streaming_elements(seq_len: int, n_init: int, n_local: int) -> int:
    # Query q attends prefix [0,n_init) plus causal local [q-n_local+1,q].
    n_init, n_local = min(n_init, seq_len), min(n_local, seq_len)
    # Sum local causal-window sizes and non-overlapping prefix sizes analytically.
    local = n_local * (n_local + 1) // 2 + max(0, seq_len - n_local) * n_local
    # At q >= n_local, the local window starts at q-n_local+1. Only the
    # prefix before that point is additional work.
    max_local_start = max(0, seq_len - n_local)
    ramp = min(n_init, max_local_start)
    prefix = ramp * (ramp + 1) // 2 + (max_local_start - ramp) * n_init
    return local + prefix


@torch.no_grad()
def minference_records(q: torch.Tensor, k: torch.Tensor, layer: int, profiles: list[dict[str, Any]], head_chunk: int) -> list[dict[str, Any]]:
    seq_len, heads = q.shape[-2], q.shape[1]
    total = causal_elements(seq_len)
    layer_profile = profiles[layer] if layer < len(profiles) else {}
    records: list[dict[str, Any]] = []
    for start in range(0, heads, head_chunk):
        end = min(heads, start + head_chunk)
        for h in range(start, end):
            pattern = layer_profile.get(str(h), ["vertical_and_slash", 1000, 6096, 1.0])
            kind, first, second = str(pattern[0]), int(pattern[1]), int(pattern[2])
            if kind == "stream_llm":
                active = _streaming_elements(seq_len, first, second)
                records.append(make_record(layer, h, "minference", active, total, native_block_size=1, pattern=kind))
            elif kind == "vertical_and_slash":
                mask = _minference_vs_mask(q[:, h:h + 1], k[:, h:h + 1], first, second)
                active = int(block_mask_elements(mask, 64, seq_len)[0].item())
                records.append(make_record(layer, h, "minference", active, total, native_block_size=64, pattern=kind))
                del mask
            elif kind == "block_sparse":
                from minference.ops.block_sparse_flash_attention import _build_block_index

                idx = _build_block_index(q[:, h:h + 1], k[:, h:h + 1], first, 64, 64)
                nblocks = seq_len // 64
                mask = torch.zeros((1, nblocks, nblocks), dtype=torch.bool, device=q.device)
                mask.scatter_(2, idx.reshape(1, nblocks, -1).long(), True)
                active = int(block_mask_elements(mask, 64, seq_len)[0].item())
                records.append(make_record(layer, h, "minference", active, total, native_block_size=64, pattern=kind))
                del idx, mask
            else:
                raise ValueError(f"Unsupported MInference pattern {pattern!r}")
        torch.cuda.empty_cache()
    return records


class DensityCollector:
    def __init__(self, args: argparse.Namespace, profiles: list[dict[str, Any]], stop_layer: int):
        self.args, self.profiles = args, profiles
        self.stop_layer = stop_layer
        self.records: list[dict[str, Any]] = []

    def hook(self, layer: int):
        def callback(module: Any, call_args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hidden = kwargs.get("hidden_states")
            if hidden is None:
                if not call_args:
                    raise RuntimeError("Attention pre-hook did not receive hidden_states")
                hidden = call_args[0]
            with torch.no_grad():
                heads = int(module.config.num_attention_heads) if hasattr(module, "config") else q_heads_from_module(module)
                kv_heads = int(getattr(module.config, "num_key_value_heads", heads)) if hasattr(module, "config") else getattr(module, "num_key_value_heads", heads)
                dim = int(getattr(module, "head_dim", hidden.shape[-1] // heads))
                q = module.q_proj(hidden).view(*hidden.shape[:-1], heads, dim).transpose(1, 2)
                k = module.k_proj(hidden).view(*hidden.shape[:-1], kv_heads, dim).transpose(1, 2)
                pos = kwargs.get("position_embeddings")
                if pos is None and len(call_args) > 1:
                    pos = call_args[1]
                if pos is None:
                    raise RuntimeError("Llama attention hook requires position_embeddings")
                q, k = sparse_ref.vs_ref.resolve_apply_rotary(module)(q, k, pos[0], pos[1])
                k = repeat_kv(k, heads)
                print(f"[Density] llama layer={layer} methods=prism,xattention,minference", flush=True)
                self.records.extend(prism_records(q, k, layer))
                self.records.extend(xattention_records(q, k, layer, self.args.xattention_threshold))
                self.records.extend(minference_records(q, k, layer, self.profiles, self.args.head_chunk))
                del q, k
                torch.cuda.empty_cache()
            # The density uses only Q/K. Abort before this attention and all
            # subsequent layers so a 128k dense forward cannot retain 32-layer
            # activations. All requested methods already shared this forward.
            if layer == self.stop_layer:
                raise sparse_ref.StopAfterDump()
        return callback


def q_heads_from_module(module: Any) -> int:
    value = getattr(module, "num_heads", None)
    if value is None:
        value = getattr(module, "num_attention_heads")
    return int(value)


def summarize(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    records = list(records)
    by_method: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_method.setdefault(r["method"], []).append(r)
    result: dict[str, Any] = {}
    for method, rows in sorted(by_method.items()):
        active = sum(int(r["active_compute_elements"]) for r in rows)
        causal = sum(int(r["causal_elements"]) for r in rows)
        result[method] = {
            "record_count": len(rows),
            "weighted_density": active / causal if causal else 0.0,
            "head_equal_density": float(np.mean([r["density"] for r in rows])) if rows else 0.0,
            "active_compute_elements": active,
            "causal_elements": causal,
        }
    return result
