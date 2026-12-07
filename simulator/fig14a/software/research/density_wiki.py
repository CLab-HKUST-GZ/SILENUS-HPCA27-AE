#!/usr/bin/env python3
"""Measure native sparse-attention compute density on five WikiText 128k chunks.

The model always runs dense FlashAttention.  This tool only reconstructs each
method's selection in attention pre-hooks, so it does not change inference code
or materialize a token-level [131072, 131072] mask.
"""

from __future__ import annotations

import argparse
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

import mask_vs as vs_ref
import head_lists as sparse_ref


ROOT = Path(__file__).resolve().parent
PRISM_ROOT = ROOT / "prism"
BLOCK_SPARSE_ROOT = PRISM_ROOT / "Block-Sparse-Attention"
for _path in (str(PRISM_ROOT), str(BLOCK_SPARSE_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)
OUTPUT_ROOT = ROOT / "outputs" / "baseline_actual_density_wiki128k"
MODEL_PATHS = {
    "llama": __import__("os").environ.get("LLAMA_MODEL", "models/llama"),
    "glm": __import__("os").environ.get("GLM_MODEL", "models/glm"),
    "qwen3_vl": __import__("os").environ.get("QWEN_VL_MODEL", "models/qwen-vl"),
}
SPARSE_CONFIGS = {
    "llama": ROOT / "cfg/llama.json",
    "glm": ROOT / "cfg/glm.json",
    "qwen3_vl": ROOT / "cfg/qwen3vl_videomme_long_block16_meanq_meank_s3_bestcfg_mass_floor_0p92_replaced_new_block_set.json",
}
MINFERENCE_CONFIGS = {
    "llama": ROOT / "MInference/minference/configs/llama-128k.json",
    "glm": ROOT / "MInference/minference/configs/glm-1m.json",
    "qwen3_vl": ROOT / "outputs/minf-long.json",
}
METHODS = ("prism", "minference", "flexprefill", "xattention", "ours")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_type", choices=tuple(MODEL_PATHS), required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--output_dir", default=str(OUTPUT_ROOT))
    parser.add_argument("--seq_len", type=int, default=131072)
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--start_sample_index", type=int, default=0)
    parser.add_argument("--start_layer", type=int, default=0)
    parser.add_argument("--end_layer", type=int, default=None, help="Exclusive layer end.")
    parser.add_argument("--head_chunk", type=int, default=1)
    parser.add_argument("--dataset", default="wikitext")
    parser.add_argument("--dataset_config", default="wikitext-2-raw-v1")
    parser.add_argument("--split", default="train")
    parser.add_argument("--dataset_cache_dir", default=None)
    parser.add_argument("--hf_cache_root", default=None)
    parser.add_argument("--merge_only", action="store_true")
    return parser.parse_args()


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
def xattention_records(q: torch.Tensor, k: torch.Tensor, layer: int) -> list[dict[str, Any]]:
    from baselines.XAttention import xattn_estimate

    # This is exactly Xattention_prefill's selection path; avoid its sparse kernel.
    _, mask = xattn_estimate(
        q, k, block_size=128, stride=16, norm=1, threshold=0.9,
        select_mode="inverse", use_triton=True, causal=True, chunk_size=2048,
        kdb=1, keep_sink=True, keep_recent=True,
    )
    mask = mask[:, :, : q.shape[-2] // 128, : k.shape[-2] // 128].squeeze(0).bool()
    total = causal_elements(q.shape[-2])
    counts = block_mask_elements(mask, 128, q.shape[-2]).cpu().tolist()
    return [make_record(layer, h, "xattention", count, total, native_block_size=128) for h, count in enumerate(counts)]


@torch.no_grad()
def flexprefill_records(q: torch.Tensor, k: torch.Tensor, layer: int) -> list[dict[str, Any]]:
    from baselines.FlexPrefill import get_active_blocks

    # get_active_blocks expects [batch, seq, heads, dim].
    seq_len = q.shape[-2]
    mask = get_active_blocks(
        q.transpose(1, 2), k.transpose(1, 2), k.transpose(1, 2), 128,
        0.9, math.ceil(1024 / 128), 2147483647, 0.1, False, return_bool=True,
    ).squeeze(0).bool()
    total = causal_elements(seq_len)
    counts = block_mask_elements(mask, 128, seq_len).cpu().tolist()
    return [make_record(layer, h, "flexprefill", count, total, native_block_size=128) for h, count in enumerate(counts)]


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


@torch.no_grad()
def ours_records(q: torch.Tensor, k: torch.Tensor, layer: int, block_heads: list[tuple[int, dict]], vs_heads: list[tuple[int, dict]], head_chunk: int) -> list[dict[str, Any]]:
    """Use the existing selection semantics; VS stays token-level without tile fill."""
    seq_len, total = q.shape[-2], causal_elements(q.shape[-2])
    records: list[dict[str, Any]] = []
    # Score q-block rows in chunks. This preserves the block16 selection rule
    # without allocating a 8192x8192 score or boolean mask per head.
    for start in range(0, len(block_heads), head_chunk):
        items = block_heads[start:start + head_chunk]
        for head, cfg in items:
            triplet = sparse_ref._triplet_from_cfg(layer, head, cfg)
            qh, kh = q[:, head:head + 1], k[:, head:head + 1]
            block = 16
            n = seq_len // block
            qb = qh.view(1, 1, n, block, q.shape[-1]).float().mean(dim=3)
            kb = kh.view(1, 1, n, block, q.shape[-1]).float().mean(dim=3)
            idx = torch.arange(n, device=q.device)
            base, long, fat = triplet
            active = 0
            row_chunk = 256
            for row_start in range(0, n, row_chunk):
                row_end = min(n, row_start + row_chunk)
                rows = idx[row_start:row_end]
                scores = torch.matmul(qb[:, :, row_start:row_end], kb.transpose(-1, -2)) / math.sqrt(q.shape[-1])
                causal = idx[None, :] <= rows[:, None]
                masked = scores.masked_fill(~causal.view(1, 1, row_end - row_start, n), float("-inf"))
                valid = (rows + 1).view(1, 1, -1, 1).to(scores.dtype)
                mean = scores.masked_fill(~causal.view(1, 1, row_end - row_start, n), 0).sum(dim=-1, keepdim=True) / valid
                maxv = masked.amax(dim=-1, keepdim=True)
                margin = base + long * torch.log(valid).clamp_min(0) + fat * (maxv - mean).clamp_min(0)
                keep = ((maxv - masked) <= margin) & causal.view(1, 1, row_end - row_start, n)
                keep |= ((idx[None, :] < 8) & causal).view(1, 1, row_end - row_start, n)
                keep |= ((idx[None, :] >= torch.clamp(rows[:, None] - 7, min=0)) & causal).view(1, 1, row_end - row_start, n)
                keep |= ((rows[:, None] >= n - 8) & causal).view(1, 1, row_end - row_start, n)
                row_counts = keep[0, 0].sum(dim=-1, dtype=torch.int64)
                diagonal = keep[0, 0, torch.arange(row_end - row_start, device=q.device), rows]
                active += int(((row_counts - diagonal.to(torch.int64)).sum() * (block * block) + diagonal.sum(dtype=torch.int64) * (block * (block + 1) // 2)).item())
                del scores, causal, masked, valid, mean, maxv, margin, keep, row_counts, diagonal
            records.append(make_record(layer, head, "ours", active, total, native_block_size=16, head_kind="block"))
            del qh, kh, qb, kb
            torch.cuda.empty_cache()

    # Exact original vertical OR slash token mask, explicitly no hardware tile expansion.
    score_rows = min(sparse_ref.VS_ROW_COUNT, seq_len)
    corner = torch.triu(torch.ones(score_rows, score_rows, dtype=torch.bool, device=q.device), diagonal=1)
    for head, cfg in vs_heads:
        qh = q[:, head:head + 1, -score_rows:].float()
        kh = k[:, head:head + 1].float()
        qk = torch.matmul(qh, kh.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        qk[..., -score_rows:].masked_fill_(corner, float("-inf"))
        vertical, slash = sparse_ref.vs_ref.compute_vertical_and_slash_from_qk(qk, sz=score_rows, seq_len=seq_len)
        if not sparse_ref.vs_ref._vs_use_original_selection(cfg):
            vertical, slash = sparse_ref.vs_ref._scheme_b_vs_scores(qk, sz=score_rows)
        vertical[..., :min(sparse_ref.VS_FORCE_KEEP_COUNT, seq_len)] = float("inf")
        slash[..., max(0, seq_len - sparse_ref.VS_FORCE_KEEP_COUNT):] = float("inf")
        density_cfg = float(cfg.get("sparsity", 0.05)) + float(sparse_ref.VS_SPARSITY_EXTRA)
        count = max(1, min(seq_len, int(density_cfg * seq_len)))
        v = torch.topk(vertical[0, 0], count).indices.sort().values.cpu().numpy()
        s = ((seq_len - 1) - torch.topk(slash[0, 0], count).indices).sort(descending=True).values.cpu().numpy()
        active = vs_ref.vs_mask_selected_count(v, s, seq_len)
        records.append(make_record(layer, head, "ours", active, total, native_block_size=1, head_kind="vertical_slash", no_tile_expansion=True))
        del qh, kh, qk, vertical, slash
        torch.cuda.empty_cache()
    return records


def qwen_project_qk(attn: Any, hidden: torch.Tensor, kwargs: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    from qwen3vl_sparse_adapters import _num_kv_groups, get_qwen3vl_repeat_kv, get_qwen3vl_rotary_fn

    pos = kwargs.get("position_embeddings")
    if pos is None:
        raise RuntimeError("Qwen attention hook requires position_embeddings")
    shape = (*hidden.shape[:-1], -1, attn.head_dim)
    q = attn.q_proj(hidden).view(shape)
    k = attn.k_proj(hidden).view(shape)
    if getattr(attn, "q_norm", None) is not None:
        q = attn.q_norm(q)
    if getattr(attn, "k_norm", None) is not None:
        k = attn.k_norm(k)
    q, k = q.transpose(1, 2), k.transpose(1, 2)
    q, k = get_qwen3vl_rotary_fn()(q, k, pos[0], pos[1])
    return q.contiguous(), get_qwen3vl_repeat_kv()(k, _num_kv_groups(attn, q.shape[1], k.shape[1])).contiguous()


class DensityCollector:
    def __init__(self, args: argparse.Namespace, kind: str, config: list[dict[str, Any]] | None, profiles: list[dict[str, Any]], stop_layer: int):
        self.args, self.kind, self.config, self.profiles = args, kind, config, profiles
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
                if self.kind == "glm":
                    rotary = kwargs.get("rotary_pos_emb")
                    if rotary is None and len(call_args) > 2:
                        rotary = call_args[2]
                    q, k, _ = sparse_ref._glm_project_qkv(module, hidden, rotary, kwargs.get("kv_cache"), kwargs.get("use_cache", False))
                elif self.kind == "qwen3_vl":
                    q, k = qwen_project_qk(module, hidden, kwargs)
                else:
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
                print(f"[Density] {self.kind} layer={layer} methods={','.join(self.args.methods)}", flush=True)
                if "prism" in self.args.methods:
                    self.records.extend(prism_records(q, k, layer))
                if "xattention" in self.args.methods:
                    self.records.extend(xattention_records(q, k, layer))
                if "flexprefill" in self.args.methods:
                    self.records.extend(flexprefill_records(q, k, layer))
                if "minference" in self.args.methods:
                    self.records.extend(minference_records(q, k, layer, self.profiles, self.args.head_chunk))
                if "ours" in self.args.methods:
                    blocks, vs = sparse_ref.split_heads(self.config, len(self.config), q.shape[1])
                    self.records.extend(ours_records(q, k, layer, blocks.get(layer, []), vs.get(layer, []), self.args.head_chunk))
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


def load_model(args: argparse.Namespace) -> tuple[Any, Any, list[Any], str]:
    path = args.model_path or MODEL_PATHS[args.model_type]
    if args.model_type in {"llama", "glm"}:
        args.model_type_for_loader = args.model_type
        args.model_type = args.model_type
        args.model_path = path
        args.attn_implementation = "flash_attention_2"
        args.forward_mode = "flash"
        model, tokenizer, resolved = sparse_ref.load_model_and_tokenizer(args)
        model = sparse_ref.apply_flash_forward_memory_patches(model, args)
        layers = sparse_ref.get_llama_layers(model) if args.model_type == "llama" else sparse_ref.get_glm_layers(model)
        return model, tokenizer, list(layers), resolved

    from transformers import AutoModelForImageTextToText, AutoProcessor
    from model_utils import get_qwen_language_model, patch_qwen_lowmem

    processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="auto", local_files_only=True, trust_remote_code=True, attn_implementation="flash_attention_2")
    model.eval()
    patch_qwen_lowmem(model)
    lang = get_qwen_language_model(model)
    lang.config.use_cache = False
    return model, processor.tokenizer, list(lang.layers), path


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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Write] {path}", flush=True)


def merge(args: argparse.Namespace) -> None:
    base = Path(args.output_dir) / args.model_type
    files = sorted(p for p in base.glob("sample_*.json") if p.name != "summary.json")
    payloads = [json.loads(p.read_text()) for p in files]
    records = [r for p in payloads for r in p["records"]]
    write_json(base / "summary.json", {"metadata": {"model_type": args.model_type, "source_files": [str(p) for p in files]}, "overall": summarize(records), "per_sample": [{"sample_index": p["metadata"]["sample_index"], "summary": summarize(p["records"])} for p in payloads]})


def main() -> None:
    args = parse_args()
    if args.merge_only:
        merge(args)
        return
    if args.seq_len != 131072 or args.seq_len % 128:
        raise ValueError("This planned measurement is fixed to a 128k length divisible by 128")
    if args.head_chunk < 1:
        raise ValueError("--head_chunk must be >= 1")
    vs_ref.window_ref._configure_hf_cache(args.hf_cache_root)
    config = json.loads(SPARSE_CONFIGS[args.model_type].read_text())
    profiles = json.loads(MINFERENCE_CONFIGS[args.model_type].read_text())
    model, tokenizer, layers, path = load_model(args)
    end = len(layers) if args.end_layer is None else min(args.end_layer, len(layers))
    if not (0 <= args.start_layer < end):
        raise ValueError(f"Invalid layer range [{args.start_layer}, {end})")
    selected = list(range(args.start_layer, end))
    collector = DensityCollector(args, args.model_type, config, profiles, end - 1)
    handles = []
    for layer in selected:
        attn = layers[layer].self_attention if args.model_type == "glm" else layers[layer].self_attn
        handles.append(attn.register_forward_pre_hook(collector.hook(layer), with_kwargs=True))
    device = next(model.parameters()).device
    out_dir = Path(args.output_dir) / args.model_type
    try:
        for index, input_ids, meta in sparse_ref.select_wiki_chunks(tokenizer, args):
            before = len(collector.records)
            try:
                # Do not retain a graph across layers: density collection is
                # read-only and a 128k multi-layer prefill otherwise OOMs.
                with torch.inference_mode():
                    if args.model_type == "llama":
                        model.model(input_ids.to(device), use_cache=False)
                    elif args.model_type == "glm":
                        model(input_ids.to(device), use_cache=False)
                    else:
                        from model_utils import get_qwen_language_model
                        get_qwen_language_model(model)(input_ids.to(device), use_cache=False)
            except sparse_ref.StopAfterDump:
                print(f"[Stop] finished density collection through layer {end - 1}", flush=True)
            sample_records, collector.records = collector.records[before:], collector.records[:before]
            method_label = "-".join(sorted(args.methods))
            write_json(out_dir / f"sample_{index:03d}_{method_label}_layers_{args.start_layer:03d}_{end - 1:03d}.json", {"metadata": {"model_type": args.model_type, "model_path": path, "sample_index": index, "chunk_meta": meta, "seq_len": args.seq_len, "layers": [args.start_layer, end], "methods": args.methods}, "records": sample_records, "summary": summarize(sample_records)})
            torch.cuda.empty_cache()
    finally:
        for handle in handles:
            handle.remove()
    merge(args)


if __name__ == "__main__":
    main()
