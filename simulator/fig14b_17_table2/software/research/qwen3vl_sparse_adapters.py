#!/usr/bin/env python3
"""Sparse-attention adapters for Qwen3-VL text attention.

The sparse kernels in this repo were mostly written around Llama/GLM wrappers.
This module keeps the Qwen3-VL projection, norm, rotary, GQA, and cache shape
conventions in one place, then dispatches only the prefill attention computation
to the requested sparse backend.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import os
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parent
QWEN3VL_ROOT = REPO_ROOT / "VLM" / "Qwen3-VL"
MMINFERENCE_ROOT = REPO_ROOT / "VLM" / "MMInference"
ORIGINAL_MINFERENCE_ROOT = REPO_ROOT / "MInference"
FLEXPREFILL_ROOT = REPO_ROOT / "FlexPrefill"
PRISM_ROOT = REPO_ROOT / "prism"
XATTENTION_ROOT = REPO_ROOT / "x-attention"
BLOCK_SPARSE_ATTN_ROOT = PRISM_ROOT / "Block-Sparse-Attention"

_IMPORT_PATHS = (
    REPO_ROOT,
    QWEN3VL_ROOT,
    ORIGINAL_MINFERENCE_ROOT,
    FLEXPREFILL_ROOT,
    PRISM_ROOT,
    XATTENTION_ROOT,
    BLOCK_SPARSE_ATTN_ROOT,
    MMINFERENCE_ROOT,
)
for _path in reversed(_IMPORT_PATHS):
    path_str = str(_path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


@dataclass
class SparseMethodConfig:
    method: str
    xattention_stride: int = 16
    xattention_threshold: float = 0.9
    xattention_block_size: int = 128
    xattention_chunk_size: int = 2048
    xattention_use_triton: bool = True
    xattention_keep_sink: bool = True
    xattention_keep_recent: bool = True
    flexprefill_gamma: float = 0.9
    flexprefill_tau: float = 0.1
    flexprefill_min_budget: int = 1024
    flexprefill_max_budget: int | None = None
    flexprefill_block_size: int = 128
    minference_config_path: str | None = None
    minference_starting_layer: int = 0
    minference_dense_below: int = 8192


def get_qwen3vl_rotary_fn() -> Callable:
    try:
        mod = importlib.import_module("transformers.models.qwen3_vl.modeling_qwen3_vl")
    except Exception:
        mod = importlib.import_module("modeling_qwen3_vl")
    return getattr(mod, "apply_rotary_pos_emb")


def get_qwen3vl_repeat_kv() -> Callable:
    try:
        mod = importlib.import_module("transformers.models.qwen3_vl.modeling_qwen3_vl")
    except Exception:
        mod = importlib.import_module("modeling_qwen3_vl")
    return getattr(mod, "repeat_kv")


def _num_kv_groups(attn: Any, q_heads: int, kv_heads: int) -> int:
    value = getattr(attn, "num_key_value_groups", None)
    if value is not None:
        return int(value)
    config = getattr(attn, "config", None)
    if config is not None and hasattr(config, "num_attention_heads") and hasattr(config, "num_key_value_heads"):
        return int(config.num_attention_heads) // int(config.num_key_value_heads)
    return int(q_heads) // int(kv_heads)


def _dense_attention(query_states: torch.Tensor, key_states: torch.Tensor, value_states: torch.Tensor) -> torch.Tensor:
    is_decode = query_states.shape[-2] == 1
    return F.scaled_dot_product_attention(
        query_states,
        key_states,
        value_states,
        attn_mask=None,
        is_causal=not is_decode,
    )


def _ensure_original_minference_first() -> None:
    """Prefer the original MInference package over VLM/MMInference."""
    original = str(ORIGINAL_MINFERENCE_ROOT)
    vlm = str(MMINFERENCE_ROOT)
    sys.path[:] = [p for p in sys.path if p not in {original, vlm}]
    sys.path.insert(0, original)
    sys.path.append(vlm)
    loaded = sys.modules.get("minference")
    loaded_file = getattr(loaded, "__file__", "") if loaded is not None else ""
    if loaded_file and str(MMINFERENCE_ROOT) in loaded_file:
        for name in list(sys.modules):
            if name == "minference" or name.startswith("minference."):
                del sys.modules[name]


def _append_minference_profile_config(path: str | None, layer_idx: int, layer_config: dict[int, tuple[str, int, int, float]]) -> None:
    if not path:
        raise ValueError("minference profile requires --minference_config_path")
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_list: list[dict[str, Any]] = []
    if config_path.is_file():
        with config_path.open("r", encoding="utf-8") as f:
            config_list = json.load(f)
    while len(config_list) < layer_idx:
        config_list.append({})
    serializable = {str(head): list(value) for head, value in layer_config.items()}
    if len(config_list) == layer_idx:
        config_list.append(serializable)
    else:
        config_list[layer_idx] = serializable
    tmp = config_path.with_name(f".{config_path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(config_list, f, indent=2)
    os.replace(tmp, config_path)


def _load_minference_prefill_forward() -> Callable:
    _ensure_original_minference_first()
    pkg = sys.modules.get("minference")
    pkg_file = getattr(pkg, "__file__", "") if pkg is not None else ""
    if pkg is None or str(ORIGINAL_MINFERENCE_ROOT) not in str(pkg_file):
        for name in list(sys.modules):
            if name == "minference" or name.startswith("minference."):
                del sys.modules[name]
        spec = importlib.util.spec_from_file_location(
            "minference",
            ORIGINAL_MINFERENCE_ROOT / "minference" / "__init__.py",
            submodule_search_locations=[str(ORIGINAL_MINFERENCE_ROOT / "minference")],
        )
        if spec is None:
            raise RuntimeError("Could not create original MInference package spec")
        pkg = importlib.util.module_from_spec(spec)
        pkg.__path__ = [str(ORIGINAL_MINFERENCE_ROOT / "minference")]
        sys.modules["minference"] = pkg
    from minference.ops.block_sparse_flash_attention import block_sparse_attention
    import minference.ops.pit_sparse_flash_attention_v2 as pit_v2
    from minference.ops.pit_sparse_flash_attention_v2 import vertical_slash_sparse_attention
    from minference.ops.streaming_kernel import streaming_forward

    if getattr(pit_v2, "sparse_attn_func", None) is None:
        pit_v2.convert_vertical_slash_indexes_opt = None
    return block_sparse_attention, vertical_slash_sparse_attention, streaming_forward


def _minference_apply_one_head(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pattern: list[Any] | tuple[Any, ...],
    kernels: tuple[Callable, Callable, Callable],
) -> torch.Tensor:
    block_sparse_attention, vertical_slash_sparse_attention, streaming_forward = kernels
    q_len = int(q.shape[-2])
    head_dim = int(q.shape[-1])
    ty, vertical_size, slash_size, _ = pattern
    vertical_size = max(1, min(int(vertical_size), q_len))
    slash_size = max(1, min(int(slash_size), q_len))
    if q_len != int(k.shape[-2]):
        return _dense_attention(q, k, v)
    if ty == "stream_llm":
        return streaming_forward(q, k, v, vertical_size, slash_size)
    if ty == "block_sparse":
        return block_sparse_attention(q, k, v, 100)
    if ty != "vertical_and_slash":
        raise ValueError(f"unsupported MInference pattern: {ty}")

    last_q = min(64, q_len)
    qk = torch.einsum("bhmk,bhnk->bhmn", q[:, :, -last_q:, :], k) / math.sqrt(head_dim)
    row_pos = torch.arange(q_len - last_q, q_len, device=q.device)
    col_pos = torch.arange(q_len, device=q.device)
    qk = qk.masked_fill(col_pos.view(1, 1, 1, -1) > row_pos.view(1, 1, -1, 1), float("-inf"))
    qk = torch.softmax(qk, dim=-1, dtype=torch.float32)
    vertical = qk.sum(-2, keepdim=True)
    vertical[..., :30] = torch.inf
    vertical_topk = torch.topk(vertical, min(vertical_size, vertical.shape[-1]), -1).indices

    bsz, heads, rows, cols = qk.shape
    zero_mat = torch.zeros((bsz, heads, rows, rows), device=q.device, dtype=qk.dtype)
    padded = torch.cat((zero_mat, qk, zero_mat), dim=-1)
    slash = padded.as_strided(
        (bsz, heads, rows, rows + cols),
        (
            padded.stride(0),
            padded.stride(1),
            padded.stride(2) + padded.stride(3),
            padded.stride(3),
        ),
    ).sum(dim=-2)[..., 1:]
    slash = slash[..., : max(1, q_len - last_q + 1)]
    slash[..., -100:] = torch.inf
    slash_topk = (q_len - 1) - torch.topk(slash, min(slash_size, slash.shape[-1]), -1).indices
    return vertical_slash_sparse_attention(q, k, v, vertical_topk, slash_topk)


@torch.no_grad()
def _profile_minference_layer(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
) -> dict[int, tuple[str, int, int, float]]:
    """Build MInference-compatible per-head pattern config without full LxL attention."""
    del value_states
    q_len = int(query_states.shape[-2])
    last_q = min(64, q_len)
    layer_config: dict[int, tuple[str, int, int, float]] = {}
    for head in range(query_states.shape[1]):
        q = query_states[:, head : head + 1, -last_q:, :].float()
        k = key_states[:, head : head + 1, :, :].float()
        qk = torch.matmul(q, k.transpose(-2, -1)) / (query_states.shape[-1] ** 0.5)
        if last_q > 1:
            row_pos = torch.arange(q_len - last_q, q_len, device=qk.device)
            col_pos = torch.arange(q_len, device=qk.device)
            qk = qk.masked_fill(col_pos.view(1, 1, 1, -1) > row_pos.view(1, 1, -1, 1), float("-inf"))
        probs = torch.softmax(qk, dim=-1, dtype=torch.float32)
        vertical_mass = probs[..., : max(0, q_len - last_q)].sum(dim=-2).sum(dim=-1).mean().item()
        local_mass = probs[..., max(0, q_len - 1024) :].sum(dim=-1).mean().item()
        if local_mass >= 0.55:
            pattern = ("stream_llm", min(100, q_len), min(800, q_len), float(local_mass))
        elif vertical_mass >= 0.35:
            pattern = ("vertical_and_slash", 1000, 6096, float(vertical_mass))
        else:
            pattern = ("block_sparse", 10, 1, float(max(vertical_mass, local_mass)))
        layer_config[head] = pattern
        del q, k, qk, probs
    return layer_config


def _project_qkv(
    attn: Any,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    past_key_value: Any,
    cache_position: torch.LongTensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, ...]]:
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)

    query_states = attn.q_proj(hidden_states).view(hidden_shape)
    key_states = attn.k_proj(hidden_states).view(hidden_shape)
    value_states = attn.v_proj(hidden_states).view(hidden_shape)

    if hasattr(attn, "q_norm") and attn.q_norm is not None:
        query_states = attn.q_norm(query_states)
    if hasattr(attn, "k_norm") and attn.k_norm is not None:
        key_states = attn.k_norm(key_states)

    query_states = query_states.transpose(1, 2)
    key_states = key_states.transpose(1, 2)
    value_states = value_states.transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = get_qwen3vl_rotary_fn()(query_states, key_states, cos, sin)

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_value.update(key_states, value_states, attn.layer_idx, cache_kwargs)

    return query_states, key_states, value_states, input_shape


def _finish_output(attn: Any, attn_output: torch.Tensor, input_shape: tuple[int, ...]) -> tuple[torch.Tensor, None]:
    attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
    return attn.o_proj(attn_output), None


def _qwen3vl_sparse_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    past_key_value: Any = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: torch.LongTensor | None = None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    **kwargs,
):
    del position_ids, output_attentions, use_cache
    if past_key_value is None:
        past_key_value = kwargs.get("past_key_values", kwargs.get("layer_past", None))
    if position_embeddings is None:
        position_embeddings = kwargs.get("position_embeddings")
    if position_embeddings is None:
        raise ValueError("position_embeddings is required for Qwen3-VL sparse attention")

    cfg: SparseMethodConfig = getattr(self, "_qwen3vl_sparse_config")
    query_states, key_states, value_states, input_shape = _project_qkv(
        self, hidden_states, position_embeddings, past_key_value, cache_position
    )
    q_len = query_states.shape[-2]
    q_heads = query_states.shape[1]
    kv_heads = key_states.shape[1]
    num_groups = _num_kv_groups(self, q_heads, kv_heads)

    # Keep other methods unchanged; dynamic owns its padding and cached-chunk path.
    if q_len <= 1:
        key_exp = get_qwen3vl_repeat_kv()(key_states, num_groups)
        value_exp = get_qwen3vl_repeat_kv()(value_states, num_groups)
        return _finish_output(self, _dense_attention(query_states, key_exp, value_exp), input_shape)

    method = cfg.method
    if method == "prism":
        from prism.prism import block_sparse_attention, prism_block_estimate

        key_exp = get_qwen3vl_repeat_kv()(key_states, num_groups)
        value_exp = get_qwen3vl_repeat_kv()(value_states, num_groups)
        block_size = int(os.environ.get("BLOCK_SIZE", "128"))
        orig_q_len = q_len
        kv_len = key_exp.shape[-2]
        pad_q = (block_size - (orig_q_len % block_size)) % block_size
        pad_kv = (block_size - (kv_len % block_size)) % block_size
        q_pad = F.pad(query_states, (0, 0, 0, pad_q), value=0.0) if pad_q else query_states
        k_pad = F.pad(key_exp, (0, 0, 0, pad_kv), value=0.0) if pad_kv else key_exp
        v_pad = F.pad(value_exp, (0, 0, 0, pad_kv), value=0.0) if pad_kv else value_exp
        block_mask = prism_block_estimate(q_pad, k_pad)
        attn_output = block_sparse_attention(q_pad, k_pad, v_pad, block_mask, block_size=block_size, causal=True)
        if pad_q:
            attn_output = attn_output[:, :, :orig_q_len, :]
    elif method == "xattention":
        from xattn.src.Xattention import Xattention_prefill

        key_exp = get_qwen3vl_repeat_kv()(key_states, num_groups)
        value_exp = get_qwen3vl_repeat_kv()(value_states, num_groups)
        attn_output = Xattention_prefill(
            query_states=query_states,
            key_states=key_exp,
            value_states=value_exp,
            stride=cfg.xattention_stride,
            threshold=cfg.xattention_threshold,
            block_size=cfg.xattention_block_size,
            use_triton=cfg.xattention_use_triton,
            causal=True,
            chunk_size=cfg.xattention_chunk_size,
            keep_sink=cfg.xattention_keep_sink,
            keep_recent=cfg.xattention_keep_recent,
        )
    elif method == "flexprefill":
        from flex_prefill.ops.flex_prefill_attention import flex_prefill_attention

        key_exp = get_qwen3vl_repeat_kv()(key_states, num_groups)
        value_exp = get_qwen3vl_repeat_kv()(value_states, num_groups)
        attn_output = flex_prefill_attention(
            query_states.transpose(1, 2).contiguous(),
            key_exp.transpose(1, 2).contiguous(),
            value_exp.transpose(1, 2).contiguous(),
            gamma=cfg.flexprefill_gamma,
            tau=cfg.flexprefill_tau,
            min_budget=cfg.flexprefill_min_budget,
            max_budget=cfg.flexprefill_max_budget,
            block_size=cfg.flexprefill_block_size,
        ).transpose(1, 2).contiguous()
    elif method in {"minference", "minference_profile"}:
        key_exp = get_qwen3vl_repeat_kv()(key_states, num_groups)
        value_exp = get_qwen3vl_repeat_kv()(value_states, num_groups)
        if method == "minference_profile":
            layer_config = _profile_minference_layer(query_states, key_exp, value_exp)
            _append_minference_profile_config(cfg.minference_config_path, self.layer_idx, layer_config)
            attn_output = _dense_attention(query_states, key_exp, value_exp)
        else:
            kernels = _load_minference_prefill_forward()
            best_pattern = (
                json.load(open(cfg.minference_config_path, "r", encoding="utf-8"))
                if cfg.minference_config_path and Path(cfg.minference_config_path).is_file()
                else []
            )
            if self.layer_idx < cfg.minference_starting_layer or q_len < cfg.minference_dense_below:
                attn_output = _dense_attention(query_states, key_exp, value_exp)
            else:
                output = torch.empty_like(query_states)
                layer_patterns = best_pattern[self.layer_idx] if self.layer_idx < len(best_pattern) else {}
                for head in range(query_states.shape[1]):
                    pattern = layer_patterns.get(str(head), ("vertical_and_slash", 1000, 6096, 1.0))
                    q = query_states[:, head : head + 1, :, :]
                    k = key_exp[:, head : head + 1, :, :]
                    v = value_exp[:, head : head + 1, :, :]
                    output[:, head : head + 1] = _minference_apply_one_head(q, k, v, pattern, kernels)
                attn_output = output
    else:
        raise ValueError(f"unsupported Qwen3-VL sparse method: {method}")

    return _finish_output(self, attn_output, input_shape)


def _language_layers(model: Any) -> list[Any]:
    backbone = model.model if hasattr(model, "model") else model
    if hasattr(backbone, "language_model") and hasattr(backbone.language_model, "layers"):
        return list(backbone.language_model.layers)
    if hasattr(backbone, "layers"):
        return list(backbone.layers)
    raise RuntimeError("Could not locate Qwen3-VL language layers")


def patch_qwen3vl_sparse(model: Any, cfg: SparseMethodConfig) -> None:
    if cfg.method == "prism":
        print("[Qwen3VL-Prism] using official Prism block estimator/default config", flush=True)
    elif cfg.method == "xattention":
        print(
            f"[Qwen3VL-XAttention] stride={cfg.xattention_stride} "
            f"threshold={cfg.xattention_threshold} block_size={cfg.xattention_block_size} "
            f"chunk_size={cfg.xattention_chunk_size} use_triton={cfg.xattention_use_triton} "
            f"keep_sink={cfg.xattention_keep_sink} keep_recent={cfg.xattention_keep_recent} "
            f"source={XATTENTION_ROOT}",
            flush=True,
        )
    elif cfg.method == "flexprefill":
        print(
            f"[Qwen3VL-FlexPrefill] gamma={cfg.flexprefill_gamma} tau={cfg.flexprefill_tau} "
            f"min_budget={cfg.flexprefill_min_budget} max_budget={cfg.flexprefill_max_budget} "
            f"block_size={cfg.flexprefill_block_size} source={FLEXPREFILL_ROOT}",
            flush=True,
        )
    elif cfg.method in {"minference", "minference_profile"}:
        _ensure_original_minference_first()
        if cfg.method == "minference":
            if not cfg.minference_config_path:
                raise ValueError("--minference_config_path is required for method=minference")
            path = Path(cfg.minference_config_path)
            if not path.is_file():
                raise FileNotFoundError(f"MInference Qwen3-VL config not found: {path}")
        os.environ["MINFERENCE_DENSE_BELOW"] = str(cfg.minference_dense_below)
        print(
            f"[Qwen3VL-MInference] method={cfg.method} config={cfg.minference_config_path} "
            f"starting_layer={cfg.minference_starting_layer} dense_below={cfg.minference_dense_below} "
            f"source={ORIGINAL_MINFERENCE_ROOT}",
            flush=True,
        )
    else:
        raise ValueError(f"unsupported Qwen3-VL sparse method: {cfg.method}")

    for idx, layer in enumerate(_language_layers(model)):
        if hasattr(layer, "self_attn"):
            layer.self_attn.layer_idx = idx
            layer.self_attn._qwen3vl_sparse_config = cfg
            layer.self_attn.forward = types.MethodType(_qwen3vl_sparse_forward, layer.self_attn)
