from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

print = functools.partial(print, flush=True)


INT8_MAX = 127.0
INT8_MIN = -128.0
FIXED_PROB_SCALE = 1.0 / INT8_MAX


@dataclass
class LowBitQuantConfig:
    scheme: str = "int8_dynamic_per_head"
    prob_scheme: str = "int8_dynamic_per_head"
    fixed_scale_path: Optional[str] = None


LOWBIT_CONFIG = LowBitQuantConfig()
FIXED_QKV_SCALES: Dict[int, Dict[str, torch.Tensor]] = {}


def reset_lowbit_state() -> None:
    FIXED_QKV_SCALES.clear()


def _normalize_loaded_scales(raw_scales: Dict[object, Dict[str, torch.Tensor]]) -> Dict[int, Dict[str, torch.Tensor]]:
    normalized: Dict[int, Dict[str, torch.Tensor]] = {}
    for raw_layer_idx, layer_scales in raw_scales.items():
        layer_idx = int(raw_layer_idx)
        normalized[layer_idx] = {
            name: tensor.detach().to(torch.float32).clone()
            for name, tensor in layer_scales.items()
            if name in {"q", "k", "v"}
        }
    return normalized


def load_fixed_qkv_scales(path: str) -> None:
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict) or "scales" not in payload:
        raise ValueError(f"invalid fixed PTQ scale file: {path}")
    reset_lowbit_state()
    FIXED_QKV_SCALES.update(_normalize_loaded_scales(payload["scales"]))
    print(f"[LowBit] Loaded fixed QKV PTQ scales for {len(FIXED_QKV_SCALES)} layers from {path}")


def configure_lowbit_runtime(
    *,
    scheme: str,
    prob_scheme: Optional[str] = None,
    fixed_scale_path: Optional[str] = None,
) -> None:
    normalized_scheme = str(scheme).strip().lower()
    if normalized_scheme not in {"int8_dynamic_per_head", "int8_fixed_ptq_per_head"}:
        raise ValueError(
            f"unsupported lowbit scheme: {scheme!r}. "
            "Expected one of {'int8_dynamic_per_head', 'int8_fixed_ptq_per_head'}."
        )
    normalized_prob_scheme = str(prob_scheme or normalized_scheme).strip().lower()
    if normalized_prob_scheme not in {"int8_dynamic_per_head", "int8_fixed_ptq_per_head"}:
        raise ValueError(
            f"unsupported lowbit probability scheme: {prob_scheme!r}. "
            "Expected one of {'int8_dynamic_per_head', 'int8_fixed_ptq_per_head'}."
        )

    LOWBIT_CONFIG.scheme = normalized_scheme
    LOWBIT_CONFIG.prob_scheme = normalized_prob_scheme
    LOWBIT_CONFIG.fixed_scale_path = fixed_scale_path

    if normalized_scheme == "int8_fixed_ptq_per_head":
        if not fixed_scale_path:
            raise ValueError("fixed_scale_path must be provided for int8_fixed_ptq_per_head")
        load_fixed_qkv_scales(fixed_scale_path)
    else:
        reset_lowbit_state()


def get_lowbit_runtime_config() -> LowBitQuantConfig:
    return LowBitQuantConfig(
        scheme=LOWBIT_CONFIG.scheme,
        prob_scheme=LOWBIT_CONFIG.prob_scheme,
        fixed_scale_path=LOWBIT_CONFIG.fixed_scale_path,
    )


def uses_fixed_ptq() -> bool:
    return LOWBIT_CONFIG.scheme == "int8_fixed_ptq_per_head"


def _expand_fixed_scale(
    x: torch.Tensor,
    scale: torch.Tensor,
    *,
    head_indices: Optional[torch.Tensor] = None,
    full_num_heads: Optional[int] = None,
) -> torch.Tensor:
    scale = scale.to(device=x.device, dtype=torch.float32)
    if scale.dim() != 4:
        raise ValueError(f"expected fixed PTQ scale shape [1,H,1,1], got {tuple(scale.shape)}")
    if head_indices is not None:
        head_indices = head_indices.to(device=x.device, dtype=torch.long)
        if int(head_indices.max().item()) >= scale.shape[1]:
            if full_num_heads is None:
                raise ValueError(
                    "full_num_heads is required when fixed PTQ scale heads are fewer than head_indices"
                )
            if int(full_num_heads) % scale.shape[1] != 0:
                raise ValueError(
                    f"cannot map expanded heads: full_num_heads={full_num_heads}, "
                    f"scale heads={scale.shape[1]}"
                )
            repeat_factor = int(full_num_heads) // scale.shape[1]
            head_indices = torch.div(head_indices, repeat_factor, rounding_mode="floor")
        scale = scale.index_select(1, head_indices)
    if scale.shape[1] != x.shape[1]:
        if full_num_heads is not None and int(full_num_heads) % scale.shape[1] == 0:
            repeat_factor = int(full_num_heads) // scale.shape[1]
            scale = scale.repeat_interleave(repeat_factor, dim=1)
        elif x.shape[1] % scale.shape[1] != 0:
            raise ValueError(
                f"fixed PTQ head mismatch: scale heads={scale.shape[1]} vs tensor heads={x.shape[1]}"
            )
        else:
            repeat_factor = x.shape[1] // scale.shape[1]
            scale = scale.repeat_interleave(repeat_factor, dim=1)
    return scale.expand(x.shape[0], -1, 1, 1)


def _get_fixed_qkv_scale(
    x: torch.Tensor,
    tensor_name: str,
    layer_idx: int,
    *,
    head_indices: Optional[torch.Tensor] = None,
    full_num_heads: Optional[int] = None,
) -> torch.Tensor:
    layer_scales = FIXED_QKV_SCALES.get(int(layer_idx))
    if layer_scales is None or tensor_name not in layer_scales:
        raise KeyError(f"missing fixed PTQ scale for layer={layer_idx} tensor={tensor_name}")
    return _expand_fixed_scale(
        x,
        layer_scales[tensor_name],
        head_indices=head_indices,
        full_num_heads=full_num_heads,
    )


def get_qkv_scale(
    x: torch.Tensor,
    *,
    tensor_name: str,
    layer_idx: int,
    head_indices: Optional[torch.Tensor] = None,
    full_num_heads: Optional[int] = None,
) -> torch.Tensor:
    if uses_fixed_ptq():
        return _get_fixed_qkv_scale(
            x,
            tensor_name,
            layer_idx,
            head_indices=head_indices,
            full_num_heads=full_num_heads,
        )
    return x.detach().abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8) / INT8_MAX


def fake_quant_qkv(
    x: torch.Tensor,
    *,
    tensor_name: str,
    layer_idx: int,
    head_indices: Optional[torch.Tensor] = None,
    full_num_heads: Optional[int] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if x.dim() != 4:
        raise ValueError(f"expected [B,H,S,D], got {tuple(x.shape)}")
    scale = get_qkv_scale(
        x,
        tensor_name=tensor_name,
        layer_idx=layer_idx,
        head_indices=head_indices,
        full_num_heads=full_num_heads,
    )
    x_fp32 = x.to(torch.float32)
    q = torch.round(x_fp32 / scale).clamp(INT8_MIN, INT8_MAX)
    dq = (q * scale).to(dtype=out_dtype or x.dtype)
    return dq, scale.to(torch.float32)


def fake_quant_probabilities_torch(
    probs: torch.Tensor,
    *,
    scheme: Optional[str] = None,
) -> torch.Tensor:
    quant_scheme = (scheme or LOWBIT_CONFIG.prob_scheme).strip().lower()
    probs_fp32 = probs.to(torch.float32)
    probs_fp32 = probs_fp32.clamp_min_(0.0)
    if quant_scheme == "int8_fixed_ptq_per_head":
        q = torch.round(probs_fp32 / FIXED_PROB_SCALE).clamp_(0.0, INT8_MAX)
        return q * FIXED_PROB_SCALE
    if quant_scheme == "int8_dynamic_per_head":
        scale = probs_fp32.amax(dim=-1, keepdim=True).clamp_min(1e-8) / INT8_MAX
        q = torch.round(probs_fp32 / scale).clamp_(0.0, INT8_MAX)
        return q * scale
    raise ValueError(f"unsupported probability quantization scheme: {quant_scheme}")


def resolve_fixed_scale_path(path_like: Optional[str]) -> Optional[str]:
    if not path_like:
        return None
    return str(Path(path_like).expanduser().resolve())
