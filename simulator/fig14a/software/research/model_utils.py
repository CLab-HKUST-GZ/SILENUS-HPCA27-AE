"""Qwen3-VL language-model and memory helpers."""
from typing import Any


def get_qwen_language_model(model: Any) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "language_model"):
        return model.language_model
    raise RuntimeError("Could not locate Qwen3-VL language_model")


def patch_qwen_lowmem(model: Any) -> None:
    from video_input import patch_language_mlp_chunk, patch_language_norm_chunk

    patch_language_mlp_chunk(model)
    patch_language_norm_chunk(model)
