"""Check imports, ABI dependencies, and index kernels in an installed interpreter."""
import importlib
from importlib.metadata import version
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

INDEX_MODULES = ("custom_index_compiler", "custom_index_compiler_qwen3vl")


def check_index_kernels():
    options = {"device": "cuda", "dtype": torch.int32}
    seqlens = torch.tensor([16], **options)
    indexes = torch.zeros((1, 1, 1), **options)
    modes = torch.zeros(1, **options)
    frames = torch.empty(0, **options)
    for name in INDEX_MODULES:
        block_count = torch.full((1, 1, 1), -1, **options)
        block_offset = torch.full((1, 1, 1, 1), -1, **options)
        column_count = torch.full_like(block_count, -1)
        column_index = torch.full_like(block_offset, -1)
        compiler = importlib.import_module(name)
        compiler.convert_indexes_forward(
            seqlens, indexes, indexes, block_count, block_offset, column_count, column_index,
            1, 1, 16, 16, 1, 1, 1, 1, modes, modes, frames, 16, 0, 0,
        )
        torch.cuda.synchronize()
        result = (block_count.item(), block_offset.item(), column_count.item())
        if result != (1, 0, 0):
            raise RuntimeError(f"{name}: expected one block at offset zero, got {result}")
    print(f"CUDA index kernels passed on {torch.cuda.get_device_name()}")


mode = sys.argv[1]
if mode == "inference":
    assert torch.__version__.split("+")[0] == "2.9.1"
    assert torch.version.cuda == "12.8" and torch.compiled_with_cxx11_abi()
    modules = (
        "accelerate", "cv2", "datasets", "decord", "einops", "flash_attn",
        "google.protobuf", "huggingface_hub", "numpy", "pandas", "PIL", "pyarrow.parquet",
        "qwen_vl_utils", "av",
        "safetensors", "sentencepiece", "tiktoken", "tqdm", "triton",
        "torchvision", "transformers", *INDEX_MODULES, "silenus_minf", "block_sparse_attn",
    )
else:
    assert mode == "qwen35" and torch.__version__.split("+")[0] == "2.11.0"
    assert torch.version.cuda == "12.8"
    modules = ("accelerate", "numpy", "safetensors", "triton", "transformers.models.qwen3_5.modeling_qwen3_5")
for name in modules:
    importlib.import_module(name)
print(f"{mode}: imports passed with torch {torch.__version__} and transformers {version('transformers')}")


if mode == "inference":
    if torch.cuda.is_available():
        check_index_kernels()

    import cv2
    import decord
    import numpy as np

    with TemporaryDirectory() as tmp:
        clip = str(Path(tmp) / "probe.mp4")
        writer = cv2.VideoWriter(clip, cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 48))
        if not writer.isOpened():
            raise RuntimeError("OpenCV could not create the Video-MME decoder probe.")
        try:
            for shade in (16, 64, 128, 192):
                writer.write(np.full((48, 64, 3), shade, dtype=np.uint8))
        finally:
            writer.release()
        capture = cv2.VideoCapture(clip)
        try:
            assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 4
            assert abs(capture.get(cv2.CAP_PROP_FPS) - 5) < 0.01
        finally:
            capture.release()
        reader = decord.VideoReader(clip, num_threads=1)
        assert reader.get_batch([0, 3]).shape == (2, 48, 64, 3)
    print("Video-MME media probe passed (OpenCV metadata and Decord frames)")
