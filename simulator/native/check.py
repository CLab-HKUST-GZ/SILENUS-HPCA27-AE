"""Check imports and ABI dependencies in an installed interpreter."""
import importlib
from importlib.metadata import version
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

mode = sys.argv[1]
if mode == "inference":
    assert torch.__version__.split("+")[0] == "2.9.1"
    assert torch.version.cuda == "12.8" and torch.compiled_with_cxx11_abi()
    modules = (
        "accelerate", "cv2", "datasets", "decord", "einops", "flash_attn",
        "google.protobuf", "huggingface_hub", "numpy", "pandas", "PIL", "pyarrow.parquet",
        "qwen_vl_utils", "av",
        "safetensors", "sentencepiece", "tiktoken", "tqdm", "triton",
        "torchvision", "transformers", "custom_index_compiler",
        "custom_index_compiler_qwen3vl", "silenus_minf", "block_sparse_attn",
    )
else:
    assert mode == "qwen35" and torch.__version__.split("+")[0] == "2.11.0"
    assert torch.version.cuda == "12.8"
    modules = ("accelerate", "numpy", "safetensors", "triton", "transformers.models.qwen3_5.modeling_qwen3_5")
for name in modules:
    importlib.import_module(name)
print(f"{mode}: imports passed with torch {torch.__version__} and transformers {version('transformers')}")


if mode == "inference":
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
