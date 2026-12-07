# Copyright (c) 2024 Microsoft
# Licensed under The MIT License [see LICENSE for details]

from .configs.model2path import get_support_models

# flake8: noqa
from .minference_configuration import MInferenceConfig
from .ops.block_sparse_flash_attention import block_sparse_attention
from .ops.pit_sparse_flash_attention_v2 import vertical_slash_sparse_attention
from .ops.streaming_kernel import streaming_forward
from .version import VERSION as __version__

try:
    from .models_patch import MInference
    from .patch import (
        minference_patch,
        minference_patch_kv_cache_cpu,
        minference_patch_with_kvcompress,
        patch_hf,
    )
except ModuleNotFoundError as exc:
    if exc.name != "tilelang":
        raise
    MInference = None
    minference_patch = None
    minference_patch_kv_cache_cpu = None
    minference_patch_with_kvcompress = None
    patch_hf = None

__all__ = [
    "MInference",
    "MInferenceConfig",
    "minference_patch",
    "minference_patch_kv_cache_cpu",
    "minference_patch_with_kvcompress",
    "patch_hf",
    "vertical_slash_sparse_attention",
    "block_sparse_attention",
    "streaming_forward",
    "get_support_models",
]
