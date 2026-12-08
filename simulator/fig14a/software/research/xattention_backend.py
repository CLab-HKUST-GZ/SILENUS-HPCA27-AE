"""Select the XAttention score backend using the input tensor's CUDA device."""

from functools import cache

import torch


def xattention_backend(device, use_triton=True):
    if use_triton and device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return "triton"
    return "torch"


@cache
def xattention_gemm_stages(device):
    from triton.runtime import driver

    shared_limit = driver.active.utils.get_device_properties(device.index)["max_shared_mem"]
    # The aligned BF16 score GEMM can use 128 KiB with the default three stages.
    return 2 if shared_limit < 128 * 1024 else 3
