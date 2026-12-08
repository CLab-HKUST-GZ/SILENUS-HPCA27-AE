"""Select the XAttention score backend using the input tensor's CUDA device."""

import torch


def xattention_backend(device, use_triton=True):
    if use_triton and device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return "triton"
    return "torch"
