#!/usr/bin/env bash
# Each exporter uses one GPU. Keep the first device in the caller's visibility mask.
ae_gpu_visibility="${CUDA_VISIBLE_DEVICES-0}"
export CUDA_VISIBLE_DEVICES="${ae_gpu_visibility%%,*}"
unset ae_gpu_visibility
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.cache/triton}"
