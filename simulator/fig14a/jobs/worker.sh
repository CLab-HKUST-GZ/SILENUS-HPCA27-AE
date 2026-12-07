#!/usr/bin/env bash
set -euo pipefail
cd "${AE_PACKAGE:?Missing artifact root}"
export AE_PACKAGE="$PWD"
work="$1"; stage="$2"; shift 2
export AE_VENDOR="$PWD/software/research"
export AE_SIM="$AE_VENDOR/silenus_hw_sim"
export PYTHONDONTWRITEBYTECODE=1 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTORCH_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/silenus-ae-${SLURM_JOB_ID:-$$}"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$AE_VENDOR:$AE_SIM/scripts:$AE_VENDOR/x-attention:$AE_VENDOR/MInference:$AE_VENDOR/prism:$AE_VENDOR/prism/Block-Sparse-Attention:$PWD/software"
if [[ "$stage" == cpu ]]; then
    if [[ "$1" == 0 ]]; then "$PYTHON_GPU" software/finalize_gpu.py "$work"; fi
    exec "$PYTHON_CPU" software/replay.py "$work" "$1"
fi
exec bash jobs/gpu.sh "$work" "$@"

