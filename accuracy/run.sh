#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")" && pwd)"
source "$root/../simulator/gpu_env.sh"
export PYTHONNOUSERSITE=1
env_root="${AE_ENV_DIR:-$root/../simulator/.env}"
gpu="${PYTHON_GPU:-$env_root/gpu/bin/python}"
if ! command -v "$gpu" >/dev/null; then
    export SILENUS_ACCURACY_MISSING_GPU=1
    gpu=python3
fi
exec "$gpu" -B "$root/run.py" "$@"

