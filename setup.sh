#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "$0")" && pwd)"
kind=${1:-conda}
case "$kind" in
    conda)
        command -v conda >/dev/null || { echo "Install Conda or Miniforge and put conda on PATH." >&2; exit 1; }
        export AE_ENV_DIR="$(realpath -m -- "${AE_ENV_DIR:-$root/simulator/.env}")"
        if [[ ! -x "$AE_ENV_DIR/gpu/bin/python" ]]; then
            conda create --yes --prefix "$AE_ENV_DIR/gpu" --override-channels \
                --channel conda-forge python=3.10 pip
        fi
        if [[ ! -x "$AE_ENV_DIR/qwen35/bin/python" ]]; then
            conda create --yes --prefix "$AE_ENV_DIR/qwen35" --override-channels \
                --channel conda-forge python=3.12 pip
        fi
        export PYTHON_CPU="$AE_ENV_DIR/gpu/bin/python"
        export PYTHON_GPU="$AE_ENV_DIR/gpu/bin/python"
        export PYTHON_QWEN35="$AE_ENV_DIR/qwen35/bin/python"
        exec bash "$root/simulator/setup.sh" gpu
        ;;
    check)
        bash "$root/simulator/setup.sh" check
        for benchmark in ruler longbenchv2 ppl videomme table2; do
            bash "$root/accuracy/run.sh" "$benchmark" --dry-run
        done
        exec bash "$root/simulator/run.sh" --help
        ;;
    *) echo "Usage: bash setup.sh [conda|check]" >&2; exit 2 ;;
esac

