#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash run.sh [replay|full] [--only BUNDLE] [--out DIR] [--models DIR] [--threads N] [--verify]"
    echo "Bundles: fig14a, fig18ab, fig14b_17_table2"
}

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mode=replay
if (( $# )) && [[ "$1" != --* ]]; then
    mode="$1"
    shift
fi
case "$mode" in
    replay|full) ;;
    *) usage >&2; exit 2 ;;
esac

only=""
work=""
models="${MODEL_DIR:-$root/models}"
threads="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}"
verify=0
while (( $# )); do
    case "$1" in
        --only|--out|--models|--threads)
            if (( $# < 2 )) || [[ "$2" == --* ]]; then
                echo "$1 requires a value." >&2
                exit 2
            fi
            case "$1" in
                --only) only="$2" ;;
                --out) work="$(realpath -m -- "$2")" ;;
                --models) models="$2" ;;
                --threads) threads="$2" ;;
            esac
            shift 2
            ;;
        --verify) verify=1; shift ;;
        --help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done

packages=(fig14a fig18ab fig14b_17_table2)
if [[ -n "$only" ]]; then
    case "$only" in
        fig14a|fig18ab|fig14b_17_table2) packages=("$only") ;;
        *) echo "Unknown bundle: $only" >&2; exit 2 ;;
    esac
fi
if [[ ! "$threads" =~ ^[1-9][0-9]*$ ]]; then
    echo "Use a positive thread count." >&2
    exit 2
fi
if ! command -v "${CXX:-g++}" >/dev/null; then
    echo "Install GCC/G++ 11 or later with OpenMP, or set CXX." >&2
    exit 1
fi

models="$(realpath -m -- "$models")"
export OMP_NUM_THREADS="$threads"
export AE_ENV_DIR="$(realpath -m -- "${AE_ENV_DIR:-$root/.env}")"
export PYTHON_GPU="${PYTHON_GPU:-$AE_ENV_DIR/gpu/bin/python}"
if [[ -z "${PYTHON_CPU:-}" ]]; then
    if [[ -x "$AE_ENV_DIR/cpu/bin/python" || ! -x "$PYTHON_GPU" ]]; then
        PYTHON_CPU="$AE_ENV_DIR/cpu/bin/python"
    else
        PYTHON_CPU="$PYTHON_GPU"
    fi
fi
export PYTHON_CPU
export PYTHON_QWEN35="${PYTHON_QWEN35:-$AE_ENV_DIR/qwen35/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1

if [[ "$mode" == full ]]; then
    source "$root/gpu_env.sh"
    export LLAMA_MODEL="$(realpath -m -- "${LLAMA_MODEL:-$models/llama}")"
    export GLM_MODEL="$(realpath -m -- "${GLM_MODEL:-$models/glm}")"
    export QWEN_VL_MODEL="$(realpath -m -- "${QWEN_VL_MODEL:-$models/qwen-vl}")"
    export QWEN35_MODEL="$(realpath -m -- "${QWEN35_MODEL:-$models/qwen35}")"
    required=("$LLAMA_MODEL" "$GLM_MODEL")
    if [[ -z "$only" || "$only" == fig14a ]]; then required+=("$QWEN_VL_MODEL"); fi
    if [[ -z "$only" || "$only" == fig14b_17_table2 ]]; then
        required+=("$QWEN35_MODEL")
        if [[ ! -x "$PYTHON_QWEN35" ]]; then
            echo "Run bash setup.sh conda at the artifact root to install the Qwen3.5 runtime." >&2
            exit 1
        fi
    fi
    if [[ ! -x "$PYTHON_GPU" ]]; then
        echo "Run bash setup.sh conda at the artifact root." >&2
        exit 1
    fi
    for checkpoint in "${required[@]}"; do
        [[ -r "$checkpoint/config.json" ]] || { echo "Missing model checkpoint: $checkpoint" >&2; exit 1; }
    done
    "$PYTHON_GPU" -c 'import torch, flash_attn, custom_index_compiler; assert torch.cuda.is_available(), "A CUDA device is required"'
    if [[ -z "$only" || "$only" == fig14a ]]; then
        "$PYTHON_GPU" -c 'import torch, block_sparse_attn, custom_index_compiler_qwen3vl'
    fi

fi

bash "$root/setup.sh" cpu
for package in "${packages[@]}"; do
    (
        cd "$root/$package"
        export AE_PACKAGE="$PWD"
        if [[ -z "$work" ]]; then
            output="$PWD/results/$mode"
        elif [[ -n "$only" ]]; then
            output="$work"
        else
            output="$work/$package"
        fi
        if [[ "$output" == "$models" ]]; then
            echo "Use separate model and output directories." >&2
            exit 2
        fi
        mkdir -p "$output"
        printf '\nRunning %s\n' "$package"

        fetch_mode="$mode"
        if [[ "$verify" == 1 ]]; then fetch_mode=replay; fi
        "$PYTHON_CPU" "$root/fetch_inputs.py" --only "$package" --mode "$fetch_mode"
        if [[ "$verify" == 1 ]]; then sha256sum -c INPUTS.sha256; fi
        if [[ "$mode" == replay ]]; then
            "$PYTHON_CPU" software/replay.py "$output" 1
        else
            case "$package" in
                fig14a) last=15 ;;
                fig18ab) last=3 ;;
                fig14b_17_table2) last=4 ;;
            esac
            for (( task=0; task<=last; task++ )); do
                printf 'Software task %s/%s\n' "$task" "$last"
                bash jobs/worker.sh "$output" gpu "$task"
            done
            bash jobs/worker.sh "$output" cpu 0
        fi
        printf 'Results: %s\n' "$output"
    )
done
