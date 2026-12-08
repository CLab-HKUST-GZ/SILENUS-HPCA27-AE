#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
root="$PWD"
envs="$(realpath -m -- "${AE_ENV_DIR:-$root/.env}")"
export PYTHONNOUSERSITE=1
export MAX_JOBS="${MAX_JOBS:-4}"
kind=${1:-cpu}
gpu="${PYTHON_GPU:-$envs/gpu/bin/python}"
qwen="${PYTHON_QWEN35:-$envs/qwen35/bin/python}"
cpu="${PYTHON_CPU:-}"
if [[ -z "$cpu" ]]; then
    cpu="$envs/cpu/bin/python"
    if [[ ! -x "$cpu" && -x "$gpu" ]]; then cpu="$gpu"; fi
fi

ensure_python() {
    local interpreter="$1" default="$2" base="$3"
    if [[ -x "$interpreter" ]]; then return; fi
    if [[ "$interpreter" != "$default/bin/python" ]]; then
        echo "Python interpreter is not executable: $interpreter" >&2
        exit 1
    fi
    "$base" -m venv "$default"
}

cpu_ready() {
    "$cpu" - "$root/requirements/cpu.txt" 2>/dev/null <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys

import pypdf
import pypdfium2

for requirement in Path(sys.argv[1]).read_text().splitlines():
    name, expected = requirement.split("==", 1)
    if version(name) != expected:
        sys.exit(1)
PY
}

install_cpu() {
    ensure_python "$cpu" "$envs/cpu" "${PYTHON3:-python3}"
    if ! cpu_ready; then
        "$cpu" -m pip install -r "$root/requirements/cpu.txt"
        cpu_ready
    fi
}

need_nvcc() {
    if ! command -v nvcc >/dev/null; then
        echo "Install CUDA Toolkit 12.8 and put nvcc on PATH to build $1." >&2
        exit 1
    fi
}

build_index() (
    need_nvcc "SILENUS index extensions"
    build="$(mktemp -d "${TMPDIR:-/tmp}/silenus-index.XXXXXX")"
    trap 'rm -rf -- "$build"' EXIT
    cp "$root/native/index/"{convert_indexes.cu,setup.py} "$build/"
    cd "$build"
    export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0+PTX;8.6;8.9;9.0;10.0;12.0}"
    "$gpu" setup.py build_ext --build-lib "$build/lib"
    "$gpu" "$root/native/install.py" --index-dir "$build/lib"
)

install_index() {
    (cd "$root/native" && sha256sum -c minf.sha256)
    case "${AE_INDEX_MODE:-source}" in
        source)
            build_index
            ;;
        prebuilt)
            (cd "$root/native" && sha256sum -c index.sha256)
            "$gpu" "$root/native/install.py"
            ;;
        *)
            echo "AE_INDEX_MODE must be source or prebuilt." >&2
            return 2
            ;;
    esac
}

install_cached_wheel() {
    local stem="$1"
    local wheels=()
    if [[ -n "${AE_NATIVE_WHEELS:-}" ]]; then
        mapfile -t wheels < <(find "$AE_NATIVE_WHEELS" -maxdepth 1 -type f -name "$stem-*.whl")
    fi
    if (( ${#wheels[@]} == 0 )); then return 1; fi
    if (( ${#wheels[@]} != 1 )); then
        echo "Expected one pinned $stem wheel in $AE_NATIVE_WHEELS" >&2
        exit 1
    fi
    "$gpu" -m pip install --no-deps "${wheels[0]}" || exit 1
}

check_gpu_packages() {
    local report
    if report=$("$gpu" -m pip check 2>&1); then
        printf '%s\n' "$report"
    elif [[ "$report" == "decord 0.6.0 is not supported on this platform" ]]; then
        # The official wheel filename is py3-none, but WHEEL records cp36.
        # Both callers run the OpenCV and Decord decode probe before this check.
        echo "Dependency check passed with the legacy Decord wheel tag and a successful decode probe."
    else
        printf '%s\n' "$report" >&2
        return 1
    fi
}

install_gpu() {
    ensure_python "$gpu" "$envs/gpu" "${PYTHON310:-python3.10}"
    local PATH="${gpu%/*}:$PATH"
    export PATH
    if ! "$gpu" -c 'import torch, torchvision; assert torch.__version__.split("+")[0] == "2.9.1" and torch.version.cuda == "12.8" and torch.compiled_with_cxx11_abi() and torchvision.__version__.split("+")[0] == "0.24.1"' 2>/dev/null; then
        "$gpu" -m pip install --index-url https://download.pytorch.org/whl/cu128 \
            'torch==2.9.1+cu128' 'torchvision==0.24.1+cu128'
    fi
    "$gpu" -m pip install -r "$root/requirements/gpu.txt"
    if ! "$gpu" -c 'import torch, flash_attn; assert flash_attn.__version__ == "2.8.3"' 2>/dev/null &&
       ! install_cached_wheel flash_attn; then
        need_nvcc FlashAttention
        "$gpu" -m pip install --no-build-isolation flash-attn==2.8.3
    fi
    install_index

    if ! "$gpu" -c 'import torch; from block_sparse_attn import block_sparse_attn_func' 2>/dev/null &&
       ! install_cached_wheel block_sparse_attn; then
        need_nvcc Block-Sparse-Attention
        BLOCK_SPARSE_ATTN_FORCE_BUILD=TRUE \
        BLOCK_SPARSE_ATTN_CUDA_ARCHS="${BLOCK_SPARSE_ATTN_CUDA_ARCHS:-80;90;100;120}" \
            "$gpu" -m pip install --no-build-isolation --no-deps \
            'git+https://github.com/mit-han-lab/Block-Sparse-Attention.git@49d6c39e4dc0303442cda3bb758b3925d4399c49'
    fi
    # The bundled MInference converter covers Ampere and Ada. Build a native
    # converter for newer GPUs or when a source build is explicitly requested.
    if [[ "${AE_BUILD_MINFERENCE:-0}" == 1 ]] || "$gpu" -c \
        'import torch; needs_build = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9; raise SystemExit(0 if needs_build else 1)'; then
        if ! "$gpu" -c 'from importlib.metadata import distribution; distribution("minference")' 2>/dev/null &&
           ! install_cached_wheel minference; then
            need_nvcc MInference
            MINFERENCE_FORCE_BUILD=TRUE "$gpu" -m pip install --no-build-isolation --no-deps \
                'git+https://github.com/microsoft/MInference.git@a4eb395f949ea39e871f9bc586d683390692c6be'
        fi
    fi
    "$gpu" "$root/native/check.py" inference
    check_gpu_packages
}

install_qwen35() {
    ensure_python "$qwen" "$envs/qwen35" "${PYTHON312:-python3.12}"
    if ! "$qwen" -c 'import torch; assert torch.__version__.split("+")[0] == "2.11.0" and torch.version.cuda == "12.8"' 2>/dev/null; then
        "$qwen" -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.11.0+cu128'
    fi
    "$qwen" -m pip install -r "$root/requirements/qwen35.txt"
    "$qwen" "$root/native/check.py" qwen35
    "$qwen" -m pip check
}

case "$kind" in
    cpu) install_cpu ;;
    check)
        "$gpu" "$root/native/check.py" inference
        "$qwen" "$root/native/check.py" qwen35
        cpu_ready
        check_gpu_packages
        "$qwen" -m pip check
        ;;
    index)
        if [[ ! -x "$gpu" ]]; then
            echo "Set up the GPU environment before rebuilding the index extensions." >&2
            exit 1
        fi
        export PATH="${gpu%/*}:$PATH"
        install_index
        ;;
    inference) install_gpu ;;
    gpu)
        install_gpu
        install_cpu
        install_qwen35
        ;;
    *) echo "Usage: bash setup.sh [cpu|index|inference|gpu|check]" >&2; exit 2 ;;
esac

