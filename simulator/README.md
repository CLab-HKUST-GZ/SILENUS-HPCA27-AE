# SILENUS Hardware Simulator Suite

The simulator suite reproduces the paper's hardware figures and Table II kernel speedups across three experiment bundles:

| Bundle | Generated Outputs |
|---|---|
| `fig14a` | **Figure 14(a)** (normalized computation and off-chip HBM traffic). |
| `fig14b_17_table2` | **Figures 14(b), 15, 16, 17** and **Table II** prefill kernel speedups (`table2_kernel_speedups.csv`). |
| `fig18ab` | **Figure 18(a,b)** (block-head and V/S-head execution redundancy). |

You can run the suite in **two modes** from the artifact root directory:
1. **`replay` mode (CPU-only, ~4 minutes):** Compiles the C++17 simulators, replays our pre-exported traces, and renders all figures and CSVs. **No GPU or model checkpoints required.**
2. **`full` mode (GPU + CPU):** Exports fresh hardware traces and baseline densities from the LLM/VLM checkpoints on an 80 GB GPU, then runs the C++ simulators and renders all figures.

---

## Mode 1: Quick Replay from Pre-exported Traces (CPU-Only)

### 1. Prerequisites & Trace Placement
Requires Linux x86-64 (or WSL 2) with Bash, `g++` 11+ (with OpenMP), Python 3.10+ (`python3-venv`), and ~16 GiB RAM. If not using the Docker/Conda environment, install basic build tools on Ubuntu/Debian via:

```bash
sudo apt-get update && sudo apt-get install -y build-essential python3 python3-venv ca-certificates
```

The launcher downloads missing simulator inputs from the [artifact-data-v1 release](https://github.com/CLab-HKUST-GZ/SILENUS-HPCA27-AE/releases/tag/artifact-data-v1) and restores them into the bundle directories with SHA-256 verification. Allow about 51 GiB for the restored inputs. If you already have a restored data tree, you can copy its input directories into place:

```bash
DATA=/path/to/silenus-artifact-data
for bundle in fig14a fig18ab fig14b_17_table2; do
  cp -a "$DATA/simulator/$bundle/inputs" "simulator/$bundle/"
done
```

### 2. Run Replay
From the artifact root:

```bash
# Verify SHA-256 checksums of all inputs, compile C++ simulators, and render all figures
bash simulator/run.sh replay --verify
```

*(Note: If the shared Conda/Docker environment is not present, `run.sh` automatically creates a lightweight CPU virtualenv at `simulator/.env/cpu` to install `pypdf` and `pypdfium2`.)*

Outputs (PDFs, PNGs, and CSVs) are written to `simulator/<bundle>/results/replay/`.

---

## Mode 2: Generate Fresh Traces and Run Simulator (GPU + CPU)

### 1. Environment & Disk Space
Follow the [Docker or Conda GPU setup in the root `README.md`](../README.md#2-shared-environment-setup) and run `bash setup.sh check`. Reserve one **80 GB GPU**, ~64 GiB host RAM, and ~150 GiB free disk space for model weights and fresh trace exports. The launcher restores the required bundled inputs, including the preprocessed video tensors.

### 2. Download Pinned Model Checkpoints (Required Before `full` Run)
Unlike `accuracy/`, the simulator's GPU export workers run strictly offline (`HF_HUB_OFFLINE=1`) and **do not auto-download models during execution**. Authenticate with Hugging Face for gated Llama access (`hf auth login` in Docker, or `simulator/.env/gpu/bin/hf auth login` in Conda), then download the pinned revisions from the artifact root:

```bash
HF=simulator/.env/gpu/bin/hf   # Inside Docker, use: HF=hf

"$HF" download meta-llama/Llama-3.1-8B-Instruct \
  --revision 0e9e39f249a16976918f6564b8830bc894c89659 \
  --local-dir simulator/models/llama --exclude 'original/*'

"$HF" download zai-org/glm-4-9b-chat-1m \
  --revision f8579ac096986e44ba24a5060d2fb79bedb56ef3 \
  --local-dir simulator/models/glm

"$HF" download Qwen/Qwen3-VL-8B-Instruct \
  --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
  --local-dir simulator/models/qwen-vl

"$HF" download Qwen/Qwen3.5-0.8B \
  --revision 2fc06364715b967f1860aea9cf38778875588b17 \
  --local-dir simulator/models/qwen35
```

*(If running only one bundle with `--only`, `qwen-vl` is only needed for `fig14a`, and `qwen35` is only needed for `fig14b_17_table2`.)*

### 3. Run Full Export and Simulation
From the artifact root:

```bash
# Run all three bundles end-to-end
bash simulator/run.sh full --models "$PWD/simulator/models"

# Or run a single bundle
bash simulator/run.sh full --only fig18ab --models "$PWD/simulator/models"
```

Fresh traces, CSVs, and rendered figures are written to `simulator/<bundle>/results/full/`.

Each exporter uses the first visible GPU. Set `CUDA_VISIBLE_DEVICES` to select
another device. GPU workers share the default `simulator/.cache/triton` cache
and use `TRITON_CACHE_DIR` when supplied by the caller.

---

## Representative Runtimes

### CPU Hardware Simulation & Plotting (Applies to `replay` and the final stage of `full`)

| Bundle | CPU Threads | Wall Time |
|---|---:|---:|
| `fig14a` | 4 | 1 min 17 s |
| `fig14b_17_table2` (Figs. 14b–17 & Table II) | 8 | 1 min 35 s |
| `fig18ab` | 12 | 1 min 11 s |

### GPU Software Trace Export (`full` mode only, excluding checkpoint downloads)

| Workload | Scope | Device | Elapsed Time |
|---|---|---|---:|
| `fig14a` (Llama 128K / GLM 128K) | SILENUS trace export (excludes baseline sweeps) | A800 (80 GB) | ~10 min / ~13 min |
| `fig14a` (All 16 tasks) | Llama/GLM 4K & 128K + Qwen3-VL short & long traces and software baselines | A800 (80 GB) | ~2.5–3.5 h serial |
| `fig18ab` (All 4 tasks) | Llama and GLM 128K full-layer mask exports | A40 (48 GB) | 24 min 30 s serial |
| `fig14b_17_table2` (All 5 tasks) | Llama/GLM 128K traces, GLM 1M sampled stats, and Qwen3.5 masks | A800 (80 GB) | ~1–1.5 h serial |

---

## Command-Line Options & Shared Files

### Options for `bash simulator/run.sh [replay|full]`

- `--only <BUNDLE>`: Run a single experiment group (`fig14a`, `fig18ab`, or `fig14b_17_table2`).
- `--verify`: Verify all input files against `INPUTS.sha256` before execution.
- `--threads <N>`: Set OpenMP CPU thread count (defaults to `OMP_NUM_THREADS`, `SLURM_CPUS_PER_TASK`, or `4`).
- `--models <DIR>`: Path to downloaded checkpoints directory for `full` mode (default: `simulator/models` or `$MODEL_DIR`).
- `--out <DIR>`: Custom output directory (default: `simulator/<bundle>/results/<mode>/`).

### Directory Overview

| Path | Purpose |
|---|---|
| `run.sh`, `setup.sh` | Top-level simulator launcher and environment/extension installer (`cpu`, `index`, `gpu`, `check`). |
| `requirements/` | Pinned pip dependencies for CPU plotting (`cpu.txt`), primary GPU export (`gpu.txt`), and Qwen3.5 (`qwen35.txt`). |
| `native/` | CUDA index compiler source (`index/convert_indexes.cu`), build script, and precompiled Docker binaries. |
| `fig14a/`, `fig14b_17_table2/`, `fig18ab/` | Self-contained experiment bundles (`hardware/` C++17 sources, `software/` exporters & PDF plotters, `inputs/`, and `README.md`). |
## Traffic and timing assumptions

V/S traffic counts the K-axis union of the vertical columns and geometric
slash footprints in each resident group of Q windows. Reuse is modeled within
a head. The BF16 and INT8 models keep three and two long-sequence windows,
respectively, with BF16 output accumulation and 32 KiB and 16 KiB prediction
workspaces. The latter split is a capacity-based assumption.

Trace export records the final masks. The C++ simulator uses the causal
all-candidate upper bound and 6-byte score/index records to model AMBS spills.
New exports zero-fill the reserved spill fields to preserve the trace ABI.
Replay still checks the binary and compact fields for agreement where supported,
including archived nonzero counters. The standalone Figure 17 model counts
materialized prediction intermediates and includes the expected CRTF fallback
transfers. Its baseline uses the matched Block output density. Figure 14(a)
estimates software predictor traffic from the explicit tensor shapes. These
are analytical traffic estimates before GPU caching and workspace effects.

The SHA-256 manifests pin the packaged input bytes. Source hashes embedded
in archived capture metadata record the versions used for those captures.
The full-export inputs and source checks pin the packaged sources separately.

The Block simulator uses the fixed half-array schedule in Sec. VI-D and
enables Tail-Q-Repl, a legacy analytical tail-balancing heuristic. Tail-Q-Repl
pairs simulated PE-group loads after fixed-half scheduling and charges Q load
and SFU merge slots. The heuristic does not construct the load-sorted group
assignment on the fixed half-array datapath. A 1-cycle bypass hop is an
architectural timing assumption. Figure 18(a) counts inactive
PE slots in issued Block spans at their full slot cost, and Naive Padding
counts the blocks executed by each issued tile.

Figure 17 reports an analytical standalone Top-p pipeline with separate
GEMM, causal masking, softmax and sorting stages. The model charges one
write and one read for each off-chip tensor, including the unmasked
FP32 score matrix. Both selectors use the same measured density for the
final index handoff. The available traces provide final masks and density
statistics.
