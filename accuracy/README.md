# SILENUS Accuracy Evaluation

> **Runtime Notice:** Full 128K accuracy benchmarks evaluate hundreds of long-context prompts and can take **several hours to over 14 hours per model-method pair** on an 80 GB GPU. Please check [Representative Runtimes](#5-representative-runtimes) before launching full suites. We recommend evaluating **Table II first**, and running **Table I** benchmarks as time permits (or with `--limit` for quick verification).

Run all commands below from the **artifact root directory** (the directory containing `accuracy/` and `simulator/`).

---

## 1. Environment Setup

Complete the shared Docker or Conda installation in the [root `README.md`](../README.md#2-shared-environment-setup) and verify it with `bash setup.sh check`. Use an **80 GB GPU** (e.g., A100/A800) for 128K evaluations.

---

## 2. Checkpoints and Datasets (Automatic Download & Sizes)

**No manual dataset or model download is required** (except Hugging Face authentication for gated Llama weights):

- **Model Checkpoints (Auto-downloaded on first run to `HF_HOME`):**
  - `meta-llama/Llama-3.1-8B-Instruct` (~16 GB) — *Gated model:* request access on Hugging Face, then run `hf auth login` (Docker) or `simulator/.env/gpu/bin/hf auth login` (Conda) before evaluating Llama.
  - `zai-org/glm-4-9b-chat-1m` (~19 GB)
  - `Qwen/Qwen3-VL-8B-Instruct` (~17 GB)
  - `Qwen/Qwen3.5-0.8B` (~1.6 GB, used in Table II)
  - *Offline/local override:* Pass `--model <MODEL> --checkpoint /path/to/local/weights`.

- **Datasets & Storage Requirements:**
  - **RULER (Table I & Table II):** Bundled under `accuracy/data/ruler/` (**no download needed**; verify integrity anytime via `(cd accuracy && sha256sum -c data/ruler.sha256)`).
  - **PG-19 (`emozilla/pg19-test`):** Auto-downloaded on first `ppl` run (~100 MB).
  - **LongBench v2 (`THUDM/LongBench-v2`):** Auto-downloaded on first `longbenchv2` run (~500 MB; or pass `--longbench-arrow /path/to/file.arrow`).
  - **Video-MME (`lmms-lab/Video-MME`):** Auto-downloaded and extracted on first `videomme` run. Because the 300 short and 300 long questions span all 20 source archives, a cold run downloads **~100 GB of ZIPs** (cached and reused across methods; or pass `--videomme-dir /path/to/Video-MME`).

---

## 3. Running the Benchmarks

### Step 1 (Recommended First): Table II Accuracy (128K RULER NIAH MultiKey-3)

Evaluates `dense`, `sparse`, and `hybrid` policies on 100 packaged 128K prompts per model (`max_new_tokens=128`):

```bash
# Run all three models (Llama, GLM, Qwen3.5) sequentially
bash accuracy/run.sh table2

# Run a single fast model (~32 min per policy on A800 for Qwen3.5)
bash accuracy/run.sh table2 --model qwen35

# Run a specific model and policy, or cap sample count with --limit for a quick test
bash accuracy/run.sh table2 --model llama --method hybrid
bash accuracy/run.sh table2 --model qwen35 --method sparse --limit 5
```

### Step 2 (If Time Permits): Table I Downstream Benchmarks

Running a benchmark without filters evaluates all covered models and methods sequentially:

```bash
bash accuracy/run.sh ruler
bash accuracy/run.sh longbenchv2
bash accuracy/run.sh ppl
bash accuracy/run.sh videomme
```

**Common filtering and customization examples:**

```bash
# Preview the execution plan and sample counts without using a GPU
bash accuracy/run.sh ruler --dry-run

# Filter by --model (llama, glm, qwen) and --method (silenus-bf16, silenus-int8, dense, minference, xattention, prism)
bash accuracy/run.sh ppl --model llama --method silenus-bf16
bash accuracy/run.sh longbenchv2 --model glm --method silenus-int8

# RULER: filter by context length (4096, 65536, 131072), subtask, and sample limit
bash accuracy/run.sh ruler --model llama --method silenus-bf16 --ruler-length 4096 --ruler-task niah_multikey_3
bash accuracy/run.sh ruler --model glm --method minference --ruler-length 65536 --limit 10

# Video-MME: select split (--duration short or long) and optional local dataset cache
bash accuracy/run.sh videomme --method silenus-int8 --duration short
bash accuracy/run.sh videomme --method xattention --duration short --limit 5 --videomme-dir /path/to/Video-MME
```

*(Note: Selecting `salo2-static`, `salo2-dynamic`, `sofa`, or `pade` writes their published Table I reference scores from `paper_results.json` into the summary table without requiring a GPU.)*

---

## 4. Viewing Results

Each invocation prints its timestamped output directory under `accuracy/results/<benchmark>-<timestamp>/` (override with `--output /path/to/dir`):

- **`summary.csv` (root of the output directory):** Aggregated cross-model, cross-method accuracy (%) or perplexity table. Live runs appear with status `complete`; archived hardware baselines appear as `paper_reference`.
- **`<model>/<method>/` subdirectories:** Contain `run.json` (exact run arguments), `summary.json` / `summary.csv`, and per-sample outputs (`predictions.jsonl`, `<subtask>.jsonl`, or `samples.jsonl`).

---

## 5. Representative Runtimes

Measured for single model-method runs with local checkpoints and cached datasets (excluding downloads):

| Workload | Scope | GPU | Wall Time |
|---|---|---|---:|
| Table II: Qwen3.5-0.8B Sparse | NIAH MultiKey-3, 128K, 100 prompts | A800 (80 GB) | 32 min |
| RULER: Llama SILENUS BF16 | Single subtask (NIAH MultiKey-3), 4K, 100 prompts | A800 (80 GB) | 25 min |
| RULER: Llama SILENUS BF16 | Single subtask (NIAH MultiKey-3), 128K, 100 prompts | A800 (80 GB) | 14 h 46 min |
| PG-19 PPL: Llama SILENUS BF16 | 20 chunks of 131,072 tokens | A40 (48 GB) | 2 h 24 min |
| PG-19 PPL: GLM SILENUS BF16 | 20 chunks of 131,072 tokens | A40 (48 GB) | 2 h 57 min |
| LongBench v2: Llama SILENUS BF16 | 503 examples (capped at 120K tokens) | A800 (80 GB) | 13 h 49 min |
| LongBench v2: GLM SILENUS BF16 | 503 examples (capped at 120K tokens) | A800 (80 GB) | 15 h 09 min |
| Video-MME: Qwen3-VL SILENUS INT8 | 300 short questions, 1 FPS | A800 (80 GB) | 46 min |
| Video-MME: Qwen3-VL SILENUS INT8 | 300 long questions, 1 FPS | A800 (80 GB) | 3 h 53 min |

---

## 6. Directory Layout

| Path | Purpose |
|---|---|
| `run.sh`, `run.py` | CLI launcher, task planner, worker dispatcher, and `summary.csv` aggregator. |
| `methods.py`, `cfg/` | Model patching logic, sparse head configurations, and INT8 calibration scales. |
| `llama_bf16.py`, `llama_int8.py`, `glm_bf16.py`, `glm_int8.py` | SILENUS BF16 and INT8 sparse prefill implementations for Llama and GLM. |
| `vs_score.py`, `lowbit_runtime_quant.py` | Stream-and-Correct / CRTF V/S scoring and runtime INT8 quantization helpers. |
| `baseline/` | Adapters for open-source baselines (MInference, XAttention, PRISM). |
| `paper_results.json` | Published Table I reference scores for non-redistributed baselines (SALO2, SOFA, PADE). |
| `table2.py` | Table II Dense/Sparse/Hybrid policies and Qwen3.5 evaluation runner. |
| `ruler_eval.py`, `data/ruler/` | RULER v1ns prompt loader, generation wrapper, and exact/partial match scorer. |
| `longbench.py`, `prompts/` | LongBench v2 zero-shot prompt formatting, middle-truncation, and choice scorer. |
| `ppl_eval.py` | PG-19 128K chunking and streaming next-token cross-entropy evaluator. |
| `videomme.py`, `video_data.py` | Video-MME async video decoding pipeline, HF archive cache, and Qwen3-VL runner. |