# Figure 14(a): computation and off-chip traffic

See the [artifact setup guide](../README.md) for the shared environment and
checkpoint download commands. From this directory, run:

```bash
bash run.sh replay
```

For fresh export, this experiment needs the Llama, GLM and Qwen3-VL snapshots.
Use an 80 GiB GPU for the complete long-sequence run and allow about 110 GiB
of free space for snapshots, builds and new traces.

```bash
bash run.sh full --models /absolute/path/to/models
```

## Inputs and accounting

Llama and GLM use two bundled prompts, with 3,840 and 130,560 tokens.
Both GLM sequence lengths use `cfg/glm.json`, the 128K sparse configuration.
Qwen3-VL uses two bundled, preprocessed video inputs, with 41,686 and
123,920 tokens. XAttention uses threshold 0.90 for all three models.
Replay reads its packaged measurements and full records new measurements.
Fresh measurements use the Triton score kernels on NVIDIA GPUs with compute
capability 8.0 or newer. Each export records the selected score backend.
The bundled Llama and GLM measurements use Triton. The bundled Qwen3-VL
measurements use the padded PyTorch backend.

BF16 computation counts formal attention and sparse-prediction MACs,
excluding projection. SILENUS counts useful causal QK/PV pairs for formal
attention and uses the simulator's per-head Block and V/S prediction
counters. The MInference, XAttention and PRISM prediction estimates use
reference score-kernel shapes, including chunk padding in XAttention
and channel padding in PRISM. The XAttention estimate uses the recorded
backend. The causal Triton GEMM skips future score tiles. The padded
PyTorch GEMM evaluates every tile and materializes the softmax output.

Both run modes use the saved final performance results for SALO2-Static,
SALO2-Dynamic, SOFA and PADE. BF16 computation is normalized to MInference,
BF16 traffic to the saved SOFA traffic, and both INT8 metrics to the
saved PADE results. These saved rows and denominators are in
`inputs/reference_results.json`.

## Files and outputs

| File or directory | Purpose |
|---|---|
| `run.sh` | Run the experiment through the shared root launcher |
| `jobs/gpu.sh`, `jobs/worker.sh` | Dispatch software workloads and finish fresh exports |
| `software/export_native.py` | Export Llama and GLM SLNS traces from bundled prompts |
| `software/prepare_qwen.py`, `software/finalize_gpu.py` | Prepare video inputs and merge GPU measurements |
| `software/research/cfg/` | Configurations for the live software exporters |
| `software/research/` | Reused exporters and baseline implementations |
| `hardware/fig14a*.cpp`, `hardware/include/` | SLNS loader, accounting and model-specific hardware drivers |
| `inputs/text/`, `inputs/video/` | Prompt text, preprocessed tensors and token checksums |
| `inputs/archived/` | Trace binaries, compact summaries, hardware metadata and replay measurements |
| `inputs/reference_results.json` | Saved final baseline results and normalization denominators |
| `INPUTS.sha256`, `profiles/` | Input fingerprints and the checkpoint and environment reference records |
| `software/replay.py`, `prediction.py`, `plot.py`, `raster.py`, `fig14a.pdf` | Simulate, normalize and render the paper-format figure template |

Find `fig14a.pdf`, `fig14a.png` and `fig14a_results.csv` in
`results/replay/` or `results/full/`. The CSV includes raw compute and
traffic, normalized values, and the added prediction percentage points
relative to dense causal attention. XAttention rows also report the threshold
and score backend. The `source` column marks the saved comparator values as
`frozen_baseline_result`. The `simulated/` directory contains per-workload
hardware counters for the live series before normalization.
