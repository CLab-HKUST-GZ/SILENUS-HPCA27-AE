# Figures 14(b), 15, 16, 17 and Table II

See the [artifact setup guide](../README.md) for the shared environment and
checkpoint download commands. From this directory, run:

```bash
bash run.sh replay
```

Fresh export needs Llama, GLM and Qwen3.5-0.8B. The root GPU installer
includes the Qwen3.5-specific interpreter selected by the Table II capture.
Use an 80 GiB GPU for the complete run and allow about 95 GiB of free space
for snapshots, builds and exports.

```bash
bash run.sh full --models /absolute/path/to/models
```

## Inputs and conventions

Figures 14(b), 15 and 16 use Llama and the bundled text sample. The
64K input is a prefix of the 128K input. Figure 14(b) normalizes end-to-end
latency to SOFA at the same length. Figure 16 uses dense attention
throughput per unit area and per watt for both precisions. It normalizes
the BF16 results to SALO2 and the INT8 results to PADE, using the final
device totals from Table IV. Both run modes read the saved results for
SALO2-Static, SALO2-Dynamic, SOFA and PADE from
`inputs/reference_results.json`. SILENUS throughput and latency are
recomputed and normalized using the saved denominators.

Figure 17 uses Llama at 64K and 128K and GLM at 128K and 1M. The GLM
1M point estimates prediction traffic on the bundled 1,048,576-token
input. To bound the cost of the forward pass, the exporter uses INT8
local attention with 1,024-token query chunks, 128 sink tokens and a
512-token local window. It estimates the Block density by sampling one
query block per 128-block stratum and scoring it against causal keys.
The V/S density is supplied by the stored per-head sparsity
configuration. The C++ traffic model consumes the resulting counts and
densities. Each group is normalized to its own baseline.

For Table II, all three models use 131,072 tokens from the same bundled
text. The prefill kernel subtotal is formal attention cycles plus exposed
prediction cycles for every policy. Dense has zero exposed prediction
cycles and serves as the 1x reference. Sparse and Hybrid speedups divide
the Dense subtotal by their respective subtotals. PCIe synchronization
is excluded for Dense, Sparse and Hybrid.
Qwen3.5 covers its six full-attention layers. The RULER accuracy run's
decoding phase is outside the hardware speedup calculation.

## Files and outputs

| File or directory | Purpose |
|---|---|
| `run.sh` | Run the experiment through the shared root launcher |
| `jobs/gpu.sh`, `jobs/worker.sh` | Fixed workload dispatch and export merge |
| `software/export_native.py`, `collect_1m.py` | SLNS export and GLM long-context statistics |
| `software/qwen35/capture.py`, `software/research/` | Qwen3.5 full-attention capture and reusable baseline and sparse code |
| `hardware/architecture.cpp`, `table2_qwen35.cpp`, `test_sim.cpp` | Figure and table simulators and deterministic tests |
| `inputs/text/`, `inputs/config/` | Text, exact token prefixes and input metadata |
| `inputs/reference_results.json` | Saved final baseline results and normalization denominators |
| `inputs/archived/` | SLNS binaries, compact traces, Qwen3.5 masks and GLM 1M statistics |
| `INPUTS.sha256`, `profiles/` | Input checksums and checkpoint and environment reference files |
| `software/replay.py`, `plot.py`, `raster.py`, `fig*.pdf` | Normalize simulator output and render with the paper vector templates |

Find the four figure PDFs and PNGs, `architecture_results.csv`,
`raw_simulator_data.csv`, `table2_kernel_speedups.csv` and `unit_tests.log`
in `results/replay/` or `results/full/`. Table II also prints in the terminal.
The result CSV identifies the GLM 1M estimate and marks saved comparator
values as `frozen_baseline_result`. The raw simulator CSV contains live
hardware metrics. Each figure's plot CSV contains the plotted values.
