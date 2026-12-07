# Figure 18(a,b): execution redundancy

See the [artifact setup guide](../README.md) for the shared environment and
checkpoint download commands. From this directory, run:

```bash
bash run.sh replay
```

Fresh export needs Llama and GLM. The original layer shards ran on a 48 GiB
NVIDIA A40. Allow about 65 GiB for the model snapshots, masks and build files.

```bash
bash run.sh full --models /absolute/path/to/models
```

## Inputs, methods and files

Both models use a bundled 131,072-token prefix of the same text sample.
The hardware simulator replays each model's mask for Naive Padding, ZCC,
SILENUS Block, MInference Padding and SILENUS V/S. Redundancy is
`(executed - useful) / useful` after summing work across each head family.
Both run modes use the saved SPSA aggregate results for these inputs in
Figure 18(a). The result CSV marks the two SPSA rows as
`frozen_baseline_result`.

| File or directory | Purpose |
|---|---|
| `run.sh` | Run the experiment through the shared root launcher |
| `jobs/gpu.sh`, `jobs/worker.sh` | Capture and replay entry points for each layer range |
| `inputs/{llama,glm}/` | Token checksums and little-endian signed int64 token IDs |
| `inputs/archived/{llama,glm}/layer_*.mask` | Bundled per-layer block and V/S masks |
| `INPUTS.sha256`, `profiles/` | Input and checkpoint fingerprints |
| `software/capture.py`, `software/research/` | Export binary masks from model layers using the packaged sparse configuration |
| `inputs/reference_results.json` | Saved SPSA aggregate results for the bundled inputs |
| `hardware/replay.cpp`, `hardware/include/` | Hardware mask replay |
| `software/replay.py`, `plot.py`, `raster.py`, `fig18ab.pdf` | Aggregate results and render the paper-format figure |

Find `fig18ab.pdf`, `fig18ab.png`, `fig18ab_results.csv` and
`fig18ab_per_head.csv` in `results/replay/` or `results/full/`. The per-head
CSV provides useful and executed work for the methods simulated in that run.
