"""Replay the two packaged masks and report execution redundancy."""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from plot import save_plot

ROOT = Path(__file__).resolve().parents[1]
METHODS = (
    ("block", "Naive Padding", "naive_slots"), ("block", "ZCC", "zcc_slots"),
    ("block", "SPSA", None), ("block", "SILENUS Block", "silenus"),
    ("vs", "MInference Padding", "minference_pad"), ("vs", "SILENUS V/S", "silenus_vs_sched"),
)


def write(path, rows):
    with path.open("w", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=rows[0].keys())
        table.writeheader()
        table.writerows(rows)


def replay(out, archived):
    source = ROOT / "inputs/archived" if archived else out
    hardware = ROOT / "hardware"
    flags = [os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-fopenmp", "-I", str(hardware / "include")]
    subprocess.run([*flags, str(hardware / "replay.cpp"), "-o", str(out / "replay")], check=True)
    references = json.loads((ROOT / "inputs/reference_results.json").read_text())
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    total = max(1, int(os.getenv("OMP_NUM_THREADS", "4")) // 2)

    def layer_run(info):
        model, layer = info
        mask = source / model / f"layer_{layer:02}.mask"
        args = [str(mask), "131072", str(layer)]
        rows = list(csv.DictReader(subprocess.check_output([str(out / "replay"), *args], text=True, env=env).splitlines()))
        if len(rows) != 32 or {int(row["head"]) for row in rows} != set(range(32)):
            raise RuntimeError(f"Invalid layer mask: {mask}")
        for row in rows:
            row["silenus"] = row["bzr_slots"]
            row["model"] = model
        print(f"Replayed {model} layer {layer}", flush=True)
        return rows

    with ThreadPoolExecutor(max_workers=total) as pool:
        args = [(m, i) for m, n in (("llama", 32), ("glm", 40)) for i in range(n)]
        heads = [row for block in pool.map(layer_run, args) for row in block]
    write(out / "fig18ab_per_head.csv", heads)
    rows, mapping = [], {}
    for model, display in (("llama", "Llama"), ("glm", "GLM")):
        metadata = json.loads((ROOT / "inputs" / model / "input.json").read_text())
        token_hash = metadata["token_sha256"]
        for family, method, key in METHODS:
            if key is None:
                fixed = references[model]
                if fixed["token_sha256"] != token_hash:
                    raise ValueError(f"Frozen baseline input mismatch for {model}")
                useful, executed, result = fixed["useful"], fixed["executed"], fixed["redundancy"]
                provenance = "frozen_baseline_result"
            else:
                selected = [row for row in heads if row["model"] == model and row["family"] == family]
                useful = sum(int(row["useful"]) for row in selected)
                executed = sum(int(row[key]) for row in selected)
                if not executed >= useful > 0:
                    raise RuntimeError(f"Invalid execution counts for {model}/{method}")
                result = (executed - useful) / useful
                provenance = "archived_mask" if archived else "fresh_mask"
            mapping[display, method] = result
            rows.append(dict(model=display, family=family, method=method, sample_id=1, seq_len=131072,
                             token_sha256=token_hash, useful=useful, executed=executed,
                             redundancy=result,
                             source=provenance))
    write(out / "fig18ab_results.csv", rows)
    save_plot("fig18ab", mapping, out)


if __name__ == "__main__":
    replay(Path(sys.argv[1]).resolve(), bool(int(sys.argv[2])))

