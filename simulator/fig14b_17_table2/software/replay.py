"""Run the packaged simulator fixtures and render figures 14(b), 15, 16 and 17."""
import csv
import os
import json
import math
from pathlib import Path
import subprocess
import sys

from plot import save_plot

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("Llama", "GLM", "Qwen3.5-0.8B")
def table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rows(binary, *args):
    return list(csv.DictReader(subprocess.check_output([str(binary), *map(str, args)], text=True).splitlines()))


def qwen_cycles(out, source):
    counts = {}
    for status in ("sparse", "hybrid"):
        meta = json.loads((source / status / "input.json").read_text())
        complete = json.loads((source / status / "complete.json").read_text())
        if (meta["sample"]["sample_id"], meta["sample"]["token_end"], complete["layers"]) != (
            1, 131072, meta["captured_layers"],
        ):
            raise ValueError("Invalid Qwen3.5 capture")
        counts[status] = meta
    if counts["sparse"]["sample"] != counts["hybrid"]["sample"]:
        raise ValueError("Qwen3.5 traces did not use one token sequence")
    result = []
    for mode in ("Dense", "Sparse", "Hybrid"):
        meta = counts.get(mode.lower())
        total = []
        for layer in [3, 7, 11, 15, 19, 23]:
            trace = source / mode.lower() / f"layer_{layer:02}.mask" if meta and layer in meta["captured_layers"] else "dense"
            heads = rows(out / "qwen35_hw", 131072, layer, trace)
            if [int(item["head"]) for item in heads] != list(range(8)):
                raise ValueError("Incomplete Qwen3.5 head replay")
            total.extend(heads)
        for series, key in (("formal", "formal_cycles"), ("prediction", "exposed_prediction_cycles")):
            result.append(dict(figure="table2", group="Qwen3.5-0.8B", series=f"{mode}/{series}",
                               raw_value=math.fsum(float(row[key]) for row in total)))
    return result


def replay(out, archived):
    hardware = ROOT / "hardware"
    flags = [os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-fopenmp", "-I", str(hardware / "include")]
    for source, binary in (("architecture.cpp", "architecture"), ("table2_qwen35.cpp", "qwen35_hw"),
                           ("test_sim.cpp", "unit_tests")):
        subprocess.run([*flags, str(hardware / source), "-o", str(out / binary)], check=True)
    with (out / "unit_tests.log").open("w") as log:
        subprocess.run([str(out / "unit_tests")], stdout=log, check=True)

    source = ROOT / "inputs/archived" if archived else out
    arch = out / "architecture"
    results = []
    for model in ("llama", "glm"):
        folder = source / (model + "128")
        args = [model, folder / "compact-131072.txt", folder / "trace-131072.bin"]
        results.extend(rows(arch, *args))
    results.extend(rows(arch, "glm1m", source / "glm1m/prediction_stats.txt"))
    results.extend(qwen_cycles(out, source / "qwen35"))
    table(out / "raw_simulator_data.csv", results)
    mapping = {}
    for row in results:
        k = row["figure"], row["group"], row["series"]
        if k in mapping:
            raise ValueError(f"Duplicate simulator point: {k}")
        mapping[k] = float(row["raw_value"])

    speedups = []
    print("Table II: prefill attention kernel cycles, excluding PCIe for every policy.")
    for model in LABELS:
        components = {
            mode: (mapping["table2", model, f"{mode}/formal"], mapping["table2", model, f"{mode}/prediction"])
            for mode in ("Dense", "Sparse", "Hybrid")
        }
        kernel_cycles = {mode: math.fsum(counts) for mode, counts in components.items()}
        dense_formal, dense_prediction = components["Dense"]
        dense = kernel_cycles["Dense"]
        print(f"{model:<14} {'Dense':<7} 1.0000x ({dense:.0f} kernel cycles)")
        for mode in ("Sparse", "Hybrid"):
            formal, prediction = components[mode]
            speedup = dense / kernel_cycles[mode]
            speedups.append(dict(
                model=model, mode=mode, sample_id=1, seq_len=131072, dense_cycles=dense,
                formal_cycles=formal, exposed_prediction_cycles=prediction, kernel_speedup=speedup,
                source="archived_trace" if archived else "fresh_exports",
                dense_formal_cycles=dense_formal, dense_exposed_prediction_cycles=dense_prediction,
                kernel_cycles=kernel_cycles[mode], pcie_sync_cycles_counted=0,
            ))
            print(f"{model:<14} {mode:<7} {speedup:.4f}x ({kernel_cycles[mode]:.0f} kernel cycles)")
    table(out / "table2_kernel_speedups.csv", speedups)
    reference = json.loads((ROOT / "inputs/reference_results.json").read_text())
    frozen = {(row["figure"], row["group"], row["series"]): float(row["raw_value"]) for row in reference["rows"]}
    anchors = reference["normalizers"]
    normalized = []
    for fig in ("fig14b", "fig15", "fig16", "fig17"):
        measured = {(group, series): v for (tag, group, series), v in mapping.items() if fig == tag}
        fixed = {(group, series): v for (tag, group, series), v in frozen.items() if fig == tag}
        if measured.keys() & fixed.keys():
            raise ValueError(f"Duplicate live and fixed point for {fig}")
        if fig == "fig14b":
            val = {(group, series): v / fixed[group, "SOFA"] for (group, series), v in (fixed | measured).items()}
        elif fig == "fig15":
            val = dict(fixed)
            for (group, series), value in measured.items():
                anchor = anchors["pade_sparse_cycles" if group.endswith("(INT8)") else "sofa_sparse_cycles"]
                val[group, series] = anchor / value if series == "sparse" else value
        elif fig == "fig16":
            val = dict(fixed)
            for (group, series), value in measured.items():
                precision = "int8" if group.endswith("(INT8)") else "bf16"
                val[group, series] = anchors[f"{precision}_{series}_scale"] / value
        else:
            val = {(group, series): v / measured[group, series.split("/")[0] + "/Baseline"]
                   for (group, series), v in measured.items()}
        for (group, series), value in val.items():
            provenance = ("frozen_baseline_result" if (group, series) in fixed
                          else "archived_trace" if archived else "fresh_exports")
            normalized.append(dict(figure=fig, group=group, series=series, normalized_result=value,
                estimated=fig == "fig17" and group == "GLM 1M", source=provenance))
        save_plot(fig, val, out)
    table(out / "architecture_results.csv", normalized)


if __name__ == "__main__":
    replay(Path(sys.argv[1]).resolve(), bool(int(sys.argv[2])))

