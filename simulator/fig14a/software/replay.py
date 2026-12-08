"""Simulate the six Figure 14(a) workloads and render the paper layout."""
import csv
import os
import json
from pathlib import Path
import subprocess
import sys

from plot import FIG14_GROUPS, FIG14_METHODS, save_plot
from prediction import baseline_prediction

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "inputs/archived"

XT_THRESHOLD = 0.90
CASES = (
    ("llama", "4096", 3840, 1), ("llama", "131072", 130560, 2),
    ("glm", "4096", 3840, 1), ("glm", "131072", 130560, 2),
    ("qwen", "short", 41686, 3), ("qwen", "long", 123920, 4),
)


def read(path):
    return json.loads(path.read_text())


def json_write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def model_inputs(model, bucket, length, sample, job, archived):
    if model == "qwen":
        folder = (ARCHIVE if archived else job) / "qwen" / bucket
        meta = read(ROOT / "inputs/video" / bucket / "input.json")
        if (meta["sample_id"], meta["seq_len"]) != (sample, length):
            raise ValueError("Unexpected video input")
        data = read(folder / "baselines.json")
        if data["source"]["token_sha256"] != meta["token_sha256"]:
            raise ValueError("video token hash mismatch")
        return folder, data, meta["token_sha256"]
    folder = (ARCHIVE if archived else job) / model / bucket
    if model == "llama":
        base_path = ARCHIVE / "llama/baselines.json" if archived else folder / "baselines.json"
        data = read(base_path)
        data["buckets"] = {bucket: data["buckets"][bucket]}
    else:
        data = read(folder / "baselines.json")
    pinned = read(ROOT / "inputs/text" / model / f"{bucket}.json")
    if (pinned["sample_id"], pinned["seq_len"]) != (sample, length):
        raise ValueError("Invalid packaged RULER token manifest")
    identity = pinned["token_sha256"]
    if not archived:
        measured = data["buckets"][bucket]["sample_meta"]
        if (measured["sample_id"], measured["aligned_seq_len"], measured["token_sha256"]) != (sample, length, identity):
            raise ValueError("Baseline did not use the packaged input")
    return folder, data, identity


def apply_operating_point(base, model, bucket, length, sample, token_hash):
    if model == "qwen":
        measured = base["baseline_settings"]["XAttention"]["threshold"]
        if measured != XT_THRESHOLD:
            raise ValueError(f"Qwen3-VL XAttention threshold was {measured}, expected {XT_THRESHOLD}")
        bucket = "65536" if bucket == "short" else "131072"

    entry = base["buckets"][bucket]
    measurement = entry["xattention_measurement"]
    if (measurement["threshold"], measurement["sample_id"], measurement["seq_len"],
        measurement["token_sha256"]) != (XT_THRESHOLD, sample, length, token_hash):
        raise ValueError(f"XAttention counters do not match {model}/{bucket} or threshold {XT_THRESHOLD}")
    return measurement["backend"]


def replay(job, archived):
    hardware = ROOT / "hardware"
    for name in ("fig14a", "fig14a_qwen"):
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-fopenmp", "-I", str(hardware / "include"),
                        str(hardware / (name + ".cpp")), "-o", str(job / name)], check=True)
    data, mapping = [], {}
    references = read(ROOT / "inputs/reference_results.json")["rows"]
    frozen = {(row["group"], row["method"]): row for row in references}
    for (model, bucket, length, sample), group in zip(CASES, FIG14_GROUPS):
        target = job / "simulated" / model / bucket
        target.mkdir(parents=True, exist_ok=True)
        folder, base, token_hash = model_inputs(model, bucket, length, sample, job, archived)
        xattention_backend = apply_operating_point(base, model, bucket, length, sample, token_hash)
        print(f"{group}: XAttention {XT_THRESHOLD:.2f} ({xattention_backend}) counters from "
              f"{'bundled measurements' if archived else 'fresh software export'}", flush=True)
        json_write(target / "baselines.json", base)
        binary = "fig14a_qwen" if model == "qwen" else "fig14a"
        args = [str(job / binary), "--model", model if model != "qwen" else "qwen3vl",
                "--compact", str(folder / f"compact-{length}.txt"),
                "--bin", str(folder / f"trace-{length}.bin"),
                "--sparsity_json", str(target / "baselines.json"), "--out_dir", str(target)]
        subprocess.run(args, check=True)
        with (target / "fig14a_compute_memory_reduction.csv").open() as stream:
            measured = {row["method"]: row for row in csv.DictReader(stream)}
        fixed = {name: row for (workload, name), row in frozen.items() if workload == group}
        if measured.keys() & fixed.keys() or measured.keys() | fixed.keys() != set(FIG14_METHODS):
            raise ValueError(f"Missing measured methods: {group}")
        prediction_pct, prediction_gb = baseline_prediction(
            ROOT / "software/research", model, bucket, length, read(folder / "hw.json"), base,
            xattention_backend=xattention_backend,
        )
        prediction_pct["SILENUS"] = float(measured["SILENUS"]["silenus_prediction_pct"])
        compute_pct = {
            name: float(row["raw_compute_pct"]) + prediction_pct.get(name, 0.0)
            for name, row in measured.items()
        }
        for name in FIG14_METHODS:
            if name in fixed:
                reference = fixed[name]
                cb, hb = reference["normalized_compute"], reference["normalized_hbm"]
                compute, hbm = reference["compute_pct"], reference["hbm_gb"]
                precision, source = reference["precision"], "frozen_baseline_result"
                formal, prediction, pred_hbm = "", "", ""
            else:
                row = measured[name]
                pred_hbm = prediction_gb.get(name, "")
                compute = compute_pct[name]
                hbm = float(row["hbm_gb"]) + prediction_gb.get(name, 0.0)
                precision = row["precision"]
                formal, prediction = row["raw_compute_pct"], prediction_pct.get(name, 0.0)
                source = "archived_trace" if archived else "fresh_exports"
                denominator = compute_pct["MInference"] if precision == "BF16" else fixed["PADE-INT8"]["compute_pct"]
                cb = compute / denominator
                hb = hbm / fixed["SOFA" if precision == "BF16" else "PADE-INT8"]["hbm_gb"]
            mapping[group, name + "/compute"] = cb
            mapping[group, name + "/traffic"] = hb
            data.append(dict(group=group, sample_id=sample, seq_len=length, token_sha256=token_hash,
                             method=name, precision=precision, compute_pct=compute,
                             compute_pct_before_prediction_addition=formal, added_prediction_pct=prediction,
                             hbm_gb=hbm, estimated_baseline_prediction_gb=pred_hbm,
                             normalized_compute=cb, normalized_hbm=hb,
                             xattention_threshold=XT_THRESHOLD if name == "XAttention" else "",
                             xattention_backend=xattention_backend if name == "XAttention" else "",
                             source=source))
    with (job / "fig14a_results.csv").open("w", newline="") as stream:
        report = csv.DictWriter(stream, fieldnames=data[0].keys())
        report.writeheader()
        report.writerows(data)
    save_plot("fig14a", mapping, job)


if __name__ == "__main__":
    replay(Path(sys.argv[1]).resolve(), bool(int(sys.argv[2])))

