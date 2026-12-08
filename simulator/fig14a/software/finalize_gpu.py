"""Assemble fresh per-layer exports using the final accuracy configurations."""
import json
from pathlib import Path
import sys

from fig14a_qwen3vl.replay import combine_trace, layer_rows


def read(p):
    return json.loads(p.read_text())


def write(p, value):
    p.write_text(json.dumps(value, indent=2) + "\n")


def glm(folder, bucket):
    trace = read(folder / "trace.json")["traces"][str(bucket)]["sample_meta"]
    measured = read(folder / "accuracy_baselines.json")
    threshold = measured["config"]["XAttention"]["threshold"]
    if threshold != 0.90:
        raise ValueError(f"Unexpected GLM XAttention threshold {threshold}")
    pct = {}
    for key in ("token_sha256", "prompt_sha256", "sample_id"):
        if trace[key] != measured["sample"][key]:
            raise ValueError(f"Mismatched GLM {key}")
    for field, method in (("MInference_attn_only", "MInference"), ("PRISM_attn_only", "PRISM"),
                          ("XAttention_attn_only", "XAttention")):
        counts = measured["counts"][method]
        length = trace["aligned_seq_len"]
        if counts["heads"] != 1280 or counts["causal"] != 1280 * length * (length + 1) // 2:
            raise ValueError(f"Incomplete GLM {method} measurement")
        pct[field] = 100 * counts["active"] / counts["causal"]
    write(folder / "baselines.json", {"buckets": {str(bucket): {
        "seq_len": trace["aligned_seq_len"], "sample_meta": trace, "densities_pct": pct,
        "software_baseline_config": measured["config"],
        "xattention_measurement": {
            "threshold": threshold, "sample_id": trace["sample_id"],
            "seq_len": trace["aligned_seq_len"], "token_sha256": trace["token_sha256"],
            "backend": measured["xattention_backend"],
        },
    }}})


def qwen(folder):
    meta = read(folder / "input.json")
    length = meta["seq_len"]
    settings = read(folder / "baseline_settings.json")
    threshold = settings["XAttention"]["threshold"]
    backend = read(folder / "software/layer_00.json")["xattention_backend"]
    sw = layer_rows(folder, "software", meta, xattention_threshold=threshold, xattention_backend=backend)
    sparse = layer_rows(folder, "silenus", meta)
    dense = 36 * 32 * length * (length + 1) // 2
    if sum(row["block_heads"] + row["vs_heads"] for row in sparse) != 36 * 32:
        raise ValueError("Incomplete Qwen3-VL trace")
    active = {key: sum(item[key] for item in sw) for key in ("MInference", "XAttention", "PRISM")}
    active["SILENUS"] = sum(item["useful"] for item in sparse)
    if not all(0 < pairs <= dense for pairs in active.values()):
        raise ValueError("Invalid Qwen3-VL attention pair count")
    pct = {key: val * 100 / dense for key, val in active.items()}
    stats = {method + "_attn_only": pct[method] for method in ("SILENUS", "MInference", "XAttention", "PRISM")}
    write(folder / "baselines.json", {
        "buckets": {"65536" if length <= 70000 else "131072": {
            "seq_len": length, "densities_pct": stats,
            "xattention_measurement": {
                "threshold": threshold, "sample_id": meta["sample_id"],
                "seq_len": length, "token_sha256": meta["token_sha256"], "backend": backend,
            },
        }},
        "source": meta, "active_pairs": active, "causal_pairs": dense,
        "baseline_settings": settings,
    })
    combine_trace(folder, length)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for bucket in (4096, 131072):
        glm(root / "glm" / str(bucket), bucket)
    for duration in ("short", "long"):
        qwen(root / "qwen" / duration)

