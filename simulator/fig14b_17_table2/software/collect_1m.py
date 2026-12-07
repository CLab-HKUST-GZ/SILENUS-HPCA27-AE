"""Collect estimated SILENUS prediction inputs from one long sample."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

import torch
from transformers import AutoTokenizer

ROOT = Path(__import__("os").environ["AE_VENDOR"])
sys.path.insert(0, str(ROOT))
import density_1m as density
from glm4_int8_local_attention_approx import patch_glm_int8_local_attention, set_density_observer


def require_head_coverage(records):
    expected = {(layer, head) for layer in range(40) for head in range(32)}
    found = [(row["layer_idx"], row["head_idx"]) for row in records]
    if len(found) != len(expected) or set(found) != expected:
        raise ValueError("Incomplete or duplicated GLM layer/head coverage")


def stats_line(payload, seq_len):
    summary = payload["summary"]
    pairs = [(summary[kind]["records"], summary[kind]["weighted_density"])
             for kind in ("block", "vertical_slash")]
    if sum(count for count, _ in pairs) != 1280 or any(
        count <= 0 or not math.isfinite(density) or not 0 < density <= 1
        for count, density in pairs
    ):
        raise ValueError("Invalid GLM 1M statistics summary")
    block, vs = pairs
    return f"{seq_len} {block[0]} {block[1]} {vs[0]} {vs[1]}\n"


def write_stats_text(path, text):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=path.name + ".", delete=False
    ) as stream:
        temp = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def reuse_completed_stats(path, stats_text, expected):
    if not path.exists():
        return False
    payload = json.loads(path.read_text())
    archived = payload["metadata"]
    if any(archived.get(key) != value for key, value in expected.items() if key != "completed_layers"):
        raise ValueError(f"Existing GLM 1M statistics use a different input or collection policy: {path}")
    require_head_coverage(payload["records"])
    expected_text = stats_line(payload, expected["seq_len"])
    if stats_text.is_file():
        if stats_text.read_text().split() != expected_text.split():
            raise ValueError(f"GLM 1M text statistics disagree with {path}")
    else:
        write_stats_text(stats_text, expected_text)
    print(f"Already exported {path.parent}", flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-id", type=int, required=True)
    parser.add_argument("--seq-len", type=int, default=1048576)
    parser.add_argument("--sample-stride", type=int, default=128)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.seq_len <= 0 or args.seq_len % 16 or args.sample_stride < 1:
        parser.error("Use a positive block16-aligned sequence length and positive stride")

    model_path = density.MODEL_PATH
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    sample = json.loads((Path(__import__("os").environ["AE_PACKAGE"]) / "inputs/text" / f"sample{args.sample_id}.json").read_text())
    tokens = tokenizer(sample["text"], return_tensors="pt", verbose=False).input_ids
    if tokens.shape[1] < args.seq_len:
        raise ValueError(f"Sample {args.sample_id} has only {tokens.shape[1]} tokens")
    ids = tokens[:, :args.seq_len].contiguous()
    reference = json.loads((Path(__import__("os").environ["AE_PACKAGE"]) / "inputs/text/glm" /
                            f"sample{args.sample_id}.json").read_text())
    if (reference["seq_len"], reference["token_sha256"]) != (
        args.seq_len, hashlib.sha256(ids.numpy().astype("<i8", copy=False).tobytes()).hexdigest(),
    ):
        raise ValueError("GLM estimation tokens differ from the packaged model input")
    config_path = density.CONFIG_PATH
    config_bytes = config_path.read_bytes()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    final_stats = args.out_dir / "prediction_stats.json"
    stats_text = args.out_dir / "prediction_stats.txt"
    metadata = {
        "model_type": "glm", "model_path": model_path, "sample_id": args.sample_id,
        "seq_len": args.seq_len, "doc_tokenized_length": tokens.shape[1],
        "token_sha256": hashlib.sha256(ids.numpy().astype("<i8", copy=False).tobytes()).hexdigest(),
        "config_path": str(config_path), "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "block_density_source": "stratified mean-QK sampling using the full causal log-length term",
        "vs_density_source": "config_vs_stats.sparsity",
        "approx_attention": {"precision": "INT8", "chunk_tokens": 1024, "sink_tokens": 128, "local_tokens": 512},
        "sample_stride_blocks": args.sample_stride, "sample_seed": 1234, "completed_layers": [],
    }
    if reuse_completed_stats(final_stats, stats_text, metadata):
        return
    print(json.dumps(metadata), flush=True)
    model, layers = density.load_glm_model(model_path)
    checkpoint = args.out_dir / "prediction_stats.partial.json"
    collector = density.GLMCollector(json.loads(config_bytes), args.sample_stride, 1234,
                                     checkpoint, metadata)
    scale = ROOT / "outputs/glm-int8.pt"
    model = patch_glm_int8_local_attention(model, fixed_scale_path=str(scale),
                                           observer=collector.observe, chunk_tokens=1024,
                                           sink_tokens=128, local_tokens=512)
    try:
        with torch.inference_mode():
            model.transformer(input_ids=ids.to(next(model.parameters()).device),
                              use_cache=False, return_dict=True)
    finally:
        set_density_observer(None)
    if len(layers) != 40:
        raise RuntimeError("Expected 40 GLM attention layers")
    require_head_coverage(collector.records)
    if config_path.read_bytes() != config_bytes:
        raise RuntimeError("GLM configuration changed during the run")
    text = stats_line(json.loads(checkpoint.read_text()), args.seq_len)
    checkpoint.replace(final_stats)
    write_stats_text(stats_text, text)


if __name__ == "__main__":
    main()

