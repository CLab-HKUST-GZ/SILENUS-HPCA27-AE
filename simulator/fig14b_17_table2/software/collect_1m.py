"""Collect estimated SILENUS prediction inputs from one long sample."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

ROOT = Path(__import__("os").environ["AE_VENDOR"])
sys.path.insert(0, str(ROOT))
import density_1m as density
from glm4_int8_local_attention_approx import patch_glm_int8_local_attention, set_density_observer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-id", type=int, required=True)
    parser.add_argument("--seq-len", type=int, default=1048576)
    parser.add_argument("--sample-stride", type=int, default=128)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.seq_len <= 0 or args.seq_len % 16 or args.sample_stride < 1:
        parser.error("Use a positive block16-aligned sequence length and positive stride")

    model_path = density.MODEL_PATHS["glm"]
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
    config_path = density.CONFIG_PATHS["glm"]
    config_bytes = config_path.read_bytes()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    final_stats = args.out_dir / "prediction_stats.json"
    if final_stats.exists():
        raise FileExistsError(final_stats)
    metadata = {
        "model_type": "glm", "model_path": model_path, "sample_id": args.sample_id,
        "seq_len": args.seq_len, "doc_tokenized_length": tokens.shape[1],
        "token_sha256": hashlib.sha256(ids.numpy().astype("<i8", copy=False).tobytes()).hexdigest(),
        "config_path": str(config_path), "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "block_density_source": "stratified mean-QK sampling with the margin log capped at 8192 blocks",
        "vs_density_source": "config_vs_stats.sparsity",
        "approx_attention": {"precision": "INT8", "chunk_tokens": 1024, "sink_tokens": 128, "local_tokens": 512},
        "sample_stride_blocks": args.sample_stride, "sample_seed": 1234, "completed_layers": [],
    }
    print(json.dumps(metadata), flush=True)
    model, _, layers, _ = density.reference.load_model(SimpleNamespace(
        model_type="glm", model_path=model_path,
        attn_implementation="flash_attention_2", forward_mode="flash",
    ))
    checkpoint = args.out_dir / "prediction_stats.partial.json"
    collector = density.GLMCollector(json.loads(config_bytes), args.sample_stride, 1234, 8192,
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
    expected = {(layer, head) for layer in range(len(layers)) for head in range(32)}
    found = [(row["layer_idx"], row["head_idx"]) for row in collector.records]
    if len(layers) != 40 or len(found) != len(expected) or set(found) != expected:
        raise RuntimeError("Incomplete or duplicated GLM layer/head coverage")
    if config_path.read_bytes() != config_bytes:
        raise RuntimeError("GLM configuration changed during the run")
    checkpoint.replace(final_stats)
    summary = json.loads(final_stats.read_text())["summary"]
    with (args.out_dir / "prediction_stats.txt").open("w") as stream:
        print(args.seq_len, summary["block"]["records"], summary["block"]["weighted_density"],
              summary["vertical_slash"]["records"], summary["vertical_slash"]["weighted_density"],
              file=stream)


if __name__ == "__main__":
    main()

