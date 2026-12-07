"""Measure software selector density on the pinned Llama prompts."""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SPARSE_ATTN_ROOT = Path(__import__("os").environ["AE_VENDOR"])
PRISM_ROOT = SPARSE_ATTN_ROOT / "prism"
BLOCK_SPARSE_ROOT = PRISM_ROOT / "Block-Sparse-Attention"
for _p in (str(SPARSE_ATTN_ROOT), str(PRISM_ROOT), str(BLOCK_SPARSE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Enable sm_80 Triton fast-path in third-party XAttention on NVIDIA A800 GPUs
# (third-party xattention_fa.py checks `"100" in get_device_properties().name`,
# inadvertently disabling sm_80 Triton kernels on A800 silicon).
_ORIG_GET_DEV_PROPS = torch.cuda.get_device_properties


class _A800CompatProps:
    def __init__(self, orig):
        self._orig = orig
        self.name = f"{orig.name} (sm80-100-compat)" if ("A800" in orig.name and "100" not in orig.name) else orig.name

    def __getattr__(self, item):
        return getattr(self._orig, item)


def _compat_get_device_properties(device=None):
    orig = _ORIG_GET_DEV_PROPS(device if device is not None else torch.cuda.current_device())
    return _A800CompatProps(orig)


torch.cuda.get_device_properties = _compat_get_device_properties

import density_wiki as base_wiki
import density_ruler as base_ruler128k


SIM_ROOT = SPARSE_ATTN_ROOT / "silenus_hw_sim"
DEFAULT_MODEL = __import__("os").environ.get("LLAMA_MODEL", "models/llama")

RULER_BUCKETS = {
    4096: {
        "jsonl": Path(__import__("os").environ.get("AE_PACKAGE", ".")) / "inputs/text/4096.json",
        "aligned_seq_len": 3840,
        "xattn_thresh": 0.90,
    },
    65536: {
        "jsonl": Path(__import__("os").environ.get("AE_PACKAGE", ".")) / "inputs/text/65536.json",
        "aligned_seq_len": 65280,
        "xattn_thresh": 0.90,
    },
    131072: {
        "jsonl": Path(__import__("os").environ.get("AE_PACKAGE", ".")) / "inputs/text/131072.json",
        "aligned_seq_len": 130560,
        "xattn_thresh": 0.90,
    },
}


# Step 1: Load sample `row_index=0` (or the first sequence meeting the 128-token
# aligned length) from the bundled prompt file.
def load_1sample_ids(tokenizer, jsonl_path: Path, aligned_seq_len: int) -> tuple[torch.Tensor, dict]:
    best = None
    with jsonl_path.open("r", encoding="utf-8") as f:
        for row_idx, line in enumerate(f):
            row = json.loads(line)
            ids = tokenizer(row["question"], return_tensors="pt").input_ids
            tok_len = int(ids.shape[1])
            if tok_len >= aligned_seq_len:
                return ids[:, :aligned_seq_len].contiguous(), {
                    "row_index": row_idx,
                    "sample_id": row["sample_id"],
                    "tokenized_length": tok_len,
                    "aligned_seq_len": aligned_seq_len,
                }
            if best is None or tok_len > best[0]:
                best = (tok_len, row_idx, ids, row)
    assert best is not None
    tok_len, row_idx, ids, row = best
    usable = (tok_len // 128) * 128
    return ids[:, :usable].contiguous(), {
        "row_index": row_idx,
        "sample_id": row["sample_id"],
        "tokenized_length": tok_len,
        "aligned_seq_len": usable,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=DEFAULT_MODEL)
    parser.add_argument("--out-json", default=str(SIM_ROOT / "results" / "ruler_1sample_sparsity_summary.json"))
    parser.add_argument("--buckets", type=int, nargs="+", default=[4096, 131072],
                        choices=[4096, 65536, 131072])
    args = parser.parse_args()

    t_start = time.monotonic()
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sparse_cfg = json.loads(Path(base_wiki.SPARSE_CONFIGS["llama"]).read_text())
    minf_profiles = json.loads(Path(base_wiki.MINFERENCE_CONFIGS["llama"]).read_text())

    print(f"[1-Sample Sparsity] Loading {args.model_path} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )
    model.eval()
    layers = model.model.layers
    from run_dense_bf16_pg19_ppl import patch_chunked_mlp_only
    patch_chunked_mlp_only(model)
    first_device = next(model.parameters()).device

    report: dict[str, Any] = {
        "model": "Llama-3.1-8B-Instruct",
        "task": "Bundled prompt",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "buckets": {},
    }

    for bucket in args.buckets:
        bspec = RULER_BUCKETS[bucket]
        sample_ids, meta = load_1sample_ids(tokenizer, bspec["jsonl"], bspec["aligned_seq_len"])
        from hashlib import sha256

        sl = int(sample_ids.shape[1])
        meta["token_sha256"] = sha256(sample_ids.numpy().astype("<i8", copy=False).tobytes()).hexdigest()
        print(f"\n=== [Bucket {bucket} | aligned_seq_len={sl} | sample_id={meta['sample_id']}] ===", flush=True)

        # Build dummy args namespace for base_wiki.DensityCollector (prism, minference, xattention, ours)
        dc_args = argparse.Namespace(
            methods=["prism", "minference", "xattention", "ours"],
            head_chunk=1,
            xattention_threshold=bspec["xattn_thresh"],
            flexprefill_gamma=0.95,
            ours_vs_density_source="actual",
        )
        base_ruler128k.install_baseline_overrides(dc_args)
        collector = base_wiki.DensityCollector(dc_args, "llama", sparse_cfg, minf_profiles, len(layers) - 1)

        handles = [layer.self_attn.register_forward_pre_hook(collector.hook(i), with_kwargs=True)
                   for i, layer in enumerate(layers)]
        t_b = time.monotonic()
        try:
            with torch.inference_mode():
                model.model(sample_ids.to(first_device), use_cache=False)
        except base_wiki.sparse_ref.StopAfterDump:
            pass
        finally:
            for h in handles:
                h.remove()
        torch.cuda.synchronize()
        elapsed_b = time.monotonic() - t_b

        # Summarize collector methods (prism, minference, xattention, ours)
        col_sum = base_wiki.summarize(collector.records)
        bucket_entry = {
            "sample_meta": meta,
            "seq_len": sl,
            "elapsed_sec": elapsed_b,
            "densities_pct": {
                "SILENUS_attn_only": col_sum["ours"]["weighted_density"] * 100.0,
                "MInference_attn_only": col_sum["minference"]["weighted_density"] * 100.0,
                "XAttention_attn_only": col_sum["xattention"]["weighted_density"] * 100.0,
                "PRISM_attn_only": col_sum["prism"]["weighted_density"] * 100.0,
            },

            "xattention_measurement": {
                "threshold": bspec["xattn_thresh"], "sample_id": meta["sample_id"],
                "seq_len": sl, "token_sha256": meta["token_sha256"],
            },
        }
        report["buckets"][str(bucket)] = bucket_entry
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[Bucket {bucket} Summary] {json.dumps(bucket_entry['densities_pct'], indent=2)}", flush=True)

        del sample_ids
        gc.collect()
        torch.cuda.empty_cache()

    report["total_elapsed_sec"] = time.monotonic() - t_start
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[1-Sample Sparsity] ALL DONE! Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
