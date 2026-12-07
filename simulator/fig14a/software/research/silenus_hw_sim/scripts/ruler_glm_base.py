#!/usr/bin/env python3
"""Measure GLM Fig. 14(a) software baselines with the packaged prompt accuracy settings."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
PRISM = dict(LOW_FREQ_DIM="96", HIGH_FREQ_DIM="64", BLOCK_SIZE="128",
             LOW_FREQ_THRESHOLD="0.95", HIGH_FREQ_THRESHOLD="0.95", CALIBRATE="true",
             USE_TRITON_SELECT="true", USE_TRITON_LOGITS="true")
XATTN = dict(block_size=128, stride=16, norm=1, threshold=0.90, select_mode="inverse",
             use_triton=True, causal=True, chunk_size=2048, kdb=1, keep_sink=True, keep_recent=True)
MINFERENCE = ROOT / "MInference/minference/configs/glm-1m.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--bucket", type=int, choices=(4096, 131072), required=True)
    parser.add_argument("--minference-config", type=Path, default=MINFERENCE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    os.environ.update(PRISM)
    sys.path[:0] = [str(ROOT / "x-attention"), str(ROOT / "MInference")]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import density_wiki as base_wiki
    from block_glm import patch_chatglm_mlp_for_chunked_forward

    DEFAULT_GLM_MODEL = os.environ["GLM_MODEL"]
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Enable sm_80 Triton fast-path in third-party XAttention on NVIDIA A800 GPUs
    _ORIG_GET_DEV_PROPS = torch.cuda.get_device_properties


    class _A800CompatProps:
        def __init__(self, orig):
            self._orig = orig
            has_big_smem = getattr(orig, "max_shared_memory_per_multiprocessor", 0) >= 131072
            needs_tag = ("100" not in orig.name) and has_big_smem
            self.name = f"{orig.name} (sm80-100-compat)" if needs_tag else orig.name

        def __getattr__(self, item):
            return getattr(self._orig, item)


    if torch.cuda.is_available():
        torch.cuda.get_device_properties = lambda dev=None: _A800CompatProps(
            _ORIG_GET_DEV_PROPS(dev if dev is not None else torch.cuda.current_device())
        )
    from glm4_sim_samples import load_ruler_sample
    from xattn.src.Xattention import xattn_estimate

    entry = json.loads(args.manifest.read_text())[str(args.bucket)]
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_GLM_MODEL, local_files_only=True, trust_remote_code=True)
    ids, sample = load_ruler_sample(tokenizer, args.bucket, 0, entry["path"],
                                    exact_length=entry["seq_len"])
    if (sample["prompt_sha256"] != entry["text_sha256"] or
        sample["sample_id"] != entry["sample_id"] or
        sample["token_sha256"] != entry["token_sha256"]):
        raise ValueError("packaged prompt sample manifest mismatch")
    seq = ids.shape[-1]

    profile_bytes = args.minference_config.read_bytes()
    profiles = json.loads(profile_bytes)
    if len(profiles) != 40 or any(len(layer) != 32 for layer in profiles):
        raise ValueError("Expected a 40-layer, 32-head MInference profile")

    model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_GLM_MODEL, torch_dtype=torch.bfloat16, device_map="auto", local_files_only=True,
        trust_remote_code=True, attn_implementation="flash_attention_2",
    ).eval()
    patch_chatglm_mlp_for_chunked_forward(model)
    layers = model.transformer.encoder.layers
    sums = {}

    class Done(RuntimeError):
        pass

    def keep(name, active, count):
        tally = sums.setdefault(name, Counter())
        tally.update(active=int(active), heads=count, causal=count * base_wiki.causal_elements(seq))

    def hook(layer):
        def collect(module, positional, kwargs):
            with torch.no_grad():
                hidden = kwargs.get("hidden_states")
                if hidden is None:
                    hidden = positional[0]
                rotary = kwargs.get("rotary_pos_emb", positional[2] if len(positional) > 2 else None)
                q, k, _ = base_wiki.sparse_ref._glm_project_qkv(
                    module, hidden, rotary, kwargs.get("kv_cache"), kwargs.get("use_cache", False)
                )
                k = base_wiki.repeat_kv(k, q.shape[1])
                for name, records in (
                    ("PRISM", base_wiki.prism_records(q, k, layer)),
                    ("MInference", base_wiki.minference_records(q, k, layer, profiles, 1)),
                ):
                    keep(name, sum(r["active_compute_elements"] for r in records), len(records))
                _, mask = xattn_estimate(q, k, **XATTN)
                mask = mask[0, :, :seq // 128, :seq // 128].bool()
                counts = base_wiki.block_mask_elements(mask, 128, seq)
                keep("XAttention", counts.sum().item(), q.shape[1])
                del mask
                print(f"Measured GLM {seq} layer {layer + 1}/{len(layers)}", flush=True)
            if layer == len(layers) - 1:
                raise Done()
        return collect

    handles = [layer.self_attention.register_forward_pre_hook(hook(i), with_kwargs=True)
               for i, layer in enumerate(layers)]
    try:
        with torch.inference_mode():
            model.transformer(input_ids=ids.to(next(model.parameters()).device),
                              use_cache=False, return_dict=True)
    except Done:
        pass
    finally:
        for handle in handles:
            handle.remove()
    if set(sums) != {"MInference", "PRISM", "XAttention"} or any(v["heads"] != 1280 or not 0 < v["active"] <= v["causal"] for v in sums.values()):
        raise RuntimeError("Incomplete GLM Fig. 14(a) software baseline measurement")
    result = {
        "sample": sample, "counts": sums,
        "density_pct": {name: 100 * v["active"] / v["causal"] for name, v in sums.items()},
        "config": {"XAttention": XATTN, "PRISM": PRISM,
                   "MInference": {"path": str(args.minference_config.resolve()), "starting_layer": -1,
                                  "sha256": hashlib.sha256(profile_bytes).hexdigest(),
                                  "counting": "shared 64x64 mask reconstruction"}},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_name(f".{args.out.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(args.out)


if __name__ == "__main__":
    main()

