"""Export the original SILENUS SLNS format using one pinned input."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from trace_io import load_module, verify_protected_files


def export():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("llama", "glm"))
    parser.add_argument("input", type=Path)
    parser.add_argument("length", type=int)
    parser.add_argument("bucket", type=int)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = json.loads(args.input.read_text(encoding="utf-8"))
    text = source.get("question") or source["text"]
    name = os.environ[args.model.upper() + "_MODEL"]
    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True, trust_remote_code=True)
    ids = tokenizer(text, return_tensors="pt", verbose=False).input_ids[:, :args.length].contiguous()
    token_sha = sha256(ids.numpy().astype("<i8", copy=False).tobytes()).hexdigest()
    if ids.shape[1] != args.length:
        raise ValueError("Pinned input did not yield the required prefix")
    verified = verify_protected_files()
    reference = json.loads((args.input.parent / args.model / args.input.name).read_text())
    if (reference["seq_len"], reference["token_sha256"]) != (args.length, token_sha):
        raise ValueError("Tokenization differs from the packaged model input")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "trace.json"
    log = dict(sample_id=source["sample_id"], seq_len=args.length, aligned_seq_len=args.length, token_sha256=token_sha,
               prompt_sha256=sha256(text.encode()).hexdigest())
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous["traces"][str(args.bucket)]["sample_meta"] == log:
            print(f"Already exported {args.output}", flush=True)
            return
        raise RuntimeError(f"Stale trace in {args.output}")
    root = Path(os.environ["AE_SIM"]) / "software_trace_exporter"
    module = load_module("ae_native_trace", root / f"trace_{args.model}.py")
    validator = load_module("ae_native_validate", root / "check_trace.py")
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16,
        local_files_only=True, device_map="auto", trust_remote_code=True, attn_implementation="flash_attention_2").eval()
    conservative = args.model == "llama"
    recorder = module.SilenusHWTraceExporter(
        out_dir=str(args.output), max_samples=1, export_group_coords=True,
        trace_abi_version=2 if conservative else 3,
        ambs_prelim_bound_mode="conservative_max" if conservative else "calibrated",
    )
    if args.model == "llama":
        module.patch_llama_for_sparse_inference(model, str(args.config), starting_layer=0)
        body = model.model
        dims = (32, 32, 8, 4096, 14336, 128)
        module.HW_TRACE_EXPORTER = recorder
    else:
        module.patch_chatglm_for_sparse_block16_meanqk_dynamic(model, str(args.config), starting_layer=0)
        body = model.transformer
        dims = (40, 32, 4, 4096, 13696, 128)
        module.set_hw_trace_exporter(recorder)
    recorder.configure_model(*dims, sparse_config_list=module.SPARSE_CONFIG_LIST, starting_layer=0)
    recorder.begin_seq_len(args.length)
    with torch.no_grad():
        body(input_ids=ids.to(next(model.parameters()).device), use_cache=False, return_dict=True)
    recorder.end_sample()
    recorder.close()
    validation = validator.validate(args.output, args.length)
    if verify_protected_files() != verified:
        raise ValueError("Protected file changed")
    manifest.write_text(json.dumps({"model": args.model, "traces": {str(args.bucket): {
        "sample_meta": log, "seq_len": args.length, "validation": validation}}}, indent=2))
    print(json.dumps(log), flush=True)


if __name__ == "__main__":
    export()

