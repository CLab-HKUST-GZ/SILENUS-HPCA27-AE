"""Reproduce the Table II accuracy measurements on RULER NIAH MultiKey-3."""
import importlib.util
import json
import os
from pathlib import Path

from methods import MODELS, ROOT

MODEL_IDS = {key: MODELS[key] for key in ("llama", "glm")}
MODEL_IDS["qwen35"] = "Qwen/Qwen3.5-0.8B"
MODES = ("dense", "sparse", "hybrid")
LENGTH = 131072
TASK = "niah_multikey_3"
SAMPLES = 100
MAX_NEW_TOKENS = 128
QWEN35_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
LAYERS = {"llama": 32, "glm": 40}
QWEN35_FULL_LAYERS = [3, 7, 11, 15, 19, 23]
QWEN35_DENSE_LAYERS = [3, 23]
QWEN35_RESEARCH = ROOT.parent / "simulator/fig14b_17_table2/software/research"
QWEN35_CONFIGS = {
    "sparse": QWEN35_RESEARCH / "qwen35_sparse_attention_search/0p8b_debug_layers/sparse.json",
    "hybrid": QWEN35_RESEARCH / "qwen35_sparse_attention_search/0p8b_mix_first_last_dense/hybrid.json",
}


def install_hybrid_prefill(model, key):
    import torch.nn.functional as functional

    import llama_bf16 as core

    layers = model.model.layers if key == "llama" else model.transformer.encoder.layers
    if len(layers) != LAYERS[key]:
        raise ValueError(f"Table II expects {LAYERS[key]} layers for {key}, got {len(layers)}")
    dense_layers = [0, 1, 2, 3, 4, len(layers) - 1]
    original = core.batched_sparse_prefill

    def dispatch(q, k, v, layer_idx, layer_sparse_config, *args, **kwargs):
        if layer_idx not in dense_layers:
            return original(q, k, v, layer_idx, layer_sparse_config, *args, **kwargs)
        if key == "llama" and core.flash_attn_func is not None:
            return core.flash_attn_func(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=True
            ).transpose(1, 2).contiguous()
        return functional.scaled_dot_product_attention(q, k, v, is_causal=True).contiguous()

    core.batched_sparse_prefill = dispatch
    print(f"Table II dense prefill layers {dense_layers}", flush=True)
    return dense_layers


def load_qwen35(checkpoint, mode):
    import torch
    from transformers import AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Qwen3.5 Table II accuracy requires a visible CUDA GPU.")
    adapter_path = QWEN35_RESEARCH / "FlashPrefill/ruler/models/qwen35_sparse.py"
    spec = importlib.util.spec_from_file_location("table2_qwen35_adapter", adapter_path)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)

    hub = {"revision": QWEN35_REVISION} if checkpoint == MODEL_IDS["qwen35"] else {}
    dense_layers = {"dense": QWEN35_FULL_LAYERS, "sparse": [], "hybrid": QWEN35_DENSE_LAYERS}[mode]
    if mode == "dense":
        cls = adapter.Qwen35ForCausalLMDense
    else:
        config_path = QWEN35_CONFIGS[mode]
        selected = json.loads(config_path.read_text())
        config_dense = [
            layer for layer in QWEN35_FULL_LAYERS
            if selected[layer].get("attention_implementation") == "dense"
        ]
        if config_dense != dense_layers:
            raise ValueError(f"Unexpected dense full-attention layers in {config_path}")
        os.environ["SPARSE_CONFIG_PATH"] = str(config_path)
        cls = adapter.Qwen35ForCausalLMSparse
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True, **hub)
    model = cls.from_pretrained(
        checkpoint, trust_remote_code=True, device_map="auto",
        dtype=torch.bfloat16, attn_implementation="sdpa", **hub,
    )
    types = model.config.get_text_config().layer_types
    full_layers = [layer for layer, layer_type in enumerate(types) if layer_type == "full_attention"]
    if full_layers != QWEN35_FULL_LAYERS:
        raise ValueError(f"Unexpected Qwen3.5 full-attention layers {full_layers}")
    for field in ("temperature", "top_p", "top_k", "min_p"):
        if hasattr(model.generation_config, field):
            setattr(model.generation_config, field, None)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return model.eval(), tokenizer, dense_layers


def evaluate(job, out):
    import torch

    from methods import load, options
    from ruler_eval import evaluate_setup, generate_task

    key, mode = job["model"], job["method"]
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    if key == "qwen35":
        model, tokenizer, dense_layers = load_qwen35(job["checkpoint"], mode)
    else:
        method = "dense" if mode == "dense" else "silenus-bf16"
        configuration = options("ruler", key, method, LENGTH, "scheme_b")
        if mode == "hybrid":
            configuration["env"]["SPARSE_BS_LOWMEM_INDEX_GEN"] = "0"
        model, tokenizer = load(key, job["checkpoint"], method, configuration, "ruler")
        dense_layers = list(range(LAYERS[key])) if mode == "dense" else []
        if mode == "hybrid":
            dense_layers = install_hybrid_prefill(model, key)
    source = ROOT / "data/ruler" / key / str(LENGTH) / f"{TASK}.jsonl.gz"
    generate_task(
        model, tokenizer, source, out / f"{TASK}.jsonl",
        count=job["limit"], max_new_tokens=MAX_NEW_TOKENS,
        description=f"Table II {key}/{mode}",
    )
    accuracy = evaluate_setup(out, [TASK])
    (out / "summary.json").write_text(json.dumps({
        "model": key, "mode": mode, "length": LENGTH, "task": TASK,
        "samples": job["limit"], "accuracy": accuracy,
        "dense_attention_layers": dense_layers,
        "max_new_tokens": MAX_NEW_TOKENS,
    }, indent=2) + "\n")
    print(f"Table II {key}/{mode}: {accuracy:.2f}% ({job['limit']} samples)", flush=True)

