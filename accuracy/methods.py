"""Select an archived operating point and load its model patch."""
import importlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT.parent / "simulator" / "fig14a" / "software" / "research"
CFG = ROOT / "cfg"
ORDER = (
    "silenus-bf16", "dense", "minference", "xattention", "prism",
    "salo2-static", "salo2-dynamic", "sofa", "pade", "silenus-int8",
)
MODELS = {
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "glm": "zai-org/glm-4-9b-chat-1m",
    "qwen": "Qwen/Qwen3-VL-8B-Instruct",
}
REVISIONS = {
    "llama": "0e9e39f249a16976918f6564b8830bc894c89659",
    "glm": "f8579ac096986e44ba24a5060d2fb79bedb56ef3",
    "qwen": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
}
PAPER_BASELINES = frozenset({"salo2-static", "salo2-dynamic", "sofa", "pade"})
LENGTHS = (4096, 65536, 131072)


def options(task, model, method, length=None, vs_score_mode="scheme_b"):
    """Return only the settings relevant to this checkpoint and method."""
    config = {"env": {}, "vs_score_mode": vs_score_mode}
    env = config["env"]
    if method.startswith("silenus-"):
        sparse = "glm-4k" if task == "ruler" and model == "glm" and length == 4096 else model
        heads = CFG / "video" / "long.json" if task == "videomme" else CFG / f"{sparse}.json"
        config["heads"] = str(heads)
        if method == "silenus-int8":
            config.update(
                lowbit_scheme="int8_fixed_ptq_per_head",
                lowbit_prob_scheme="int8_dynamic_per_head",
                fixed_scale_path=str(CFG / f"int8-{model}.pt"),
            )
    elif method == "minference":
        config["pattern"] = str(CFG / f"minf-{model}.json")
        env.update(
            MINFERENCE_ATTN_TYPE="minference",
            MINFERENCE_KV_TYPE="dense",
            MINFERENCE_STARTING_LAYER="-1",
            MINFERENCE_IS_SEARCH="0",
            MINFERENCE_MODEL_NAME="THUDM/glm-4-9b-chat-1m" if model == "glm" else MODELS[model],
            MINFERENCE_CONFIG_PATH=config["pattern"],
        )
    elif method == "xattention":
        env.update(
            XATTN_STRIDE="16", XATTN_THRESHOLD="0.9", XATTN_BLOCK_SIZE="128",
            XATTN_CHUNK_SIZE="2048", XATTN_STARTING_LAYER="0",
            XATTN_USE_TRITON="true", XATTN_KEEP_SINK="true", XATTN_KEEP_RECENT="true",
        )
    elif method == "prism":
        env.update(
            BLOCK_SIZE="128", LOW_FREQ_DIM="96", HIGH_FREQ_DIM="64",
            LOW_FREQ_THRESHOLD="0.95", HIGH_FREQ_THRESHOLD="0.95",
            LOW_FREQ_TEMP="1.0", HIGH_FREQ_TEMP="1.0",
            FORCE_SINK="true", FORCE_RECENT="true", CALIBRATE="true",
            USE_TRITON_SELECT="true", USE_TRITON_LOGITS="true",
        )
    return config


def setup_runtime(config):
    if not RESEARCH.is_dir():
        raise FileNotFoundError(f"Shared runtime is missing at {RESEARCH}. Keep accuracy and simulator together.")
    os.environ["AE_VENDOR"] = str(RESEARCH)
    for path in (RESEARCH, RESEARCH / "MInference", RESEARCH / "prism",
                 RESEARCH / "prism" / "Block-Sparse-Attention",
                 RESEARCH / "x-attention", ROOT / "baseline"):
        sys.path.insert(0, str(path))
    os.environ.update(config["env"])


def get_qwen_language_model(model):
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    return model.language_model


def patch_qwen(model, method, config):
    from video_input import patch_block16_dynamic, patch_language_mlp_chunk, patch_language_norm_chunk

    patch_language_mlp_chunk(model)
    patch_language_norm_chunk(model)
    if method == "dense":
        return
    if method == "silenus-bf16":
        module = patch_block16_dynamic(model)
    elif method == "silenus-int8":
        from video_lowbit import patch_block16_lowbit

        module = patch_block16_lowbit(model)
        module.configure_block16_lowbit_runtime(
            lowbit_scheme=config["lowbit_scheme"],
            lowbit_prob_scheme=config["lowbit_prob_scheme"],
            fixed_scale_path=config["fixed_scale_path"],
        )
    else:
        from qwen3vl_sparse_adapters import SparseMethodConfig, patch_qwen3vl_sparse

        patch_qwen3vl_sparse(model, SparseMethodConfig(
            method=method.replace("-", "_"),
            minference_config_path=config.get("pattern"),
            minference_dense_below=8192,
        ))
        return

    module.ATTENTION_FORWARD_CONFIG = {
        "starting_layer": 0, "is_search": False, "config_path": config["heads"],
        "vision_ranges": [], "text_ranges": [], "frame_ranges": [], "frame_size": 0,
    }


def patch_text(model, key, method, config, task):
    if method.startswith("silenus-"):
        precision = method.split("-")[1]
        module = importlib.import_module(f"{key}_{precision}")
        kwargs = {"starting_layer": 0, "vs_score_mode": config["vs_score_mode"]}
        if precision == "int8":
            kwargs.update({k: config[k] for k in ("lowbit_scheme", "lowbit_prob_scheme", "fixed_scale_path")})
        if key == "llama":
            patch = module.patch_llama_for_sparse_inference
        else:
            name = "patch_chatglm_for_sparse_block16_meanqk_dynamic"
            patch = getattr(module, name + ("_lowbit" if precision == "int8" else ""))
        patch(model, config["heads"], **kwargs)
    elif method == "prism":
        # Share the configured PRISM block size, frequency bands and top-p
        # thresholds. Each adapter handles its model's padding and cache
        # conventions. LongBench v2 and PPL also use chunked MLP execution;
        # the Llama PPL variant has a separate selector wrapper and fallback.
        if task == "ruler":
            if key == "llama":
                from prism_llama import _patch_llama_attention_with_prism as patch
            else:
                from prism_glm import _patch_chatglm_attention_with_prism as patch
            patch(model)
        elif key == "glm":
            from prism_glm_prefill import patch_chatglm_for_prism
            patch_chatglm_for_prism(model)
        elif task == "ppl":
            from prism_llama_ppl import patch_llama_model_with_prism
            patch_llama_model_with_prism(model, block_size=128, patch_mlp=True)
        else:
            from prism.prism import prism_attention_forward
            from prism.prism.utils.patch import apply_patch
            from run_dense_bf16_pg19_ppl import patch_chunked_mlp_only
            apply_patch(forward_fn=prism_attention_forward, model_id=MODELS["llama"])
            patch_chunked_mlp_only(model)
    elif method == "dense" and task != "ruler":
        if key == "glm":
            from glm_bf16 import patch_chatglm_mlp_for_chunked_forward
            patch_chatglm_mlp_for_chunked_forward(model)
        else:
            from run_dense_bf16_pg19_ppl import patch_chunked_mlp_only
            patch_chunked_mlp_only(model)


def load(key, path, method, config, task):
    setup_runtime(config)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU is visible. Run the command inside a GPU allocation.")
    kwargs = {
        "torch_dtype": torch.bfloat16, "device_map": "auto",
        "trust_remote_code": True, "attn_implementation": "flash_attention_2",
    }
    hub = {"revision": REVISIONS[key]} if path == MODELS[key] else {}
    kwargs.update(hub)
    if key == "qwen":
        from transformers import AutoModelForImageTextToText, AutoProcessor
        tokenizer = AutoProcessor.from_pretrained(path, trust_remote_code=True, **hub).tokenizer
        model = AutoModelForImageTextToText.from_pretrained(path, **kwargs)
        patch_qwen(model, method, config)
    else:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, **hub)
        if method == "minference":
            from minf import ChatGLMForCausalLMMInference, LlamaForCausalLMMInference
            cls = ChatGLMForCausalLMMInference if key == "glm" else LlamaForCausalLMMInference
        elif method == "xattention":
            from xattn_text import ChatGLMForCausalLMXAttention, LlamaForCausalLMXAttention
            cls = ChatGLMForCausalLMXAttention if key == "glm" else LlamaForCausalLMXAttention
        else:
            cls = AutoModelForCausalLM
        model = cls.from_pretrained(path, **kwargs)
        if method not in {"minference", "xattention"}:
            patch_text(model, key, method, config, task)

    if task == "ppl":
        model.config.use_cache = False
        if key == "qwen":
            get_qwen_language_model(model).config.use_cache = False
    elif task == "ruler":
        from ruler_eval import patch_chatglm_attention_cache_compat, patch_chatglm_generation_compat
        patch_chatglm_generation_compat(model)
        patch_chatglm_attention_cache_compat(model)
        for field in ("temperature", "top_p", "top_k", "min_p"):
            if getattr(model, "generation_config", None) is not None:
                setattr(model.generation_config, field, None)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
    model.eval()
    return model, tokenizer

