#!/usr/bin/env python3
"""GLM-4-9B-Chat-1M Sparse Attention Inference + SILENUS Hardware Trace Exporter v4.

Standalone, non-intrusive adaptation of `sparse_glm.py`
located inside `silenus_hw_sim/software_trace_exporter/`. The original algorithm source file and
sparse configuration JSON outside `silenus_hw_sim/` are never modified.

Architecture & Trace Pipeline Overview:
  Step 1 : Split fused ChatGLM QKV projections (`query_key_value`) into 32 query heads and
           4 multi-query KV groups (`GQA = 8`, `head_dim = 128`), and apply ChatGLM RoPE.
  Step 2 : Expand the 4 KV groups across the 32 query heads for Triton sparse prefill execution,
           while preserving the true physical `num_kv_heads = 4` (`gqa_groups = 8`) in the
           `SilenusHWTraceExporter` metadata (`SLNS` ABI v3 `.bin` + `SILENUS_TRACE_V2` `.txt`).
  Step 3 : Dispatch all 40 ChatGLM transformer layers (`671` Block-Sparse + `609` Vertical-Slash
           = `1,280` heads) through `sparse_base.batched_sparse_prefill(...)` so that exact
           Q-axis 8-bit BZR masks, AMBS 32 KiB spill counts, and V/S indices are recorded.
  Step 4 : Chunk the `13,696`-dim SwiGLU MLP (`dense_h_to_4h` -> `dense_4h_to_h`) along the
           sequence dimension (`GLM_MLP_CHUNK_SIZE = 1024`) to bound peak activation memory
           during 128K prefill on a single 80 GB GPU.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Step 0: Dynamically load the sibling `hw_trace_v4` kernel & trace engine
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent
_LLAMA_HW_TRACE_V4 = _THIS_DIR / "trace_llama.py"


def _load_sparse_base():
    mod_name = "silenus_llama3_hw_trace_v4_base"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, _LLAMA_HW_TRACE_V4)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load base trace module from {_LLAMA_HW_TRACE_V4}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


sparse_base = _load_sparse_base()
SilenusHWTraceExporter = sparse_base.SilenusHWTraceExporter

GLM_MLP_CHUNK_SIZE = int(os.environ.get("GLM_MLP_CHUNK_SIZE", "1024"))
GLM_MLP_CHUNK_THRESHOLD = int(os.environ.get("GLM_MLP_CHUNK_THRESHOLD", "8192"))

SPARSE_CONFIG_LIST = None
SPARSE_STARTING_LAYER = 0
GLM_SPARSE_PREFILL_LOGGED = False
GLM_SPARSE_DENSE_LOGGED = False


def set_hw_trace_exporter(exporter: Optional[SilenusHWTraceExporter]) -> None:
    """Attach or detach an active `SilenusHWTraceExporter` instance on `sparse_base`."""
    sparse_base.HW_TRACE_EXPORTER = exporter


# ---------------------------------------------------------------------------
# Step 1: ChatGLM QKV Projection Split, RoPE, and GQA=8 KV Group Expansion
# ---------------------------------------------------------------------------
def _glm_apply_rotary_pos_emb(attention, states: torch.Tensor, rotary_pos_emb: torch.Tensor) -> torch.Tensor:
    apply_rotary_pos_emb = attention.__class__.forward.__globals__["apply_rotary_pos_emb"]
    return apply_rotary_pos_emb(states, rotary_pos_emb)


def _normalize_glm_kv_cache(kv_cache):
    if kv_cache is None:
        return None
    if torch.is_tensor(kv_cache):
        if kv_cache.ndim >= 2 and kv_cache.shape[0] == 1 and kv_cache.shape[1] == 2:
            kv_cache = kv_cache.squeeze(0)
        if kv_cache.ndim >= 1 and kv_cache.shape[0] == 2:
            return kv_cache[0], kv_cache[1]
        return None
    if isinstance(kv_cache, (list, tuple)):
        if len(kv_cache) == 2:
            cache_k, cache_v = kv_cache
            if cache_k is None or cache_v is None:
                return None
            return cache_k, cache_v
        if len(kv_cache) == 1:
            return _normalize_glm_kv_cache(kv_cache[0])
    return None


def _split_glm_qkv(attention, hidden_states: torch.Tensor):
    mixed_x_layer = attention.query_key_value(hidden_states)
    if attention.multi_query_attention:
        query_layer, key_layer, value_layer = mixed_x_layer.split(
            [
                attention.num_attention_heads_per_partition * attention.hidden_size_per_attention_head,
                attention.num_multi_query_groups_per_partition * attention.hidden_size_per_attention_head,
                attention.num_multi_query_groups_per_partition * attention.hidden_size_per_attention_head,
            ],
            dim=-1,
        )
        query_layer = query_layer.view(
            query_layer.size()[:-1]
            + (attention.num_attention_heads_per_partition, attention.hidden_size_per_attention_head)
        )
        key_layer = key_layer.view(
            key_layer.size()[:-1]
            + (attention.num_multi_query_groups_per_partition, attention.hidden_size_per_attention_head)
        )
        value_layer = key_or_val = value_layer.view(
            value_layer.size()[:-1]
            + (attention.num_multi_query_groups_per_partition, attention.hidden_size_per_attention_head)
        )
        _ = key_or_val
    else:
        new_tensor_shape = mixed_x_layer.size()[:-1] + (
            attention.num_attention_heads_per_partition,
            3 * attention.hidden_size_per_attention_head,
        )
        mixed_x_layer = mixed_x_layer.view(*new_tensor_shape)
        query_layer, key_layer, value_layer = torch.split(
            mixed_x_layer,
            attention.hidden_size_per_attention_head,
            dim=-1,
        )
    return [x.transpose(1, 2).contiguous() for x in (query_layer, key_layer, value_layer)]


def _expand_glm_multi_query_kv(attention, key_layer: torch.Tensor, value_layer: torch.Tensor):
    if not attention.multi_query_attention:
        return key_layer, value_layer
    group_size = attention.num_attention_heads_per_partition // attention.num_multi_query_groups_per_partition
    key_layer = key_layer.unsqueeze(2)
    key_layer = key_layer.expand(-1, -1, group_size, -1, -1)
    key_layer = key_layer.contiguous().view(
        key_layer.size()[:1] + (attention.num_attention_heads_per_partition,) + key_layer.size()[3:]
    )
    value_layer = value_layer.unsqueeze(2)
    value_layer = value_layer.expand(-1, -1, group_size, -1, -1)
    value_layer = value_layer.contiguous().view(
        value_layer.size()[:1] + (attention.num_attention_heads_per_partition,) + value_layer.size()[3:]
    )
    return key_layer, value_layer


def _dense_attention_fallback(
    query_layer: torch.Tensor,
    key_layer: torch.Tensor,
    value_layer: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    if attention_mask is None and query_layer.shape[2] == key_layer.shape[2]:
        return F.scaled_dot_product_attention(query_layer, key_layer, value_layer, is_causal=True)
    if attention_mask is not None:
        attention_mask = ~attention_mask
    return F.scaled_dot_product_attention(query_layer, key_layer, value_layer, attention_mask)


def _load_sparse_config(config_path: str):
    global SPARSE_CONFIG_LIST
    sparse_base.SPARSE_CONFIG_LIST = None
    SPARSE_CONFIG_LIST = sparse_base._load_sparse_config(config_path)
    return SPARSE_CONFIG_LIST


# ---------------------------------------------------------------------------
# Step 2: Patched ChatGLM SelfAttention Forward (Dispatches to Trace Exporter)
# ---------------------------------------------------------------------------
def _glm_sparse_attn_forward(self, hidden_states, attention_mask, rotary_pos_emb, kv_cache=None, use_cache=True):
    global GLM_SPARSE_PREFILL_LOGGED, GLM_SPARSE_DENSE_LOGGED

    query_layer, key_layer, value_layer = _split_glm_qkv(self, hidden_states)

    if rotary_pos_emb is not None:
        query_layer = _glm_apply_rotary_pos_emb(self, query_layer, rotary_pos_emb)
        key_layer = _glm_apply_rotary_pos_emb(self, key_layer, rotary_pos_emb)

    normalized_kv_cache = _normalize_glm_kv_cache(kv_cache)
    had_kv_cache = normalized_kv_cache is not None
    if normalized_kv_cache is not None:
        cache_k, cache_v = normalized_kv_cache
        key_layer = torch.cat((cache_k, key_layer), dim=2)
        value_layer = torch.cat((cache_v, value_layer), dim=2)
    if use_cache:
        if normalized_kv_cache is None:
            kv_cache = torch.cat(
                (key_layer.unsqueeze(0).unsqueeze(0), value_layer.unsqueeze(0).unsqueeze(0)),
                dim=1,
            )
        else:
            kv_cache = (key_layer, value_layer)
    else:
        kv_cache = None

    expanded_k, expanded_v = _expand_glm_multi_query_kv(self, key_layer, value_layer)

    layer_idx = int(getattr(self, "_glm_sparse_layer_idx", self.layer_number - 1))
    q_len = query_layer.shape[2]
    kv_len = expanded_k.shape[2]
    layer_sparse_config = None
    if (
        q_len > 1
        and not had_kv_cache
        and q_len == kv_len
        and attention_mask is None
        and layer_idx >= SPARSE_STARTING_LAYER
        and SPARSE_CONFIG_LIST is not None
        and layer_idx < len(SPARSE_CONFIG_LIST)
    ):
        layer_sparse_config = SPARSE_CONFIG_LIST[layer_idx]

    if layer_sparse_config is not None:
        if not GLM_SPARSE_PREFILL_LOGGED:
            print(
                f"[GLM-HW-Trace] running sparse prefill q_len={q_len} "
                f"starting_layer={SPARSE_STARTING_LAYER}",
                flush=True,
            )
            GLM_SPARSE_PREFILL_LOGGED = True
        attn_output = sparse_base.batched_sparse_prefill(
            query_layer,
            expanded_k,
            expanded_v,
            layer_idx,
            layer_sparse_config,
            block_size_M=32,
            block_size_N=32,
        )
        context_layer = attn_output.transpose(1, 2).contiguous()
    else:
        if not GLM_SPARSE_DENSE_LOGGED:
            print(
                f"[GLM-HW-Trace] dense fallback q_len={q_len} kv_len={kv_len} "
                f"attention_mask={attention_mask is not None}",
                flush=True,
            )
            GLM_SPARSE_DENSE_LOGGED = True
        context_layer = _dense_attention_fallback(query_layer, expanded_k, expanded_v, attention_mask)
        context_layer = context_layer.transpose(1, 2).contiguous()

    # Release large [1, 32, S, 128] expanded KV buffers prior to output projection & MLP
    del query_layer, key_layer, value_layer, expanded_k, expanded_v

    context_layer = context_layer.reshape(context_layer.size()[:-2] + (self.projection_size,))
    output = self.dense(context_layer)
    return output, kv_cache


# ---------------------------------------------------------------------------
# Step 3: Chunked ChatGLM MLP Forward (Bounds Peak Memory at 128K Tokens)
# ---------------------------------------------------------------------------
def _chunked_glm_mlp_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    seq_len = hidden_states.shape[1] if hidden_states.dim() >= 3 else 0
    if seq_len < GLM_MLP_CHUNK_THRESHOLD:
        intermediate_parallel = self.dense_h_to_4h(hidden_states)
        intermediate_parallel = self.activation_func(intermediate_parallel)
        return self.dense_4h_to_h(intermediate_parallel)

    outputs = []
    for start in range(0, seq_len, GLM_MLP_CHUNK_SIZE):
        end = min(start + GLM_MLP_CHUNK_SIZE, seq_len)
        chunk = hidden_states[:, start:end, :]
        intermediate_parallel = self.dense_h_to_4h(chunk)
        intermediate_parallel = self.activation_func(intermediate_parallel)
        outputs.append(self.dense_4h_to_h(intermediate_parallel))
    return torch.cat(outputs, dim=1)


def patch_chatglm_mlp_for_chunked_forward(model) -> int:
    patched = 0
    for _, module in model.named_modules():
        if module.__class__.__name__ == "MLP" and hasattr(module, "dense_h_to_4h") and hasattr(module, "dense_4h_to_h"):
            module.forward = types.MethodType(_chunked_glm_mlp_forward, module)
            patched += 1
    print(
        f"[GLM-HW-Trace] patched {patched} MLP layers "
        f"(chunk_size={GLM_MLP_CHUNK_SIZE}, threshold={GLM_MLP_CHUNK_THRESHOLD})",
        flush=True,
    )
    return patched


# ---------------------------------------------------------------------------
# Step 4: Model-Level Monkey-Patch Entrypoint for GLM-4-9B-Chat-1M
# ---------------------------------------------------------------------------
def patch_chatglm_for_sparse_block16_meanqk_dynamic(
    model,
    config_path: str,
    starting_layer: int = 0,
):
    global SPARSE_STARTING_LAYER, GLM_SPARSE_PREFILL_LOGGED, GLM_SPARSE_DENSE_LOGGED

    SPARSE_STARTING_LAYER = int(starting_layer)
    GLM_SPARSE_PREFILL_LOGGED = False
    GLM_SPARSE_DENSE_LOGGED = False
    _load_sparse_config(config_path)
    sparse_base.STARTING_LAYER = SPARSE_STARTING_LAYER
    sparse_base.BS_SPARSITY_STATS.clear()
    sparse_base.SPARSE_ATTENTION_LOGGED = False

    layers = getattr(getattr(getattr(model, "transformer", None), "encoder", None), "layers", None)
    if layers is None:
        raise RuntimeError("Expected a ChatGLM model with transformer.encoder.layers")

    attn_count = 0
    for layer_idx, layer in enumerate(layers):
        attention = getattr(layer, "self_attention", None)
        if attention is None:
            continue
        attention._glm_sparse_layer_idx = layer_idx
        attention.forward = types.MethodType(_glm_sparse_attn_forward, attention)
        attn_count += 1

    if attn_count == 0:
        raise RuntimeError("No ChatGLM self_attention modules were patched with sparse block16 attention")
    mlp_count = patch_chatglm_mlp_for_chunked_forward(model)
    print(
        f"[GLM-HW-Trace] patched {attn_count} attention layers and {mlp_count} MLP layers; "
        f"starting_layer={SPARSE_STARTING_LAYER} config_path={config_path}",
        flush=True,
    )
    return model


def print_bs_sparsity_summary(seq_len=None):
    return sparse_base.print_bs_sparsity_summary(seq_len=seq_len)
