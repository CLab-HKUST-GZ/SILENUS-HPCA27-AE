"""Qwen3.5 mixed linear/full attention wrapper for RULER.

The Qwen3.5 linear-attention modules are left untouched.  Only full-attention
``Qwen3_5Attention`` modules are patched during prefill and use the selected
per-head block16 dynamic-margin triplets from ``SPARSE_CONFIG_PATH``.
"""
from __future__ import annotations

import json
import math
import os
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention,
    apply_rotary_pos_emb,
    repeat_kv,
)

try:
    import triton
    import triton.language as tl
except ImportError as exc:  # pragma: no cover - only reached in an unsupported env
    raise ImportError("Qwen3.5 sparse RULER requires Triton") from exc


BLOCK_SIZE = 16
FORCE_FIRST_BLOCKS = 1
FORCE_LAST_BLOCKS = 3
FORCE_LAST_ROWS = 1
_ORIGINAL_FORWARD = Qwen3_5Attention.forward


@triton.jit
def _block_sparse_kernel(
    Q, K, V, seqlens, sm_scale, row_counts, block_indices, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    Z, H, N_CTX, NUM_ROWS, MAX_BLOCKS,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr, dtype: tl.constexpr,
):
    row = tl.program_id(0)
    off_hz = tl.program_id(1)
    batch = off_hz // H
    head = off_hz % H
    seqlen = tl.load(seqlens + batch)
    if row * BLOCK_M >= seqlen:
        return

    offs_m = row * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)
    q_base = batch * stride_qz + head * stride_qh
    k_base = batch * stride_kz + head * stride_kh
    v_base = batch * stride_vz + head * stride_vh
    o_base = batch * stride_oz + head * stride_oh
    q_ptr = Q + q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    o_ptr = Out + o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok
    k_ptr = K + k_base + offs_d[None, :] * stride_kk
    v_ptr = V + v_base + offs_d[None, :] * stride_vk

    q_mask = offs_m[:, None] < seqlen
    q = tl.load(q_ptr, mask=q_mask, other=0.0)
    q = (q * (sm_scale * 1.44269504)).to(dtype)
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)
    count = tl.load(row_counts + off_hz * NUM_ROWS + row)
    indices = block_indices + (off_hz * NUM_ROWS + row) * MAX_BLOCKS

    block_i = 0
    while block_i < count:
        block_n = tl.load(indices + block_i)
        cols = block_n * BLOCK_N + offs_n
        n_mask = cols < seqlen
        k = tl.load(k_ptr + cols[:, None] * stride_kn, mask=n_mask[:, None], other=0.0)
        v = tl.load(v_ptr + cols[:, None] * stride_vn, mask=n_mask[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        causal = cols[None, :] <= offs_m[:, None]
        qk = tl.where(q_mask & n_mask[None, :] & causal, qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - m_safe)
        p = tl.math.exp2(qk - m_safe[:, None])
        acc *= alpha[:, None]
        acc += tl.dot(p.to(dtype), v, out_dtype=tl.float32)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new
        block_i += 1

    acc /= tl.where(l_i == 0.0, 1.0, l_i)[:, None]
    tl.store(o_ptr, acc.to(dtype), mask=q_mask)


def _run_block_sparse(q, k, v, triplets, block_size=BLOCK_SIZE):
    """Run block16 dynamic-margin attention on [B,H,N,D] tensors."""
    bsz, nheads, seq_len, dim = q.shape
    pad = (block_size - seq_len % block_size) % block_size
    q_pad = F.pad(q, (0, 0, 0, pad)) if pad else q
    k_pad = F.pad(k, (0, 0, 0, pad)) if pad else k
    v_pad = F.pad(v, (0, 0, 0, pad)) if pad else v
    num_blocks = q_pad.shape[2] // block_size
    q_blocks = q_pad.reshape(bsz, nheads, num_blocks, block_size, dim).float().mean(3)
    k_blocks = k_pad.reshape(bsz, nheads, num_blocks, block_size, dim).float().mean(3)
    row = torch.arange(num_blocks, device=q.device)
    col = row
    causal = row[:, None] >= col[None, :]
    valid_counts = (row + 1).view(1, num_blocks, 1).float()
    max_width = 1
    selected = []
    for head in range(nheads):
        scores = torch.matmul(q_blocks[:, head], k_blocks[:, head].transpose(-1, -2)) / math.sqrt(dim)
        scores = scores.masked_fill(~causal[None], float("-inf"))
        mean = scores.masked_fill(~causal[None], 0.0).sum(-1, keepdim=True) / valid_counts
        spread = (scores.amax(-1, keepdim=True) - mean).clamp_min(0.0)
        base, long, fat = (float(x) for x in triplets[head])
        margin = base + long * torch.log(valid_counts).clamp_min(0.0) + fat * spread
        keep = (scores.amax(-1, keepdim=True) - scores) <= margin
        keep[:, :, :FORCE_FIRST_BLOCKS] = True
        last_cols = col[None, :] >= torch.clamp(row[:, None] - (FORCE_LAST_BLOCKS - 1), min=0)
        keep |= last_cols[None] & causal[None]
        last_rows = row >= max(0, num_blocks - FORCE_LAST_ROWS)
        keep |= last_rows[None, :, None] & causal[None]
        keep &= causal[None]
        counts = keep.sum(-1).to(torch.int32)
        max_width = max(max_width, int(counts.max().item()))
        selected.append((keep, counts))
        del scores, mean, spread, margin

    block_index = torch.full(
        (bsz, nheads, num_blocks, max_width), -1, dtype=torch.int32, device=q.device
    )
    row_counts = torch.empty((bsz, nheads, num_blocks), dtype=torch.int32, device=q.device)
    cols = torch.arange(num_blocks, dtype=torch.int32, device=q.device).view(1, 1, num_blocks)
    for head, (keep, counts) in enumerate(selected):
        padded = torch.where(keep, cols, torch.full_like(cols, num_blocks))
        sorted_cols = padded.sort(-1).values[..., :max_width]
        block_index[:, head] = torch.where(sorted_cols == num_blocks, -1, sorted_cols).to(torch.int32)
        row_counts[:, head] = counts
        del keep, counts, padded, sorted_cols
    del selected, q_blocks, k_blocks

    seqlens = torch.full((bsz,), seq_len, dtype=torch.int32, device=q.device)
    out = torch.empty_like(q_pad)
    dtype = tl.bfloat16 if q.dtype == torch.bfloat16 else tl.float16
    grid = (num_blocks, bsz * nheads, 1)
    _block_sparse_kernel[grid](
        q_pad, k_pad, v_pad, seqlens, 1.0 / math.sqrt(dim), row_counts, block_index, out,
        q_pad.stride(0), q_pad.stride(1), q_pad.stride(2), q_pad.stride(3),
        k_pad.stride(0), k_pad.stride(1), k_pad.stride(2), k_pad.stride(3),
        v_pad.stride(0), v_pad.stride(1), v_pad.stride(2), v_pad.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        bsz, nheads, q_pad.shape[2], num_blocks, max_width,
        BLOCK_M=block_size, BLOCK_N=block_size, BLOCK_DMODEL=dim,
        dtype=dtype, num_warps=4, num_stages=2,
    )
    return out[:, :, :seq_len].contiguous()


def _run_mixed_attention(q, k, v, triplets, vs_heads, block_size=BLOCK_SIZE):
    """Run block16 attention for block heads and dense attention for VS heads.

    The search artifact stores the selected VS pattern and recall, but not the
    per-head vertical/slash index arrays.  Those heads therefore use their
    exact dense attention path; block heads still use the selected dynamic
    margin kernel independently.  This avoids falling back to dense for an
    entire 24-head layer when only one head is VS.
    """
    nheads = q.shape[1]
    vs = sorted(set(int(h) for h in vs_heads))
    block = [h for h in range(nheads) if h not in vs]
    # Advanced indexing can produce non-contiguous views.  The Triton kernel
    # expects compact [B,H,N,D] strides, especially when the model is split
    # across multiple GPUs, so materialize each head group explicitly.
    out = torch.empty_like(q).contiguous()
    if block:
        block_idx = torch.tensor(block, dtype=torch.long, device=q.device)
        block_q = torch.index_select(q, 1, block_idx).contiguous()
        block_k = torch.index_select(k, 1, block_idx).contiguous()
        block_v = torch.index_select(v, 1, block_idx).contiguous()
        block_triplets = [triplets[h] for h in block]
        if any(t is None for t in block_triplets):
            raise ValueError("block head is missing dynamic_margin_triplet")
        block_out = _run_block_sparse(block_q, block_k, block_v, block_triplets, block_size).contiguous()
        out.index_copy_(1, block_idx, block_out)
    if vs:
        vs_idx = torch.tensor(vs, dtype=torch.long, device=q.device)
        vs_out = F.scaled_dot_product_attention(
            torch.index_select(q, 1, vs_idx), torch.index_select(k, 1, vs_idx),
            torch.index_select(v, 1, vs_idx), is_causal=True,
            dropout_p=0.0, scale=1.0 / math.sqrt(q.shape[-1]),
        )
        out.index_copy_(1, vs_idx, vs_out.contiguous())
    return out


def _load_sparse_config():
    path = os.environ.get("SPARSE_CONFIG_PATH")
    if not path:
        raise ValueError("SPARSE_CONFIG_PATH must point to a Qwen3.5 sparse config")
    with Path(path).open("r", encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config, list):
        raise ValueError(f"Qwen3.5 sparse config must be a layer list: {path}")
    return config


def _qwen35_sparse_forward(self, hidden_states, position_embeddings, attention_mask=None,
                           past_key_values=None, **kwargs):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    query_states, gate = torch.chunk(
        self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
    )
    gate = gate.reshape(*input_shape, -1)
    query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    # Decode uses the upstream implementation and therefore keeps the normal KV-cache path.
    if query_states.shape[2] <= 1:
        return _ORIGINAL_FORWARD(
            self, hidden_states, position_embeddings, attention_mask,
            past_key_values=past_key_values, **kwargs
        )
    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)
    if query_states.shape[2] != key_states.shape[2]:
        dense = F.scaled_dot_product_attention(
            query_states, repeat_kv(key_states, self.num_key_value_groups),
            repeat_kv(value_states, self.num_key_value_groups),
            is_causal=False, dropout_p=0.0, scale=self.scaling,
        )
        attn_output = dense.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output * torch.sigmoid(gate)), None

    key_full = repeat_kv(key_states, self.num_key_value_groups)
    value_full = repeat_kv(value_states, self.num_key_value_groups)
    layer_config = getattr(self, "_qwen35_sparse_layer_config", {})
    triplets = []
    vs_heads = []
    for head in range(query_states.shape[1]):
        head_cfg = layer_config.get(str(head), {})
        stats = head_cfg.get("dynamic_margin_stats", {})
        triplet = stats.get("dynamic_margin_triplet")
        if head_cfg.get("pattern") == "vertical_and_slash":
            vs_heads.append(head)
            triplets.append(None)
        elif not triplet or len(triplet) != 3:
            triplets.append(None)
        else:
            triplets.append(tuple(float(x) for x in triplet))

    if not vs_heads and not any(t is None for t in triplets):
        attn_output = _run_block_sparse(query_states, key_full, value_full, triplets)
        attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
    elif vs_heads:
        mixed = _run_mixed_attention(query_states, key_full, value_full, triplets, vs_heads)
        attn_output = mixed.transpose(1, 2).reshape(*input_shape, -1).contiguous()
    else:
        dense = F.scaled_dot_product_attention(
            query_states, key_full, value_full, is_causal=True,
            dropout_p=0.0, scale=self.scaling,
        )
        attn_output = dense.transpose(1, 2).reshape(*input_shape, -1).contiguous()
    attn_output = attn_output * torch.sigmoid(gate)
    return self.o_proj(attn_output), None


def patch_qwen35_for_sparse(model, config_path=None):
    config = _load_sparse_config() if config_path is None else json.loads(Path(config_path).read_text())
    patched = 0
    full_layers = []
    dense_layers = []
    for module in model.modules():
        if module.__class__.__name__ != "Qwen3_5Attention":
            continue
        layer = int(module.layer_idx)
        layer_cfg = config[layer] if layer < len(config) else {}
        if layer_cfg.get("layer_type") != "full_attention":
            raise ValueError(f"Layer {layer} is Qwen3_5Attention but config marks it non-full")
        if layer_cfg.get("attention_implementation") == "dense":
            dense_layers.append(layer)
            continue
        module._qwen35_sparse_layer_config = layer_cfg
        module.forward = types.MethodType(_qwen35_sparse_forward, module)
        full_layers.append(layer)
        patched += 1
    print(
        f"[Qwen3.5 sparse] patched full-attention layers={sorted(full_layers)}; "
        f"native dense full-attention layers={sorted(dense_layers)}; "
        "linear-attention layers retain the original forward",
        flush=True,
    )
    return model


class Qwen35ForCausalLMSparse:
    """RULER model adapter for Qwen3.5 mixed linear/full attention."""

    @classmethod
    def from_pretrained(cls, model_name, **kwargs):
        kwargs.setdefault("attn_implementation", "sdpa")
        try:
            import accelerate  # noqa: F401
        except ImportError:
            kwargs.pop("device_map", None)
            model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
            if torch.cuda.is_available():
                model = model.to("cuda")
        else:
            model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        patch_qwen35_for_sparse(model)
        return model


class Qwen35ForCausalLMDense:
    """Unmodified Qwen3.5 loader for the matched dense RULER baseline."""

    @classmethod
    def from_pretrained(cls, model_name, **kwargs):
        kwargs.setdefault("attn_implementation", "sdpa")
        try:
            import accelerate  # noqa: F401
        except ImportError:
            kwargs.pop("device_map", None)
            model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
            if torch.cuda.is_available():
                model = model.to("cuda")
        else:
            model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        print("[Qwen3.5 dense] original attention implementation retained", flush=True)
        return model
