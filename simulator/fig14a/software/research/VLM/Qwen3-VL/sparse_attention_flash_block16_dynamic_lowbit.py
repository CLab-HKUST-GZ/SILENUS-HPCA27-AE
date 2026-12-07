import json
import math
import os
import types
import traceback
import triton
import triton.language as tl


os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
import random
from transformers.video_utils import load_video
import inspect
from lowbit_runtime_quant import (
    configure_lowbit_runtime,
    fake_quant_qkv,
    get_lowbit_runtime_config,
    resolve_fixed_scale_path,
)
#from modeling_qwen3_vl import apply_rotary_pos_emb as qwen3vl_apply_rotary_pos_emb
try:
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        eager_attention_forward,
        ALL_ATTENTION_FUNCTIONS,
        repeat_kv,
    )
except ImportError:
    from modeling_qwen3_vl import eager_attention_forward, ALL_ATTENTION_FUNCTIONS, repeat_kv

try:
    from flash_attn import flash_attn_func
except ImportError:
    flash_attn_func = None
import custom_index_compiler_qwen3vl as custom_index_compiler


os.environ["FORCE_QWENVL_VIDEO_READER"] = "torchvision"

SEARCH_MASK = None
ATTENTION_FORWARD_CONFIG = None
LOWBIT_DECODE = False
BS_BLOCK_SIZE = 16
BS_FORCE_FIRST_COL_BLOCKS = 1
BS_FORCE_LAST_COL_BLOCKS = 3
BS_FORCE_LAST_ROWS = 1
DEFAULT_BLOCK16_DYNAMIC_CONFIG_PATH = (
    f"{__import__('os').environ['AE_VENDOR']}/"
    "cfg/"
    "qwen3vl_videomme_long_block16_meanq_meank_s3_bestcfg_mass_floor_0p92.json"
)


def _prob_quant_mode_from_runtime() -> int:
    scheme = get_lowbit_runtime_config().prob_scheme
    if scheme == "int8_fixed_ptq_per_head":
        return 1
    if scheme == "int8_dynamic_per_head":
        return 2
    return 0


def configure_block16_lowbit_runtime(
    *,
    lowbit_scheme: str = "int8_fixed_ptq_per_head",
    lowbit_prob_scheme: str = "int8_dynamic_per_head",
    fixed_scale_path: str | None = None,
) -> None:
    configure_lowbit_runtime(
        scheme=lowbit_scheme,
        prob_scheme=lowbit_prob_scheme,
        fixed_scale_path=resolve_fixed_scale_path(fixed_scale_path),
    )


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


@triton.jit
def _triton_round_nearest(x):
    return tl.where(x >= 0, tl.floor(x + 0.5), tl.ceil(x - 0.5))


def _repeat_kv_bhsd(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat KV heads for tensors laid out as [batch, heads, seq, dim]."""
    if n_rep == 1:
        return hidden_states
    batch, num_key_value_heads, seq_len, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch,
        num_key_value_heads,
        n_rep,
        seq_len,
        head_dim,
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, seq_len, head_dim)


def _remap_head_config(layer_sparse_config, original_head_ids):
    return {
        str(local_head): layer_sparse_config.get(str(original_head), layer_sparse_config.get(original_head, {}))
        for local_head, original_head in enumerate(original_head_ids)
    }



output_dir = f"{__import__('os').environ['AE_VENDOR']}/VLM/Qwen3-VL/cfg"
os.makedirs(output_dir, exist_ok=True)

qk_output_dir = os.path.join(output_dir, "qk")
os.makedirs(qk_output_dir, exist_ok=True)



def _load_mmminference_layer_config(attn_forward_config, layer_idx):
    #print(f"Loading MMM Inference config for layer {layer_idx}...")
    cached = attn_forward_config.get("_cached_mmminference_config", None)
    if cached is None:
        config_list = None
        if isinstance(attn_forward_config.get("best_pattern", None), list):
            config_list = attn_forward_config["best_pattern"]
        elif isinstance(attn_forward_config.get("config_list", None), list):
            config_list = attn_forward_config["config_list"]
        else:
            config_path = attn_forward_config.get("config_path", None)
            if config_path and os.path.isfile(config_path):
                with open(config_path, "r") as f:
                    try:
                        config_list = json.load(f)
                    except json.JSONDecodeError as e:
                        print(f"Warning: failed to parse {config_path} ({e}); sparse config disabled.")
                        config_list = []
        if not isinstance(config_list, list):
            config_list = []
        attn_forward_config["_cached_mmminference_config"] = config_list
        cached = config_list

    if layer_idx < 0 or layer_idx >= len(cached):
        return None
    layer_cfg = cached[layer_idx]
    return layer_cfg if isinstance(layer_cfg, dict) else None

def fast_sum_diagonal_matrix(mat: torch.Tensor) -> torch.Tensor:
    b, h, n, m = mat.shape
    if n == 0 or m == 0:
        return torch.zeros((b, h, m), device=mat.device, dtype=mat.dtype)

    mat_padded = F.pad(mat, (n - 1, 0)) 
    stride_b, stride_h, stride_n, stride_m = mat_padded.stride()
    mat_strided = mat_padded.as_strided(
        size=(b, h, m, n),
        stride=(stride_b, stride_h, stride_m, stride_n + stride_m)
    )
 
    return mat_strided.sum(dim=-1)

@triton.jit
def _triton_mixed_sparse_attn_fwd_kernel(
    Q, K, V, seqlens, sm_scale,
    block_count, block_offset, column_count, column_index,
    Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    Z, H, N_CTX,
    NUM_ROWS, NNZ_S, NNZ_V,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    dtype: tl.constexpr,
    PROB_QUANT_MODE: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)

    seqlen = tl.load(seqlens + off_hz // H)
    if start_m * BLOCK_M >= seqlen:
        return

    # initialize offsets
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)

    qo_offset = (off_hz // H) * stride_qz + (off_hz % H) * stride_qh
    kv_offset = (off_hz // H) * stride_kz + (off_hz % H) * stride_kh

    q_ptrs = Q + qo_offset + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    k_ptrs = K + kv_offset + offs_d[None, :] * stride_kk
    v_ptrs = V + kv_offset + offs_d[None, :] * stride_vk
    o_ptrs = Out + qo_offset + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok

    num_blks = tl.load(block_count + off_hz * NUM_ROWS + start_m)
    blks_ptr = block_offset + (off_hz * NUM_ROWS + start_m) * NNZ_S
    num_cols = tl.load(column_count + off_hz * NUM_ROWS + start_m)
    cols_ptr = column_index + (off_hz * NUM_ROWS + start_m) * NNZ_V

    # initialize pointer to m and l
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)
    # scale sm_scale by log_2(e) and use
    # 2^x instead of exp in the loop because CSE and LICM
    # don't work as expected with `exp` in the loop
    qk_scale = sm_scale * 1.44269504
    m_mask = offs_m[:, None] < seqlen
    # load q: it will stay in SRAM throughout
    q = tl.load(q_ptrs, mask=m_mask, other=0.0)
    q = (q * qk_scale).to(dtype)


    for block_index in range(num_blks):
        start_n = tl.load(blks_ptr + block_index)
        cols = start_n + offs_n
        n_mask = cols < seqlen
        # -- load k, v --
        k = tl.load(k_ptrs + cols[:, None] * stride_kn, mask=n_mask[:, None], other=0.0)
        v = tl.load(v_ptrs + cols[:, None] * stride_vn, mask=n_mask[:, None], other=0.0)
        
        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        causal_mask = cols[None, :] <= offs_m[:, None]
        qk = tl.where(m_mask & causal_mask, qk, float("-inf"))
        
        # -- compute scaling constant --
        m_i_new = tl.maximum(m_i, tl.max(qk, 1))
        m_i_new_safe = tl.where(m_i_new == float("-inf"), 0.0, m_i_new)
        
        alpha = tl.math.exp2(m_i - m_i_new_safe)
        p = tl.math.exp2(qk - m_i_new_safe[:, None])
        p = p.to(tl.float16).to(tl.float32)
        if PROB_QUANT_MODE == 1:
            p = tl.maximum(p, 0.0)
            p = _triton_round_nearest(p * 127.0) * 0.007874015748031496
        elif PROB_QUANT_MODE == 2:
            p = tl.maximum(p, 0.0)
            p_scale = tl.maximum(tl.max(p, 1) / 127.0, 1.0e-8)
            p = _triton_round_nearest(p / p_scale[:, None]) * p_scale[:, None]
        # -- scale and update acc --
        acc_scale = l_i * 0 + alpha 
        acc *= acc_scale[:, None]
        acc += tl.dot(p.to(dtype), v, out_dtype=tl.float32)
        # -- update m_i and l_i --
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_i_new

    for start_n in range(0, num_cols, BLOCK_N):
        n_mask = start_n + offs_n < num_cols
        cols = tl.load(cols_ptr + start_n + offs_n, mask=n_mask, other=0)
        # -- load k, v --
        k = tl.load(k_ptrs + cols[:, None] * stride_kn, mask=n_mask[:, None], other=0.0)
        v = tl.load(v_ptrs + cols[:, None] * stride_vn, mask=n_mask[:, None], other=0.0)
        
        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        qk = tl.where(m_mask & n_mask[None, :], qk, float("-inf"))
        
        # -- compute scaling constant --
        m_i_new = tl.maximum(m_i, tl.max(qk, 1))
        m_i_new_safe = tl.where(m_i_new == float("-inf"), 0.0, m_i_new)
        
        alpha = tl.math.exp2(m_i - m_i_new_safe)
        p = tl.math.exp2(qk - m_i_new_safe[:, None])
        p = p.to(tl.float16).to(tl.float32)
        if PROB_QUANT_MODE == 1:
            p = tl.maximum(p, 0.0)
            p = _triton_round_nearest(p * 127.0) * 0.007874015748031496
        elif PROB_QUANT_MODE == 2:
            p = tl.maximum(p, 0.0)
            p_scale = tl.maximum(tl.max(p, 1) / 127.0, 1.0e-8)
            p = _triton_round_nearest(p / p_scale[:, None]) * p_scale[:, None]
        # -- scale and update acc --
        acc_scale = l_i * 0 + alpha 
        acc *= acc_scale[:, None]
        acc += tl.dot(p.to(dtype), v, out_dtype=tl.float32)
        # -- update m_i and l_i --
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_i_new

    # write back O
    l_i_safe = tl.where(l_i == 0.0, 1.0, l_i)
    acc /= l_i_safe[:, None]

    # acc = tl.where(m_mask, acc / l_i[:, None], 0.0)
    tl.store(o_ptrs, acc.to(dtype), mask=m_mask)

def _triton_mixed_sparse_attention(
    q: torch.Tensor,          # [BATCH, N_HEADS, N_CTX, D_HEAD]
    k: torch.Tensor,          # [BATCH, N_HEADS, N_CTX, D_HEAD]
    v: torch.Tensor,          # [BATCH, N_HEADS, N_CTX, D_HEAD]
    seqlens: torch.Tensor,    # [BATCH, ]
    block_count: torch.Tensor,  # [BATCH, N_HEADS, cdiv(N_CTX, BLOCK_SIZE_M)]
    block_offset: torch.Tensor,  # [BATCH, N_HEADS, cdiv(N_CTX, BLOCK_SIZE_M), NNZ_S]
    column_count: torch.Tensor,  # [BATCH, N_HEADS, cdiv(N_CTX, BLOCK_SIZE_M)]
    column_index: torch.Tensor,  # [BATCH, N_HEADS, cdiv(N_CTX, BLOCK_SIZE_M), NNZ_V]
    sm_scale: float,
    block_size_M: int = 32,
    block_size_N: int = 32,
    prob_quant_mode: int = 0,
) -> torch.Tensor:
    # shape constraints
    Lq, Lk, Lv = q.shape[-1], k.shape[-1], v.shape[-1]
    assert Lq == Lk and Lk == Lv
    assert Lk in {16, 32, 64, 128}
    o = torch.zeros_like(q)
    grid = (triton.cdiv(q.shape[2], block_size_M), q.shape[0] * q.shape[1], 1)
    dtype = tl.bfloat16 if q.dtype == torch.bfloat16 else tl.float16
    _triton_mixed_sparse_attn_fwd_kernel[grid](
        q, k, v, seqlens, sm_scale,
        block_count, block_offset, column_count, column_index,
        o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        q.shape[0], q.shape[1], q.shape[2],
        block_count.shape[-1], block_offset.shape[-1], column_index.shape[-1],
        BLOCK_M=block_size_M, BLOCK_N=block_size_N,
        BLOCK_DMODEL=Lk,
        dtype=dtype,
        PROB_QUANT_MODE=prob_quant_mode,
        num_warps=4, num_stages=2,
    )

    return o


@triton.jit
def _triton_block_sparse_attn_fwd_kernel(
    Q, K, V, seqlens, sm_scale,
    block_index,
    Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    Z, H, N_CTX,
    NUM_ROWS, MAX_BLOCKS_PRE_ROW,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    dtype: tl.constexpr,
    PROB_QUANT_MODE: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)

    seqlen = tl.load(seqlens + off_hz // H)
    if start_m * BLOCK_M >= seqlen:
        return

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)

    qo_offset = (off_hz // H) * stride_qz + (off_hz % H) * stride_qh
    kv_offset = (off_hz // H) * stride_kz + (off_hz % H) * stride_kh

    q_ptrs = Q + qo_offset + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    
    k_ptrs = K + kv_offset + offs_d[None, :] * stride_kk
    v_ptrs = V + kv_offset + offs_d[None, :] * stride_vk
    o_ptrs = Out + qo_offset + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok

    blocks_ptr = block_index + (off_hz * NUM_ROWS + start_m) * MAX_BLOCKS_PRE_ROW

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)
    qk_scale = sm_scale * 1.44269504
    
    m_mask = offs_m[:, None] < seqlen
    q = tl.load(q_ptrs, mask=m_mask, other=0.0)
    q = (q * qk_scale).to(dtype)

    block_count = tl.minimum((start_m + 1) * BLOCK_M // BLOCK_N, MAX_BLOCKS_PRE_ROW)

    sparse_block_idx = 0
    while sparse_block_idx < block_count:
        real_block_idx = tl.load(blocks_ptr + sparse_block_idx)
        
        if real_block_idx >= 0:
            start_n = real_block_idx * BLOCK_N
            cols = start_n + offs_n
            
            n_mask = cols < seqlen
            
            k = tl.load(k_ptrs + cols[:, None] * stride_kn, mask=n_mask[:, None], other=0.0)
            v = tl.load(v_ptrs + cols[:, None] * stride_vn, mask=n_mask[:, None], other=0.0)
            
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
            causal_mask = cols[None, :] <= offs_m[:, None]
            
            qk = tl.where(m_mask & n_mask[None, :] & causal_mask, qk, float("-inf"))
            
            m_i_new = tl.maximum(m_i, tl.max(qk, 1))
            m_i_new_safe = tl.where(m_i_new == float("-inf"), 0.0, m_i_new)
            
            alpha = tl.math.exp2(m_i - m_i_new_safe)
            p = tl.math.exp2(qk - m_i_new_safe[:, None])
            p = p.to(tl.float16).to(tl.float32)
            if PROB_QUANT_MODE == 1:
                p = tl.maximum(p, 0.0)
                p = _triton_round_nearest(p * 127.0) * 0.007874015748031496
            elif PROB_QUANT_MODE == 2:
                p = tl.maximum(p, 0.0)
                p_scale = tl.maximum(tl.max(p, 1) / 127.0, 1.0e-8)
                p = _triton_round_nearest(p / p_scale[:, None]) * p_scale[:, None]
            
            acc_scale = l_i * 0 + alpha  
            acc *= acc_scale[:, None]
            
            acc += tl.dot(p.to(dtype), v, out_dtype=tl.float32)
            
            l_i = l_i * alpha + tl.sum(p, 1)
            m_i = m_i_new
            
            sparse_block_idx += 1
            
        else:
            sparse_block_idx = block_count

    l_i_safe = tl.where(l_i == 0.0, 1.0, l_i)
    acc /= l_i_safe[:, None]
    
    tl.store(o_ptrs, acc.to(dtype), mask=m_mask)

def _triton_block_sparse_attention(
    q,                 # [BATCH, N_HEADS, N_CTX, D_HEAD]
    k,                 # [BATCH, N_HEADS, N_CTX, D_HEAD]
    v,                 # [BATCH, N_HEADS, N_CTX, D_HEAD]
    seqlens,           # [BATCH, ]
    block_index,       # [BATCH, N_HEADS, cdiv(N_CTX, BLOCK_SIZE_M), MAX_BLOCKS_PRE_ROW]
    sm_scale,
    block_size_M=64,
    block_size_N=64,
    prob_quant_mode=0,
) -> torch.Tensor:
    # shape constraints
    Lq, Lk, Lv = q.shape[-1], k.shape[-1], v.shape[-1]
    assert Lq == Lk and Lk == Lv
    assert Lk in {16, 32, 64, 128}
    o = torch.zeros_like(q)
    grid = (triton.cdiv(q.shape[2], block_size_M), q.shape[0] * q.shape[1], 1)
    dtype = tl.bfloat16 if q.dtype == torch.bfloat16 else tl.float16
    _triton_block_sparse_attn_fwd_kernel[grid](
        q, k, v, seqlens, sm_scale,
        block_index,
        o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        q.shape[0], q.shape[1], q.shape[2],
        block_index.shape[-2], block_index.shape[-1],
        BLOCK_M=block_size_M, BLOCK_N=block_size_N,
        BLOCK_DMODEL=Lk,
        dtype=dtype,
        PROB_QUANT_MODE=prob_quant_mode,
        num_warps=4, num_stages=3,
    )

    return o




def batched_minference_prefill(q, k, v, layer_idx, layer_sparse_config, block_size_M=32, block_size_N=32, vision_ranges=None, text_ranges=None, frame_ranges=None, frame_size=None, ref_block_idx=5, original_head_ids=None, full_num_heads=None):
    """
    Launch all attention heads in a single batched kernel.
    """
    bsz, num_heads, seq_len, head_dim = q.shape
    device = q.device
    out = torch.zeros_like(q)
    if original_head_ids is None:
        original_head_ids = list(range(num_heads))
    if full_num_heads is None:
        full_num_heads = int(max(original_head_ids) + 1) if original_head_ids else int(q.shape[1])
    prob_quant_mode = _prob_quant_mode_from_runtime()

    # --- 1.
    vs_heads, bs_heads, legacy_bs_heads = [], [], []
    vs_v_sizes, vs_s_sizes = [], []
    vs_slash_block_modes, vs_stair_modes, vs_grid_vertical_modes = [], [], []
    vertical_modes, slash_modes = [], []
    bs_margin_triplets = []
    
    n_frames = max(0, len(frame_ranges) - 1) if frame_ranges else 0

    for head_id in range(num_heads):
        
        head_cfg = layer_sparse_config.get(str(head_id), layer_sparse_config.get(head_id, None))
        vertical_mode = int(head_cfg.get("vertical_mode", 0) or 0)
        slash_mode = int(head_cfg.get("slash_mode", 0) or 0)
        hline_mode = int(head_cfg.get("hline_mode", 0) or 0)
        slash_block_mode = int(head_cfg.get("slash_block_mode", 0) or 0)
        stair_mode = int(head_cfg.get("stair_mode", 0) or 0)
        grid_vertical_mode = int(head_cfg.get("grid_vertical_mode", 0) or 0)
        grid_hline_mode = int(head_cfg.get("grid_hline_mode", 0) or 0)
        grid_slash_mode = int(head_cfg.get("grid_slash_mode", 0) or 0)
        sparse_degree = float(head_cfg.get("sparse_degree", 0.3) or 0.3)
        vertical_padding = head_cfg.get("vertical_padding", None)
        slash_padding = head_cfg.get("slash_padding", None)

        if vertical_padding == "block":
            dynamic_margin_stats = head_cfg.get("dynamic_margin_stats", {})
            triplet = dynamic_margin_stats.get("dynamic_margin_triplet")
            if triplet is None or len(triplet) != 3:
                raise ValueError(
                    f"Missing dynamic_margin_stats.dynamic_margin_triplet for "
                    f"layer={layer_idx} head={head_id}: {triplet!r}"
                )
            bs_heads.append(head_id)
            bs_margin_triplets.append(tuple(float(x) for x in triplet))
        elif vertical_padding != "block_ref" and hline_mode != 1:
            vs_heads.append(head_id)
            vs_v_sizes.append(min(min(8192, seq_len), int(sparse_degree * 2 * seq_len)))
            vs_s_sizes.append(min(min(8192, seq_len), int(sparse_degree * 2 * seq_len)))
            vs_slash_block_modes.append(slash_block_mode)
            vs_stair_modes.append(stair_mode)
            vs_grid_vertical_modes.append(grid_vertical_mode)
            vertical_modes.append(vertical_mode)
            slash_modes.append(slash_mode)
        else:
            legacy_bs_heads.append(head_id)
        
        
        #print(f"Head {head_id}: vertical_mode={vertical_mode}, slash_mode={slash_mode}, hline_mode={hline_mode}, slash_block_mode={slash_block_mode}, stair_mode={stair_mode}, grid_vertical_mode={grid_vertical_mode}, grid_hline_mode={grid_hline_mode}, grid_slash_mode={grid_slash_mode}, sparse_degree={sparse_degree}, vertical_padding={vertical_padding}, slash_padding={slash_padding}")

    # --- 2.
    if len(vs_heads) > 0:
        q_vs = q[:, vs_heads, :, :].contiguous()
        k_vs = k[:, vs_heads, :, :].contiguous()
        v_vs = v[:, vs_heads, :, :].contiguous()
        H_vs = len(vs_heads)
        vs_head_t = torch.tensor([original_head_ids[h] for h in vs_heads], dtype=torch.long, device=device)
        q_vs_low, _ = fake_quant_qkv(
            q_vs,
            tensor_name="q",
            layer_idx=layer_idx,
            head_indices=vs_head_t,
            full_num_heads=full_num_heads,
            out_dtype=q_vs.dtype,
        )
        k_vs_low, _ = fake_quant_qkv(
            k_vs,
            tensor_name="k",
            layer_idx=layer_idx,
            head_indices=vs_head_t,
            full_num_heads=full_num_heads,
            out_dtype=k_vs.dtype,
        )
        v_vs_low, _ = fake_quant_qkv(
            v_vs,
            tensor_name="v",
            layer_idx=layer_idx,
            head_indices=vs_head_t,
            full_num_heads=full_num_heads,
            out_dtype=v_vs.dtype,
        )

        frame_size_int = int(frame_size) if frame_size and frame_size > 0 else 0
        last_q = int(min(128*2, frame_size_int if frame_size_int > 0 else seq_len))
        if len(text_ranges) > ref_block_idx:
            half_last_q = max(1, last_q // 2)
            center = int(text_ranges[-ref_block_idx][0]) + (frame_size_int // 2)
            sample_start_5 = max(0, center - half_last_q)
            sample_end_5 = min(seq_len, sample_start_5 + last_q)
            #sample_start_4 = max(0, text_ranges[-(ref_block_idx - 1)][0] - half_last_q)
            #sample_end_4 = min(seq_len, text_ranges[-(ref_block_idx - 1)][0])
            sample_rows = max(1, int(sample_end_5 - sample_start_5))
            sample_weights = torch.zeros(
                bsz,
                H_vs,
                sample_rows,
                seq_len,
                dtype=q_vs.dtype,
                device=q_vs.device,
            )
            #print(f"Sampling for Vertical Heads: [{sample_start_5}:{sample_end_5}] and [{sample_start_4}:{sample_end_4}]")
            if sample_end_5 > sample_start_5:
                sample_weights[:, :, sample_start_5 - sample_start_5 : sample_end_5 - sample_start_5, :] = (
                    torch.matmul(q_vs_low[:, :, sample_start_5: sample_end_5, :], k_vs_low.transpose(-1, -2)) / math.sqrt(head_dim)
                )
            #if sample_end_4 > sample_start_4:
            #    sample_weights[:, :, sample_start_4 - sample_start_5 : sample_end_4 - sample_start_5, :] = (
            #        torch.matmul(q_vs[:, :, sample_start_4: sample_end_4, :], k_vs.transpose(-1, -2)) / math.sqrt(head_dim)
            #    )
        elif len(vision_ranges) > 0:
            end = min(seq_len, max(0, int(vision_ranges[-1][1])))
            start = max(0, end - last_q)
            sample_weights = torch.matmul(q_vs_low[:, :, start:end, :], k_vs_low.transpose(-1, -2)) / math.sqrt(head_dim)
        else:
            sample_weights = torch.matmul(q_vs_low[:, :, max(0, seq_len - last_q) : seq_len, :], k_vs_low.transpose(-1, -2)) / math.sqrt(head_dim)

        q_len = sample_weights.shape[-2] 

        mask = torch.ones((q_len, seq_len), device=device, dtype=torch.bool).tril(diagonal=seq_len - q_len)

        #print(f"Sample weights shape: {sample_weights.shape}, Mask shape: {mask.shape}")
        qk = torch.where(mask, sample_weights, torch.tensor(-10000.0, device=device, dtype=sample_weights.dtype))
        qk = torch.nn.functional.softmax(qk, dim=-1, dtype=torch.float32)

        vertical = qk.sum(dim=-2) 
        vertical[..., :30] = float('inf')
        
        slash = fast_sum_diagonal_matrix(qk)
        slash[..., -30:] = float('inf')
        #print(f"Vertical scores (sample): {vertical[0, 0, :50]}")
        #print(f"Slash scores (sample): {slash[0, 0, -50:]}")

        if len(text_ranges) > 0:
            text_weights = torch.zeros(
                    bsz,
                    H_vs,
                    max(1, text_ranges[-1][1] - text_ranges[-1][0]),
                    seq_len,
                    dtype=q_vs.dtype,
                    device=q_vs.device,
                )

            text_weights[:, :, 0: text_ranges[-1][1] - text_ranges[-1][0],:] = (
                torch.matmul(q_vs_low[:, :, text_ranges[-1][0]: text_ranges[-1][1], :], k_vs_low.transpose(-1, -2)) / math.sqrt(head_dim)
            )
            text_len = text_weights.shape[-2] 

            mask = torch.ones((text_len, seq_len), device=device, dtype=torch.bool).tril(diagonal=seq_len - text_len)

            #print(f"Sample weights shape: {sample_weights.shape}, Mask shape: {mask.shape}")
            qk_text = torch.where(mask, text_weights, torch.tensor(-10000.0, device=device, dtype=text_weights.dtype))
            qk_text = torch.nn.functional.softmax(qk_text, dim=-1, dtype=torch.float32)

            vertical_t = qk_text.sum(dim=-2) 
            vertical_t[..., :30] = float('inf')
            
            slash_t = fast_sum_diagonal_matrix(qk_text)
            slash_t[..., -30:] = float('inf')
        else:
            vertical_t = vertical
            slash_t = slash

        

        max_v, max_s = max(2*vs_v_sizes), max(2*vs_s_sizes)
        
        v_idx_padded = torch.full((bsz, H_vs, max_v), 2147483647, dtype=torch.int32, device=device)
        s_idx_padded = torch.full((bsz, H_vs, max_s), -1, dtype=torch.int32, device=device)

        mode1_indices = None

        for i in range(H_vs):
            v_sz, s_sz = vs_v_sizes[i], vs_s_sizes[i]
            
            if vs_grid_vertical_modes[i] == 1:
                if mode1_indices is None:
                    if len(text_ranges) > 0:
                        mode1_indices = torch.cat([
                            torch.arange(st, ed, dtype=torch.int32, device=device) 
                            for st, ed in text_ranges
                        ])
                    else:
                        mode1_indices = torch.empty(0, dtype=torch.int32, device=device)
                
                valid_len = min(mode1_indices.size(0), v_sz)
                if valid_len > 0:
                    v_idx_padded[:, i, :valid_len] = mode1_indices[:valid_len]
            
            elif vertical_modes[i] == 1:
            
            #if vertical_modes[i] == 1 or vs_grid_vertical_modes[i] == 1:
                v_topk = torch.topk(vertical[:, i, :], v_sz, dim=-1).indices.to(torch.int32)
                v_topk_text = torch.topk(vertical_t[:, i, :], v_sz, dim=-1).indices.to(torch.int32)
                v_merged = torch.cat([v_topk, v_topk_text], dim=-1)
                v_merged = v_merged.sort(dim=-1, descending=False)[0]
                for b in range(bsz):
                    v_unique = torch.unique_consecutive(v_merged[b])
                    valid_len = min(v_idx_padded.shape[-1], 2 * v_sz, v_unique.numel())
                    if valid_len > 0:
                        v_idx_padded[b, i, :valid_len] = v_unique[:valid_len]
            elif vertical_modes[i] == 0 and vs_grid_vertical_modes[i] == 0:
                valid_v = min(64, v_idx_padded.shape[-1])
                if valid_v > 0:
                    v_idx_padded[:, i, :valid_v] = torch.arange(0, valid_v, dtype=torch.int32, device=device)
            #print(f"Head {vs_heads[i]}: vertical_mode={vertical_modes[i]}, grid_vertical_mode={vs_grid_vertical_modes[i]}, slash_mode={slash_modes[i]}, slash_block_mode={vs_slash_block_modes[i]}, stair_mode={vs_stair_modes[i]} - selected V indices: {v_idx_padded[0, i, :v_sz].tolist()}")

            # s_idx
            if slash_modes[i] == 1:
                s_topk = torch.topk(slash[:, i, :], s_sz, dim=-1).indices.to(torch.int32)
                s_topk_text = torch.topk(slash_t[:, i, :], s_sz, dim=-1).indices.to(torch.int32)
                s_merged = torch.cat([s_topk, s_topk_text], dim=-1)
                s_merged = s_merged.sort(dim=-1, descending=True)[0]
                for b in range(bsz):
                    s_unique = torch.unique_consecutive(s_merged[b])
                    valid_len = min(s_idx_padded.shape[-1], 2 * s_sz, s_unique.numel())
                    if valid_len > 0:
                        s_unique_sort = ((seq_len - 1) - s_unique[:valid_len]).sort(dim=-1, descending=True)[0]
                        s_idx_padded[b, i, :valid_len] = s_unique_sort
            else:
                valid_s = min(64, s_idx_padded.shape[-1])
                if valid_s > 0:
                    s_idx_padded[:, i, :valid_s] = torch.arange(seq_len - 1, seq_len - 1 - valid_s, -1, dtype=torch.int32, device=device)
            #print(f"Head {vs_heads[i]}: slash_mode={slash_modes[i]}, slash_block_mode={vs_slash_block_modes[i]}, stair_mode={vs_stair_modes[i]} - selected S indices: {s_idx_padded[0, i, :s_sz].tolist()}")
            
        n_rows = (seq_len + block_size_M - 1) // block_size_M
        max_cols = max_v * 3
        max_block = seq_len // block_size_N+1 

        block_count = torch.zeros((bsz, H_vs, n_rows), dtype=torch.int32, device=device)
        block_offset = torch.zeros((bsz, H_vs, n_rows, max_block), dtype=torch.int32, device=device)
        column_count = torch.zeros((bsz, H_vs, n_rows), dtype=torch.int32, device=device)
        column_index = torch.zeros((bsz, H_vs, n_rows, max_cols), dtype=torch.int32, device=device)

        seqlens_t = torch.full((bsz,), seq_len, dtype=torch.int32, device=device)
        slash_block_modes_t = torch.tensor(vs_slash_block_modes, dtype=torch.int32, device=device)
        stair_modes_t = torch.tensor(vs_stair_modes, dtype=torch.int32, device=device)
        frames_t = torch.tensor(frame_ranges or [], dtype=torch.int32, device=device)
        last_text_range = text_ranges[-1][0] if text_ranges else 0
        num_texts = len(text_ranges) if text_ranges else 0
        ref_block_idx = num_texts - ref_block_idx if num_texts > ref_block_idx else 0
        #print(f"Invoking custom_index_compiler")

        block_count, block_offset, column_count, column_index = custom_index_compiler.convert_indexes_forward(
            seqlens_t.contiguous(), v_idx_padded.contiguous(), s_idx_padded.contiguous(),
            block_count.contiguous(), block_offset.contiguous(), column_count.contiguous(), column_index.contiguous(),
            H_vs, n_rows, block_size_M, block_size_N,
            max_v, max_s, max_cols,max_block,
            slash_block_modes_t.contiguous(), stair_modes_t.contiguous(),
            frames_t.contiguous(), last_text_range, n_frames, ref_block_idx
        )
        #print(f"block_count sample: {block_count[0, :, :5]}")

        sm_scale = head_dim ** -0.5

        out_vs = _triton_mixed_sparse_attention(
            q_vs_low, k_vs_low, v_vs_low, seqlens_t,
            block_count, block_offset, column_count, column_index,
            sm_scale, block_size_M, block_size_N,
            prob_quant_mode=prob_quant_mode,
        )
        # -------------------------------------------------------------
        
        out[:, vs_heads, :, :] = out_vs

    # --- 3. Dynamic block16 heads driven by per-head searched margin triplets ---
    if len(bs_heads) > 0:
        q_bs = q[:, bs_heads, :, :].contiguous()
        k_bs = k[:, bs_heads, :, :].contiguous()
        v_bs = v[:, bs_heads, :, :].contiguous()

        B, H_b, seq_L, D = q_bs.shape
        bs_block_size = BS_BLOCK_SIZE
        pad_amount = (bs_block_size - (seq_L % bs_block_size)) % bs_block_size
        if pad_amount > 0:
            q_pad = F.pad(q_bs, (0, 0, 0, pad_amount))
            k_pad = F.pad(k_bs, (0, 0, 0, pad_amount))
            v_pad = F.pad(v_bs, (0, 0, 0, pad_amount))
        else:
            q_pad, k_pad, v_pad = q_bs, k_bs, v_bs
        bs_head_t = torch.tensor([original_head_ids[h] for h in bs_heads], dtype=torch.long, device=device)
        q_pad_low, _ = fake_quant_qkv(
            q_pad,
            tensor_name="q",
            layer_idx=layer_idx,
            head_indices=bs_head_t,
            full_num_heads=full_num_heads,
            out_dtype=q_pad.dtype,
        )
        k_pad_low, _ = fake_quant_qkv(
            k_pad,
            tensor_name="k",
            layer_idx=layer_idx,
            head_indices=bs_head_t,
            full_num_heads=full_num_heads,
            out_dtype=k_pad.dtype,
        )
        v_pad_low, _ = fake_quant_qkv(
            v_pad,
            tensor_name="v",
            layer_idx=layer_idx,
            head_indices=bs_head_t,
            full_num_heads=full_num_heads,
            out_dtype=v_pad.dtype,
        )

        actual_block_num = q_pad.shape[2] // bs_block_size
        seq_idx = torch.arange(actual_block_num, device=device)
        q_block_means = q_pad_low.view(B, H_b, actual_block_num, bs_block_size, D).float().mean(dim=3)
        k_block_means = k_pad_low.view(B, H_b, actual_block_num, bs_block_size, D).float().mean(dim=3)
        qk_block = torch.einsum("bhqd,bhkd->bhqk", q_block_means, k_block_means)
        qk_block = qk_block * (1.0 / math.sqrt(D))
        del q_block_means, k_block_means

        row_idx_b = seq_idx.unsqueeze(1)
        col_idx_b = seq_idx.unsqueeze(0)
        causal_mask_bc = (row_idx_b >= col_idx_b).unsqueeze(0).unsqueeze(0)
        valid_counts = (seq_idx + 1).view(1, 1, actual_block_num, 1).to(qk_block.dtype)

        qk_block.masked_fill_(~causal_mask_bc, 0.0)
        mean_qk = qk_block.sum(dim=-1, keepdim=True) / valid_counts
        qk_block.masked_fill_(~causal_mask_bc, float("-inf"))
        max_qk = qk_block.amax(dim=-1, keepdim=True)
        spread_qk = torch.clamp(max_qk - mean_qk, min=0.0)
        del mean_qk

        triplets_t = torch.tensor(bs_margin_triplets, dtype=qk_block.dtype, device=device)
        margin_base = triplets_t[:, 0].view(1, H_b, 1, 1)
        margin_long = triplets_t[:, 1].view(1, H_b, 1, 1)
        margin_fat = triplets_t[:, 2].view(1, H_b, 1, 1)
        dynamic_margin = (
            margin_base
            + margin_long * torch.clamp(torch.log(valid_counts), min=0.0)
            + margin_fat * spread_qk
        )
        dynamic_keep_mask = (max_qk - qk_block) <= dynamic_margin
        dynamic_keep_mask &= causal_mask_bc
        del max_qk, spread_qk, dynamic_margin, triplets_t

        first_cols = col_idx_b < min(BS_FORCE_FIRST_COL_BLOCKS, actual_block_num)
        dynamic_keep_mask.logical_or_(first_cols.unsqueeze(0).unsqueeze(0) & causal_mask_bc)

        last_causal_cols = col_idx_b >= torch.clamp(row_idx_b - (BS_FORCE_LAST_COL_BLOCKS - 1), min=0)
        dynamic_keep_mask.logical_or_(last_causal_cols.unsqueeze(0).unsqueeze(0) & causal_mask_bc)

        last_rows = row_idx_b >= max(0, actual_block_num - BS_FORCE_LAST_ROWS)
        dynamic_keep_mask.logical_or_(last_rows.unsqueeze(0).unsqueeze(0) & causal_mask_bc)

        per_head_counts = []
        max_blocks_per_row = 1
        for b_idx in range(B):
            per_batch_counts = []
            for h_idx in range(H_b):
                kept = dynamic_keep_mask[b_idx, h_idx].nonzero(as_tuple=False)
                if kept.numel() == 0:
                    counts = torch.zeros(actual_block_num, dtype=torch.int32, device=device)
                else:
                    counts = torch.bincount(kept[:, 0], minlength=actual_block_num).to(torch.int32)
                    max_blocks_per_row = max(max_blocks_per_row, int(counts.max().item()))
                per_batch_counts.append(counts)
                del kept
            per_head_counts.append(per_batch_counts)
        block_index = torch.full(
            (B, H_b, actual_block_num, max_blocks_per_row),
            -1,
            dtype=torch.int32,
            device=device,
        )
        for b_idx in range(B):
            for h_idx in range(H_b):
                kept = dynamic_keep_mask[b_idx, h_idx].nonzero(as_tuple=False)
                if kept.numel() == 0:
                    continue
                rows = kept[:, 0]
                cols = kept[:, 1].to(torch.int32)
                counts = per_head_counts[b_idx][h_idx].to(torch.int64)
                row_offsets = torch.cumsum(counts, dim=0) - counts
                positions = torch.arange(kept.shape[0], device=device, dtype=torch.int64) - row_offsets[rows]
                block_index[b_idx, h_idx, rows, positions] = cols
        del qk_block, dynamic_keep_mask, per_head_counts

        seqlens_tensor = torch.full((B,), seq_L, dtype=torch.int32, device=device)
        out_pad = _triton_block_sparse_attention(
            q=q_pad_low,
            k=k_pad_low,
            v=v_pad_low,
            seqlens=seqlens_tensor,
            block_index=block_index,
            sm_scale=1.0 / math.sqrt(D),
            block_size_M=bs_block_size,
            block_size_N=bs_block_size,
            prob_quant_mode=prob_quant_mode,
        )
        out[:, bs_heads, :, :] = out_pad[:, :, :seq_L, :] if pad_amount > 0 else out_pad

    # --- 4. Schedule coarse-block profile heads with 64-token blocks ---
    if len(legacy_bs_heads) > 0:
        q_bs = q[:, legacy_bs_heads, :, :].contiguous()
        k_bs = k[:, legacy_bs_heads, :, :].contiguous()
        v_bs = v[:, legacy_bs_heads, :, :].contiguous()
        legacy_head_t = torch.tensor([original_head_ids[h] for h in legacy_bs_heads], dtype=torch.long, device=device)
        q_bs_low, _ = fake_quant_qkv(
            q_bs,
            tensor_name="q",
            layer_idx=layer_idx,
            head_indices=legacy_head_t,
            full_num_heads=full_num_heads,
            out_dtype=q_bs.dtype,
        )
        k_bs_low, _ = fake_quant_qkv(
            k_bs,
            tensor_name="k",
            layer_idx=layer_idx,
            head_indices=legacy_head_t,
            full_num_heads=full_num_heads,
            out_dtype=k_bs.dtype,
        )
        v_bs_low, _ = fake_quant_qkv(
            v_bs,
            tensor_name="v",
            layer_idx=layer_idx,
            head_indices=legacy_head_t,
            full_num_heads=full_num_heads,
            out_dtype=v_bs.dtype,
        )

        num_bs_heads = len(legacy_bs_heads)
        block_size = 64
        block_num = (seq_len - 1) // block_size + 1
        pad_len = block_num * block_size - seq_len
        padded_q_for_pool = F.pad(q_bs_low, (0, 0, 0, pad_len))
        padded_k_for_pool = F.pad(k_bs_low, (0, 0, 0, pad_len))
        block_q = padded_q_for_pool.reshape(bsz, num_bs_heads, block_num, block_size, head_dim).mean(dim=-2)
        block_k = padded_k_for_pool.reshape(bsz, num_bs_heads, block_num, block_size, head_dim).mean(dim=-2)
        qk_block = torch.matmul(block_q, block_k.transpose(-2, -1)) / math.sqrt(head_dim)

        seq_idx = torch.arange(block_num, device=device)
        row_idx = seq_idx.unsqueeze(1)
        col_idx = seq_idx.unsqueeze(0)
        causal_mask = row_idx >= col_idx
        qk_block = torch.where(
            causal_mask.unsqueeze(0).unsqueeze(0),
            qk_block,
            torch.tensor(-10000.0, dtype=qk_block.dtype, device=device),
        )
        max_qk = qk_block.max(dim=-1, keepdim=True).values
        is_valid = causal_mask.unsqueeze(0).unsqueeze(0)
        valid_counts = is_valid.to(qk_block.dtype).sum(dim=-1, keepdim=True).clamp(min=1.0)
        qk_valid = torch.where(is_valid, qk_block, torch.zeros_like(qk_block))
        mean_qk = qk_valid.sum(dim=-1, keepdim=True) / valid_counts

        base_margin = 2
        length_factor = torch.log(320.0 * valid_counts)
        alpha = 0.05
        dynamic_margin = base_margin + alpha * length_factor * torch.clamp(max_qk - mean_qk, min=0.0)
        dynamic_margin = torch.clamp(dynamic_margin, max=15.0)

        dynamic_keep_mask = (max_qk - qk_block) <= dynamic_margin
        dynamic_keep_mask[:, :, :, 0] = True
        local_mask = (row_idx - col_idx >= 0) & (row_idx - col_idx <= 2)
        dynamic_keep_mask = dynamic_keep_mask | local_mask.unsqueeze(0).unsqueeze(0)
        dynamic_keep_mask = dynamic_keep_mask & causal_mask.unsqueeze(0).unsqueeze(0)

        max_blocks_per_row = dynamic_keep_mask.sum(dim=-1).max().item()
        max_blocks_per_row = max(1, max_blocks_per_row)
        col_indices = col_idx.view(1, 1, 1, block_num).expand_as(dynamic_keep_mask)
        padded_indices = torch.where(dynamic_keep_mask, col_indices, torch.tensor(block_num, device=device))
        sorted_indices, _ = torch.sort(padded_indices, dim=-1)
        block_index = sorted_indices[..., :max_blocks_per_row]
        block_index = torch.where(block_index == block_num, -1, block_index).to(torch.int32).contiguous()

        seqlens_tensor = torch.full((bsz,), seq_len, dtype=torch.int32, device=device)
        out_bs = _triton_block_sparse_attention(
            q=q_bs_low,
            k=k_bs_low,
            v=v_bs_low,
            seqlens=seqlens_tensor,
            block_index=block_index,
            sm_scale=1.0 / math.sqrt(head_dim),
            block_size_M=block_size,
            block_size_N=block_size,
            prob_quant_mode=prob_quant_mode,
        )
        out[:, legacy_bs_heads, :, :] = out_bs

    return out




def mmminference_prefill_forward(
    query_states,
    key_states,
    value_states,
    prefill_kwargs,
):
    attn_forward_config = prefill_kwargs.get("attn_forward_config") or {}
    starting_layer = attn_forward_config.get("starting_layer", 0)
    is_search = attn_forward_config.get("is_search", False)
    config_path = attn_forward_config.get("config_path", None)
    layer_idx = prefill_kwargs.get("layer_idx", 0)
    num_hidden_layers = prefill_kwargs.get("num_hidden_layers", 0)

    #print("begin prefill")
    # Load or initialize search configs
    config_list = []
    if is_search:
        if config_path and os.path.isfile(config_path):
            with open(config_path, "r") as f:
                try:
                    config_list = json.load(f)
                except json.JSONDecodeError as e:
                    print(f"Warning: failed to parse {config_path} ({e}); starting fresh.")
                    config_list = []
            if num_hidden_layers and len(config_list) == num_hidden_layers:
                raise RuntimeError(f"Search already completed; see {config_path}.")
        print(f"--- Searching layer {layer_idx} ---")


    layer_sparse_config = None
    if not is_search and layer_idx >= starting_layer:
        layer_sparse_config = _load_mmminference_layer_config(attn_forward_config, layer_idx)
    #print("config loaded")
    bsz, num_heads, q_len, head_dim = query_states.shape
    output = torch.empty_like(query_states)
    new_config: dict[int, dict] = {}

    vision_ranges = prefill_kwargs.get("vision_ranges", [])
    text_ranges = prefill_kwargs.get("text_ranges", [])
    frame_size = prefill_kwargs.get("frame_size", 0)
    frame_ranges = prefill_kwargs.get("frame_ranges", [])

    use_eager = flash_attn_func is None
    if use_eager:
        module = prefill_kwargs.get("module", None)
        if module is None:
            raise RuntimeError("module is required for eager attention fallback.")
    def _trim_prefill_kv(k_states, v_states):
        if k_states.size(2) != q_len:
            if k_states.size(2) > q_len:
                k_states = k_states[:, :, -q_len:, :].contiguous()
                v_states = v_states[:, :, -q_len:, :].contiguous()
            else:
                raise RuntimeError(
                    f"block16_dynamic prefill KV length {k_states.size(2)} "
                    f"is shorter than q_len {q_len}"
                )
        return k_states, v_states

    block_ref_pattern = None
   
    if not is_search and layer_idx >=0 and isinstance(layer_sparse_config, dict):
        #print(f"Running prefill with MMInference Sparse Attention for layer {layer_idx}...")
        kv_heads = key_states.size(1)
        if kv_heads == num_heads:
            key_states_for_search, value_states_for_search = _trim_prefill_kv(key_states, value_states)
            output = batched_minference_prefill(
                query_states,
                key_states_for_search,
                value_states_for_search,
                layer_idx,
                layer_sparse_config,
                block_size_M=32,
                block_size_N=32,
                vision_ranges=vision_ranges,
                text_ranges=text_ranges,
                frame_ranges=frame_ranges,
                frame_size=frame_size,
                ref_block_idx=5,
                original_head_ids=list(range(num_heads)),
                full_num_heads=num_heads)
        else:
            if num_heads % kv_heads != 0:
                raise RuntimeError(f"num_heads={num_heads} is not divisible by kv_heads={kv_heads}")
            groups = num_heads // kv_heads
            output = torch.empty_like(query_states)
            for kv_head in range(kv_heads):
                head_start = kv_head * groups
                head_end = head_start + groups
                q_group = query_states[:, head_start:head_end, :, :].contiguous()
                k_group = key_states[:, kv_head:kv_head + 1, :, :].expand(
                    -1, groups, -1, -1
                ).contiguous()
                v_group = value_states[:, kv_head:kv_head + 1, :, :].expand(
                    -1, groups, -1, -1
                ).contiguous()
                k_group, v_group = _trim_prefill_kv(k_group, v_group)
                group_config = _remap_head_config(layer_sparse_config, range(head_start, head_end))
                output[:, head_start:head_end, :, :] = batched_minference_prefill(
                    q_group,
                    k_group,
                    v_group,
                    layer_idx,
                    group_config,
                    block_size_M=32,
                    block_size_N=32,
                    vision_ranges=vision_ranges,
                    text_ranges=text_ranges,
                    frame_ranges=frame_ranges,
                    frame_size=frame_size,
                    ref_block_idx=5,
                    original_head_ids=list(range(head_start, head_end)),
                    full_num_heads=num_heads)
        
    else:
        print(f"Running prefill with Flash Attention for layer {layer_idx}...")
        key_states_for_search, value_states_for_search = key_states, value_states
        if key_states.size(1) != num_heads:
            key_states_for_search = _repeat_kv_bhsd(key_states, num_heads // key_states.size(1))
            value_states_for_search = _repeat_kv_bhsd(value_states, num_heads // value_states.size(1))
        key_states_for_search, value_states_for_search = _trim_prefill_kv(
            key_states_for_search, value_states_for_search
        )
        q_fa = query_states.transpose(1, 2)
        k_fa = key_states_for_search.transpose(1, 2)
        v_fa = value_states_for_search.transpose(1, 2)
        output_fa = flash_attn_func(q_fa, k_fa, v_fa, causal=True)
        output = output_fa.transpose(1, 2)

        
    if is_search and new_config and config_path:
        config_list.append(new_config)
        config_dir = os.path.dirname(config_path) or "."
        os.makedirs(config_dir, exist_ok=True)
        with open(config_path, "w") as f:
            json.dump(config_list, f, indent=2)
    #return attn_output.transpose(1, 2).contiguous()

    #if is_search and new_config and config_path:
    #    config_list.append(new_config)
    #    with open(config_path, "w") as f:
    #        json.dump(config_list, f, indent=2)
    return output


def _mmminference_attn_forward(
    self,
    hidden_states,
    attention_mask=None,
    position_ids=None,
    past_key_value=None,
    output_attentions=False,
    use_cache=False,
    cache_position=None,
    position_embeddings=None,
    **kwargs,
):
    if past_key_value is None:
        past_key_value = kwargs.get("past_key_values", kwargs.get("layer_past", None))
    #print(f"Layer {self.layer_idx}: past_key_value is {'present' if past_key_value is not None else 'absent'}")
    #print(f"Layer {self.layer_idx}: use_cache={use_cache}, cache_position={cache_position}, position_embeddings={'present' if position_embeddings is not None else 'absent'}")
    default_attn_forward_config = {
        "starting_layer": 0,
        "is_search": True,
        "config_path": DEFAULT_BLOCK16_DYNAMIC_CONFIG_PATH,
        "vision_ranges": [],
        "text_ranges": [],
        "frame_ranges": [],
        "frame_size": 0,
    }
    attn_forward_config = kwargs.pop("attn_forward_config", None)
    if attn_forward_config is None:
        attn_forward_config = ATTENTION_FORWARD_CONFIG or default_attn_forward_config

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

    q_len = query_states.size(2)
    
    is_prefill = q_len > 1

    if is_prefill:
        prefill_kwargs = {
            "attention_mask": attention_mask,
            "layer_idx": self.layer_idx,
            "num_hidden_layers": getattr(self.config, "num_hidden_layers", 0),
            "attn_forward_config": attn_forward_config,
            "vision_ranges": attn_forward_config.get("vision_ranges", []),
            "text_ranges": attn_forward_config.get("text_ranges", []),
            "frame_ranges": attn_forward_config.get("frame_ranges", []),
            "frame_size": attn_forward_config.get("frame_size", 0),
            "module": self,
        }
        attn_output = mmminference_prefill_forward(
            query_states,
            key_states,
            value_states,
            prefill_kwargs,
        )
        attn_weights = None
        attn_output = attn_output.transpose(1, 2).contiguous()
    else:
        #print(f"Layer {self.layer_idx}: Running fast SDPA for decoding...")
        import torch.nn.functional as F
        
        num_q_heads = query_states.size(1)
        num_kv_heads = key_states.size(1)
        if num_q_heads != num_kv_heads:
            num_rep = num_q_heads // num_kv_heads
            key_states = key_states.repeat_interleave(num_rep, dim=1)
            value_states = value_states.repeat_interleave(num_rep, dim=1)
            
        attn_output = F.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=None,
        )
        attn_weights = None
        attn_output = attn_output.transpose(1, 2).contiguous()

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    
    return attn_output, attn_weights


def get_vision_text_ranges(input_ids, image_pad_id, video_pad_id=None, video_grid_thw=None):
    """
    Extract visual and text token ranges and the number of tokens per frame.
    
    Args:
        input_ids: Input token IDs.
        image_pad_id: Image padding token ID.
        video_pad_id: Optional video padding token ID.
        video_grid_thw: Per-video temporal, height and width grid.
    
    Returns:
        vision_ranges: Visual token intervals.
        text_ranges: Text token intervals.
        frame_size: Tokens per video frame, or zero for images.
    """
    input_ids_list = input_ids.squeeze(0).tolist()
    seq_len = len(input_ids_list)
    
    vision_ranges = []
    text_ranges = []
    
    vision_ids = set()
    if image_pad_id is not None and image_pad_id != -1:
        vision_ids.add(image_pad_id)
    if video_pad_id is not None and video_pad_id != -1:
        vision_ids.add(video_pad_id)
    
    if not vision_ids:
        return [], [(0, seq_len)], 0
    
    i = 0
    while i < seq_len:
        if input_ids_list[i] in vision_ids:
            start = i
            while i < seq_len and input_ids_list[i] in vision_ids:
                i += 1
            vision_ranges.append((start, i))
        else:
            start = i
            while i < seq_len and input_ids_list[i] not in vision_ids:
                i += 1
            text_ranges.append((start, i))
    
    frame_size = 0
    if video_grid_thw is not None and len(video_grid_thw) > 0:
        # video_grid_thw
        total_vision_tokens = sum(e - s for s, e in vision_ranges)
        total_temporal = sum(t.item() if hasattr(t, 'item') else t for t, h, w in video_grid_thw)
        if total_temporal > 0:
            frame_size = total_vision_tokens // total_temporal
            #print(f"
    
    return vision_ranges, text_ranges, frame_size
