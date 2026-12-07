#!/usr/bin/env python3
"""Dump per-sample sparse head index lists for WikiText 128k chunks.

This script is intentionally standalone: it reads existing sparse configs and
reuses existing helper logic, but does not patch or modify repo code.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F

_qwen_dir = Path(__file__).resolve().parent / "VLM" / "Qwen3-VL"
if str(_qwen_dir) not in sys.path:
    sys.path.insert(0, str(_qwen_dir))

import dump_llama31_vs_masks_wiki128k as vs_ref


DEFAULT_LLAMA_MODEL = "models/llama"
DEFAULT_GLM_MODEL = "models/glm"
DEFAULT_LLAMA_CONFIG = (
    f"{__import__('os').environ['AE_VENDOR']}/cfg/"
    "llama.json"
)
DEFAULT_GLM_CONFIG = (
    f"{__import__('os').environ['AE_VENDOR']}/cfg/"
    "glm.json"
)
DEFAULT_OUTPUT_DIR = f"{__import__('os').environ['AE_VENDOR']}/outputs/sparse_head_lists_wiki128k_debug"

BS_BLOCK_SIZE = 16
BS_FORCE_FIRST_COL_BLOCKS = 8
BS_FORCE_LAST_COL_BLOCKS = 8
BS_FORCE_LAST_ROWS = 8
VS_ROW_COUNT = 128
VS_FORCE_KEEP_COUNT = 30
VS_SPARSITY_EXTRA = 0.015


class StopAfterDump(RuntimeError):
    pass


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_type", choices=("llama", "glm"), required=True)
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--config_path", default=None)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dataset", default="wikitext")
    parser.add_argument("--dataset_config", default="wikitext-2-raw-v1")
    parser.add_argument("--split", default="test")
    parser.add_argument("--dataset_cache_dir", default=None)
    parser.add_argument("--seq_len", type=int, default=131072)
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--start_sample_index", type=int, default=0)
    parser.add_argument("--block_head_chunk", type=int, default=8)
    parser.add_argument("--vs_head_chunk", type=int, default=2)
    parser.add_argument("--attn_implementation", default="flash_attention_2")
    parser.add_argument(
        "--forward_mode",
        choices=("flash", "sparse"),
        default="flash",
        help="Use FlashAttention/dense forward for hidden states, or patch model with existing sparse forward.",
    )
    parser.add_argument("--hf_cache_root", default=None)
    parser.add_argument("--start_layer", type=int, default=0)
    parser.add_argument("--max_layers", type=int, default=None)
    parser.add_argument("--stop_after_dump", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def _configure_hf_cache(path: str | None):
    if not path:
        return
    root = Path(path).resolve()
    for child in (root, root / "hub", root / "modules", root / "transformers"):
        child.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(root)
    os.environ["HF_HUB_CACHE"] = str(root / "hub")
    os.environ["HF_MODULES_CACHE"] = str(root / "modules")
    os.environ["TRANSFORMERS_CACHE"] = str(root / "transformers")


def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config, list):
        raise ValueError(f"Expected sparse config list, got {type(config).__name__}: {path}")
    return config


def split_heads(config, num_layers: int, num_heads: int):
    if len(config) != num_layers:
        raise ValueError(f"Config has {len(config)} layers but model has {num_layers} layers.")
    block_by_layer: Dict[int, List[Tuple[int, dict]]] = {}
    vs_by_layer: Dict[int, List[Tuple[int, dict]]] = {}
    for layer_idx, layer_cfg in enumerate(config):
        for head_idx in range(num_heads):
            head_cfg = layer_cfg.get(str(head_idx), layer_cfg.get(head_idx, {}))
            if not isinstance(head_cfg, dict):
                head_cfg = {}
            if head_cfg.get("pattern", "block_sparse") == "vertical_and_slash":
                vs_by_layer.setdefault(layer_idx, []).append((head_idx, head_cfg))
            else:
                block_by_layer.setdefault(layer_idx, []).append((head_idx, head_cfg))
    return block_by_layer, vs_by_layer


def filter_heads_by_layer(heads_by_layer, start_layer: int, max_layers: int | None):
    start_layer = int(start_layer)
    if max_layers is None:
        return {layer: heads for layer, heads in heads_by_layer.items() if layer >= start_layer}
    stop_layer = int(max_layers)
    return {
        layer: heads
        for layer, heads in heads_by_layer.items()
        if start_layer <= layer < stop_layer
    }


def select_wiki_chunks(tokenizer, args):
    from datasets import load_dataset

    first = int(args.start_sample_index)
    last = first + int(args.num_samples)
    need_tokens = last * int(args.seq_len)
    ds = load_dataset(
        args.dataset,
        args.dataset_config,
        split=args.split,
        cache_dir=args.dataset_cache_dir,
    )

    token_chunks = []
    docs_used = 0
    token_count = 0
    for item in ds:
        text = item.get("text", "")
        if not isinstance(text, str) or not text.strip():
            continue
        encoded = tokenizer(text + "\n\n", return_tensors="pt", add_special_tokens=False).input_ids
        if encoded.numel() == 0:
            continue
        token_chunks.append(encoded)
        docs_used += 1
        token_count += int(encoded.shape[1])
        if docs_used == 1 or docs_used % 128 == 0 or token_count >= need_tokens:
            print(f"[Wiki] docs={docs_used} tokens={token_count}", flush=True)
            if token_count >= need_tokens:
                break

    all_ids = torch.cat(token_chunks, dim=1) if token_chunks else torch.empty((1, 0), dtype=torch.long)
    token_count = int(all_ids.shape[1])
    if token_count < need_tokens:
        raise RuntimeError(
            f"WikiText tokens not enough for samples {first}..{last - 1}: need {need_tokens}, got {token_count}."
        )

    chunks = []
    for sample_index in range(first, last):
        begin = sample_index * int(args.seq_len)
        end = begin + int(args.seq_len)
        chunks.append(
            (
                sample_index,
                all_ids[:, begin:end].contiguous(),
                {
                    "dataset": args.dataset,
                    "dataset_config": args.dataset_config,
                    "split": args.split,
                    "sample_index": int(sample_index),
                    "seq_len": int(args.seq_len),
                    "token_begin": int(begin),
                    "token_end": int(end),
                    "source_docs_joined": int(docs_used),
                    "joined_token_count": int(token_count),
                },
            )
        )
    return chunks


def _triplet_from_cfg(layer_idx: int, head_idx: int, head_cfg: dict):
    dm = head_cfg.get("dynamic_margin_stats", {})
    triplet = dm.get("dynamic_margin_triplet")
    if triplet is None or len(triplet) != 3:
        raise ValueError(
            f"Missing dynamic_margin_stats.dynamic_margin_triplet for layer={layer_idx} head={head_idx}: {triplet!r}"
        )
    return tuple(float(x) for x in triplet)


def _repeat_glm_kv_for_mqa(kv: torch.Tensor, num_attention_heads: int) -> torch.Tensor:
    bsz, num_kv_heads, seq_len, head_dim = kv.shape
    if num_kv_heads == num_attention_heads:
        return kv
    if num_attention_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_attention_heads={num_attention_heads} is not divisible by num_kv_heads={num_kv_heads}"
        )
    repeat_factor = num_attention_heads // num_kv_heads
    kv = kv.unsqueeze(2).expand(bsz, num_kv_heads, repeat_factor, seq_len, head_dim)
    return kv.reshape(bsz, num_attention_heads, seq_len, head_dim)


def _glm_remote_module(attention):
    module = sys.modules.get(attention.__class__.__module__)
    if module is None:
        raise RuntimeError(f"Cannot resolve GLM module for {attention.__class__.__module__}")
    return module


def _glm_project_qkv(attention, hidden_states, rotary_pos_emb, kv_cache=None, use_cache=False):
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
        value_layer = value_layer.view(
            value_layer.size()[:-1]
            + (attention.num_multi_query_groups_per_partition, attention.hidden_size_per_attention_head)
        )
    else:
        new_tensor_shape = mixed_x_layer.size()[:-1] + (
            attention.num_attention_heads_per_partition,
            3 * attention.hidden_size_per_attention_head,
        )
        mixed_x_layer = mixed_x_layer.view(*new_tensor_shape)
        query_layer, key_layer, value_layer = mixed_x_layer.split(attention.hidden_size_per_attention_head, dim=-1)

    query_layer, key_layer, value_layer = [x.transpose(1, 2).contiguous() for x in (query_layer, key_layer, value_layer)]

    if rotary_pos_emb is not None:
        rotary_fn = getattr(_glm_remote_module(attention), "apply_rotary_pos_emb", None)
        if rotary_fn is None:
            raise RuntimeError("GLM remote module does not expose apply_rotary_pos_emb")
        query_layer = rotary_fn(query_layer, rotary_pos_emb)
        key_layer = rotary_fn(key_layer, rotary_pos_emb)

    if kv_cache is not None:
        raise RuntimeError("This dump script only supports prefill without kv_cache.")
    if use_cache:
        use_cache = False

    if attention.multi_query_attention and key_layer.shape[1] != attention.num_attention_heads_per_partition:
        key_layer = _repeat_glm_kv_for_mqa(key_layer, attention.num_attention_heads_per_partition)
        value_layer = _repeat_glm_kv_for_mqa(value_layer, attention.num_attention_heads_per_partition)

    return query_layer.contiguous(), key_layer.contiguous(), value_layer.contiguous()


@torch.no_grad()
def compute_block_head_records(
    q: torch.Tensor,
    k: torch.Tensor,
    layer_idx: int,
    head_items: Sequence[Tuple[int, dict]],
    block_head_chunk: int,
):
    if not head_items:
        return []
    if q.shape[0] != 1:
        raise RuntimeError(f"Expected batch size 1, got q shape={tuple(q.shape)}")

    records = []
    device = q.device
    _, _, seq_len, head_dim = q.shape
    pad_amount = (BS_BLOCK_SIZE - (seq_len % BS_BLOCK_SIZE)) % BS_BLOCK_SIZE
    seq_idx = None
    row_idx_b = None
    col_idx_b = None
    causal_mask_bc = None

    for start in range(0, len(head_items), block_head_chunk):
        chunk = list(head_items[start:start + block_head_chunk])
        head_ids = [head_idx for head_idx, _ in chunk]
        triplets = [_triplet_from_cfg(layer_idx, head_idx, cfg) for head_idx, cfg in chunk]
        head_t = torch.tensor(head_ids, dtype=torch.long, device=device)

        q_bs = q.index_select(1, head_t).contiguous()
        k_bs = k.index_select(1, head_t).contiguous()
        if pad_amount > 0:
            q_pad = F.pad(q_bs, (0, 0, 0, pad_amount))
            k_pad = F.pad(k_bs, (0, 0, 0, pad_amount))
        else:
            q_pad, k_pad = q_bs, k_bs

        B, H_b, seq_L_pad, D = q_pad.shape
        actual_block_num = seq_L_pad // BS_BLOCK_SIZE
        if seq_idx is None or seq_idx.numel() != actual_block_num:
            seq_idx = torch.arange(actual_block_num, device=device)
            row_idx_b = seq_idx.unsqueeze(1)
            col_idx_b = seq_idx.unsqueeze(0)
            causal_mask_bc = (row_idx_b >= col_idx_b).unsqueeze(0).unsqueeze(0)

        q_block_means = q_pad.view(B, H_b, actual_block_num, BS_BLOCK_SIZE, D).float().mean(dim=3)
        k_block_means = k_pad.view(B, H_b, actual_block_num, BS_BLOCK_SIZE, D).float().mean(dim=3)
        qk_block = torch.einsum("bhqd,bhkd->bhqk", q_block_means, k_block_means)
        qk_block = qk_block * (1.0 / math.sqrt(D))
        del q_block_means, k_block_means

        valid_counts = (seq_idx + 1).view(1, 1, actual_block_num, 1).to(qk_block.dtype)
        qk_for_mean = qk_block.masked_fill(~causal_mask_bc, 0.0)
        mean_qk = qk_for_mean.sum(dim=-1, keepdim=True) / valid_counts
        qk_masked = qk_block.masked_fill(~causal_mask_bc, float("-inf"))
        max_qk = qk_masked.amax(dim=-1, keepdim=True)
        spread_qk = torch.clamp(max_qk - mean_qk, min=0.0)
        triplets_t = torch.tensor(triplets, dtype=qk_block.dtype, device=device)
        margin_base = triplets_t[:, 0].view(1, H_b, 1, 1)
        margin_long = triplets_t[:, 1].view(1, H_b, 1, 1)
        margin_fat = triplets_t[:, 2].view(1, H_b, 1, 1)
        dynamic_margin = (
            margin_base
            + margin_long * torch.clamp(torch.log(valid_counts), min=0.0)
            + margin_fat * spread_qk
        )
        keep = (max_qk - qk_masked) <= dynamic_margin
        keep &= causal_mask_bc

        first_cols = col_idx_b < min(BS_FORCE_FIRST_COL_BLOCKS, actual_block_num)
        keep.logical_or_(first_cols.unsqueeze(0).unsqueeze(0) & causal_mask_bc)
        last_causal_cols = col_idx_b >= torch.clamp(row_idx_b - (BS_FORCE_LAST_COL_BLOCKS - 1), min=0)
        keep.logical_or_(last_causal_cols.unsqueeze(0).unsqueeze(0) & causal_mask_bc)
        last_rows = row_idx_b >= max(0, actual_block_num - BS_FORCE_LAST_ROWS)
        keep.logical_or_(last_rows.unsqueeze(0).unsqueeze(0) & causal_mask_bc)

        row_counts = keep.sum(dim=-1, dtype=torch.int32)
        keep_cpu = keep[0].detach().cpu()
        row_counts_cpu = row_counts[0].detach().cpu()
        for local_idx, (head_idx, head_cfg) in enumerate(chunk):
            select_block_list = [
                torch.nonzero(keep_cpu[local_idx, row], as_tuple=False).flatten().to(torch.int64).tolist()
                for row in range(actual_block_num)
            ]
            counts = row_counts_cpu[local_idx].to(torch.int64).tolist()
            records.append(
                {
                    "layer_idx": int(layer_idx),
                    "head_idx": int(head_idx),
                    "selected_cfg": head_cfg.get("dynamic_margin_stats", {}).get("selected_cfg"),
                    "dynamic_margin_triplet": [float(x) for x in triplets[local_idx]],
                    "block_size": int(BS_BLOCK_SIZE),
                    "num_query_blocks": int(actual_block_num),
                    "row_block_counts": [int(x) for x in counts],
                    "select_block_list": select_block_list,
                }
            )

        del q_bs, k_bs, q_pad, k_pad, qk_block, qk_for_mean, qk_masked
        del mean_qk, max_qk, spread_qk, dynamic_margin, keep, row_counts, triplets_t
        torch.cuda.empty_cache()

    return records


@torch.no_grad()
def compute_vs_head_records(
    q: torch.Tensor,
    k: torch.Tensor,
    layer_idx: int,
    head_items: Sequence[Tuple[int, dict]],
    vs_head_chunk: int,
):
    if not head_items:
        return []
    if q.shape[0] != 1:
        raise RuntimeError(f"Expected batch size 1, got q shape={tuple(q.shape)}")

    records = []
    device = q.device
    _, _, seq_len, head_dim = q.shape
    sz = min(VS_ROW_COUNT, seq_len)
    st = seq_len - sz
    corner_mask = torch.triu(torch.ones(sz, sz, dtype=torch.bool, device=device), diagonal=1)

    for start in range(0, len(head_items), vs_head_chunk):
        chunk = list(head_items[start:start + vs_head_chunk])
        head_ids = [head_idx for head_idx, _ in chunk]
        head_t = torch.tensor(head_ids, dtype=torch.long, device=device)
        q_vs = q.index_select(1, head_t)[:, :, st:seq_len, :].to(torch.float32)
        k_vs = k.index_select(1, head_t).to(torch.float32)
        qk_vs = torch.matmul(q_vs, k_vs.transpose(-1, -2)) / math.sqrt(head_dim)
        qk_vs[..., -sz:].masked_fill_(corner_mask, float("-inf"))

        vertical, slash = vs_ref.compute_vertical_and_slash_from_qk(qk_vs, sz=sz, seq_len=seq_len)
        scheme_b_positions = [
            local_idx
            for local_idx, (_, head_cfg) in enumerate(chunk)
            if not vs_ref._vs_use_original_selection(head_cfg)
        ]
        for local_idx in scheme_b_positions:
            v_b, s_b = vs_ref._scheme_b_vs_scores(qk_vs[:, local_idx:local_idx + 1], sz=sz)
            vertical[:, local_idx:local_idx + 1, :] = v_b
            slash[:, local_idx:local_idx + 1, :] = s_b
            del v_b, s_b

        chunk_results = vs_ref.compute_lists_for_scores(
            vertical=vertical,
            slash=slash,
            head_items=chunk,
            seq_len=seq_len,
            force_keep_count=VS_FORCE_KEEP_COUNT,
            sparsity_extra=VS_SPARSITY_EXTRA,
        )
        for item in chunk_results:
            records.append(
                {
                    "layer_idx": int(layer_idx),
                    "head_idx": int(item["head_idx"]),
                    "k": int(item["k"]),
                    "sparsity_with_extra": float(item["sparsity_with_extra"]),
                    "use_original_selection": bool(item["use_original_selection"]),
                    "vertical_list": item["vertical_list"].to(torch.int64).tolist(),
                    "slash_list": item["slash_list"].to(torch.int64).tolist(),
                }
            )

        del q_vs, k_vs, qk_vs, vertical, slash
        torch.cuda.empty_cache()

    return records


class LlamaCollector:
    def __init__(self, config, block_by_layer, vs_by_layer, args, model_config):
        self.config = config
        self.block_by_layer = block_by_layer
        self.vs_by_layer = vs_by_layer
        self.args = args
        self.model_config = model_config
        self.block_records = []
        self.vs_records = []
        self.target_layers = sorted(set(block_by_layer) | set(vs_by_layer))
        self.max_layer = max(self.target_layers) if self.target_layers else -1

    def make_hook(self, layer_idx: int):
        def hook(module, call_args, kwargs):
            hidden_states = kwargs.get("hidden_states")
            if hidden_states is None:
                hidden_states = call_args[0]
            if hidden_states.shape[0] != 1:
                raise RuntimeError("Only batch size 1 is supported.")
            q_len = int(hidden_states.shape[1])
            num_heads = int(self.model_config.num_attention_heads)
            num_kv_heads = int(getattr(self.model_config, "num_key_value_heads", num_heads))
            num_kv_groups = num_heads // num_kv_heads
            head_dim = int(getattr(self.model_config, "head_dim", self.model_config.hidden_size // num_heads))
            apply_rotary_pos_emb = vs_ref.resolve_apply_rotary(module)
            input_shape = hidden_states.shape[:-1]
            q_shape = (*input_shape, num_heads, head_dim)
            kv_shape = (*input_shape, num_kv_heads, head_dim)

            print(f"[Llama] layer={layer_idx} q_len={q_len}", flush=True)
            with torch.no_grad():
                q_all = module.q_proj(hidden_states).view(q_shape).transpose(1, 2)
                k_all = module.k_proj(hidden_states).view(kv_shape).transpose(1, 2)
                position_embeddings = kwargs.get("position_embeddings")
                if position_embeddings is None:
                    if len(call_args) > 1:
                        position_embeddings = call_args[1]
                    else:
                        raise RuntimeError("Missing Llama position_embeddings in attention pre-hook.")
                cos, sin = position_embeddings
                q_all, k_all = apply_rotary_pos_emb(q_all, k_all, cos, sin)
                if num_kv_groups != 1:
                    k_all = k_all[:, :, None, :, :].expand(
                        -1, -1, num_kv_groups, -1, -1
                    ).reshape(1, num_heads, q_len, head_dim)

                self.block_records.extend(
                    compute_block_head_records(
                        q_all,
                        k_all,
                        layer_idx,
                        self.block_by_layer.get(layer_idx, []),
                        int(self.args.block_head_chunk),
                    )
                )
                self.vs_records.extend(
                    compute_vs_head_records(
                        q_all,
                        k_all,
                        layer_idx,
                        self.vs_by_layer.get(layer_idx, []),
                        int(self.args.vs_head_chunk),
                    )
                )
                del q_all, k_all
                torch.cuda.empty_cache()

            if self.args.stop_after_dump and layer_idx == self.max_layer:
                raise StopAfterDump()

        return hook


class GlmCollector:
    def __init__(self, block_by_layer, vs_by_layer, args):
        self.block_by_layer = block_by_layer
        self.vs_by_layer = vs_by_layer
        self.args = args
        self.block_records = []
        self.vs_records = []
        self.target_layers = sorted(set(block_by_layer) | set(vs_by_layer))
        self.max_layer = max(self.target_layers) if self.target_layers else -1

    def make_hook(self, layer_idx: int):
        def hook(module, call_args, kwargs):
            hidden_states = kwargs.get("hidden_states")
            attention_mask = kwargs.get("attention_mask")
            rotary_pos_emb = kwargs.get("rotary_pos_emb")
            kv_cache = kwargs.get("kv_cache", None)
            use_cache = kwargs.get("use_cache", True)
            if hidden_states is None:
                hidden_states = call_args[0]
            if attention_mask is None and len(call_args) > 1:
                attention_mask = call_args[1]
            if rotary_pos_emb is None and len(call_args) > 2:
                rotary_pos_emb = call_args[2]
            if hidden_states.shape[0] != 1:
                raise RuntimeError("Only batch size 1 is supported.")

            print(f"[GLM] layer={layer_idx} q_len={int(hidden_states.shape[1])}", flush=True)
            with torch.no_grad():
                q_all, k_all, _ = _glm_project_qkv(
                    module,
                    hidden_states,
                    rotary_pos_emb,
                    kv_cache,
                    use_cache,
                )
                self.block_records.extend(
                    compute_block_head_records(
                        q_all,
                        k_all,
                        layer_idx,
                        self.block_by_layer.get(layer_idx, []),
                        int(self.args.block_head_chunk),
                    )
                )
                self.vs_records.extend(
                    compute_vs_head_records(
                        q_all,
                        k_all,
                        layer_idx,
                        self.vs_by_layer.get(layer_idx, []),
                        int(self.args.vs_head_chunk),
                    )
                )
                del q_all, k_all
                torch.cuda.empty_cache()

            if self.args.stop_after_dump and layer_idx == self.max_layer:
                raise StopAfterDump()

        return hook


def get_llama_layers(model):
    return model.model.layers


def get_glm_layers(model):
    layers = getattr(getattr(getattr(model, "transformer", None), "encoder", None), "layers", None)
    if layers is None:
        raise RuntimeError("Expected GLM model.transformer.encoder.layers.")
    return layers


def load_model_and_tokenizer(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = args.model_path or (DEFAULT_LLAMA_MODEL if args.model_type == "llama" else DEFAULT_GLM_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
        trust_remote_code=True,
        attn_implementation=args.attn_implementation,
    )
    model.eval()
    model.config.use_cache = False
    return model, tokenizer, model_path


def apply_sparse_forward_patch(model, args, config_path: str):
    if args.model_type == "llama":
        from block_llama import (
            patch_llama_for_sparse_inference,
        )

        patch_llama_for_sparse_inference(model, config_path, starting_layer=0)
    else:
        from block_glm import (
            patch_chatglm_for_sparse_block16_meanqk_dynamic,
        )

        patch_chatglm_for_sparse_block16_meanqk_dynamic(model, config_path, starting_layer=0)
    return model


def apply_flash_forward_memory_patches(model, args):
    if args.model_type == "llama":
        from block_llama import (
            MLP_CHUNK_SIZE,
            MLP_CHUNK_THRESHOLD,
            _chunked_mlp_forward,
        )
        import types

        patched = 0
        for _, module in model.named_modules():
            if module.__class__.__name__ == "LlamaMLP":
                module.forward = types.MethodType(_chunked_mlp_forward, module)
                patched += 1
        print(
            f"[Patch] Flash forward: patched {patched} LlamaMLP layers "
            f"(chunk_size={MLP_CHUNK_SIZE}, threshold={MLP_CHUNK_THRESHOLD})",
            flush=True,
        )
    else:
        from block_glm import (
            patch_chatglm_mlp_for_chunked_forward,
        )

        patch_chatglm_mlp_for_chunked_forward(model)
    return model


def write_sample_output(args, model_path, config_path, chunk_meta, collector, block_by_layer, vs_by_layer):
    out_dir = Path(args.output_dir) / args.model_type
    out_dir.mkdir(parents=True, exist_ok=True)
    partial_layers = int(args.start_layer) != 0 or args.max_layers is not None
    if partial_layers:
        stop_label = int(args.max_layers) - 1 if args.max_layers is not None else "last"
        path = out_dir / f"sample_{int(chunk_meta['sample_index']):03d}_layers_{int(args.start_layer):03d}_{stop_label}.json"
    else:
        path = out_dir / f"sample_{int(chunk_meta['sample_index']):03d}.json"
    payload = {
        "metadata": {
            "model_type": args.model_type,
            "model_path": model_path,
            "config_path": config_path,
            "dataset": args.dataset,
            "dataset_config": args.dataset_config,
            "split": args.split,
            "sample_index": int(chunk_meta["sample_index"]),
            "token_begin": int(chunk_meta["token_begin"]),
            "token_end": int(chunk_meta["token_end"]),
            "seq_len": int(args.seq_len),
            "block_size": int(BS_BLOCK_SIZE),
            "bs_force_first_col_blocks": int(BS_FORCE_FIRST_COL_BLOCKS),
            "bs_force_last_col_blocks": int(BS_FORCE_LAST_COL_BLOCKS),
            "bs_force_last_rows": int(BS_FORCE_LAST_ROWS),
            "vs_row_count": int(VS_ROW_COUNT),
            "vs_force_keep_count": int(VS_FORCE_KEEP_COUNT),
            "vs_sparsity_extra": float(VS_SPARSITY_EXTRA),
            "start_layer": int(args.start_layer),
            "max_layers": None if args.max_layers is None else int(args.max_layers),
            "is_layer_partial": bool(partial_layers),
            "dumped_layers": sorted(int(x) for x in collector.target_layers),
            "num_block_heads_expected": int(sum(len(v) for v in block_by_layer.values())),
            "num_vertical_slash_heads_expected": int(sum(len(v) for v in vs_by_layer.values())),
            "num_block_heads_dumped": int(len(collector.block_records)),
            "num_vertical_slash_heads_dumped": int(len(collector.vs_records)),
            "chunk_meta": chunk_meta,
        },
        "block_heads": sorted(collector.block_records, key=lambda x: (x["layer_idx"], x["head_idx"])),
        "vertical_slash_heads": sorted(collector.vs_records, key=lambda x: (x["layer_idx"], x["head_idx"])),
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"[Write] {path}", flush=True)
    return path


def validate_records(records, seq_len: int):
    num_blocks = math.ceil(seq_len / BS_BLOCK_SIZE)
    for rec in records["block_heads"]:
        if int(rec["num_query_blocks"]) != num_blocks:
            raise RuntimeError("Unexpected num_query_blocks")
        if len(rec["row_block_counts"]) != num_blocks or len(rec["select_block_list"]) != num_blocks:
            raise RuntimeError(f"Block row count mismatch for layer={rec['layer_idx']} head={rec['head_idx']}")
        for row, cols in enumerate(rec["select_block_list"]):
            if len(cols) != int(rec["row_block_counts"][row]):
                raise RuntimeError("select_block_list length mismatch")
            if any(int(col) > row for col in cols):
                raise RuntimeError("Non-causal block selected")
    for rec in records["vertical_slash_heads"]:
        k = int(rec["k"])
        if len(rec["vertical_list"]) != k or len(rec["slash_list"]) != k:
            raise RuntimeError(f"VS list length mismatch for layer={rec['layer_idx']} head={rec['head_idx']}")


def main():
    args = parse_args()
    _configure_hf_cache(args.hf_cache_root)
    if args.block_head_chunk < 1 or args.vs_head_chunk < 1:
        raise ValueError("head chunk sizes must be >= 1")
    if args.start_layer < 0:
        raise ValueError("start_layer must be >= 0")
    if args.max_layers is not None and args.max_layers <= args.start_layer:
        raise ValueError("max_layers must be greater than start_layer")

    model_path_default = DEFAULT_LLAMA_MODEL if args.model_type == "llama" else DEFAULT_GLM_MODEL
    config_path_default = DEFAULT_LLAMA_CONFIG if args.model_type == "llama" else DEFAULT_GLM_CONFIG
    model_path = args.model_path or model_path_default
    config_path = args.config_path or config_path_default

    print(f"[Config] model_type={args.model_type}", flush=True)
    print(f"[Config] model_path={model_path}", flush=True)
    print(f"[Config] config_path={config_path}", flush=True)
    print(f"[Config] forward_mode={args.forward_mode} attn_implementation={args.attn_implementation}", flush=True)
    print(f"[Config] layer_range=[{args.start_layer}, {args.max_layers})", flush=True)
    config = load_config(config_path)
    model, tokenizer, model_path = load_model_and_tokenizer(args)
    if args.forward_mode == "sparse":
        model = apply_sparse_forward_patch(model, args, config_path)
    else:
        model = apply_flash_forward_memory_patches(model, args)

    if args.model_type == "llama":
        layers = get_llama_layers(model)
        num_layers = int(model.config.num_hidden_layers)
        num_heads = int(model.config.num_attention_heads)
    else:
        layers = get_glm_layers(model)
        transformer = model.transformer
        num_layers = int(getattr(transformer, "num_layers", getattr(model.config, "num_layers")))
        num_heads = int(getattr(transformer, "num_attention_heads", getattr(model.config, "num_attention_heads")))

    all_block_by_layer, all_vs_by_layer = split_heads(config, num_layers, num_heads)
    block_by_layer = filter_heads_by_layer(all_block_by_layer, int(args.start_layer), args.max_layers)
    vs_by_layer = filter_heads_by_layer(all_vs_by_layer, int(args.start_layer), args.max_layers)
    print(
        f"[Heads] layers={num_layers} heads={num_heads} "
        f"block={sum(len(v) for v in block_by_layer.values())} "
        f"vs={sum(len(v) for v in vs_by_layer.values())}",
        flush=True,
    )

    chunks = select_wiki_chunks(tokenizer, args)
    target_device = next(model.parameters()).device

    for sample_index, input_ids, chunk_meta in chunks:
        print(f"[Sample] start sample={sample_index}", flush=True)
        if args.model_type == "llama":
            collector = LlamaCollector(config, block_by_layer, vs_by_layer, args, model.config)
            handles = [
                layers[layer_idx].self_attn.register_forward_pre_hook(
                    collector.make_hook(layer_idx),
                    with_kwargs=True,
                )
                for layer_idx in collector.target_layers
            ]
        else:
            collector = GlmCollector(block_by_layer, vs_by_layer, args)
            handles = [
                layers[layer_idx].self_attention.register_forward_pre_hook(
                    collector.make_hook(layer_idx),
                    with_kwargs=True,
                )
                for layer_idx in collector.target_layers
            ]

        try:
            with torch.no_grad():
                if args.model_type == "llama":
                    _ = model.model(input_ids.to(target_device), use_cache=False)
                else:
                    _ = model(input_ids.to(target_device), use_cache=False)
        except StopAfterDump:
            print("[Stop] dumped last configured layer", flush=True)
        finally:
            for handle in handles:
                handle.remove()
            torch.cuda.empty_cache()

        out_path = write_sample_output(args, model_path, config_path, chunk_meta, collector, block_by_layer, vs_by_layer)
        if int(args.start_layer) == 0 and args.max_layers is None:
            with out_path.open("r", encoding="utf-8") as f:
                validate_records(json.load(f), int(args.seq_len))

        del collector, input_ids
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
