#!/usr/bin/env python3
"""
Single-GPU pipelined VideoMME long evaluation for Qwen3-VL.

The producer thread performs CPU-heavy video/message preprocessing for the next
sample while the main thread runs model.generate for the current sample across
one or more attention methods.
"""

from __future__ import annotations

import argparse
import ast
import csv
import gc
import json
import os
import queue
import random
import re
import sys
import threading
import time
import traceback
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


REPO_ROOT = Path(__file__).resolve().parent
VLMEVAL_ROOT = REPO_ROOT / "VLM" / "VLMEvalKit"
QWEN3VL_ROOT = REPO_ROOT / "VLM" / "Qwen3-VL"
QWEN_VL_UTILS = QWEN3VL_ROOT / "qwen-vl-utils" / "src"

for path in (str(QWEN3VL_ROOT), str(QWEN_VL_UTILS)):
    if path not in sys.path:
        sys.path.insert(0, path)


DEFAULT_MODEL_PATH = __import__("os").environ.get("QWEN_VL_MODEL", "models/qwen-vl")
DEFAULT_VIDEOMME_TSV = (
    ".cache/huggingface/hub/datasets--lmms-lab--Video-MME/"
    "snapshots/ead1408f75b618502df9a1d8e0950166bf0a2a0b/Video-MME.tsv"
)
DEFAULT_SPARSE_CONFIG = str(REPO_ROOT.parents[3] / "accuracy" / "cfg" / "video" / "long.json")


@dataclass
class PreprocessedSample:
    sample_pos: int
    record: dict[str, Any]
    inputs: Any | None
    preprocess_s: float
    vision_ranges: list[tuple[int, int]]
    text_ranges: list[tuple[int, int]]
    frame_ranges: list[tuple[int, int]]
    frame_size: int
    seq_len: int
    error: str | None = None
    traceback: str | None = None


class StopItem:
    pass


def extract_characters_regex(text: str) -> str:
    text = text.strip()
    answer_prefixes = [
        "The best answer is",
        "The correct answer is",
        "The answer is",
        "The answer",
        "The best option is",
        "The correct option is",
        "Best answer:",
        "Best option:",
        "Answer:",
        "Option:",
    ]
    for prefix in answer_prefixes:
        text = text.replace(prefix, "")
    if len(text.split()) > 10 and not re.search("[ABCD]", text):
        return ""
    match = re.search(r"[ABCD]", text)
    return "" if match is None else match[0]


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_completed_indices(path: Path) -> set[int]:
    if not path.is_file():
        return set()
    completed: set[int] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if item.get("error") is None:
                completed.add(int(item["index"]))
    return completed


def parse_candidates(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str):
        parsed = ast.literal_eval(raw)
        return [str(x) for x in parsed]
    return [str(x) for x in raw]


def build_videomme_message(
    record: dict[str, Any],
    data_root: str,
    *,
    nframe: int | None,
    fps: float | None,
    target_tokens: int,
    frame_factor: int = 2,
) -> list[dict[str, Any]]:
    candidates = parse_candidates(record["candidates"])
    video_path = Path(data_root) / "video" / f"{record['video']}.mp4"

    video_item: dict[str, Any] = {
        "type": "video",
        "video": str(video_path),
    }
    actual_nframes = nframe or frame_factor
    if fps is not None and fps > 0:
        video_item["fps"] = fps
        try:
            import cv2

            video = cv2.VideoCapture(str(video_path))
            frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
            video_fps = float(video.get(cv2.CAP_PROP_FPS))
            video.release()
            if frame_count > 0 and video_fps > 0:
                required_frames = int((frame_count / video_fps) * fps)
                actual_nframes = max(frame_factor, required_frames // frame_factor * frame_factor)
        except Exception:
            actual_nframes = frame_factor
    elif nframe is not None and nframe > 0:
        video_item["nframes"] = nframe
        actual_nframes = nframe

    target_total_pixels = int(target_tokens) * 1024
    target_pixels_per_frame = int(target_total_pixels / max(actual_nframes / frame_factor, 1))
    target_pixels_per_frame = min(target_pixels_per_frame, 2_211_840)
    video_item["min_pixels"] = min(target_pixels_per_frame, 128 * 1024)
    video_item["max_pixels"] = target_pixels_per_frame
    video_item["total_pixels"] = target_total_pixels

    question = str(record["question"])
    prompt = (
        "These are the frames of a video. "
        "Select the best answer to the following multiple-choice question based on the video. "
        "Respond with only the letter (A, B, C, or D) of the correct option.\n"
        f"Question: {question}\n"
        + "\n".join(candidates)
        + "\nAnswer: "
    )
    return [
        {"role": "user", "content": [video_item, {"type": "text", "text": prompt}]},
    ]


def get_vision_text_ranges(
    input_ids: torch.Tensor,
    image_pad_id: int,
    video_pad_id: int | None = None,
    video_grid_thw: torch.Tensor | None = None,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], int]:
    ids = input_ids[0].tolist() if input_ids.dim() > 1 else input_ids.tolist()
    seq_len = len(ids)
    vision_ids = {x for x in (image_pad_id, video_pad_id) if x is not None and x != -1}
    if not vision_ids:
        return [], [(0, seq_len)], 0

    vision_ranges: list[tuple[int, int]] = []
    text_ranges: list[tuple[int, int]] = []
    i = 0
    while i < seq_len:
        is_vision = ids[i] in vision_ids
        start = i
        while i < seq_len and ((ids[i] in vision_ids) == is_vision):
            i += 1
        if is_vision:
            vision_ranges.append((start, i))
        else:
            text_ranges.append((start, i))

    frame_size = 0
    if video_grid_thw is not None and len(video_grid_thw) > 0:
        t, h, w = [v.item() if hasattr(v, "item") else int(v) for v in video_grid_thw[0]]
        del t
        frame_size = int(h // 2) * int(w // 2)
    return vision_ranges, text_ranges, frame_size


def build_frame_ranges(
    seq_len: int,
    vision_ranges: list[tuple[int, int]],
    text_ranges: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    frame_ranges: list[tuple[int, int]] = []
    n_ranges = max(len(vision_ranges), len(text_ranges))
    for i in range(n_ranges):
        text_range = text_ranges[i] if i < len(text_ranges) else None
        vision_range = vision_ranges[i] if i < len(vision_ranges) else None
        if text_range is not None and vision_range is not None:
            start = min(text_range[0], vision_range[0])
            end = max(text_range[1], vision_range[1])
        elif text_range is not None:
            start, end = text_range
        elif vision_range is not None:
            start, end = vision_range
        else:
            continue
        start = max(0, int(start))
        end = min(seq_len, int(end))
        if end > start:
            frame_ranges.append((start, end))
    return frame_ranges


def preprocess_one(
    processor: Any,
    data_root: str,
    sample_pos: int,
    record: dict[str, Any],
    args: argparse.Namespace,
) -> PreprocessedSample:
    started = time.time()
    try:
        from qwen_vl_utils import process_vision_info

        messages = build_videomme_message(
            record,
            data_root,
            nframe=args.nframe,
            fps=args.fps,
            target_tokens=args.target_tokens,
        )
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos, video_kwargs = process_vision_info(
            messages,
            image_patch_size=16,
            return_video_kwargs=True,
            return_video_metadata=True,
        )

        video_metadatas = None
        plain_videos = videos
        if videos is not None:
            plain_videos, video_metadatas = zip(*videos)
            plain_videos, video_metadatas = list(plain_videos), list(video_metadatas)

        inputs = processor(
            text=text,
            images=images,
            videos=plain_videos,
            video_metadata=video_metadatas,
            do_resize=False,
            return_tensors="pt",
            **(video_kwargs or {}),
        )
        vocab = processor.tokenizer.get_vocab()
        image_pad_id = vocab.get("<|image_pad|>", vocab.get("<|image|>", -1))
        video_pad_id = vocab.get("<|video_pad|>", -1)
        video_grid_thw = inputs.get("video_grid_thw", None)
        vision_ranges, text_ranges, frame_size = get_vision_text_ranges(
            inputs["input_ids"],
            image_pad_id,
            video_pad_id if video_pad_id != -1 else None,
            video_grid_thw,
        )
        seq_len = int(inputs["input_ids"].shape[1])
        frame_ranges = build_frame_ranges(seq_len, vision_ranges, text_ranges)
        return PreprocessedSample(
            sample_pos=sample_pos,
            record=record,
            inputs=inputs,
            preprocess_s=time.time() - started,
            vision_ranges=vision_ranges,
            text_ranges=text_ranges,
            frame_ranges=frame_ranges,
            frame_size=frame_size,
            seq_len=seq_len,
        )
    except Exception as exc:
        return PreprocessedSample(
            sample_pos=sample_pos,
            record=record,
            inputs=None,
            preprocess_s=time.time() - started,
            vision_ranges=[],
            text_ranges=[],
            frame_ranges=[],
            frame_size=0,
            seq_len=0,
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
        )


def producer_loop(
    out_queue: queue.Queue,
    processor: Any,
    data_root: str,
    records: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    for sample_pos, record in enumerate(records):
        item = preprocess_one(processor, data_root, sample_pos, record, args)
        out_queue.put(item)
    out_queue.put(StopItem())


def get_language_layers(model: Any) -> list[Any]:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return list(model.model.language_model.layers)
    if hasattr(model, "language_model"):
        return list(model.language_model.layers)
    raise RuntimeError("Could not find Qwen3-VL language_model.layers")


def patch_visual_fastpath(model: Any) -> None:
    try:
        visual_mod = __import__(
            "transformers.models.qwen3_vl.modeling_qwen3_vl",
            fromlist=["apply_rotary_pos_emb_vision", "rotate_half"],
        )

        def lowmem_apply_rotary_pos_emb_vision(q, k, cos, sin):
            q_cos = cos.unsqueeze(-2).to(dtype=q.dtype, device=q.device)
            q_sin = sin.unsqueeze(-2).to(dtype=q.dtype, device=q.device)
            k_cos = q_cos if k.dtype == q.dtype and k.device == q.device else q_cos.to(dtype=k.dtype, device=k.device)
            k_sin = q_sin if k.dtype == q.dtype and k.device == q.device else q_sin.to(dtype=k.dtype, device=k.device)
            q_embed = (q * q_cos) + (visual_mod.rotate_half(q) * q_sin)
            k_embed = (k * k_cos) + (visual_mod.rotate_half(k) * k_sin)
            return q_embed, k_embed

        visual_mod.apply_rotary_pos_emb_vision = lowmem_apply_rotary_pos_emb_vision
    except Exception:
        pass

    if not (hasattr(model, "model") and hasattr(model.model, "visual")):
        return
    visual_model = model.model.visual
    if hasattr(visual_model, "config"):
        visual_model.config._attn_implementation = "flash_attention_2"
    if hasattr(visual_model, "blocks"):
        for block in visual_model.blocks:
            if hasattr(block, "attn") and hasattr(block.attn, "config"):
                block.attn.config._attn_implementation = "flash_attention_2"
    if not hasattr(visual_model, "patch_embed"):
        return
    patch_embed = visual_model.patch_embed

    def fast_patch_embed_forward(self_pe, hidden_states):
        target_dtype = self_pe.proj.weight.dtype
        hidden_states = hidden_states.to(dtype=target_dtype)
        if hidden_states.dim() != 2:
            hidden_states = hidden_states.flatten(1)
        weight_2d = self_pe.proj.weight.flatten(1)
        return torch.nn.functional.linear(hidden_states, weight_2d, self_pe.proj.bias)

    patch_embed.forward = types.MethodType(fast_patch_embed_forward, patch_embed)


def patch_decode_rope(model: Any) -> None:
    backbone = model.model if hasattr(model, "model") else model
    if not hasattr(backbone, "get_rope_index") or getattr(backbone, "_pipeline_rope_patched", False):
        return
    original = backbone.get_rope_index

    def safe_get_rope_index(self, input_ids, image_grid_thw=None, video_grid_thw=None, attention_mask=None, **kwargs):
        if input_ids.shape[1] == 1 and attention_mask is not None and attention_mask.shape[1] > 1:
            batch_size = input_ids.shape[0]
            seq_len = attention_mask.shape[1]
            rope_deltas = getattr(self, "rope_deltas", None)
            if rope_deltas is None:
                rope_deltas = torch.zeros(batch_size, dtype=torch.long, device=input_ids.device)
            pos = seq_len - 1 + rope_deltas
            position_ids = pos.view(1, batch_size, 1).expand(3, batch_size, 1).contiguous()
            return position_ids, rope_deltas
        position_ids, rope_deltas = original(input_ids, image_grid_thw, video_grid_thw, attention_mask, **kwargs)
        self.rope_deltas = rope_deltas
        return position_ids, rope_deltas

    backbone.get_rope_index = types.MethodType(safe_get_rope_index, backbone)
    backbone._pipeline_rope_patched = True


def patch_language_mlp_chunk(model: Any) -> None:
    chunk_size = int(os.environ.get("QWEN3VL_MLP_CHUNK_SIZE", "32768"))
    if chunk_size <= 0:
        return
    for layer in get_language_layers(model):
        mlp = getattr(layer, "mlp", None)
        if mlp is None or getattr(mlp, "_pipeline_chunked", False):
            continue
        if not all(hasattr(mlp, name) for name in ("gate_proj", "up_proj", "down_proj", "act_fn")):
            continue
        original_forward = mlp.forward

        def chunked_mlp_forward(self_mlp, hidden_states, *args, **kwargs):
            if args or kwargs or hidden_states.dim() < 3 or hidden_states.shape[-2] <= chunk_size:
                return self_mlp._pipeline_original_forward(hidden_states, *args, **kwargs)
            outputs = []
            seq_len = int(hidden_states.shape[-2])
            for start in range(0, seq_len, chunk_size):
                end = min(start + chunk_size, seq_len)
                chunk = hidden_states[..., start:end, :]
                chunk = self_mlp.down_proj(self_mlp.act_fn(self_mlp.gate_proj(chunk)) * self_mlp.up_proj(chunk))
                outputs.append(chunk)
            return torch.cat(outputs, dim=-2)

        mlp._pipeline_original_forward = original_forward
        mlp.forward = types.MethodType(chunked_mlp_forward, mlp)
        mlp._pipeline_chunked = True


def patch_language_norm_chunk(model: Any) -> None:
    chunk_size = int(os.environ.get("QWEN3VL_NORM_CHUNK_SIZE", "32768"))
    if chunk_size <= 0:
        return
    for layer in get_language_layers(model):
        norms = [
            getattr(layer, "input_layernorm", None),
            getattr(layer, "post_attention_layernorm", None),
        ]
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            norms.extend([getattr(attn, "q_norm", None), getattr(attn, "k_norm", None)])
        for norm in norms:
            if norm is None or getattr(norm, "_pipeline_chunked", False):
                continue
            if not hasattr(norm, "weight") or not hasattr(norm, "variance_epsilon"):
                continue
            original_forward = norm.forward

            def chunked_norm_forward(self_norm, hidden_states):
                if hidden_states.dim() < 3:
                    return self_norm._pipeline_original_forward(hidden_states)
                seq_dim = -3 if hidden_states.dim() >= 4 and hidden_states.shape[-3] >= hidden_states.shape[-2] else -2
                seq_len = int(hidden_states.shape[seq_dim])
                if seq_len <= chunk_size:
                    return self_norm._pipeline_original_forward(hidden_states)
                input_dtype = hidden_states.dtype
                output = torch.empty_like(hidden_states)
                for start in range(0, seq_len, chunk_size):
                    end = min(start + chunk_size, seq_len)
                    if seq_dim == -3:
                        chunk = hidden_states[..., start:end, :, :].to(torch.float32)
                    else:
                        chunk = hidden_states[..., start:end, :].to(torch.float32)
                    variance = chunk.pow(2).mean(-1, keepdim=True)
                    chunk = chunk * torch.rsqrt(variance + self_norm.variance_epsilon)
                    if seq_dim == -3:
                        output[..., start:end, :, :] = self_norm.weight * chunk.to(input_dtype)
                    else:
                        output[..., start:end, :] = self_norm.weight * chunk.to(input_dtype)
                return output

            norm._pipeline_original_forward = original_forward
            norm.forward = types.MethodType(chunked_norm_forward, norm)
            norm._pipeline_chunked = True


def snapshot_attention_forwards(model: Any) -> list[Any]:
    return [layer.self_attn.forward for layer in get_language_layers(model) if hasattr(layer, "self_attn")]


def restore_attention_forwards(model: Any, originals: list[Any]) -> None:
    layers = [layer for layer in get_language_layers(model) if hasattr(layer, "self_attn")]
    if len(layers) != len(originals):
        raise RuntimeError("Attention layer count changed; cannot restore original forwards.")
    for layer, forward in zip(layers, originals):
        layer.self_attn.forward = forward


def patch_block16_dynamic(model: Any) -> Any:
    import sparse_attention_flash_block16_dynamic as block16

    def repeat_kv_bhsd(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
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

    # The HF Qwen3-VL repeat_kv helper may use [B,S,H,D] layout depending on
    # version. This sparse kernel expects [B,H,S,D] throughout.
    block16.repeat_kv = repeat_kv_bhsd

    for idx, layer in enumerate(get_language_layers(model)):
        if hasattr(layer, "self_attn"):
            layer.self_attn.layer_idx = idx
            layer.self_attn.forward = types.MethodType(block16._mmminference_attn_forward, layer.self_attn)
    return block16


def patch_block16_lowbit(model: Any) -> Any:
    import sparse_attention_flash_block16_dynamic_lowbit as block16

    def repeat_kv_bhsd(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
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

    block16.repeat_kv = repeat_kv_bhsd

    for idx, layer in enumerate(get_language_layers(model)):
        if hasattr(layer, "self_attn"):
            layer.self_attn.layer_idx = idx
            layer.self_attn.forward = types.MethodType(block16._mmminference_attn_forward, layer.self_attn)
    return block16


def configure_method(
    method: str,
    model: Any,
    original_forwards: list[Any],
    sample: PreprocessedSample,
    args: argparse.Namespace,
) -> None:
    restore_attention_forwards(model, original_forwards)
    if method in {"dense", "noop"}:
        return
    if method in {"block16_dynamic", "sparse_block16_dynamic"}:
        module = patch_block16_dynamic(model)
        module.ATTENTION_FORWARD_CONFIG = {
            "starting_layer": 0,
            "is_search": False,
            "config_path": args.sparse_config_path,
            "vision_ranges": sample.vision_ranges,
            "text_ranges": sample.text_ranges,
            "frame_ranges": sample.frame_ranges,
            "frame_size": sample.frame_size,
        }
        return
    if method in {"block16_lowbit", "sparse_block16_lowbit"}:
        if not args.block16_lowbit_scale_path:
            raise ValueError("--block16_lowbit_scale_path is required for block16_lowbit")
        module = patch_block16_lowbit(model)
        module.configure_block16_lowbit_runtime(
            lowbit_scheme=args.block16_lowbit_scheme,
            lowbit_prob_scheme=args.block16_lowbit_prob_scheme,
            fixed_scale_path=args.block16_lowbit_scale_path,
        )
        module.ATTENTION_FORWARD_CONFIG = {
            "starting_layer": 0,
            "is_search": False,
            "config_path": args.sparse_config_path,
            "vision_ranges": sample.vision_ranges,
            "text_ranges": sample.text_ranges,
            "frame_ranges": sample.frame_ranges,
            "frame_size": sample.frame_size,
        }
        return
    if method in {"prism", "xattention", "flexprefill", "minference", "minference_profile"}:
        from qwen3vl_sparse_adapters import SparseMethodConfig, patch_qwen3vl_sparse

        patch_qwen3vl_sparse(
            model,
            SparseMethodConfig(
                method=method,
                xattention_stride=args.xattention_stride,
                xattention_threshold=args.xattention_threshold,
                xattention_block_size=args.xattention_block_size,
                xattention_chunk_size=args.xattention_chunk_size,
                xattention_use_triton=args.xattention_use_triton,
                xattention_keep_sink=args.xattention_keep_sink,
                xattention_keep_recent=args.xattention_keep_recent,
                flexprefill_gamma=args.flexprefill_gamma,
                flexprefill_tau=args.flexprefill_tau,
                flexprefill_min_budget=args.flexprefill_min_budget,
                flexprefill_max_budget=args.flexprefill_max_budget,
                flexprefill_block_size=args.flexprefill_block_size,
                minference_config_path=args.minference_config_path,
                minference_starting_layer=args.minference_starting_layer,
                minference_dense_below=args.minference_dense_below,
            ),
        )
        return
    raise ValueError(f"Unsupported method: {method}")


def move_inputs_to_device(inputs: Any, device: torch.device, dtype: torch.dtype | None) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in inputs.items():
        if torch.is_tensor(value):
            value = value.to(device)
            if dtype is not None and torch.is_floating_point(value):
                value = value.to(dtype=dtype)
        moved[key] = value
    return moved


def generate_for_sample(model: Any, tokenizer: Any, sample: PreprocessedSample, args: argparse.Namespace) -> str:
    if sample.inputs is None:
        raise RuntimeError(sample.error or "preprocess failed")
    device = next(model.parameters()).device
    dtype = getattr(model, "dtype", None)
    inputs = move_inputs_to_device(sample.inputs, device, dtype)
    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
    prompt_len = int(inputs["input_ids"].shape[1])
    output_ids = generated_ids[:, prompt_len:]
    return tokenizer.batch_decode(output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


def record_result(
    method: str,
    sample: PreprocessedSample,
    prediction: str | None,
    generate_s: float,
    error: str | None,
    error_traceback: str | None = None,
) -> dict[str, Any]:
    record = sample.record
    pred = prediction or ""
    extracted = extract_characters_regex(pred) if error is None else ""
    answer = str(record["answer"]).strip()
    return {
        "index": int(record["index"]),
        "sample_pos": int(sample.sample_pos),
        "video": str(record["video"]),
        "duration": str(record.get("duration", "")),
        "domain": str(record.get("domain", "")),
        "sub_category": str(record.get("sub_category", "")),
        "task_type": str(record.get("task_type", "")),
        "question": str(record.get("question", "")),
        "answer": answer,
        "prediction": pred,
        "extracted_choice": extracted,
        "correct": bool(extracted == answer) if error is None else False,
        "method": method,
        "seq_len": int(sample.seq_len),
        "frame_size": int(sample.frame_size),
        "preprocess_s": float(sample.preprocess_s),
        "generate_s": float(generate_s),
        "error": error,
        "error_traceback": error_traceback,
        "updated_at": time.time(),
    }


def summarize_method(method_dir: Path) -> dict[str, Any]:
    pred_path = method_dir / "predictions.jsonl"
    rows_by_index: dict[int, dict[str, Any]] = {}
    if pred_path.is_file():
        with pred_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                rows_by_index[int(item["index"])] = item
    rows = list(rows_by_index.values())
    total = len(rows)
    ok_rows = [row for row in rows if row.get("error") is None]
    correct = sum(1 for row in ok_rows if row.get("correct"))
    summary = {
        "total_records": total,
        "successful_records": len(ok_rows),
        "failed_records": total - len(ok_rows),
        "correct": correct,
        "accuracy": (correct / len(ok_rows)) if ok_rows else 0.0,
        "avg_preprocess_s": sum(float(row.get("preprocess_s", 0.0)) for row in rows) / total if total else 0.0,
        "avg_generate_s": sum(float(row.get("generate_s", 0.0)) for row in ok_rows) / len(ok_rows) if ok_rows else 0.0,
        "updated_at": time.time(),
    }
    write_json_atomic(method_dir / "summary.json", summary)
    return summary


def load_videomme_records(tsv_path: str) -> tuple[str, list[dict[str, Any]]]:
    tsv = Path(tsv_path).resolve()
    records: list[dict[str, Any]] = []
    with tsv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            item = dict(row)
            item["index"] = int(item["index"])
            records.append(item)
    return str(tsv.parent), records


def select_records(all_records: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    records = [record for record in all_records if record.get("duration") == args.duration]
    if args.index_list_path:
        index_path = Path(args.index_list_path)
        wanted: list[int] = []
        with index_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    wanted.append(int(line))
        by_index = {int(record["index"]): record for record in records}
        missing = [idx for idx in wanted if idx not in by_index]
        if missing:
            preview = ", ".join(str(idx) for idx in missing[:10])
            raise ValueError(
                f"{len(missing)} indices from {index_path} are not {args.duration} "
                f"Video-MME records: {preview}"
            )
        return [by_index[idx] for idx in wanted]
    if args.start_index is not None:
        records = [record for record in records if int(record["index"]) >= args.start_index]
    if args.end_index is not None:
        records = [record for record in records if int(record["index"]) <= args.end_index]
    if args.random_sample:
        rng = random.Random(args.sample_seed)
        records = list(records)
        rng.shuffle(records)
    if args.max_videos is not None:
        # Video-MME stores several questions per video. Select all questions
        # belonging to the first N distinct videos, preserving TSV order.
        selected_videos: set[str] = set()
        selected_records: list[dict[str, Any]] = []
        for record in records:
            video = str(record["video"])
            if video not in selected_videos:
                if len(selected_videos) >= args.max_videos:
                    continue
                selected_videos.add(video)
            selected_records.append(record)
        records = selected_records
    if args.max_samples is not None:
        records = records[: args.max_samples]
    if args.random_sample:
        records = sorted(records, key=lambda record: int(record["index"]))
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pipelined Qwen3-VL VideoMME long evaluation")
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--videomme_tsv", default=DEFAULT_VIDEOMME_TSV)
    parser.add_argument("--output_root", default="outputs/videomme_long_pipeline")
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--duration", choices=("short", "medium", "long"), default="long")
    parser.add_argument(
        "--methods",
        default="block16_lowbit",
        help=(
            "Comma-separated: dense,prism,xattention,"
            "block16_dynamic,block16_lowbit,flexprefill,minference,minference_profile"
        ),
    )
    parser.add_argument("--sparse_config_path", default=DEFAULT_SPARSE_CONFIG)
    parser.add_argument("--block16_lowbit_scale_path", default=None)
    parser.add_argument("--block16_lowbit_scheme", default="int8_fixed_ptq_per_head")
    parser.add_argument("--block16_lowbit_prob_scheme", default="int8_dynamic_per_head")
    parser.add_argument("--xattention_stride", type=int, default=16)
    parser.add_argument("--xattention_threshold", type=float, default=0.9)
    parser.add_argument("--xattention_block_size", type=int, default=128)
    parser.add_argument("--xattention_chunk_size", type=int, default=2048)
    parser.add_argument("--xattention_use_triton", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--xattention_keep_sink", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--xattention_keep_recent", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--flexprefill_gamma", type=float, default=0.9)
    parser.add_argument("--flexprefill_tau", type=float, default=0.1)
    parser.add_argument("--flexprefill_min_budget", type=int, default=1024)
    parser.add_argument("--flexprefill_max_budget", type=int, default=None)
    parser.add_argument("--flexprefill_block_size", type=int, default=128)
    parser.add_argument("--minference_config_path", default=None)
    parser.add_argument("--minference_starting_layer", type=int, default=0)
    parser.add_argument("--minference_dense_below", type=int, default=8192)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_videos", type=int, default=None, help="Select all questions from the first N distinct videos after duration filtering.")
    parser.add_argument("--random_sample", action="store_true")
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument("--index_list_path", default=None)
    parser.add_argument("--start_index", type=int, default=None)
    parser.add_argument("--end_index", type=int, default=None)
    parser.add_argument("--queue_size", type=int, default=1)
    parser.add_argument("--nframe", type=int, default=1024)
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--target_tokens", type=int, default=129500)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device_map", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    if not methods:
        raise ValueError("--methods must contain at least one method")
    print(f"[Block16Config] config={args.sparse_config_path}", flush=True)

    run_name = args.run_name or time.strftime("qwen3vl_long_%Y%m%d_%H%M%S")
    run_dir = Path(args.output_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    config_payload = {k: v for k, v in vars(args).items() if not k.startswith("_")}
    write_json_atomic(
        run_dir / "run_config.json",
        config_payload | {
            "methods": methods,
            "run_name": run_name,
        },
    )

    print(f"[Load] dataset=Video-MME duration={args.duration} tsv={args.videomme_tsv}", flush=True)
    data_root, all_records = load_videomme_records(args.videomme_tsv)
    records = select_records(all_records, args)
    print(f"[Load] selected_records={len(records)} unique_videos={len({str(r['video']) for r in records})}", flush=True)

    print(f"[Load] model={args.model_path}", flush=True)
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    device_map: Any = {"": 0} if args.device_map == "cuda:0" else args.device_map
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype="auto",
        device_map=device_map,
        attn_implementation="flash_attention_2",
        trust_remote_code=True,
    )
    model.eval()
    patch_visual_fastpath(model)
    patch_decode_rope(model)
    patch_language_mlp_chunk(model)
    patch_language_norm_chunk(model)
    original_forwards = snapshot_attention_forwards(model)

    method_completed = {
        method: load_completed_indices(run_dir / method / "predictions.jsonl") if args.resume else set()
        for method in methods
    }
    producer_records = [
        record for record in records
        if any(int(record["index"]) not in method_completed[method] for method in methods)
    ]

    q: queue.Queue = queue.Queue(maxsize=max(1, int(args.queue_size)))
    producer = threading.Thread(
        target=producer_loop,
        args=(q, processor, data_root, producer_records, args),
        daemon=True,
    )
    producer.start()

    processed = 0
    while True:
        item = q.get()
        if isinstance(item, StopItem):
            break
        assert isinstance(item, PreprocessedSample)
        processed += 1
        rec_idx = int(item.record["index"])
        print(
            f"[Sample] {processed}/{len(producer_records)} index={rec_idx} "
            f"video={item.record['video']} seq_len={item.seq_len} preprocess={item.preprocess_s:.2f}s",
            flush=True,
        )
        for method in methods:
            method_dir = run_dir / method
            pred_path = method_dir / "predictions.jsonl"
            if rec_idx in method_completed[method]:
                print(f"[Skip] method={method} index={rec_idx}", flush=True)
                continue
            started = time.time()
            prediction = None
            error = item.error
            error_traceback = item.traceback
            try:
                if error is None:
                    configure_method(method, model, original_forwards, item, args)
                    prediction = generate_for_sample(model, processor.tokenizer, item, args)
                    torch.cuda.synchronize()
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                error_traceback = traceback.format_exc()
            finally:
                restore_attention_forwards(model, original_forwards)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            generate_s = time.time() - started
            result = record_result(method, item, prediction, generate_s, error, error_traceback)
            append_jsonl(pred_path, result)
            method_completed[method].add(rec_idx)
            print(
                f"[Result] method={method} index={rec_idx} correct={result['correct']} "
                f"pred={result['extracted_choice'] or '-'} answer={result['answer']} "
                f"generate={generate_s:.2f}s error={error or '-'}",
                flush=True,
            )
            summarize_method(method_dir)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

    producer.join()
    restore_attention_forwards(model, original_forwards)
    for method in methods:
        summary = summarize_method(run_dir / method)
        print(f"[Summary] method={method} accuracy={summary['accuracy']:.4f} n={summary['successful_records']}", flush=True)
    print(f"[Done] output_root={run_dir}", flush=True)


if __name__ == "__main__":
    main()
