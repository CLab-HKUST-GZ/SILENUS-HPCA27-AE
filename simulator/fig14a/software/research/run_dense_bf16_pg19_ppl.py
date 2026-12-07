#!/usr/bin/env python3
"""Evaluate PG19 PPL with original dense BF16 attention.

For 128K contexts this runner chunks LlamaMLP to reduce peak memory.
It uses the original flash-attn BF16 attention path.
"""

from __future__ import annotations

import argparse
import functools
import gc
import math
import os
import time
import types
from typing import Iterable

import torch
import torch.nn.functional as F
from datasets import DownloadConfig, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from block_llama import (
    MLP_CHUNK_SIZE,
    MLP_CHUNK_THRESHOLD,
    _chunked_mlp_forward,
)

print = functools.partial(print, flush=True)
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", default=__import__("os").environ.get("LLAMA_MODEL", "models/llama"))
    parser.add_argument("--dataset", default="emozilla/pg19-test")
    parser.add_argument("--dataset_config", default="default")
    parser.add_argument("--split", default="test")
    parser.add_argument("--dataset_cache_dir", default=None)
    parser.add_argument("--dataset_local_only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seq_len", type=int, default=131072)
    parser.add_argument("--max_samples", type=int, default=1)
    parser.add_argument("--loss_chunk_size", type=int, default=512)
    parser.add_argument("--attn_implementation", default="flash_attention_2")
    return parser.parse_args()


def load_eval_dataset(args):
    load_kwargs = {
        "split": args.split,
        "cache_dir": args.dataset_cache_dir,
    }
    if args.dataset_local_only:
        load_kwargs["download_config"] = DownloadConfig(local_files_only=True)
        load_kwargs["download_mode"] = "reuse_dataset_if_exists"
    return load_dataset(args.dataset, args.dataset_config, **load_kwargs)


def collect_chunks(dataset, tokenizer, seq_len: int, max_samples: int) -> Iterable[torch.Tensor]:
    emitted = 0
    for item in dataset:
        text = item.get("text", "")
        if not text.strip():
            continue
        ids = tokenizer(text, return_tensors="pt").input_ids
        n_chunks = ids.shape[1] // seq_len
        for idx in range(n_chunks):
            yield ids[:, idx * seq_len:(idx + 1) * seq_len].contiguous()
            emitted += 1
            if max_samples > 0 and emitted >= max_samples:
                return


def patch_chunked_mlp_only(model):
    mlp_count = 0
    for _, module in model.named_modules():
        if module.__class__.__name__ == "LlamaMLP":
            module.forward = types.MethodType(_chunked_mlp_forward, module)
            mlp_count += 1
    print(
        f"[Dense BF16] patched {mlp_count} LlamaMLP layers only "
        f"(chunk_size={MLP_CHUNK_SIZE}, threshold={MLP_CHUNK_THRESHOLD}); attention remains dense"
    )
    return model


@torch.no_grad()
def eval_chunk_nll(model, input_chunk: torch.Tensor, loss_chunk_size: int):
    outputs = model.model(input_chunk)
    hidden = outputs[0]
    shift_hidden = hidden[:, :-1, :]
    shift_labels = input_chunk[:, 1:]
    del outputs, hidden

    total_nll = 0.0
    total_tokens = 0
    for start in range(0, shift_hidden.shape[1], loss_chunk_size):
        end = min(start + loss_chunk_size, shift_hidden.shape[1])
        logits = model.lm_head(shift_hidden[:, start:end, :]).float()
        labels = shift_labels[:, start:end]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            reduction="sum",
        )
        total_nll += loss.item()
        total_tokens += labels.numel()
        del logits, labels, loss

    del shift_hidden, shift_labels
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return total_nll, total_tokens


@torch.no_grad()
def evaluate_ppl(model, tokenizer, dataset, *, seq_len: int, max_samples: int, loss_chunk_size: int):
    device = next(model.parameters()).device
    total_nll = 0.0
    total_tokens = 0
    total_chunks = 0
    elapsed = 0.0

    for chunk in collect_chunks(dataset, tokenizer, seq_len, max_samples):
        chunk = chunk.to(device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        nll, tokens = eval_chunk_nll(model, chunk, loss_chunk_size)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed += time.perf_counter() - start
        total_nll += nll
        total_tokens += tokens
        total_chunks += 1
        ppl = math.exp(total_nll / total_tokens) if total_tokens else float("inf")
        print(f"  chunk={total_chunks} running_ppl={ppl:.4f} tokens={total_tokens} elapsed_s={elapsed:.2f}")
        del chunk
        if max_samples > 0 and total_chunks >= max_samples:
            break

    if total_tokens == 0:
        return float("inf"), total_chunks, elapsed
    return math.exp(total_nll / total_tokens), total_chunks, elapsed


def main():
    args = parse_args()
    print(f"Loading tokenizer: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=True)
    print(f"Loading dataset: {args.dataset}/{args.split}")
    dataset = load_eval_dataset(args)

    print(f"Loading model: {args.model_path}")
    print(f"[Dense BF16] attn_implementation={args.attn_implementation}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
        trust_remote_code=True,
        attn_implementation=args.attn_implementation,
    )
    model.eval()
    patch_chunked_mlp_only(model)

    ppl, chunks, elapsed = evaluate_ppl(
        model,
        tokenizer,
        dataset,
        seq_len=args.seq_len,
        max_samples=args.max_samples,
        loss_chunk_size=args.loss_chunk_size,
    )
    print(f"[result] mode=dense_bf16 ppl={ppl:.4f} chunks={chunks} elapsed_s={elapsed:.2f}")


if __name__ == "__main__":
    main()
