"""Evaluate PG-19 test perplexity using the archived chunk and loss protocol."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn.functional as F

from methods import load, options

from methods import get_qwen_language_model

def collect_chunks(dataset: Any, tokenizer: Any, seq_len: int, max_samples: int, sample_start: int) -> Iterable[tuple[int, torch.Tensor, dict[str, Any]]]:
    emitted = 0
    seen = 0
    for doc_idx, item in enumerate(dataset):
        text = item.get("text", "")
        if not text.strip():
            continue
        ids = tokenizer(text, return_tensors="pt").input_ids
        n_chunks = ids.shape[1] // seq_len
        for chunk_idx in range(n_chunks):
            global_idx = seen
            seen += 1
            if global_idx < sample_start:
                continue
            meta = {
                "doc_index": doc_idx,
                "chunk_in_doc": chunk_idx,
                "short_book_title": item.get("short_book_title", f"doc_{doc_idx}"),
                "doc_tokens": int(ids.shape[1]),
            }
            yield global_idx, ids[:, chunk_idx * seq_len : (chunk_idx + 1) * seq_len].contiguous(), meta
            emitted += 1
            if max_samples > 0 and emitted >= max_samples:
                return


@torch.no_grad()
def eval_llama_like(model: Any, input_chunk: torch.Tensor, loss_chunk_size: int) -> tuple[float, int]:
    outputs = model.model(input_ids=input_chunk, use_cache=False, return_dict=True)
    hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
    return eval_loss_from_hidden(model.lm_head, hidden, input_chunk, loss_chunk_size)


@torch.no_grad()
def eval_glm(model: Any, input_chunk: torch.Tensor, loss_chunk_size: int) -> tuple[float, int]:
    outputs = model.transformer(input_ids=input_chunk, use_cache=False, return_dict=True)
    hidden = outputs.last_hidden_state
    return eval_loss_from_hidden(model.transformer.output_layer, hidden, input_chunk, loss_chunk_size)


@torch.no_grad()
def eval_qwen3_vl(model: Any, input_chunk: torch.Tensor, loss_chunk_size: int) -> tuple[float, int]:
    lang = get_qwen_language_model(model)
    outputs = lang(input_ids=input_chunk, use_cache=False, return_dict=True)
    hidden = outputs.last_hidden_state
    lm_head = getattr(model, "lm_head", None) or getattr(lang, "lm_head", None)
    if lm_head is None:
        raise RuntimeError("Could not locate Qwen3-VL lm_head")
    return eval_loss_from_hidden(lm_head, hidden, input_chunk, loss_chunk_size)


@torch.no_grad()
def eval_loss_from_hidden(lm_head: Any, hidden: torch.Tensor, input_chunk: torch.Tensor, loss_chunk_size: int) -> tuple[float, int]:
    shift_hidden = hidden[:, :-1, :]
    shift_labels = input_chunk[:, 1:]
    del hidden

    total_nll = 0.0
    total_tokens = 0
    for start in range(0, shift_hidden.shape[1], loss_chunk_size):
        end = min(start + loss_chunk_size, shift_hidden.shape[1])
        logits = lm_head(shift_hidden[:, start:end, :]).float()
        labels = shift_labels[:, start:end]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum")
        total_nll += float(loss.item())
        total_tokens += int(labels.numel())
        del logits, labels, loss
    del shift_hidden, shift_labels
    cleanup_cuda()
    return total_nll, total_tokens


def evaluate_one_sample(model: Any, model_key: str, chunk: torch.Tensor, loss_chunk_size: int) -> tuple[float, int, float]:
    device = next(model.parameters()).device
    chunk = chunk.to(device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    if model_key == "glm":
        nll, tokens = eval_glm(model, chunk, loss_chunk_size)
    elif model_key == "qwen3_vl":
        nll, tokens = eval_qwen3_vl(model, chunk, loss_chunk_size)
    else:
        nll, tokens = eval_llama_like(model, chunk, loss_chunk_size)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    del chunk
    cleanup_cuda()
    return nll, tokens, elapsed



def cleanup_cuda():
    import gc

    gc.collect()
    torch.cuda.empty_cache()


def evaluate(job, out):
    from datasets import load_dataset

    key = job["model"]
    method = job["method"]
    dataset = load_dataset(
        "emozilla/pg19-test", "default", split="test",
        revision="c5e39bf32e33f9111323aa68d7d9000d22722035",
    )
    config = options("ppl", key, method, vs_score_mode=job["vs_score_mode"])
    model, tokenizer = load(key, job["checkpoint"], method, config, "ppl")
    chunk_size = 512 if key == "llama" else 256
    count = total_tokens = 0
    total_nll = 0.0
    with (out / "samples.jsonl").open("w", encoding="utf-8", buffering=1) as handle:
        for index, ids, meta in collect_chunks(dataset, tokenizer, 131072, job["limit"], 0):
            nll, tokens, elapsed = evaluate_one_sample(model, "qwen3_vl" if key == "qwen" else key, ids, chunk_size)
            count += 1
            total_nll += nll
            total_tokens += tokens
            handle.write(json.dumps({
                "sample_index": index, **meta, "tokens": tokens, "nll": nll,
                "ppl": math.exp(nll / tokens), "elapsed_s": elapsed,
            }) + "\n")
            print(f"PG-19 sample {index} perplexity {math.exp(nll / tokens):.4f}", flush=True)
    if count != job["limit"]:
        raise RuntimeError(f"Expected {job['limit']} PG-19 chunks, got {count}")
    result = {"samples": count, "tokens": total_tokens, "nll": total_nll, "ppl": math.exp(total_nll / total_tokens)}
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"PG-19 perplexity {result['ppl']:.4f}", flush=True)

