"""RULER v1ns scoring and ChatGLM cache compatibility from the archived evaluator."""
import csv
import json
import os
import re
from pathlib import Path
from types import MethodType

import torch

TASKS = [
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
    "vt",
    "cwe",
    "fwe",
    "qa_1",
    "qa_2",
]
OFFICIAL_V1NS_TOKENS_TO_GENERATE = 4096
NIAH_MULTIVALUE_TOKENS_TO_GENERATE = 128
MATCH_TYPES = {
    "niah": "all",
    "vt": "all",
    "cwe": "all",
    "fwe": "all",
    "qa": "part",
}


def patch_chatglm_generation_compat(model):
    config = getattr(model, "config", None)
    if getattr(config, "model_type", None) != "chatglm":
        return
    try:
        getattr(model, "_extract_past_from_model_output")
        return
    except AttributeError:
        pass

    def _extract_past_from_model_output(self, outputs, standardize_cache_format=False):
        if hasattr(outputs, "past_key_values"):
            return "past_key_values", outputs.past_key_values
        if isinstance(outputs, dict):
            return "past_key_values", outputs.get("past_key_values")
        return "past_key_values", None

    model._extract_past_from_model_output = _extract_past_from_model_output.__get__(model, model.__class__)
    print("[model] patched ChatGLM generation cache compatibility", flush=True)


def _normalize_chatglm_kv_cache(kv_cache):
    if kv_cache is None:
        return None
    if torch.is_tensor(kv_cache):
        if kv_cache.ndim >= 2 and kv_cache.shape[0] == 1 and kv_cache.shape[1] == 2:
            kv_cache = kv_cache.squeeze(0)
        if kv_cache.ndim >= 1 and kv_cache.shape[0] == 2:
            return kv_cache[0], kv_cache[1]
        return kv_cache
    if isinstance(kv_cache, (list, tuple)):
        if len(kv_cache) == 2:
            cache_k, cache_v = kv_cache
            if cache_k is None or cache_v is None:
                return None
            return cache_k, cache_v
        if len(kv_cache) == 1:
            return _normalize_chatglm_kv_cache(kv_cache[0])
    return kv_cache


def patch_chatglm_attention_cache_compat(model):
    config = getattr(model, "config", None)
    if getattr(config, "model_type", None) != "chatglm":
        return

    layers = getattr(getattr(getattr(model, "transformer", None), "encoder", None), "layers", None)
    if layers is None:
        return

    patched = 0
    for layer in layers:
        attention = getattr(layer, "self_attention", None)
        if attention is None or getattr(attention, "_cache_compat_patched", False):
            continue

        original_forward = attention.forward

        def _forward_with_cache_compat(self, *args, __orig_forward=original_forward, **kwargs):
            if "kv_cache" in kwargs:
                kwargs["kv_cache"] = _normalize_chatglm_kv_cache(kwargs["kv_cache"])
            elif len(args) >= 4:
                args = list(args)
                args[3] = _normalize_chatglm_kv_cache(args[3])
                args = tuple(args)
            return __orig_forward(*args, **kwargs)

        attention.forward = MethodType(_forward_with_cache_compat, attention)
        attention._cache_compat_patched = True
        patched += 1

    if patched:
        print(f"[model] patched ChatGLM attention cache compatibility on {patched} layers", flush=True)


def generate_task(model, tokenizer, source, destination, *, count, max_new_tokens, description):
    """Generate the first count rows from a packaged RULER task."""
    import gzip
    from itertools import islice

    from tqdm import tqdm

    device = next(model.parameters()).device
    with gzip.open(source, "rt", encoding="utf-8") as inputs:
        samples = [json.loads(line) for line in islice(inputs, count)]
    if len(samples) != count:
        raise ValueError(f"{source} has {len(samples)} rows in the selected slice")
    with destination.open("w", encoding="utf-8") as handle:
        for position, record in enumerate(tqdm(samples, desc=description)):
            question = record.pop("question")
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True,
            )
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
            with torch.inference_mode():
                output = model.generate(
                    **inputs, do_sample=False, max_new_tokens=max_new_tokens,
                    use_cache=True, pad_token_id=tokenizer.pad_token_id,
                )
            generated_ids = output[0, inputs.input_ids.shape[-1]:]
            generation = tokenizer.decode(generated_ids, skip_special_tokens=True)
            record.update(
                sample_position=position, generation=generation, prompt_tokens=inputs.input_ids.shape[-1],
                generated_tokens=int(generated_ids.numel()),
            )
            handle.write(json.dumps(record) + "\n")


def eval_ruler_file(path: Path, match_type: str):
    np_pattern = re.compile(r"[\x00-\x1f]")
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)
            generation = sample["generation"]
            predicted_answer = np_pattern.sub("\n", generation.strip()).strip()
            refs = sample["expected_answer"]
            if match_type == "all":
                score = sum(1.0 if ref.lower() in generation.lower() else 0.0 for ref in refs) / len(refs)
            elif match_type == "part":
                score = max(1.0 if ref.lower() in generation.lower() else 0.0 for ref in refs)
            else:
                raise ValueError(f"Unsupported RULER match_type: {match_type}")
            sample["is_correct"] = score
            sample["predicted_answer"] = predicted_answer
            rows.append(sample)

    tmp_path = path.with_name(path.name + "-tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for sample in rows:
            f.write(json.dumps(sample) + "\n")
    os.replace(tmp_path, path)


def evaluate_setup(out_setup_dir: Path, tasks):
    scores = {}
    nulls = {}
    for task in tasks:
        path = out_setup_dir / f"{task}.jsonl"
        short_name = task.split("_")[0]
        match_type = MATCH_TYPES[short_name]
        eval_ruler_file(path, match_type)
        values = []
        empty = 0
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                generation = item.get("generation", "")
                empty += int(len(generation.strip()) == 0)
                values.append(float(item["is_correct"]))
        if not values:
            raise RuntimeError(f"No predictions found for {task} in {out_setup_dir}")
        scores[task] = round(sum(values) / len(values) * 100, 2)
        nulls[task] = f"{empty}/{len(values)}"

    with (out_setup_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Tasks"] + tasks)
        writer.writerow(["Score"] + [scores[t] for t in tasks])
        writer.writerow(["Nulls"] + [nulls[t] for t in tasks])
        writer.writerow(["Average"] + [round(sum(scores.values()) / len(scores), 2)])

    return round(sum(scores.values()) / len(scores), 2)


