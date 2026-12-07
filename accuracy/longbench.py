"""Run the archived zero-shot LongBench v2 protocol."""
import json
import re
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from methods import ROOT, load, options

CONTEXT_LIMIT = 120000
NEW_TOKENS = 128


def extract_answer(response: str | None) -> str | None:
    if not response:
        return None
    text = response.replace("*", "")
    for pattern in (
        r"The correct answer is \(([A-D])\)",
        r"The correct answer is ([A-D])",
    ):
        match = re.search(pattern, text)
        if match:
            return match.group(1)
    return None


def fill_prompt(template: str, item: dict[str, Any], context: str) -> str:
    return (
        template.replace("$DOC$", context.strip())
        .replace("$Q$", item["question"].strip())
        .replace("$C_A$", item["choice_A"].strip())
        .replace("$C_B$", item["choice_B"].strip())
        .replace("$C_C$", item["choice_C"].strip())
        .replace("$C_D$", item["choice_D"].strip())
    )


def apply_chat_template(prompt: str, tokenizer, enabled: bool) -> str:
    if not enabled:
        return prompt
    if not hasattr(tokenizer, "apply_chat_template") or tokenizer.chat_template is None:
        return prompt
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def build_model_inputs(prompt: str, tokenizer, max_len: int | None) -> tuple[dict[str, Any], int]:
    encoded = tokenizer(prompt, truncation=False, return_tensors="pt")
    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask")
    original_len = int(input_ids.shape[-1])

    if max_len is not None and original_len > max_len:
        half = max_len // 2
        input_ids = torch.cat([input_ids[:, :half], input_ids[:, -half:]], dim=-1)
        if attention_mask is not None:
            attention_mask = torch.cat([attention_mask[:, :half], attention_mask[:, -half:]], dim=-1)

    model_inputs = {"input_ids": input_ids}
    if attention_mask is not None:
        model_inputs["attention_mask"] = attention_mask
    return model_inputs, original_len


def run_chatglm_cached_generation(
    encoded: dict[str, Any],
    model,
    tokenizer,
    context_length: int,
) -> tuple[str, int]:
    input_ids = encoded["input_ids"]
    position_ids = model.transformer.get_position_ids(input_ids, device=input_ids.device)
    eos_token_id = getattr(model.generation_config, "eos_token_id", None) or tokenizer.eos_token_id
    if eos_token_id is None:
        eos_ids: set[int] = set()
    elif isinstance(eos_token_id, int):
        eos_ids = {eos_token_id}
    else:
        eos_ids = {int(token_id) for token_id in eos_token_id}

    past_key_values = None
    next_input_ids = input_ids
    next_position_ids = position_ids
    generated: list[int] = []

    with torch.no_grad():
        for step in range(NEW_TOKENS):
            outputs = model(
                input_ids=next_input_ids,
                position_ids=next_position_ids,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
                return_last_logit=True,
            )
            logits = outputs.logits[:, -1, :]
            next_token = torch.argmax(logits, dim=-1, keepdim=True)

            token_id = int(next_token.item())
            generated.append(token_id)
            past_key_values = outputs.past_key_values
            if token_id in eos_ids:
                break

            next_input_ids = next_token
            next_position_ids = torch.full(
                (input_ids.shape[0], 1),
                context_length + step,
                dtype=torch.long,
                device=input_ids.device,
            )

    response = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return response, context_length


def summarize_run(output_path: Path) -> dict[str, Any]:
    rows = []
    with output_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))

    total = len(rows)
    pred_none = sum(1 for row in rows if row.get("pred") is None)
    correct = sum(1 for row in rows if row.get("judge"))
    buckets = {
        "easy": [row for row in rows if row["difficulty"] == "easy"],
        "hard": [row for row in rows if row["difficulty"] == "hard"],
        "short": [row for row in rows if row["length"] == "short"],
        "medium": [row for row in rows if row["length"] == "medium"],
        "long": [row for row in rows if row["length"] == "long"],
    }

    def pct(group: list[dict[str, Any]]) -> float:
        if not group:
            return 0.0
        return round(100.0 * sum(1 for row in group if row.get("judge")) / len(group), 1)

    return {
        "output_path": str(output_path),
        "num_samples": total,
        "overall": pct(rows),
        "easy": pct(buckets["easy"]),
        "hard": pct(buckets["hard"]),
        "short": pct(buckets["short"]),
        "medium": pct(buckets["medium"]),
        "long": pct(buckets["long"]),
        "valid_prediction_rate": round(100.0 * (total - pred_none) / total, 1) if total else 0.0,
        "pred_none": pred_none,
        "correct": correct,
    }



def generate(model_inputs, model, tokenizer):
    device = next(model.parameters()).device
    encoded = {key: value.to(device) for key, value in model_inputs.items()}
    width = encoded["input_ids"].shape[-1]
    if model.__class__.__name__ == "ChatGLMForConditionalGeneration":
        return run_chatglm_cached_generation(encoded, model, tokenizer, width)[0]
    with torch.inference_mode():
        output = model.generate(
            **encoded, max_new_tokens=NEW_TOKENS, do_sample=False, num_beams=1,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )[0]
    return tokenizer.decode(output[width:], skip_special_tokens=True).strip()


def evaluate(job, out):
    from datasets import Dataset, load_dataset

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    if job["arrow"]:
        dataset = Dataset.from_file(job["arrow"])
    else:
        dataset = load_dataset(
            "THUDM/LongBench-v2", split="train",
            revision="2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9",
        )
    if len(dataset) < job["limit"]:
        raise RuntimeError(f"Expected {job['limit']} LongBench examples, got {len(dataset)}")
    samples = dataset.select(range(job["limit"]))
    key, method = job["model"], job["method"]
    config = options("longbenchv2", key, method, vs_score_mode=job["vs_score_mode"])
    model, tokenizer = load(key, job["checkpoint"], method, config, "longbenchv2")
    template = (ROOT / "prompts" / "0shot.txt").read_text(encoding="utf-8")
    predictions = out / "predictions.jsonl"
    with predictions.open("w", encoding="utf-8", buffering=1) as handle:
        for item in tqdm(samples, desc=f"LongBench v2 {method}"):
            prompt = fill_prompt(template, item, item["context"])
            chat = apply_chat_template(prompt, tokenizer, True)
            inputs, original = build_model_inputs(chat, tokenizer, CONTEXT_LIMIT)
            response = generate(inputs, model, tokenizer)
            pred = extract_answer(response)
            record = {key: item[key] for key in ("_id", "domain", "sub_domain", "difficulty", "length", "answer")}
            record.update(
                response=response, pred=pred, judge=pred == item["answer"],
                prompt_tokens=inputs["input_ids"].shape[-1], original_prompt_tokens=original,
            )
            handle.write(json.dumps(record) + "\n")
    summary = summarize_run(predictions)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"LongBench v2 accuracy {summary['overall']:.1f} ({summary['num_samples']} examples)", flush=True)
