"""Shared GLM prompt samples for SILENUS and baseline measurements."""
import hashlib
import json
from pathlib import Path

ALIGNED_LENGTHS = {4096: 4096, 65536: 65408, 131072: 130560}

def load_ruler_sample(tokenizer, bucket, row_index, jsonl_path, native_4k=True, exact_length=None):
    path = Path(jsonl_path)
    if row_index < 0:
        raise ValueError("prompt row index must be nonnegative")
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            if index == row_index:
                row = json.loads(line)
                break
        else:
            raise ValueError(f"{path} has no row {row_index}")
    text = row.get("question") or (row.get("input", "") + row.get("prompt_suffix", ""))
    ids = tokenizer(text, return_tensors="pt").input_ids
    tokenized = ids.shape[1]
    if exact_length is None and bucket == 4096 and native_4k and tokenized > 4096:
        raise ValueError(f"Native prompt 4K sample has {tokenized} tokens: {path}:{row_index}")
    target = ALIGNED_LENGTHS[bucket]
    usable = min(target, tokenized // 128 * 128)
    if not native_4k and usable != target:
        raise ValueError(f"prompt row {row_index} has {tokenized} tokens, need {target}")
    if not usable:
        raise ValueError(f"Empty aligned prompt sample {path}:{row_index}")
    if exact_length is not None:
        if exact_length <= 0 or exact_length % 128 or exact_length > target or exact_length > tokenized:
            raise ValueError(f"Requested GLM prefix {exact_length} is incompatible with bucket {bucket}, {tokenized} tokens")
        usable = exact_length
        removed = 0
        ids = ids[:, :usable].contiguous()
    elif bucket == 4096 and native_4k and usable < tokenized:
        # Keep ChatGLM's two leading special tokens and the complete question suffix.
        removed = tokenized - usable
        import torch
        ids = torch.cat((ids[:, :2], ids[:, 2 + removed:]), dim=1).contiguous()
    else:
        removed = 0
        ids = ids[:, :usable].contiguous()
    return ids, {
        "sample_id": row["sample_id"], "tokenized_length": tokenized,
        "seq_len": usable, "aligned_seq_len": usable,
        **({"prefix_length_rule": "Llama replay", "dropped_trailing_tokens": tokenized - usable}
           if exact_length is not None else
           ({"dropped_leading_context_tokens": removed} if bucket == 4096 and native_4k else {})),
        "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "token_sha256": hashlib.sha256(ids.numpy().astype("<i8", copy=False).tobytes()).hexdigest(),
    }
