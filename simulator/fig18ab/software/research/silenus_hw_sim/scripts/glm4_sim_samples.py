"""Shared GLM RULER samples for SILENUS and baseline measurements."""
import hashlib
import json
from pathlib import Path

RULER = Path(__file__).resolve().parents[2] / "FlashPrefill/official_ruler_v1ns"
PAPER_ROWS = {4096: (0, 1, 2, 3, 4), 131072: (0, 1, 3, 4, 6)}

def load_ruler_sample(tokenizer, bucket, row_index=0, jsonl_path=None, native_4k=True, exact_length=None):
    source_bucket = 65536 if bucket == 65536 else (4096 if bucket == 4096 and native_4k else 131072)
    path = Path(jsonl_path) if jsonl_path else (
        RULER / f"data_glm4_sparse_block16_meanqk_dynamic_fixed_init_{source_bucket}"
        / "ruler" / f"glm4_9b_chat_1m_v1ns_{source_bucket}" / "niah_multikey_3/test.jsonl"
    )
    if row_index < 0:
        raise ValueError("RULER row index must be nonnegative")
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
        raise ValueError(f"Native RULER 4K sample has {tokenized} tokens: {path}:{row_index}")
    target = {4096: 4096, 65536: 65408, 131072: 130560}[bucket]
    usable = min(target, tokenized // 128 * 128)
    if bucket in PAPER_ROWS and not native_4k and usable != target:
        raise ValueError(f"RULER row {row_index} has {tokenized} tokens, need {target}")
    if not usable:
        raise ValueError(f"Empty aligned RULER sample {path}:{row_index}")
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
        "dataset": "ruler", "task": "niah_multikey_3", "jsonl_path": str(path),
        "row_index": row_index, "ruler_index": row["index"],
        "declared_length": row.get("length"), "tokenized_length": tokenized,
        "seq_len": usable, "aligned_seq_len": usable,
        **({"prefix_length_rule": "Llama replay", "dropped_trailing_tokens": tokenized - usable}
           if exact_length is not None else
           ({"dropped_leading_context_tokens": removed} if bucket == 4096 and native_4k else {})),
        "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "token_sha256": hashlib.sha256(ids.numpy().astype("<i8", copy=False).tobytes()).hexdigest(),
    }
