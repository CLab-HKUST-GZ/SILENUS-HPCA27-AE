"""Capture masks from the original Qwen3.5 prefill kernel on the packaged text."""
import argparse
import fcntl
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
import torch
from transformers import AutoTokenizer

SIM = Path(os.environ["AE_SIM"])
ROOT = SIM.parent
ADAPTER = ROOT / "FlashPrefill/ruler/models/qwen35_sparse.py"
MODEL = Path(os.environ["QWEN35_MODEL"])
SEARCH = ROOT / "qwen35_sparse_attention_search"
CONFIGS = {
    "sparse": SEARCH / "0p8b_debug_layers/sparse.json",
    "hybrid": SEARCH / "0p8b_mix_first_last_dense/hybrid.json",
}
MAGIC = 0x51333554
CHUNK = 128
SAMPLE_ID = 1
LENGTH = 131072


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def read_adapter():
    spec = importlib.util.spec_from_file_location("table2_qwen35_adapter", ADAPTER)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    return adapter


def sample(tokenizer, limit):
    record = json.loads((Path(os.environ["AE_PACKAGE"]) / "inputs/text/sample1.json").read_text())
    text_hash = sha256(record["text"].encode()).hexdigest()
    reference = json.loads((Path(os.environ["AE_PACKAGE"]) / "inputs/archived/paired_input.json").read_text())["sample"]
    if reference["sample_id"] != SAMPLE_ID or reference["text_sha256"] != text_hash:
        raise ValueError("Packaged text differs from the Llama replay")
    tokens = tokenizer(record["text"], return_tensors="pt", verbose=False).input_ids
    length = min(tokens.shape[-1] // 128 * 128, limit)
    if length < min(130000, limit):
        raise ValueError(f"Sample {SAMPLE_ID} has only {tokens.shape[-1]} Qwen tokens")
    ids = tokens[:, :length].contiguous()
    token_hash = sha256(ids.numpy().astype("<i8", copy=False).tobytes()).hexdigest()
    manifest = json.loads((Path(os.environ["AE_PACKAGE"]) / "inputs/text/qwen35/sample1.json").read_text())
    if limit == LENGTH and (length, token_hash) != (manifest["seq_len"], manifest["token_sha256"]):
        raise ValueError("Qwen3.5 tokens differ from the packaged model input")
    return ids, {
        "sample_id": SAMPLE_ID, "tokenized_length": tokens.shape[-1],
        "token_begin": 0, "token_end": length, "text_sha256": text_hash,
        "token_sha256": token_hash,
    }


def prelim_counts(adapter, q, k, triplet, blocks, block_size):
    """Replay calibrated AMBS prefix selection with Qwen's own forced blocks."""
    q_mean = q.reshape(blocks, block_size, -1).float().mean(1)
    k_mean = k.reshape(blocks, block_size, -1).float().mean(1)
    base, long, fat = triplet
    counts = []
    for start in range(0, blocks, CHUNK):
        end = min(start + CHUNK, blocks)
        rows = torch.arange(start, end, device=q.device)[:, None]
        cols = torch.arange(end, device=q.device)[None, :]
        causal = cols <= rows
        scores = (q_mean[start:end] @ k_mean[:end].T) / math.sqrt(q.shape[-1])
        scores = scores.masked_fill(~causal, float("-inf"))
        valid = (rows + 1).float()
        mean = scores.masked_fill(~causal, 0.0).sum(-1, keepdim=True) / valid
        gap = (scores.amax(-1, keepdim=True) - mean).clamp_min(0.0)
        margin = base + long * valid.log() + fat * (1.25 * gap)
        keep = (scores.cummax(-1).values - scores) <= margin
        keep |= cols < adapter.FORCE_FIRST_BLOCKS
        keep |= cols >= (rows - (adapter.FORCE_LAST_BLOCKS - 1)).clamp_min(0)
        keep |= rows >= blocks - adapter.FORCE_LAST_ROWS
        counts.append((keep & causal).sum())
    return torch.stack(counts).cpu().numpy().astype("<u4", copy=False)

def cpu_sparse_attention(q, k, v, indices, counts, output, block_size):
    """Propagate the original selected blocks through BF16 CPU SDPA."""
    _, heads, seq, _ = q.shape
    key_tokens = torch.arange(seq)
    for token_start in range(0, seq, 128):
        token_end = min(token_start + 128, seq)
        first, stop = token_start // block_size, token_end // block_size
        width = int(counts[:, :, first:stop].max().item())
        idx = indices[:, :, first:stop, :width].long().remainder(stop + 1)
        active = torch.zeros((1, heads, stop - first, stop + 1), dtype=torch.bool)
        active.scatter_(3, idx, True)
        mask = active[:, :, :, :stop].repeat_interleave(block_size, 2).repeat_interleave(block_size, 3)
        mask &= key_tokens[:token_end] <= key_tokens[token_start:token_end, None]
        output[:, :, token_start:token_end] = torch.nn.functional.scaled_dot_product_attention(
            q[:, :, token_start:token_end], k[:, :, :token_end], v[:, :, :token_end], attn_mask=mask,
        )


class CaptureKernel:
    def __init__(self, adapter, folder, layers, block_size, heads):
        self.adapter = adapter
        self.kernel = adapter._block_sparse_kernel
        self.folder = folder
        self.layers = iter(layers)
        self.block_size = block_size
        self.heads = heads
        self.triplets = None
        self.seen = []

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def capture(*args, **kwargs):
            q, k, v, _, _, row_counts, block_indices, output = args[:8]
            layer = next(self.layers)
            batch, heads, seq_len, head_dim = q.shape
            blocks = seq_len // self.block_size
            if batch != 1 or heads != self.heads or blocks % 8 or len(self.triplets) != heads:
                raise ValueError("Unexpected full-attention kernel dimensions")
            path = self.folder / f"layer_{layer:02}.mask"
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as stream:
                stream.write(struct.pack("<7I", MAGIC, 1, seq_len, layer, heads, head_dim, CHUNK))
                for head in range(heads):
                    counts = row_counts[0, head].cpu().numpy().astype("<u4", copy=False)
                    counts.tofile(stream)
                    prelim = prelim_counts(self.adapter, q[0, head], k[0, head], self.triplets[head],
                                           blocks, self.block_size)
                    prelim.tofile(stream)
                    for start in range(0, blocks, CHUNK):
                        stop = min(blocks, start + CHUNK)
                        width = int(counts[start:stop].max())
                        indices = block_indices[0, head, start:stop, :width].long().remainder(blocks + 1)
                        selected = torch.zeros((stop - start, blocks + 1), dtype=torch.bool, device=q.device)
                        selected.scatter_(1, indices, True)
                        bits = selected[:, :blocks].reshape((stop - start) // 8, 8, blocks)
                        packed = np.packbits(bits.permute(0, 2, 1).cpu().numpy(), axis=-1, bitorder="little")
                        packed.tofile(stream)
            if q.is_cuda:
                result = launch(*args, **kwargs)
                torch.cuda.synchronize()
            else:
                result = cpu_sparse_attention(q, k, v, block_indices, row_counts, output, self.block_size)
            tmp.replace(path)
            self.seen.append(layer)
            print(f"Captured layer {layer} with {heads} native masks", flush=True)
            return result

        return capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=CONFIGS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, default=LENGTH)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.tokens < 128 or args.tokens > LENGTH or args.tokens % 128:
        raise ValueError("Token limit must be a multiple of 128, up to 131072")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Another capture job owns {args.output}", flush=True)
            return
        if (args.output / "complete.json").is_file():
            print(f"Capture already complete: {args.output}", flush=True)
            return
        capture_masks(args)


def capture_masks(args):
    sparse_config = CONFIGS[args.mode]
    protected = {str(path): digest(path) for path in (ADAPTER, MODEL / "config.json", *CONFIGS.values())}
    config = json.loads((MODEL / "config.json").read_text())["text_config"]
    attention = json.loads(sparse_config.read_text())
    full = [index for index, kind in enumerate(config["layer_types"]) if kind == "full_attention"]
    dense = [index for index in full if attention[index].get("attention_implementation") == "dense"]
    selected = [index for index in full if index not in dense]
    if dense != ([full[0], full[-1]] if args.mode == "hybrid" else []):
        raise ValueError(f"Unexpected dense layer policy: {dense}")
    heads = config["num_attention_heads"]
    for layer in selected:
        for head in range(heads):
            item = attention[layer][str(head)]
            if item["pattern"] != "block_sparse" or len(item["dynamic_margin_stats"]["dynamic_margin_triplet"]) != 3:
                raise ValueError(f"Invalid block head {layer}:{head}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    ids, meta = sample(tokenizer, args.tokens)
    adapter = read_adapter()
    write_json(args.output / "input.json", {
        "mode": args.mode, "model": str(MODEL), "sparse_config": str(sparse_config),
        "text_config": config, "block_size": adapter.BLOCK_SIZE, "sample": meta,
        "full_layers": full, "dense_layers": dense, "captured_layers": selected, "sha256": protected,
    })
    print(f"{args.mode}: {meta}; full layers {full}, dense layers {dense}", flush=True)
    os.environ["SPARSE_CONFIG_PATH"] = str(sparse_config)
    if args.device == "cpu":
        # CPU Flash SDPA expects expanded KV heads.
        from transformers.integrations import sdpa_attention
        sdpa_attention.use_gqa_in_sdpa = lambda *unused: False
    model = adapter.Qwen35ForCausalLMSparse.from_pretrained(
        str(MODEL), local_files_only=True, attn_implementation="sdpa",
        dtype=torch.bfloat16, device_map={"": 0 if args.device == "cuda" else "cpu"},
    ).eval()
    body = getattr(model.model, "language_model", model.model)
    if [i for i, layer in enumerate(body.layers) if hasattr(layer, "self_attn")] != full:
        raise ValueError("Loaded model does not match configured full-attention layers")
    capture = CaptureKernel(adapter, args.output, selected, adapter.BLOCK_SIZE, heads)
    run = adapter._run_block_sparse

    def with_triplets(q, k, v, triplets, block_size=adapter.BLOCK_SIZE):
        capture.triplets = triplets
        return run(q, k, v, triplets, block_size)

    adapter._block_sparse_kernel = capture
    adapter._run_block_sparse = with_triplets
    try:
        with torch.inference_mode():
            body(input_ids=ids.to(args.device), use_cache=False)
        if args.device == "cuda":
            torch.cuda.synchronize()
    finally:
        adapter._block_sparse_kernel = capture.kernel
        adapter._run_block_sparse = run
        if {path: digest(Path(path)) for path in protected} != protected:
            raise ValueError("Protected file checksum changed")
    if capture.seen != selected:
        raise ValueError("Mask replay finished with missing full-attention layers")
    write_json(args.output / "complete.json", {
        "layers": capture.seen, "sha256_after": protected, "device": args.device,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "torch": torch.__version__, "cuda": torch.version.cuda,
    })


if __name__ == "__main__":
    main()

