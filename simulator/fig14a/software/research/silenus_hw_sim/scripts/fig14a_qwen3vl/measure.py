"""Measure Fig. 14(a) on pinned Qwen3-VL video inputs."""
import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import density_video as density
from trace_io import load_module
from video_input import write_json_atomic

REPO = Path.cwd()
SPARSE = REPO.parent
OUT = Path(os.environ["AE_QWEN_RUN"])
PROFILES = SPARSE / "outputs"

class EndShard(Exception):
    pass

def read(path):
    return json.loads(path.read_text())

def verify(meta):
    for p, digest in meta["protected"].items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Protected file changed: {p}")

def token_count(seq_len):
    return seq_len * (seq_len + 1) // 2

def pair_total(records, seq_len, layer):
    assert len(records) == 32 and {r["head_idx"] for r in records} == set(range(32))
    assert all(r["layer_idx"] == layer and r["causal_elements"] == token_count(seq_len) for r in records)
    return sum(r["active_compute_elements"] for r in records)

def expand_software(q, k, layer, profiles, xattention_threshold):
    length = q.shape[-2]
    rec = {
        "PRISM": density.prism_records(q, k, layer),
        "XAttention": density.xattention_records(q, k, layer, xattention_threshold),
        "MInference": density.minference_records(q, k, layer, profiles, 1),
    }
    return {method: pair_total(rows, length, layer) for method, rows in rec.items()}

def export_block(q, k, layer, head, cfg, exporter):
    length = q.shape[-2]
    blocks = (length + 15) // 16
    pad = blocks * 16 - length
    q = torch.nn.functional.pad(q[:, head], (0, 0, 0, pad))
    k = torch.nn.functional.pad(k[:, head], (0, 0, 0, pad))
    q = q.reshape(blocks, 16, 128).float().mean(dim=1)
    k = k.reshape(blocks, 16, 128).float().mean(dim=1)
    triplet = cfg["dynamic_margin_stats"]["dynamic_margin_triplet"]
    mb, ml, mf = triplet
    pos = torch.arange(blocks, device=q.device)
    mask = torch.empty((1, 1, blocks, blocks), dtype=torch.bool, device=q.device)
    prelim = []
    token_lengths = density._block_lengths(length, 16, q.device)
    active = 0
    for start in range(0, blocks, 128):
        rows = pos[start:start+128]
        allowed = pos[None, :] <= rows[:, None]
        score = (q[start:start+128] @ k.T) * (1.0 / math.sqrt(128))
        mean = score.masked_fill(~allowed, 0.0).sum(dim=-1, keepdim=True) / (rows[:, None] + 1)
        masked = score.masked_fill(~allowed, float("-inf"))
        maximum = masked.amax(dim=-1, keepdim=True)
        gap = (maximum - mean).clamp_min(0.0)
        margin = mb + ml * (rows[:, None] + 1).float().log()
        forced = ((pos[None, :] < 1) | (pos[None, :] >= rows[:, None] - 2) | (rows[:, None] >= blocks - 1))
        keep = ((maximum - masked <= margin + mf * gap) | forced) & allowed
        active += density._block_active_count(keep, rows, token_lengths)
        mask[0, 0, start:start+128] = keep
        prefix = score.cummax(dim=-1).values
        cand = ((prefix - score <= margin + mf * (1.25 * gap)) | forced) & allowed
        assert not torch.any(keep & ~cand).item()
        prelim.append(cand.sum(dtype=torch.int64).item())
    exporter.record_bs_heads(layer, [head], [triplet], mask, length,
                             np.asarray([prelim], dtype=np.int64))
    return active

def make_vs_observer():
    # Capture the exact lists immediately before the existing Qwen density counter.
    src = inspect.getsource(density._qwen_vs_records)
    before = "        active = base.vs_ref.vs_mask_selected_count(vertical_indices, slash_indices, seq_len)"
    assert src.count(before) == 1
    src = src.replace(before, "        _fig14_export(layer, head, vertical_indices, slash_indices, seq_len)\n" + before)
    namespace = dict(vars(density))
    exec(src, namespace)
    return namespace

def export_legacy(q, k, layer, heads, exporter):
    if not heads:
        return []
    src = inspect.getsource(density._legacy_block_records)
    marker = "    counts = _selected_block_elements"
    assert src.count(marker) == 1
    src = src.replace(marker, "    _fig14_export(keep)\n" + marker)
    length = q.shape[-2]
    n16 = (length + 15) // 16

    def capture(keep):
        pos = torch.arange(n16, device=q.device)
        for j, head in enumerate(heads):
            expanded = keep[:, j:j+1, pos[:, None] // 4, pos[None, :] // 4]
            expanded &= pos[:, None] >= pos[None, :]
            # Four coarse-block profile heads use native 64-token masks.
            # Their selected entries give a lower bound on AMBS candidates.
            candidate = [expanded[:, :, start:start+128].sum(dtype=torch.int64).item()
                         for start in range(0, n16, 128)]
            exporter.record_bs_heads(layer, [head], [(0, 0, 0)], expanded, length,
                                     np.asarray([candidate], dtype=np.int64))
    scope = dict(vars(density), _fig14_export=capture)
    exec(src, scope)
    return scope["_legacy_block_records"](q, k, layer, heads)

def export_silenus(q, k, layer, meta, config, exporter, vs):
    block_heads, vs_heads, legacy = density._split_ours_heads(config[layer])
    active = sum(export_block(q, k, layer, head, cfg, exporter) for head, cfg in block_heads)

    def capture(layer_idx, head, v, s, length):
        assert layer_idx == layer
        vp = torch.from_numpy(v.astype(np.int32, copy=True)).reshape(1, 1, -1)
        sp = torch.from_numpy(s.astype(np.int32, copy=True)).reshape(1, 1, -1)
        # Fig.14 uses exact index lists for V/S scheduling. The optional native
        # kernel's row-index histogram is not part of this measurement.
        no_kernel_row_stats = torch.empty((1, 1, 0), dtype=torch.int32)
        exporter.record_vs_heads_chunk(layer, [head], [False], [len(v)], [len(s)], vp, sp,
                                       no_kernel_row_stats, no_kernel_row_stats, length, 0)

    vs["_fig14_export"] = capture
    records = vs["_qwen_vs_records"](q, k, layer, vs_heads, meta["text_ranges"],
                                    meta["frame_ranges"], meta["frame_size"])
    legacy_records = export_legacy(q, k, layer, legacy, exporter)
    records.extend(legacy_records)
    assert len(block_heads) + len(records) == 32
    active += sum(row["active_compute_elements"] for row in records)
    return dict(useful=active, block_heads=len(block_heads) + len(legacy), vs_heads=len(vs_heads), legacy_heads=len(legacy))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("duration", choices=("short", "long"))
    parser.add_argument("method", choices=("software", "silenus"))
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    args = parser.parse_args()
    folder = OUT / args.duration
    meta = read(folder / "input.json")
    verify(meta)
    data = torch.load(folder / "inputs.pt", map_location="cpu", weights_only=True)
    token_sha = hashlib.sha256(data["input_ids"].numpy().astype("<i8", copy=False).tobytes()).hexdigest()
    assert token_sha == meta["token_sha256"] and data["input_ids"].shape == (1, meta["seq_len"])
    length = meta["seq_len"]
    shard = folder / args.method
    shard.mkdir(parents=True, exist_ok=True)
    baseline_settings = read(folder / "baseline_settings.json")
    xattention_threshold = baseline_settings["XAttention"]["threshold"]

    def needs_measurement(layer):
        path = shard / f"layer_{layer:02}.json"
        if not path.exists():
            return True
        return args.method == "software" and read(path).get("xattention_threshold") != xattention_threshold

    pending = [layer for layer in range(args.first, args.last) if needs_measurement(layer)]
    if not pending:
        return
    assert 0 <= args.first < args.last <= 36
    model, _, layers = density._load_model(SimpleNamespace(model_path=meta["model"]))
    assert len(layers) == 36
    config = read(Path(meta["config"]))
    profiles = None
    for setting in baseline_settings.values():
        if "path" in setting:
            assert hashlib.sha256(Path(setting["path"]).read_bytes()).hexdigest() == setting["sha256"]
    trace_module = None
    vs = None
    if args.method == "software":
        profiles = read(PROFILES / f"minf-{args.duration}.json")
    elif args.method == "silenus":
        trace_module = load_module("silenus_qwen_exporter", REPO / "software_trace_exporter/trace_llama.py")
        vs = make_vs_observer()

    def hook_for(layer):
        def hook(attn, positional, kwargs):
            hidden = kwargs.get("hidden_states")
            if hidden is None:
                hidden = positional[0]
            q, k = density._project_qk(attn, hidden, kwargs)
            assert q.shape == k.shape == (1, 32, length, 128)
            print(f"{args.duration} {args.method} layer={layer} tokens={length}", flush=True)
            if args.method == "software":
                stats = expand_software(q, k, layer, profiles, xattention_threshold)
            else:
                trace_dir = shard / f"trace_{layer:02}"
                exporter = trace_module.SilenusHWTraceExporter(str(trace_dir), max_samples=1, export_group_coords=True,
                                                                trace_abi_version=3, ambs_prelim_bound_mode="calibrated")
                exporter.configure_model(36, 32, 8, 4096, 12288, 128, None, 0)
                exporter.begin_seq_len(length)
                stats = export_silenus(q, k, layer, meta, config, exporter, vs)
                assert len(exporter._compact_records) == 32
                exporter.end_sample()
                exporter.close()
            verify(meta)
            record = dict(
                layer=layer, tokens=length, token_sha256=token_sha,
                dense_pairs=token_count(length) * 32, stats=stats,
            )
            if args.method == "software":
                record["xattention_threshold"] = xattention_threshold
            write_json_atomic(shard / f"layer_{layer:02}.json", record)
            print(f"Completed {args.duration} {args.method} layer {layer}: {stats}", flush=True)
            if layer == pending[-1]:
                raise EndShard()
        return hook

    hooks = [layers[layer].self_attn.register_forward_pre_hook(hook_for(layer), with_kwargs=True) for layer in pending]
    try:
        inputs = density._move_inputs(data, next(model.parameters()).device, model.dtype)
        del data
        with torch.inference_mode():
            model(**inputs, use_cache=False)
    except EndShard:
        pass
    finally:
        for hook in hooks:
            hook.remove()
    assert all((shard / f"layer_{layer:02}.json").is_file() for layer in pending)
    verify(meta)

if __name__ == "__main__":
    main()
