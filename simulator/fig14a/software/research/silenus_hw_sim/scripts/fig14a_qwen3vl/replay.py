"""Validate per-layer counters and assemble Qwen3-VL traces."""
import json
import shutil
import struct

LAYERS, HEADS = 36, 32

def read(path):
    return json.loads(path.read_text())

def write(path, obj):
    stage = path.with_suffix(".partial")
    stage.write_text(json.dumps(obj, indent=2) + "\n")
    stage.replace(path)

def layer_rows(folder, group, source, *, xattention_threshold=None, xattention_backend=None):
    rows = [read(folder / group / f"layer_{layer:02}.json") for layer in range(LAYERS)]
    s = source["seq_len"]
    for layer, row in enumerate(rows):
        assert (row["layer"], row["tokens"], row["token_sha256"], row["dense_pairs"]) == (
            layer, s, source["token_sha256"], HEADS * s * (s + 1) // 2)
        if xattention_threshold is not None and row.get("xattention_threshold") != xattention_threshold:
            raise ValueError(f"Wrong XAttention threshold in {folder / group}, layer {layer}")
        if xattention_backend is not None and row.get("xattention_backend") != xattention_backend:
            raise ValueError(f"Mixed XAttention backends in {folder / group}, layer {layer}")
    return [row["stats"] for row in rows]

def combine_trace(folder, s):
    header = struct.pack("<4sHHHHI", b"SLNS", 3, LAYERS, HEADS, 8, s)
    out_bin = folder / f"trace-{s}.bin"
    txt = folder / f"compact-{s}.txt"
    temp_bin = out_bin.with_suffix(".partial")
    lines = ["SILENUS_TRACE_V2", f"{s} {LAYERS} 4096 12288 {HEADS} 8 128 {(s+2047)//2048}"]
    with temp_bin.open("wb") as dest:
        dest.write(header)
        for layer in range(LAYERS):
            part = folder / "silenus" / f"trace_{layer:02}"
            with (part / out_bin.name).open("rb") as src:
                assert src.read(len(header)) == header
                shutil.copyfileobj(src, dest, length=4 * 1024 * 1024)
            source = (part / txt.name).read_text().splitlines()
            assert source[:2] == lines[:2]
            pos = 2
            for source_layer in range(LAYERS):
                start = pos
                assert source[pos] == f"{source_layer} 0"
                pos += 1
                kinds = []
                for head in range(HEADS):
                    h, kind, *_ = map(int, source[pos].split()[:2])
                    assert h == head
                    kinds.append(kind)
                    pos += 4 if kind in (1, 2) else 1
                if source_layer == layer:
                    assert all(kind in (1, 2) for kind in kinds)
                    lines.extend(source[start:pos])
                else:
                    assert not any(kinds)
            assert pos == len(source)
    temp_bin.replace(out_bin)
    txt.write_text("\n".join(lines) + "\n")
    header_meta = read(folder / "silenus" / "trace_00" / "hw.json")
    header_meta["model"] = "Qwen3-VL-8B-Instruct"
    header_meta["input_token_sha256"] = read(folder / "input.json")["token_sha256"]
    header_meta["legacy_heads"] = (
        "Four coarse-block profile heads use native 64-token masks expanded for the 16-token scheduler."
    )
    header_meta["vs_row_stats_layout"] = "omitted"
    header_meta["vs_row_histogram"] = "Exact V/S indices drive scheduling and traffic. Optional kernel-row diagnostics were omitted."
    write(folder / "hw.json", header_meta)
    return txt, out_bin
