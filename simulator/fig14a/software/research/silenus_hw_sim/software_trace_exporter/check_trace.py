#!/usr/bin/env python3
"""Validate SILENUS binary trace ABI (`SLNS` v2 K-axis and v3 Q-axis) and companions.

Validation Steps:
  Step 1 : Parse `hw.json` and verify model dimensions and
           per-(layer, head) Block-Sparse vs. Vertical-Slash classification.
  Step 2 : Parse `compact-<N>.txt` (`SILENUS_TRACE_V2`) and check chunk
           dimensions and non-negativity across all 32 layers x 32 heads.
  Step 3 : Stream `trace-<N>.bin` (`SLNS` binary header + 1,024
           head records), verifying byte lengths, popcount histograms, AMBS
           chunk spill sums, non-zero coordinate bounds, and V/S Scheme-B flags.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import struct
import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_compact(path, config, seq_len):
    lines = iter(path.read_text().splitlines())
    require(next(lines) == "SILENUS_TRACE_V2", "compact magic")
    dims = list(map(int, next(lines).split()))
    n_chunks = (seq_len + 2047) // 2048
    expected = [seq_len] + [config[k] for k in (
        "num_layers", "hidden_size", "intermediate_size", "num_q_heads",
        "num_kv_heads", "head_dim",
    )] + [n_chunks]
    require(dims == expected, "compact dimensions")
    records = {}
    for layer in range(config["num_layers"]):
        require(list(map(int, next(lines).split())) == [layer, int(layer < config["starting_layer"])],
                f"compact layer {layer}")
        for head in range(config["num_q_heads"]):
            fields = next(lines).split()
            kind = int(fields[1])
            require(int(fields[0]) == head, "compact head order")
            require(kind in (0, 1, 2), "compact head type")
            if config["layer_head_classification"]:
                declared = config["layer_head_classification"][str(layer)][str(head)]["type"]
                require(kind == {"dense": 0, "bs": 1, "vs": 2}[declared], "static/compact head type")
            if kind == 0:
                continue
            require(len(fields) == (3 if kind == 1 else 6), "compact head fields")
            arrays = [list(map(int, next(lines).split())) for _ in range(3)]
            require(all(len(a) == n_chunks and min(a) >= 0 for a in arrays), "compact chunk arrays")
            records[layer, head] = (fields, arrays)
    require(next(lines, None) is None, "trailing compact records")
    return records


def validate(directory, seq_len):
    directory = Path(directory)
    config = json.loads((directory / "hw.json").read_text())
    require(config["trace_version"] in (3, 4), "static trace version")
    row_stats_layout = config.get("vs_row_stats_layout", "native")
    require(row_stats_layout in ("native", "omitted"), "VS row stats layout")
    static_heads = config["layer_head_classification"]
    require(static_heads or row_stats_layout == "omitted", "missing native static head classification")
    expected_vs_rows = 0 if row_stats_layout == "omitted" else (seq_len + 31) // 32
    compact = read_compact(directory / f"compact-{seq_len}.txt", config, seq_len)
    path = directory / f"trace-{seq_len}.bin"
    seen = set()
    counts = Counter()
    modes = Counter()
    pop_lookup = np.array([bin(i).count("1") for i in range(256)])

    with path.open("rb") as stream:
        header = stream.read(16)
        require(len(header) == 16, "truncated file header")
        magic, abi_ver, nl, nqh, nkvh, sl0 = struct.unpack("<4sHHHHI", header)
        require(magic == b"SLNS" and abi_ver in (2, 3), "binary magic/ABI version")
        require((nl, nqh, nkvh, sl0) == (
            config["num_layers"], config["num_q_heads"], config["num_kv_heads"], seq_len
        ), "binary header dimensions")

        while header := stream.read(16):
            require(len(header) == 16, "truncated head header")
            sample, layer, head, kind, kv, sl, size = struct.unpack("<HHHBBII", header)
            payload = stream.read(size)
            require(len(payload) == size and sl == seq_len, "truncated/wrong-length head payload")
            require((sample, layer, head) not in seen, "duplicate head record")
            seen.add((sample, layer, head))
            require(sample == 0 and 0 <= layer < nl and 0 <= head < nqh, "head record range")
            require(nqh % nkvh == 0 and kv == head // (nqh // nkvh), "binary KV grouping")
            if static_heads:
                classification = static_heads[str(layer)][str(head)]
                require(classification["kv_head"] == kv, "static/binary KV identity")
            fields, arrays = compact[layer, head]
            require(kind == int(fields[1]) - 1, "binary/compact head type")
            counts["bs" if kind == 0 else "vs"] += 1

            if kind == 0:
                block, qb, kb, nc, ng, active, spill, bins = struct.unpack_from("<HHHHIIQI", payload)
                require(block == 16 and qb == kb == (seq_len + 15) // 16, "BS dimensions")
                require(nc == (seq_len + 2047) // 2048 and bins == 9, "BS chunk/bin count")
                require(size == 64 + 4 * nc + 5 * ng, "BS payload size")
                hist = np.frombuffer(payload, "<u4", 9, 28).astype(np.uint64)
                spills = np.frombuffer(payload, "<u4", nc, 64)
                expected_groups = (((qb + 7) // 8) * kb) if abi_ver == 3 else (qb * ((kb + 7) // 8))
                require(hist.sum() == expected_groups, "BS popcount group total")
                require(int(hist @ np.arange(9, dtype=np.uint64)) == active, "BS popcount active total")
                require(int(spills.sum()) == spill, "BS spill total")
                if config["export_group_coords"]:
                    require(ng == hist[1:].sum(), "BS nonzero groups")
                    idx0 = np.frombuffer(payload, "<u2", ng, 64 + 4 * nc)
                    idx1 = np.frombuffer(payload, "<u2", ng, 64 + 4 * nc + 2 * ng)
                    masks = np.frombuffer(payload, "u1", ng, 64 + 4 * nc + 4 * ng)
                    if abi_ver == 3:
                        require(np.all(idx0 < (qb + 7) // 8) and np.all(idx1 < kb), "BS v3 index bounds")
                    else:
                        require(np.all(idx0 < qb) and np.all(idx1 < (kb + 7) // 8), "BS v2 index bounds")
                    require(np.all(masks != 0), "BS zero mask in coordinate stream")
                    require(np.array_equal(np.bincount(pop_lookup[masks], minlength=9)[1:], hist[1:]),
                            "BS masks/histogram mismatch")
            else:
                use_sb, r0, r1, r2, vb, sb, rows, nv, ns, bins = struct.unpack_from("<BBBBIIHHHH", payload)
                require((r0, r1, r2) == (0, 0, 0) and bins == 14, "VS reserved/bin fields")
                require(rows == expected_vs_rows and size == 76 + 4 * (rows + nv + ns), "VS payload size")
                modes[str(use_sb)] += 1

    require(seen == {(0, layer, head) for layer, head in compact}, "binary layer/head coverage")
    return {
        "seq_len": seq_len,
        "abi_version": abi_ver,
        "records": len(seen),
        "head_types": dict(counts),
        "vs_scheme_b": dict(modes),
        "binary_bytes": path.stat().st_size,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--seq-len", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(validate(args.directory, args.seq_len), indent=2))
