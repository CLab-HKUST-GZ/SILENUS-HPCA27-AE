"""Estimate BF16 prediction MACs and global tensor traffic for Figure 14(a)."""
import json
from collections import Counter
from hashlib import sha256


def minference_profile_counts(research, model, bucket, layers, heads, baselines):
    if model == "qwen":
        profile_path = research / "outputs" / f"minf-{bucket}.json"
        settings = baselines.get("baseline_settings", {})
    else:
        name = {"llama": "llama-128k", "glm": "glm-1m"}[model]
        profile_path = research / "MInference/minference/configs" / f"{name}.json"
        settings = baselines["buckets"][bucket].get("software_baseline_config", {})
    profile_bytes = profile_path.read_bytes()
    expected_hash = settings.get("MInference", {}).get("sha256")
    if expected_hash and sha256(profile_bytes).hexdigest() != expected_hash:
        raise ValueError(f"MInference profile does not match the measured baseline: {profile_path}")

    profiles = json.loads(profile_bytes)
    kinds = Counter()
    for layer in range(layers):
        layer_profile = profiles[layer] if layer < len(profiles) else {}
        for head in range(heads):
            kinds[layer_profile.get(str(head), ["vertical_and_slash"])[0]] += 1
    unknown = kinds.keys() - {"vertical_and_slash", "block_sparse", "stream_llm"}
    if unknown:
        raise ValueError(f"Unknown MInference predictor patterns: {sorted(unknown)}")
    return kinds


def baseline_prediction(research, model, bucket, seq_len, hardware, baselines, *, xattention_backend):
    layers = hardware["num_layers"]
    heads = hardware["num_q_heads"]
    head_dim = hardware["head_dim"]
    total_heads = layers * heads
    dense_macs = total_heads * seq_len * (seq_len + 1) * head_dim

    kinds = minference_profile_counts(research, model, bucket, layers, heads, baselines)
    if kinds["block_sparse"] and seq_len % 64:
        raise ValueError("MInference block scores require 64-token-aligned input")
    last_q = min(64, seq_len)
    vb_scores = last_q * seq_len
    mb = seq_len // 64
    minference_macs = (kinds["vertical_and_slash"] * vb_scores +
                       kinds["block_sparse"] * mb**2) * head_dim

    stride, chunk, block = 16, 2048, 128
    chunks = (seq_len + chunk - 1) // chunk
    if xattention_backend == "triton":
        # Causal GEMM skips future score tiles.
        score_tiles = chunks * (chunks + 1) // 2
        x_score_passes = 2
    elif xattention_backend == "torch":
        # The padded PyTorch GEMM evaluates every tile and materializes probabilities.
        score_tiles = chunks**2
        x_score_passes = 4
    else:
        raise ValueError(f"Unknown XAttention prediction backend: {xattention_backend}")
    x_scores = score_tiles * (chunk // stride)**2
    xattention_macs = total_heads * x_scores * (head_dim * stride)

    blocks = (seq_len + block - 1) // block
    # Both PRISM sweeps pad the 96-channel band to 128 for the MAC count.
    prism_macs = total_heads * 2 * blocks**2 * (128 + 64)

    # One read at each consumer and one write at each producer. These are
    # tensor-traffic estimates before GPU cache effects and kernel workspace.
    # MInference produces BF16 logits, FP32 probabilities, and two score vectors.
    vs_bytes = 2 * (last_q + seq_len) * head_dim + (2 * 2 + 2 * 4) * vb_scores + 2 * 2 * seq_len * 4
    bs_bytes = 2 * (2 * seq_len + 4 * mb) * head_dim + 2 * mb**2 * 2
    minference_bytes = kinds["vertical_and_slash"] * vs_bytes + kinds["block_sparse"] * bs_bytes

    # XAttention writes the stride-16 score grid and the 128-token block scores.
    padded = chunks * chunk
    xattention_bytes = total_heads * (
        2 * 2 * padded * head_dim + 2 * x_score_passes * x_scores +
        (2 * 2 + 1) * (chunks * chunk // block)**2
    )

    # PRISM pools Q and K into 128-token sketches before dual-band softmax.
    # The fused score kernel writes two FP32 probability grids for block selection.
    prism_bytes = total_heads * (
        2 * (seq_len + 2 * blocks) * head_dim * 2 + 2 * 2 * blocks**2 * 4 + blocks**2
    )

    macs = {"MInference": minference_macs, "XAttention": xattention_macs, "PRISM": prism_macs}
    traffic = {"MInference": minference_bytes, "XAttention": xattention_bytes, "PRISM": prism_bytes}
    return ({name: 100 * count / dense_macs for name, count in macs.items()},
            {name: count / 1e9 for name, count in traffic.items()})
