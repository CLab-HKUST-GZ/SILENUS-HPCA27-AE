"""Reference BF16 sparse-prediction MAC counts for Figure 14(a)."""
import json
from collections import Counter
from hashlib import sha256


def minference_prediction_macs(research, model, bucket, seq_len, layers, heads, head_dim, baselines):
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
    if kinds["block_sparse"] and seq_len % 64:
        raise ValueError("MInference block-sparse predictor requires a sequence aligned to 64 tokens")

    vertical_slash = kinds["vertical_and_slash"] * min(64, seq_len) * seq_len
    block_sparse = kinds["block_sparse"] * (seq_len // 64) ** 2
    return (vertical_slash + block_sparse) * head_dim


def baseline_prediction_pct(research, model, bucket, seq_len, hardware, baselines):
    layers = hardware["num_layers"]
    heads = hardware["num_q_heads"]
    head_dim = hardware["head_dim"]
    total_heads = layers * heads
    dense_macs = total_heads * seq_len * (seq_len + 1) * head_dim

    stride, chunk = 16, 2048
    chunks = (seq_len + chunk - 1) // chunk
    # The reference text runs skip future Triton tiles. The video runs compute
    # the full padded score matrix with the PyTorch fallback.
    score_tiles = chunks**2 if model == "qwen" else chunks * (chunks + 1) // 2
    xattention_macs = total_heads * score_tiles * (chunk // stride)**2 * (head_dim * stride)

    prism_block = 128
    blocks = (seq_len + prism_block - 1) // prism_block
    # Both sweeps score the 96-channel band padded to 128 and the 64-channel band.
    prism_macs = total_heads * 2 * blocks**2 * (128 + 64)
    minference_macs = minference_prediction_macs(
        research, model, bucket, seq_len, layers, heads, head_dim, baselines
    )
    return {
        "MInference": 100 * minference_macs / dense_macs,
        "XAttention": 100 * xattention_macs / dense_macs,
        "PRISM": 100 * prism_macs / dense_macs,
    }
