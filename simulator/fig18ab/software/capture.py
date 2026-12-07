"""Run dense FlashAttention and capture both raw Fig. 18 masks per completed layer."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import numpy as np
import torch

import mask_block as block
import mask_vs as vs

MAGIC = 0x4631384D

def llama_qk(module, hidden, position_embeddings, config):
    q_heads = config.num_attention_heads
    kv_heads = config.num_key_value_heads
    dim = getattr(config, "head_dim", config.hidden_size // q_heads)
    q = module.q_proj(hidden).view(*hidden.shape[:-1], q_heads, dim).transpose(1, 2)
    k = module.k_proj(hidden).view(*hidden.shape[:-1], kv_heads, dim).transpose(1, 2)
    rotary = block.dump_ref.vs_ref.resolve_apply_rotary(module)
    q, k = rotary(q, k, *position_embeddings)
    if q_heads != kv_heads:
        groups = q_heads // kv_heads
        k = k[:, :, None, :, :].expand(-1, -1, groups, -1, -1).reshape(1, q_heads, hidden.shape[1], dim)
    return q, k

def capture(folder, start, stop):
    manifest = json.loads((folder / "input.json").read_text())
    cfg = Path(manifest["config_path"])
    if sha256(cfg.read_bytes()).hexdigest() != manifest["config_sha256"]:
        raise ValueError("Model configuration checksum differs from input pin")
    data = (folder / "tokens.i64").read_bytes()
    seq_len = manifest["seq_len"]
    if len(data) != 8 * seq_len or sha256(data).hexdigest() != manifest["token_sha256"]:
        raise ValueError("Input token checksum differs")
    if not 0 <= start < stop <= manifest["num_layers"]:
        raise ValueError("Layer range outside model")

    wanted = [i for i in range(start, stop) if not (folder / f"layer_{i:02}.mask").is_file()]
    if not wanted:
        return
    model_type = manifest["model"]
    args = SimpleNamespace(model_type=model_type, model_path=manifest["model_path"], config_path=str(cfg),
                           forward_mode="flash", attn_implementation="flash_attention_2")
    model, _, _ = block._load_model_and_tokenizer(args)
    layers, num_layers, num_heads = block._select_layers(model, args)
    assert (num_layers, num_heads) == (manifest["num_layers"], manifest["num_heads"])
    cfg_data = block.dump_ref.load_config(str(cfg))
    block_heads, vs_heads = block.dump_ref.split_heads(cfg_data, num_layers, num_heads)
    assert sum(map(len, block_heads.values())) == manifest["block_heads"]
    ids = torch.from_numpy(np.frombuffer(data, dtype="<i8").copy()).view(1, seq_len)
    ids = ids.to(next(model.parameters()).device)
    num_blocks = seq_len // 16
    last = wanted[-1]
    device_name = torch.cuda.get_device_name()
    print(f"{model_type} sample={manifest['sample_id']} tokens={seq_len} layers={wanted} GPU={device_name}", flush=True)

    def hook_for(layer):
        def hook(module, positional, kwargs):
            path = folder / f"layer_{layer:02}.mask"
            stage = path.with_suffix(".partial")
            bheads = block_heads.get(layer, [])
            vheads = vs_heads.get(layer, [])
            assert len(bheads) + len(vheads) == num_heads
            hidden = kwargs.get("hidden_states")
            if hidden is None:
                hidden = positional[0]

            if model_type == "llama":
                embeddings = kwargs.get("position_embeddings")
                if embeddings is None:
                    embeddings = positional[1]
                q, k = llama_qk(module, hidden, embeddings, model.config)
            else:
                rotary = kwargs.get("rotary_pos_emb", positional[2] if len(positional) > 2 else None)
                q, k, unused_v = block._glm_project_qkv(module, hidden, rotary, kwargs.get("kv_cache"), False)
                del unused_v

            with stage.open("wb") as stream:
                stream.write(struct.pack("<7I", MAGIC, 1, seq_len, layer, num_heads, len(bheads), len(vheads)))
                block_order = iter(head for head, _ in bheads)

                def save_block(mask):
                    assert mask.shape == (num_blocks, num_blocks)
                    head = next(block_order)
                    stream.write(struct.pack("<I", head))
                    grouped = mask.reshape(num_blocks // 8, 8, num_blocks).transpose(0, 2, 1)
                    np.packbits(grouped, axis=-1, bitorder="little").tofile(stream)
                    return {}

                def save_vs(layer_idx, head, head_cfg, vertical, slash, length, completion):
                    assert layer_idx == layer and length == seq_len and completion == "tile128"
                    fraction = float(head_cfg.get("sparsity", .05)) + block.dump_ref.VS_SPARSITY_EXTRA
                    size = max(1, min(length, int(fraction * length)))
                    v = torch.topk(vertical, k=size).indices.sort()[0].cpu().numpy().astype("<i4")
                    s = (length - 1 - torch.topk(slash, k=size).indices).sort()[0].cpu().numpy().astype("<i4")
                    stream.write(struct.pack("<3I", head, size, size))
                    v.tofile(stream)
                    s.tofile(stream)
                    return {"head_idx": head}

                old_block, old_vs = block._summarize_grouped_masks, vs._density_record
                block._summarize_grouped_masks, vs._density_record = save_block, save_vs
                try:
                    b = block._summarize_block_heads_for_chunk(q, k, layer, bheads, 1)
                    v = vs.compute_vs_density_records(q, k, layer, vheads, 1, "tile128")
                finally:
                    block._summarize_grouped_masks, vs._density_record = old_block, old_vs
                assert [x["head_idx"] for x in b] == [h for h, _ in bheads]
                assert [x["head_idx"] for x in v] == [h for h, _ in vheads]
            stage.replace(path)
            print(f"Completed layer {layer:02} ({len(bheads)} Block, {len(vheads)} V/S)", flush=True)
            if layer == last:
                raise block.StopAfterDump()
        return hook

    handles = []
    for layer in wanted:
        attention = layers[layer].self_attn if model_type == "llama" else layers[layer].self_attention
        handles.append(attention.register_forward_pre_hook(hook_for(layer), with_kwargs=True))
    try:
        with torch.no_grad():
            body = model.model if model_type == "llama" else model.transformer
            body(ids, use_cache=False)
    except block.StopAfterDump:
        pass
    finally:
        for handle in handles:
            handle.remove()
    assert all((folder / f"layer_{i:02}.mask").is_file() for i in range(start, stop))
    assert sha256(cfg.read_bytes()).hexdigest() == manifest["config_sha256"]

if __name__ == "__main__":
    capture(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
