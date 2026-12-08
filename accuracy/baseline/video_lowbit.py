"""Attach Qwen3-VL's SILENUS INT8 prefill to the language attention layers."""

from types import MethodType


def patch_block16_lowbit(model):
    import qwen_vl_int8 as block16
    from video_input import get_language_layers

    for index, layer in enumerate(get_language_layers(model)):
        if hasattr(layer, "self_attn"):
            layer.self_attn.layer_idx = index
            layer.self_attn.forward = MethodType(block16._mmminference_attn_forward, layer.self_attn)
    return block16
