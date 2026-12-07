import os
import sys
from types import MethodType

from transformers import AutoModelForCausalLM


SPARSE_ATTN_ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2] / "simulator" / "fig14a" / "software" / "research")
if SPARSE_ATTN_ROOT not in sys.path:
    sys.path.insert(0, SPARSE_ATTN_ROOT)

from prism.prism import prism_attention_forward


def _prism_attention_forward_with_log(self, *args, **kwargs):
    if not getattr(self, "_prism_logged", False):
        print("running prism", flush=True)
        self._prism_logged = True
    return prism_attention_forward(self, *args, **kwargs)


def _patch_llama_attention_with_prism(model):
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise RuntimeError("Expected a Hugging Face Llama-style model with model.layers")

    patched = 0
    for layer in layers:
        attention = getattr(layer, "self_attn", None)
        if attention is None:
            continue
        attention.forward = MethodType(_prism_attention_forward_with_log, attention)
        patched += 1

    if patched == 0:
        raise RuntimeError("No self_attn modules were patched with Prism attention")

    return patched


class LlamaForCausalLMPrismOriginal:
    """Proxy loader that replaces Llama self attention with the original Prism attention."""

    @classmethod
    def from_pretrained(cls, model_name, **kwargs):
        kwargs.setdefault("attn_implementation", "flash_attention_2")
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        patched = _patch_llama_attention_with_prism(model)
        print(f"Patched {patched} Llama attention layers with original Prism attention.", flush=True)
        return model
