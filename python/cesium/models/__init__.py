"""Model steppers.  Each file, or package of files, is one architecture family."""

from __future__ import annotations

from . import loader

DECODERS = {
    "llama": "llama.Llama",
    "mistral": "llama.Llama",
    "qwen2": "llama.Llama",
    "qwen3": "llama.Llama",
    "qwen3_moe": "llama.Llama",
    "qwen3_vl": "llama.Llama",
    "qwen3_5": "qwen35.Qwen35",
    "qwen3_5_text": "qwen35.Qwen35",
    "qwen2_5_omni": "qwen_omni.Thinker",
    "qwen3_omni_moe": "qwen3_omni.Thinker",
    "personaplex": "moshi.Moshi",
    "hibiki": "hibiki.Hibiki",
}


def decoder(model: str, **kw):
    """The stepper class for a checkpoint's model_type, instantiated."""
    import importlib

    kind = loader.config(loader.resolve(model))["model_type"]
    try:
        module, cls = DECODERS[kind].split(".")
    except KeyError:
        raise ValueError(f"no stepper for model_type {kind}; have {sorted(DECODERS)}") from None
    return getattr(importlib.import_module(f".{module}", __name__), cls)(model, **kw)
