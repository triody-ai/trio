"""A tiny random Hibiki: kyutai's `LMModel` in Hibiki-Zero's shape (more codebooks heard than the first, grouped
queries, a depformer that shares its weights past the first codebooks and norms before its heads), saved as the
release saves it, with its config.json."""

import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("moshi")
from moshi.models import lm as kyutai

DIM, LAYERS, HEADS, KV_REPEAT = 64, 2, 4, 2
DEP_DIM, DEP_LAYERS, DEP_HEADS = 32, 2, 2
CARD, TEXT_CARD = 32, 100
DEP_Q, N_Q = 4, 8
DELAYS = [0, 0, 2, 2, 2, 0, 2, 2, 2]
SCHEDULE = [0, 1, 2, 2]


def config(positional: str, context: int) -> dict:
    """The release's config.json, small."""
    return {
        "card": CARD,
        "n_q": N_Q,
        "dep_q": DEP_Q,
        "delays": DELAYS,
        "dim": DIM,
        "text_card": TEXT_CARD,
        "existing_text_padding_id": 3,
        "num_heads": HEADS,
        "num_layers": LAYERS,
        "hidden_scale": 6,
        "causal": True,
        "context": context,
        "max_period": 20000.0,
        "gating": "silu",
        "norm": "rms_norm_f32",
        "positional_embedding": positional,
        "depformer_dim": DEP_DIM,
        "depformer_num_heads": DEP_HEADS,
        "depformer_num_layers": DEP_LAYERS,
        "depformer_dim_feedforward": None,
        "depformer_multi_linear": True,
        "depformer_norm": "layer_norm",
        "depformer_pos_emb": "none",
        "depformer_weights_per_step": True,
        "demux_second_stream": False,
        "kv_repeat": KV_REPEAT,
        "depformer_kv_repeat": 1,
        "conditioners": {},
        "fuser": {
            "cross_attention_pos_emb": False,
            "cross_attention_pos_emb_scale": 1,
            "sum": [],
            "prepend": [],
            "cross": [],
        },
        "cross_attention": False,
        "layer_scale": None,
        "text_card_out": None,
        "depformer_weights_per_step_schedule": SCHEDULE,
        "model_type": "hibiki",
        "lm_gen_config": {"temp": 0.8, "temp_text": 0.8, "top_k": 250, "top_k_text": 250},
        "moshi_name": "model.safetensors",
    }


def tiny_lm(positional: str = "rope_concat", context: int = 64, seed: int = 0) -> kyutai.LMModel:
    """kyutai's model as its loader makes it of the config, random, with its loader's end-of-text fix."""
    c = config(positional, context)
    kw = {k: v for k, v in c.items() if k not in ("conditioners", "fuser", "model_type", "lm_gen_config", "moshi_name")}
    kw["demux_second_text_stream"] = kw.pop("demux_second_stream")
    kw.pop("cross_attention")
    m = kyutai.LMModel(**kw, device="cpu", dtype=torch.float32).eval()
    # Seeded after the model is made: how much of the generator its layers' own initialization draws is torch's
    # to change, and every weight is drawn again below, so the model is the same on every torch.
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, w in m.named_parameters():
            if "alpha" in name or name.startswith("depformer_norms.") and name.endswith(".weight"):
                w.normal_(1.0, 0.1)
            else:
                w.normal_(0, 0.1)
        # Sharper heads keep greedy choices clear of ties, so comparisons stay exact.
        m.text_linear.weight.mul_(8)
        for lin in m.linears:
            lin.weight.mul_(8)
        # The end of the text is said now and then: early, while the speaker talks, and after.
        m.text_linear.weight[2].mul_(2.4)
        m.text_emb.weight[2] = m.text_emb.weight[3]  # kyutai's loader, for model_type "hibiki"
    return m


def checkpoint(m: kyutai.LMModel, path: Path, positional: str = "rope_concat", context: int = 64) -> None:
    """The model in the layout of the released file (one `in_proj_weight` a layer, the steps' stacked), and the
    release's config.json.  The end-of-text fix is the loader's, not the file's: the file has its own row."""
    from safetensors.torch import save_file

    state = {}
    for k, v in m.state_dict().items():
        if ".in_projs." in k or ".out_projs." in k:
            continue
        state[k] = v.contiguous()
    state["text_emb.weight"] = state["text_emb.weight"].clone()
    state["text_emb.weight"][2].normal_(0, 0.1)  # whatever it was: the loader overwrites it
    for name, mod in m.named_modules():
        if hasattr(mod, "in_projs"):
            state[f"{name}.in_proj_weight"] = torch.cat([lin.weight for lin in mod.in_projs]).contiguous()
            state[f"{name}.out_proj.weight"] = torch.cat([lin.weight for lin in mod.out_projs]).contiguous()
    path.mkdir(parents=True, exist_ok=True)
    save_file(state, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps(config(positional, context)))
