"""A tiny random Moshi, the checkpoint of one as kyutai or PersonaPlex ships it, and a voice."""

import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("moshi")
from moshi.models import lm as kyutai

from trio_engine.models import moshi as pp

DIM, LAYERS, HEADS, FFN = 64, 2, 4, 176
DEP_DIM, DEP_LAYERS, DEP_HEADS, DEP_FFN = 32, 2, 2, 88
CARD, TEXT_CARD = 32, 100
VOICE_FRAMES = 3


def tiny_lm(dep_q: int = 16, context: int = 64) -> kyutai.LMModel:
    """kyutai's Moshi, small, with PersonaPlex's depformer of sixteen codebooks, or Moshi's of eight."""
    torch.manual_seed(0)
    m = kyutai.LMModel(
        delays=list(pp.DELAYS),
        n_q=16,
        dep_q=dep_q,
        card=CARD,
        text_card=TEXT_CARD,
        dim=DIM,
        num_heads=HEADS,
        hidden_scale=4.125,
        norm="rms_norm_f32",
        gating="silu",
        positional_embedding="rope",
        depformer_dim=DEP_DIM,
        depformer_dim_feedforward=int(4.125 * DEP_DIM),
        depformer_num_heads=DEP_HEADS,
        depformer_num_layers=DEP_LAYERS,
        depformer_multi_linear=True,
        depformer_weights_per_step=True,
        depformer_pos_emb="none",
        depformer_context=8,
        context=context,
        causal=True,
        max_period=10000,
        num_layers=LAYERS,
        existing_text_padding_id=3,
        device="cpu",
        dtype=torch.float32,
    ).eval()
    with torch.no_grad():
        for name, w in m.named_parameters():
            if "alpha" in name:
                w.normal_(1.0, 0.1)
            else:
                w.normal_(0, 0.1)
        # Sharper heads keep greedy choices clear of ties, so comparisons stay exact.
        m.text_linear.weight.mul_(8)
        for lin in m.linears:
            lin.weight.mul_(8)
    return m


def checkpoint(m: kyutai.LMModel, path: Path, context: int = 64, model_type: str | None = "personaplex") -> None:
    """The model in the layout of the released file: one `in_proj_weight` a layer, the codebooks' stacked.  A
    config.json says PersonaPlex's; kyutai's has none."""
    from safetensors.torch import save_file

    state = {}
    for k, v in m.state_dict().items():
        if ".in_projs." in k or ".out_projs." in k:
            continue
        state[k] = v.contiguous()
    for name, mod in m.named_modules():
        if hasattr(mod, "in_projs"):
            state[f"{name}.in_proj_weight"] = torch.cat([lin.weight for lin in mod.in_projs]).contiguous()
            state[f"{name}.out_proj.weight"] = torch.cat([lin.weight for lin in mod.out_projs]).contiguous()
    path.mkdir(parents=True, exist_ok=True)
    save_file(state, str(path / pp.MOSHI_NAME))
    (path / "moshi.json").write_text(
        json.dumps(
            dict(
                dim=DIM,
                layers=LAYERS,
                heads=HEADS,
                ffn=FFN,
                text_card=TEXT_CARD,
                card=CARD,
                dep_dim=DEP_DIM,
                dep_layers=DEP_LAYERS,
                dep_heads=DEP_HEADS,
                dep_ffn=DEP_FFN,
                context=context,
            )
        )
    )
    if model_type:
        (path / "config.json").write_text(json.dumps({"model_type": model_type}))


def voice(path: Path, name: str = "TEST") -> dict:
    """A stored voice prompt as the release ships them: the frames' embeddings and the delay buffer after them."""
    torch.manual_seed(1)
    emb = torch.randn(VOICE_FRAMES, 1, 1, DIM) * 0.1
    cache = torch.full((1, pp.STREAMS, pp.DelayBuffer.COLUMNS), -2, dtype=torch.int64)
    # What the reference's buffer holds after the voice: a sampled text token and codes in the last columns.
    g = torch.Generator().manual_seed(2)
    cache[0, 0] = torch.randint(0, TEXT_CARD, (pp.DelayBuffer.COLUMNS,), generator=g)
    cache[0, 1:] = torch.randint(0, CARD, (pp.STREAMS - 1, pp.DelayBuffer.COLUMNS), generator=g)
    d = path / "voices"
    d.mkdir(exist_ok=True)
    torch.save({"embeddings": emb, "cache": cache}, d / f"{name}.pt")
    return {"embeddings": emb, "cache": cache}
