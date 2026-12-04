"""A tiny random Self-Forcing as the real one is laid out: Wan2.1's transformer, VAE and umT5 in diffusers' layout,
the generator's weights as the vendor's checkpoint holds them, and what its tests ask of them."""

import pytest
import torch

from trio_engine.models import self_forcing as sf

diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")

H, W = 32, 48  # pixels: a latent frame of 4 x 6, six tokens after the 2 x 2 patch
LATENT = (4, 6)
CH = 4
TEXT_LEN, TEXT_DIM = 8, 16
FRAME_TOKENS = 6
BLOCK = (CH, sf.FRAMES_PER_BLOCK, *LATENT)
#: What the steppers are told of the tiny model where it is not the real one's.
SHAPE = dict(height=H, width=W, text_len=TEXT_LEN)


def wan_name(name: str) -> str:
    """diffusers' name of a Wan2.1 weight, as Wan's own modules (and Self-Forcing's checkpoint) name it."""
    for theirs, ours in (
        ("condition_embedder.time_embedder.linear_1", "time_embedding.0"),
        ("condition_embedder.time_embedder.linear_2", "time_embedding.2"),
        ("condition_embedder.text_embedder.linear_1", "text_embedding.0"),
        ("condition_embedder.text_embedder.linear_2", "text_embedding.2"),
        ("condition_embedder.time_proj", "time_projection.1"),
        ("attn1.to_out.0", "self_attn.o"),
        ("attn2.to_out.0", "cross_attn.o"),
        ("attn1.to_", "self_attn."),
        ("attn2.to_", "cross_attn."),
        ("attn1.", "self_attn."),
        ("attn2.", "cross_attn."),
        ("ffn.net.0.proj", "ffn.0"),
        ("ffn.net.2", "ffn.2"),
        ("norm2.", "norm3."),  # the cross-attention's norm, the only one with weights
        ("proj_out", "head.head"),
    ):
        name = name.replace(theirs, ours)
    if name == "scale_shift_table":
        return "head.modulation"
    return name.replace("scale_shift_table", "modulation")


def make(path):
    """A tiny Wan2.1 in diffusers' layout under `path`, its transformer's weights as Self-Forcing's checkpoint holds
    them: (transformer, VAE, umT5's encoder)."""
    torch.manual_seed(0)
    model = diffusers.WanTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=2,
        attention_head_dim=12,
        in_channels=CH,
        out_channels=CH,
        text_dim=TEXT_DIM,
        freq_dim=16,
        ffn_dim=32,
        num_layers=2,
        cross_attn_norm=True,
        qk_norm="rms_norm_across_heads",
        eps=1e-6,
        rope_max_seq_len=1024,
    ).eval()
    # Random tables of modulation are small; a trained model's are not, and a block's shift and scale are what
    # tells a clean block from a noisy one.
    for t in [model.scale_shift_table, *(b.scale_shift_table for b in model.blocks)]:
        t.data.normal_()
    model.save_pretrained(path / "transformer")
    vae = diffusers.AutoencoderKLWan(
        base_dim=8,
        z_dim=CH,
        dim_mult=[1, 2, 2, 2],
        num_res_blocks=1,
        temperal_downsample=[False, True, True],
        latents_mean=[0.1, -0.2, 0.3, 0.0],
        latents_std=[1.5, 0.5, 2.0, 1.0],
    ).eval()
    vae.save_pretrained(path / "vae")
    (path / "checkpoints").mkdir()
    state = {"model." + wan_name(k): v for k, v in model.state_dict().items()}
    torch.save({"generator_ema": state}, path / sf.WEIGHTS)
    config = transformers.UMT5Config(
        vocab_size=64, d_model=TEXT_DIM, d_kv=4, d_ff=32, num_layers=2, num_heads=4, relative_attention_num_buckets=8
    )
    umt5 = transformers.UMT5EncoderModel(config).eval()
    umt5.save_pretrained(path / "text_encoder")
    return model, vae, umt5
