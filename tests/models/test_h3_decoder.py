"""MiniMax-H3's decoder and VAEs against diffusers' decode blocks."""

import io

import pytest
import torch

from support.h3 import MB, canvas, tokens
from trio_engine import pipeline
from trio_engine.engine import Engine
from trio_engine.models import h3
from trio_engine.recipe import START

diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
av = pytest.importorskip("av")
pytest.importorskip("diffusers.modular_pipelines.minimax_h3")

from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (  # noqa: E402
    MiniMaxH3DecodeStep,
)


def test_the_decoder_matches_diffusers(h3_checkpoint):
    from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio

    root, _ = h3_checkpoint
    c = canvas(root)
    engine = Engine(START, "cpu", memory=64 * MB)
    decoder = h3.Decoder(str(root), c, torch.float32)
    engine.add(decoder)
    torch.manual_seed(2)
    page = torch.randn(c.page_floats)
    frames, sound = (x.numpy() for x in decoder.decode(page, c))
    video, audio = c.split(page)

    pipe = MiniMaxH3DecodeStep().init_pipeline()
    pipe.update_components(  # the checkpoint's VAEs as diffusers reads them, not the decoder's own
        vae=AutoencoderKLMiniMaxH3.from_pretrained(root / "vae").eval(),
        audio_vae=AutoencoderKLMiniMaxH3Audio.from_pretrained(root / "audio_vae").eval(),
    )
    want = pipe(
        latents=c.unpatchify(video)[None],
        audio_latents=audio.view(2, c.audio_latents, 32).transpose(1, 2),
        output_type="np",
        output=["videos", "audio"],
    )
    assert frames.shape == (c.frames, c.height, c.width, 3)
    assert abs(frames.astype(int) - (want["videos"][0] * 255).round().astype(int)).max() <= 1
    torch.testing.assert_close(torch.from_numpy(sound), want["audio"][0])


def test_the_mp4_comes_a_clip_at_a_time(h3_checkpoint):
    """The latents are a position a clip; the decoder decodes one a step and hands on the mp4's bytes it completed:
    as many chunks as clips, the file their concatenation, and its first chunks already play."""
    root, _ = h3_checkpoint
    c = canvas(root)
    engine = Engine(START, "cpu", memory=256 * MB)
    engine.add(h3.H3(str(root), c, steps=3, dtype=torch.float32))
    engine.add(h3.Encoder(str(root), torch.float32, tokens_per_page=4))
    engine.add(h3.Decoder(str(root), c, torch.float32))
    chunks = []
    engine.open(
        pipeline.h3(),
        {"encoder": ("tokens", tokens(root))},
        {"encoder": {"max_new": 0}},
        conds={"h3": ("tokens", [7])},
        on_event=lambda e: e[0] == "output" and chunks.append(e[5][1]),
    )
    while engine.step():
        pass
    assert c.clips > 2 and len(chunks) == c.clips
    with av.open(io.BytesIO(b"".join(chunks))) as box:
        assert sum(1 for _ in box.decode(video=0)) == c.frames
    with av.open(io.BytesIO(b"".join(chunks[:3]))) as box:
        assert 0 < sum(1 for _ in box.decode(video=0)) < c.frames


def test_the_vae_s_blocks_on_trio_s_kernels_are_diffusers(h3_checkpoint):
    """The decoder's blocks on trio's kernels (`FusedAttention`: one projection, the norms and rotation in one
    pass; the block's norms, SwiGLU and residual updates fused): the clip diffusers' own blocks make."""
    from diffusers import AutoencoderKLMiniMaxH3

    root, _ = h3_checkpoint
    vae = AutoencoderKLMiniMaxH3.from_pretrained(root / "vae").eval()
    z = torch.randn(1, 24, vae.tokens_chunk_size + vae.token_overlap, 2, 4, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        want = vae._decode_clip(z)
        h3.fuse(vae, torch.device("cpu"))
        got = vae._decode_clip(z)
    assert isinstance(vae.decoder.transformer_blocks[0].attn.processor, h3.FusedAttention)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_a_clip_decoded_a_row_of_tiles_at_a_time_is_diffusers_tile_by_tile(h3_checkpoint):
    """Three rows of three tiles, each row one batch: the frames diffusers' loop makes a tile at a time."""
    from diffusers import AutoencoderKLMiniMaxH3

    from trio_engine.group import Group

    root, _ = h3_checkpoint
    vae = AutoencoderKLMiniMaxH3.from_pretrained(root / "vae").eval()
    vae.enable_tiling(
        tile_sample_min_height=32,
        tile_sample_min_width=32,
        tile_sample_min_overlap_height=16,
        tile_sample_min_overlap_width=16,
    )
    z = torch.randn(1, 24, vae.tokens_chunk_size + vae.token_overlap, 4, 4, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        want = vae._decode_clip(z)
        h3.tiled(vae, Group())
        got = vae._decode_clip(z)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
