"""MiniMax-H3's geometry, layout and sampler against diffusers: pure functions, no engine."""

import pytest
import torch

from cesium.models import h3
from support.h3 import canvas, fl2va

diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
av = pytest.importorskip("av")
pytest.importorskip("diffusers.modular_pipelines.minimax_h3")  # a diffusers with MiniMax-H3 in it

from diffusers.modular_pipelines.minimax_h3 import modular_pipeline as mp  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.before_denoise import (  # noqa: E402
    MiniMaxH3PrepareLayoutStep,
)


@pytest.mark.parametrize("frames,height,width", [(124, 768, 1344), (124, 32, 64), (345, 1344, 768), (130, 512, 512)])
def test_canvas_and_positions_match_diffusers(h3_checkpoint, frames, height, width):
    root, _ = h3_checkpoint
    c = canvas(root, frames, height, width)
    aligned = mp.align_num_frames(frames, 17, 5)
    assert c.frames == aligned
    assert c.latent_frames == mp.video_latent_num_frames(aligned, 17, 5)
    assert c.audio_latents == mp.audio_latent_num_frames(aligned)
    for text in (1, 77):
        pos, tags, video, audio, words, _, _ = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            torch.ones(text, dtype=torch.long),
            c.latent_frames,
            c.latent_height,
            c.latent_width,
            c.audio_latents,
            c.patch,
            h3.STEREO,
            h3.AUDIO,
            h3.VIDEO,
        )
        # The sequence is [text | audio | video], each a contiguous block.
        S = pos.shape[0]
        assert torch.equal(words, torch.arange(text))
        assert torch.equal(audio, torch.arange(text, text + c.audio_rows))
        assert torch.equal(video, torch.arange(text + c.audio_rows, S))
        assert S == text + c.audio_rows + c.video_rows
        assert torch.equal(h3.positions(text, c), pos)


@pytest.mark.parametrize("seconds,frames", [(5, 124), (10, 243), (12.5, 311), (15, 345)])
def test_seconds_are_the_frames_diffusers_aligns_to_and_fifteen_is_its_longest(h3_checkpoint, seconds, frames):
    g = h3.Geometry.load(h3_checkpoint[0])
    assert g.frames(seconds) == frames
    assert mp.align_num_frames(frames, 17, 5) == frames and frames / 24 <= 15
    with pytest.raises(ValueError, match="5 to 15 seconds"):
        g.canvas(360, 768, 1344)  # aligned to 362, 15.08 s: diffusers refuses it too
    with pytest.raises(ValueError, match="5 to 15 seconds"):
        g.frames(4)


@pytest.mark.parametrize("aspect", [(16, 9), (9, 16), (1, 1), (4, 3), (1, 4), (4, 1), (1920, 1080), (1000, 777)])
def test_a_canvas_is_resolved_from_an_aspect_as_diffusers_resolves_it(h3_checkpoint, aspect):
    g = h3.Geometry.load(h3_checkpoint[0])
    assert g.size(*aspect) == mp.resolve_canvas_size(*aspect, 32, 768, 768 * 1344)
    assert g.largest().page_floats >= g.canvas(345, *g.size(*aspect)).page_floats


def test_aspects_beyond_four_to_one_are_refused(h3_checkpoint):
    with pytest.raises(ValueError, match="1:4 to 4:1"):
        h3.Geometry.load(h3_checkpoint[0]).size(5, 1)


def test_patchify_is_diffusers_and_unpatchify_undoes_it(h3_checkpoint):
    from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents

    c = canvas(h3_checkpoint[0])
    latents = torch.randn(c.channels, c.latent_frames, c.latent_height, c.latent_width)
    rows = c.patchify(latents)
    assert torch.equal(rows, patchify_video_latents(latents[None], c.patch))
    assert torch.equal(c.unpatchify(rows), latents)


@pytest.mark.parametrize("shift", [12.0, 3.0])
@pytest.mark.parametrize("points", [50, 6])
def test_sigmas_and_euler_match_the_scheduler(shift, points):
    from diffusers import MiniMaxH3Scheduler

    s = MiniMaxH3Scheduler(shift=shift)
    s.set_timesteps(points)
    ours = h3.sigmas(points, shift)
    assert torch.equal(ours, s.sigmas)
    torch.manual_seed(0)
    x = torch.randn(7, 5)
    for i, t in enumerate(s.timesteps):
        v = torch.randn(7, 5)
        want = s.step(v, t, x).prev_sample
        x_next = h3.euler(x, v, 1 - ours[i], ours[i], ours[i + 1])
        assert torch.equal(x_next, want)
        x = want


def test_fl2va_positions_and_tags_are_diffusers_layout(h3_checkpoint):
    root, _ = h3_checkpoint
    request = fl2va(root)
    c, want_ = request.canvas, h3.Conditions.parse(request.conds["h3"][1])
    text = len(request.prompts["encoder"][1])
    layout = h3.Layout.fl2va(text, c, want_.keyframes, want_.vision)
    tags = torch.ones(text, dtype=torch.long)
    for start, n in want_.vision:
        tags[start : start + n] = 0
    pos, row_tags, *_ = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        tags,
        c.latent_frames,
        c.latent_height,
        c.latent_width,
        c.audio_latents,
        c.patch,
        h3.STEREO,
        h3.AUDIO,
        h3.VIDEO,
        keyframe_anchors=("first", "last"),
    )
    assert torch.equal(layout.positions, pos)
    assert [t for s in layout.segments for t in [s.tag] * s.rows] == row_tags.tolist()


def test_canvas_refuses_a_size_the_vae_cannot_tile(h3_checkpoint):
    with pytest.raises(ValueError, match="multiple of 32x32"):
        canvas(h3_checkpoint[0], height=48)
