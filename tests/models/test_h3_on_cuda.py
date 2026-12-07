"""MiniMax-H3 on CUDA: bfloat16 and the fast kernels stay close to float32 on the CPU."""

import io

import numpy as np
import pytest
import torch

from support.h3 import MB, PROMPT, canvas, denoised, reference_hidden, tokens
from trio_engine.engine import Engine
from trio_engine.models import h3
from trio_engine.pipeline import Pipeline
from trio_engine.recipe import START

diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
av = pytest.importorskip("av")
pytest.importorskip("diffusers.modular_pipelines.minimax_h3")

from diffusers.modular_pipelines.minimax_h3.before_denoise import (  # noqa: E402
    MiniMaxH3PrepareLayoutStep,
    MiniMaxH3SetTimestepsStep,
)

pytestmark = pytest.mark.gpu


def close(got: torch.Tensor, want: torch.Tensor) -> float:
    """The error of `got` relative to `want`, over the whole tensor."""
    return ((got.float().cpu() - want.float()).norm() / want.float().norm()).item()


def test_on_cuda_in_bfloat16_the_encoder_and_transformer_stay_close(h3_checkpoint):
    """The CUDA paths (Triton kernels, paged attention, fused SDPA) in bfloat16, against the float32 references."""
    from diffusers import MiniMaxH3Transformer3DModel

    root, text_model = h3_checkpoint
    c = canvas(root)
    engine = Engine(START, "cuda", memory=256 * MB)
    encoder = h3.Encoder(str(root), torch.bfloat16, tokens_per_page=4)
    model = h3.H3(str(root), c, steps=4, dtype=torch.bfloat16)
    engine.add(encoder)
    engine.add(model)
    p = Pipeline()
    _, hidden = p.add("encoder", outputs=("text", "hidden"))
    p.output(hidden)
    ids, got = tokens(root), []

    def read(e):
        if e[0] == "output":
            pages = torch.tensor(e[5][2], device=encoder.hidden.device)
            got.append(encoder.hidden[pages // encoder.hidden.shape[1], pages % encoder.hidden.shape[1]].clone())

    engine.open(p, {"encoder": ("tokens", ids)}, {"encoder": {"max_new": 0}}, on_event=read)
    while engine.step():
        pass
    assert close(torch.cat(got), reference_hidden(text_model, ids)) < 0.05

    reference = MiniMaxH3Transformer3DModel.from_pretrained(root / "transformer").eval()
    torch.manual_seed(1)
    T = 5
    text, video, audio = torch.randn(T, 64), torch.randn(c.video_rows, c.row_width), torch.randn(c.audio_rows, 32)
    pos, tags, vidx, aidx, widx, _, _ = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        torch.ones(T, dtype=torch.long),
        c.latent_frames,
        c.latent_height,
        c.latent_width,
        c.audio_latents,
        c.patch,
        h3.STEREO,
        h3.AUDIO,
        h3.VIDEO,
    )
    times, which = MiniMaxH3SetTimestepsStep.build_row_timesteps(vidx, aidx, 0, 0, T, 0.3, 0.6, 1.0, 1.0)
    with torch.no_grad():
        want = reference(
            hidden_states=video[None],
            audio_hidden_states=audio[None],
            encoder_hidden_states=text[None],
            timestep=times,
            timestep_indices=which,
            token_tags=tags,
            position_ids=pos,
            video_indices=vidx,
            audio_indices=aidx,
            text_indices=widx,
            return_dict=False,
        )
        cuda = lambda x: x.cuda()  # noqa: E731
        ours = model.forward(
            *map(cuda, (text, video, audio, torch.tensor([0.3, 0.6]))), model.ready(h3.Layout.t2va(T, c))
        )
    assert close(ours[0], want[0][0]) < 0.05 and close(ours[1], want[1][0]) < 0.05


def test_trio_generate_on_cuda(h3_checkpoint, tmp_path, capsys):
    from trio_engine import cli

    root, _ = h3_checkpoint
    out = tmp_path / "h3.mp4"
    cli.main(
        [
            "generate",
            str(root),
            "--pipeline",
            "h3",
            "--prompt",
            PROMPT,
            "--frames",
            "124",
            "--height",
            "32",
            "--width",
            "64",
            "--steps",
            "3",
            "--device",
            "cuda",
            "--memory",
            "2G",
            "--out",
            str(out),
        ]
    )
    with av.open(io.BytesIO(out.read_bytes())) as box:
        assert sum(1 for _ in box.decode(video=0)) == 124
    assert "h3 2 steps" in capsys.readouterr().err


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
@pytest.mark.parametrize("task", ["fl2va", "ref2va"])
def test_keyframes_and_references_on_two_gpus(h3_checkpoint, tmp_path, task):
    """The CUDA paths of what conditions a video: the vision tower and the VAEs' encoders in bfloat16, the
    condition rows broadcast over NCCL, ref2va's clean audio with them."""
    from PIL import Image

    from trio_engine import cli

    root, _ = h3_checkpoint
    g = np.random.default_rng(3)
    for name in ("a", "b"):
        Image.fromarray(g.integers(0, 256, (40, 70, 3), dtype=np.uint8)).save(tmp_path / f"{name}.png")
    media = (
        ["--image", str(tmp_path / "a.png"), "--last-image", str(tmp_path / "b.png")]
        if task == "fl2va"
        else ["--ref", str(tmp_path / "a.png")]
    )
    out = tmp_path / f"{task}.mp4"
    cli.main(
        [
            "generate",
            str(root),
            "--pipeline",
            "h3",
            "--prompt",
            PROMPT,
            "--height",
            "32",
            "--width",
            "64",
            *media,
            "--steps",
            "3",
            "--device",
            "cuda:0,cuda:1",
            "--memory",
            "2G",
            "--out",
            str(out),
        ]
    )
    with av.open(io.BytesIO(out.read_bytes())) as box:
        assert sum(1 for _ in box.decode(video=0)) == 124


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_on_two_gpus_the_split_transformer_stays_close(h3_checkpoint, tmp_path, capsys):
    """NCCL, bfloat16 and the CUDA kernels under the split, against one CPU device in float32; then the whole
    command line on two GPUs."""
    from trio_engine import cli

    root, _ = h3_checkpoint
    assert close(denoised(root, 2, "cuda", torch.bfloat16), denoised(root, 1)) < 0.05
    out = tmp_path / "h3.mp4"
    cli.main(
        [
            "generate",
            str(root),
            "--pipeline",
            "h3",
            "--prompt",
            PROMPT,
            "--frames",
            "124",
            "--height",
            "32",
            "--width",
            "64",
            "--steps",
            "3",
            "--device",
            "cuda:0,cuda:1",
            "--memory",
            "2G",
            "--out",
            str(out),
        ]
    )
    with av.open(io.BytesIO(out.read_bytes())) as box:
        assert sum(1 for _ in box.decode(video=0)) == 124
    assert "sequence over cuda:0,1" in capsys.readouterr().err
