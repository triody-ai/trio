"""`cesium generate` on MiniMax-H3: a prompt to an mp4, from the command line."""

import io
import re

import numpy as np
import pytest

from support.h3 import PROMPT, keyframe_pair

diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
av = pytest.importorskip("av")
pytest.importorskip("diffusers.modular_pipelines.minimax_h3")  # a diffusers with MiniMax-H3 in it


def test_cesium_generate_makes_a_video_between_two_keyframes(h3_checkpoint, tmp_path, capsys):
    from cesium import cli

    root, _ = h3_checkpoint
    first, last = keyframe_pair()
    first.save(tmp_path / "first.png")
    last.save(tmp_path / "last.png")
    out = tmp_path / "fl2va.mp4"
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
            "--image",
            str(tmp_path / "first.png"),
            "--last-image",
            str(tmp_path / "last.png"),
            "--steps",
            "3",
            "--device",
            "cpu,cpu",
            "--memory",
            "1G",
            "--out",
            str(out),
        ]
    )
    with av.open(io.BytesIO(out.read_bytes())) as box:
        v = box.streams.video[0]
        assert (v.width, v.height) == (64, 32) and sum(1 for _ in box.decode(video=0)) == 124
    err = capsys.readouterr().err
    assert "conditioner" in err and "vision" in err and "h3 2 steps" in err, err


def test_cesium_generate_makes_a_video_of_its_references(h3_checkpoint, tmp_path, capsys):
    """An image, a video with sound and a sound, from files, ref2va's own transformer split over two devices."""
    from PIL import Image

    from cesium import cli
    from cesium import video as mp4

    root, _ = h3_checkpoint
    g = np.random.default_rng(2)
    Image.fromarray(g.integers(0, 256, (40, 40, 3), dtype=np.uint8)).save(tmp_path / "picture.png")
    (tmp_path / "clip.mp4").write_bytes(
        mp4.encode(
            g.integers(0, 256, (13, 32, 32, 3), dtype=np.uint8),
            12,
            (0.1 * g.standard_normal((2, 16000))).astype(np.float32),
            32000,
        )
    )
    with av.open(str(tmp_path / "sound.wav"), "w") as box:
        a = box.add_stream("pcm_s16le", rate=32000, layout="mono")
        frame = av.AudioFrame.from_ndarray(
            (3000 * g.standard_normal((1, 24000))).astype(np.int16), format="s16", layout="mono"
        )
        frame.sample_rate = 32000
        box.mux(a.encode(frame))
        box.mux(a.encode())
    out = tmp_path / "ref2va.mp4"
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
            "--ref",
            str(tmp_path / "picture.png"),
            "--ref",
            str(tmp_path / "clip.mp4"),
            "--ref",
            str(tmp_path / "sound.wav"),
            "--steps",
            "3",
            "--device",
            "cpu,cpu",
            "--memory",
            "1G",
            "--out",
            str(out),
        ]
    )
    with av.open(io.BytesIO(out.read_bytes())) as box:
        assert sum(1 for _ in box.decode(video=0)) == 124
    err = capsys.readouterr().err
    assert "h3_ref" in err and "conditioner" in err, err


def test_cesium_generate_writes_a_video_with_sound(h3_checkpoint, tmp_path, capsys):
    from cesium import cli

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
            "cpu",
            "--memory",
            "1G",
            "--out",
            str(out),
        ]
    )
    with av.open(io.BytesIO(out.read_bytes())) as box:
        v, a = box.streams.video[0], box.streams.audio[0]
        assert (v.width, v.height, v.average_rate) == (64, 32, 24)
        assert (a.rate, a.channels) == (32000, 2)
        assert sum(1 for _ in box.decode(video=0)) == 124
    err = capsys.readouterr().err
    assert "h3 2 steps" in err and "decoder" in err, err


def test_cesium_generate_draws_fasth3_videos(h3_checkpoint, h3_fasth3, tmp_path, capsys):
    """`--fasth3 --draws 2`: two videos of the prompt from four forwards each, an mp4 apiece."""
    from cesium import cli

    root, _ = h3_checkpoint
    bundle, _ = h3_fasth3
    out = tmp_path / "draft.mp4"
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
            "--device",
            "cpu",
            "--memory",
            "1G",
            "--fasth3",
            str(bundle),
            "--draws",
            "2",
            "--out",
            str(out),
        ]
    )
    said = capsys.readouterr().err
    assert "h3 8 steps" in said and "draft-0.mp4" in said and "draft-1.mp4" in said
    for i in range(2):
        with av.open(str(tmp_path / f"draft-{i}.mp4")) as box:
            assert sum(1 for _ in box.decode(video=0)) == 124
    assert (tmp_path / "draft-0.mp4").read_bytes() != (tmp_path / "draft-1.mp4").read_bytes()


def test_cesium_generate_splits_the_transformer_over_two_devices(h3_checkpoint, tmp_path, capsys):
    from cesium import cli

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
            "cpu,cpu",
            "--memory",
            "1G",
            "--out",
            str(out),
        ]
    )
    with av.open(io.BytesIO(out.read_bytes())) as box:
        assert sum(1 for _ in box.decode(video=0)) == 124
    err = capsys.readouterr().err
    assert re.search(r"h3 +steps 2, sequence over cpu,cpu", err) and "h3 2 steps" in err, err
