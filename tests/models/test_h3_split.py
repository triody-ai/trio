"""MiniMax-H3 split over several devices (a worker process each): the oracle is one device."""

import functools

import pytest
import torch

from cesium import pipeline
from cesium.engine import Engine
from cesium.models import h3
from cesium.pipeline import Pipeline
from cesium.stepper import Binding
from support.h3 import MB, PROMPT, Latents, canvas, denoised, fl2va, tokens

diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
av = pytest.importorskip("av")
pytest.importorskip("diffusers.modular_pipelines.minimax_h3")  # a diffusers with MiniMax-H3 in it


def fl2va_latents(root, devices: int) -> torch.Tensor:
    """The latents three fl2va steps make, the transformer and the VAEs on `devices` CPU worker processes."""
    request = fl2va(root)
    c = request.canvas
    with Engine(",".join(["cpu"] * devices), memory=256 * MB, processes=devices > 1) as engine:
        everyone = tuple(range(devices))
        engine.add(h3.H3(str(root), c, steps=4, dtype=torch.float32), device=everyone)
        engine.add(h3.Vision(str(root), torch.float32))
        engine.add(h3.Encoder(str(root), torch.float32, tokens_per_page=4))
        engine.add(h3.Conditioner(str(root), c, torch.float32))
        engine.add(Latents(c.page_floats))
        p = Pipeline()
        seen = p.add("vision", p.input("pictures"), outputs=("tokens",))
        _, hidden = p.add("encoder", seen, outputs=("text", "hidden"))
        rows = p.add("conditioner", p.input("conditions"), outputs=("rows",))
        p.output(p.add("latents", p.add("h3", hidden, rows, outputs=("latents",)), outputs=("bytes",)))
        events = []
        engine.open(
            p,
            request.prompts,
            request.sampling,
            conds={k: request.conds[k] for k in ("encoder", "h3")},
            inputs=request.inputs,
            on_event=events.append,
        )
        while engine.step():
            pass
    (out,) = [e for e in events if e[0] == "output"]
    return torch.frombuffer(bytearray(out[5][1]), dtype=torch.float32)


def test_fl2va_split_over_two_devices_denoises_as_one_does(h3_checkpoint):
    """The condition rows, which only the leader reads, broadcast to the group with the text every step."""
    root, _ = h3_checkpoint
    torch.testing.assert_close(fl2va_latents(root, 2), fl2va_latents(root, 1), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("devices", [2, 4])
def test_the_sequence_split_over_devices_denoises_as_one_does(h3_checkpoint, devices):
    """Ulysses on CPU worker processes: each a run of rows that do not divide evenly, heads traded around
    attention, the leader gathering the steps back; against the transformer on one device."""
    root, _ = h3_checkpoint
    rows = len(tokens(root)) + canvas(root).audio_rows + canvas(root).video_rows
    assert rows % devices, "the runs should not divide evenly"
    torch.testing.assert_close(denoised(root, devices), denoised(root, 1), rtol=1e-5, atol=1e-5)


class Raw:
    """A writer of raw frames, a clip at a time, and the sound after them."""

    def __init__(self, sound):
        self.sound = sound

    def frames(self, frames):
        return frames.tobytes()

    def close(self):
        return self.sound.cpu().numpy().tobytes()


class Frames(h3.Decoder):
    """The decoder with tiles small enough that a test canvas has several (three of 32 pixels over 64), writing
    its raw frames and sound rather than an mp4."""

    def bind(self, b: Binding) -> None:
        super().bind(b)
        self.vae.enable_tiling(
            tile_sample_min_height=32,
            tile_sample_min_width=32,
            tile_sample_min_overlap_height=16,
            tile_sample_min_overlap_width=16,
        )

    def open(self, cv, sound):
        return Raw(sound)


@functools.cache
def decoded(root, devices: int) -> bytes:
    """What the decoder makes of three steps' latents, split over `devices` CPU worker processes; on one, in this
    one.  The transformer is on the first device either way, so the latents are the same.  A portrait canvas, so
    that a clip is three rows of tiles."""
    c = canvas(root, height=64, width=32)
    with Engine(",".join(["cpu"] * devices), memory=256 * MB, processes=devices > 1) as engine:
        engine.add(h3.H3(str(root), c, steps=4, dtype=torch.float32))
        engine.add(h3.Encoder(str(root), torch.float32, tokens_per_page=4))
        engine.add(Frames(str(root), c, torch.float32), device=tuple(range(devices)))
        events = []
        engine.open(
            pipeline.h3(),
            {"encoder": ("tokens", tokens(root))},
            {"encoder": {"max_new": 0}},
            conds={"h3": ("tokens", [7])},
            on_event=events.append,
        )
        while engine.step():
            pass
    return b"".join(e[5][1] for e in events if e[0] == "output")  # a clip's frames at a time, the sound last


@pytest.mark.parametrize("draws", [2, 3])
def test_draws_side_by_side_a_device_each_are_the_draws_one_device_makes(h3_checkpoint, h3_fasth3, draws):
    """Split by rows over two CPU worker processes, the transformer and the decoder take a draw a device (three:
    two on one): every draw's mp4 is, byte for byte, the one a single device makes."""
    root, _ = h3_checkpoint
    bundle, _ = h3_fasth3
    c = canvas(root)
    request = h3.Requests(root).make(PROMPT, 5, frames=c.frames, size=(c.height, c.width), draws=draws)

    from collections import Counter

    batches = Counter()

    def run(devices: int) -> dict[str, bytes]:
        split = "rows" if devices > 1 else "sequence"
        out = {}
        batches.clear()
        with Engine(",".join(["cpu"] * devices), memory=256 * MB, processes=devices > 1) as engine:
            engine.on_batch.append(lambda stepper, sessions, seconds: batches.update([stepper]))
            every = tuple(range(devices))
            engine.add(h3.H3(str(root), c, dtype=torch.float32, student=h3.Student.load(bundle), split=split), every)
            engine.add(h3.Encoder(str(root), torch.float32, tokens_per_page=4))
            engine.add(h3.Decoder(str(root), c, torch.float32, split="rows" if devices > 1 else "tiles"), every)
            request.open(engine, on_event=lambda e: e[0] == "output" and out.setdefault(e[2], []).append(e[5][1]))
            while engine.step():
                pass
        return {name: b"".join(chunks) for name, chunks in out.items()}

    apart = run(2)
    # Every step of every draw in one batch, and every draw's clip i in another: the devices side by side.
    assert batches["h3"] == 4 and batches["decoder"] == c.clips
    together = run(1)
    assert sorted(apart) == [f"decoder.{i}.av" for i in range(draws)] and apart == together


@pytest.mark.parametrize("devices", [2, 3])
def test_the_decoder_split_over_devices_decodes_as_one_does(h3_checkpoint, devices):
    """Three rows of tiles a clip over two devices (two and one) and over three: the same bytes as one device."""
    root, _ = h3_checkpoint
    assert decoded(root, devices) == decoded(root, 1)


def test_heads_that_do_not_divide_over_the_devices_are_refused(h3_checkpoint):
    with Engine("cpu,cpu,cpu", memory=64 * MB, processes=True) as engine:
        with pytest.raises(RuntimeError, match="4 heads do not split over 3 devices"):
            engine.add(
                h3.H3(str(h3_checkpoint[0]), canvas(h3_checkpoint[0]), steps=4, dtype=torch.float32), device=(0, 1, 2)
            )
