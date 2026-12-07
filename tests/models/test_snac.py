"""Orpheus-style speech pipeline on CPU: a fake LLM emitting codec tokens, real SNAC."""

import pytest
import torch

from trio_engine import pipeline
from trio_engine.engine import Clock, Engine
from trio_engine.models.snac import AUDIO_BASE, CODEBOOK, END_OF_SPEECH, FRAME_SAMPLES, OrpheusCodes, Snac
from trio_engine.recipe import START
from trio_engine.stepper import Binding, Manifest, Stepper

pytestmark = pytest.mark.model
pytest.importorskip("snac")

MB = 1 << 20


class FakeOrpheus(Stepper):
    """Emits a start marker, then a deterministic stream of audio tokens."""

    manifest = Manifest(
        name="lm",
        autoregressive=True,
        max_num_batched_tokens=64,
        max_batch_size=4,
        kv_page_bytes=1024,
        tokens_per_page=4,
    )

    def bind(self, b: Binding) -> None:
        pass

    def step(self, steps):
        outs = []
        for r in steps:
            if not r.sample:
                outs.append(None)
                continue
            i = len(r.context) + len(r.tokens) - 8 if r.context else r.start + len(r.tokens) - 8
            outs.append(128257 if i == 0 else AUDIO_BASE + ((i - 1) % 7) * CODEBOOK + (i * 37) % CODEBOOK)
        return outs


def test_tokens_become_audio_frames():
    engine = Engine(START, "cpu", memory=256 * MB)
    engine.add(FakeOrpheus())
    engine.add(OrpheusCodes())
    engine.add(Snac())
    events = []
    prompt = [1, 2, 3, 4, 5, 6, 7, 8]
    sampling = {"max_new": 1 + 7 * 5, "eos": [END_OF_SPEECH], "temperature": 0.0}
    engine.open(
        pipeline.orpheus(),
        {"lm": ("tokens", prompt)},
        {"lm": sampling},
        clocks={"snac.audio": Clock(0, 24000.0)},
        on_event=events.append,
    )
    while engine.step():
        pass
    out = [e for e in events if e[0] == "output"]
    assert [e[2] for e in out] == ["snac.audio"] * 4
    assert [(e[3], e[4]) for e in out] == [(0, 2048), (2048, 2048), (4096, 2048), (6144, 4096)]
    pcm = b"".join(e[5][1] for e in out)
    assert len(pcm) == 5 * FRAME_SAMPLES * 2
    wave = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float()
    assert wave.abs().max() > 0
    assert events[-1][0] == "finished"
