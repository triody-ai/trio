"""MiniCPM-o's flow against the vendor's, on its real weights and a recorded run of the vendor's `Token2wav`,
when both are at hand: CESIUM_MINICPM_O=/path/to/the/checkpoint's/snapshot and
CESIUM_MINICPM_O_VOICE=/path/to/voice.pt, the recording.

The recording is of a voice (its codes, its speaker and its mel), the noise the vendor's flow had drawn, and a
turn in that voice, a `stream` call a chunk: the codes it was given, and what its Conformer and its solver made
of them."""

import os
from pathlib import Path

import pytest
import torch

from cesium.models.minicpm_o.flow import SILENCE, Flow, apart, together

MODEL, RECORDING = os.environ.get("CESIUM_MINICPM_O"), os.environ.get("CESIUM_MINICPM_O_VOICE")


@pytest.mark.model
@pytest.mark.skipif(not (MODEL and RECORDING), reason="CESIUM_MINICPM_O and CESIUM_MINICPM_O_VOICE name no run")
def test_the_flow_is_the_vendors_chunk_by_chunk():
    """Six chunks of a turn: after the third the vendor first trims what the attentions keep, and from the
    fourth every chunk starts from the same noise; the sixth is the turn's last, with nothing read ahead.
    What a frame is to say is the vendor's within 1e-4 and the mel, through ten Euler steps, within 3e-4 (of
    values between -12 and 2)."""
    recorded = torch.load(RECORDING, weights_only=False)
    flow = Flow.load(Path(MODEL) / "assets" / "token2wav", steps=recorded["steps"])
    flow.noise = recorded["noise"]
    voice = recorded["voice"]
    start = flow.voice(voice["codes"], voice["speaker"], voice["mel"])
    kept = {name: value.clone() for name, value in vars(start).items() if isinstance(value, torch.Tensor)}

    turn = start
    for chunk in recorded["chunks"]:
        codes = torch.tensor([chunk["codes"]])
        mu, _ = flow.encode(codes, turn, chunk["last"])
        mel, turn = flow.chunk(codes, turn, chunk["last"])
        torch.testing.assert_close(mu, chunk["mu"], rtol=0, atol=1e-4)
        torch.testing.assert_close(mel, chunk["mel"], rtol=0, atol=3e-4)

    # The next turn in this voice starts where this one did.
    for name, value in kept.items():
        assert torch.equal(getattr(start, name), value), name


@pytest.mark.model
@pytest.mark.skipif(not (MODEL and RECORDING), reason="CESIUM_MINICPM_O and CESIUM_MINICPM_O_VOICE name no run")
def test_turns_as_far_along_run_as_rows_of_one():
    """Two turns in a voice, at their first chunks with different codes: run together they make what each makes
    alone, and each is left what it would have kept.  Two Euler steps: what is batched is the same."""
    recorded = torch.load(RECORDING, weights_only=False)
    flow = Flow.load(Path(MODEL) / "assets" / "token2wav", steps=2)
    voice = recorded["voice"]
    start = flow.voice(voice["codes"], voice["speaker"], voice["mel"])
    ours = [recorded["chunks"][0]["codes"], [SILENCE] * 3 + voice["codes"][0, 40:53].tolist()]
    alone = [flow.chunk(torch.tensor([codes]), start, False) for codes in ours]
    mel, turn = flow.chunk(torch.tensor(ours), together([start, start]), False)
    for row, after, (mine, kept) in zip(mel, apart(turn), alone, strict=True):
        torch.testing.assert_close(row, mine[0], rtol=0, atol=1e-4)
        assert after.shape == kept.shape
        for name in ("speaker", "ahead", "up", "codes", "frames", "convs", "keys"):
            torch.testing.assert_close(getattr(after, name), getattr(kept, name), rtol=0, atol=2e-4, msg=name)
