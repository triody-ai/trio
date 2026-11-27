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

from cesium.models.minicpm_o.flow import SILENCE, Flow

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
        row = (torch.tensor(chunk["codes"]), turn, chunk["last"])
        mu, _, _ = flow.encode([row])
        ((mel, turn),) = flow.chunks([row])
        torch.testing.assert_close(mu, chunk["mu"], rtol=0, atol=1e-4)
        torch.testing.assert_close(mel[None], chunk["mel"], rtol=0, atol=3e-4)

    # The next turn in this voice starts where this one did.
    for name, value in kept.items():
        assert torch.equal(getattr(start, name), value), name


@pytest.mark.model
@pytest.mark.skipif(not (MODEL and RECORDING), reason="CESIUM_MINICPM_O and CESIUM_MINICPM_O_VOICE name no run")
def test_turns_are_spoken_together_whatever_each_has_said():
    """Four turns in a voice as a batch: one at its first chunk, a short one; one four chunks in, whose keys
    have been trimmed, at a whole chunk; that one again at its last chunk, shorter and with nothing read
    ahead; and another at a first chunk of other codes.  Each is given the mel it is given alone, as long as
    its own, and is left what it would have kept.  Two Euler steps: what is batched is the same."""
    recorded = torch.load(RECORDING, weights_only=False)
    flow = Flow.load(Path(MODEL) / "assets" / "token2wav", steps=2)
    voice = recorded["voice"]
    start = far = flow.voice(voice["codes"], voice["speaker"], voice["mel"])
    chunks = [torch.tensor(c["codes"]) for c in recorded["chunks"]]
    for codes in chunks[:4]:
        ((_, far),) = flow.chunks([(codes, far, False)])
    assert far.keys.shape[4] > start.keys.shape[4]
    rows = [
        (chunks[0][:11], start, False),
        (chunks[4], far, False),
        (chunks[5], far, True),
        (torch.cat([torch.full((3,), SILENCE), voice["codes"][0, 40:60]]), start, False),
    ]
    alone = [flow.chunks([row])[0] for row in rows]
    for (mel, after), (mine, kept), (codes, _, last) in zip(flow.chunks(rows), alone, rows, strict=True):
        assert mel.shape == mine.shape == (80, 2 * (len(codes) if last else len(codes) - 3))
        torch.testing.assert_close(mel, mine, rtol=0, atol=1e-4)
        for name in ("speaker", "ahead", "up", "codes", "frames", "convs", "keys"):
            torch.testing.assert_close(getattr(after, name), getattr(kept, name), rtol=0, atol=2e-4, msg=name)


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.skipif(not (MODEL and RECORDING), reason="CESIUM_MINICPM_O and CESIUM_MINICPM_O_VOICE name no run")
def test_a_batch_replayed_is_the_batch_run_as_it_comes(monkeypatch):
    """On a card: three turns that are not alike, run as they come and then through the graph of four rows,
    which is over more frames and more keys than any of them has and holds what the batch before left there.
    The mel and what each turn keeps are the same within 1e-4, the convolutions reading all of a float: with
    eleven bits of it (TF32) a batch of another shape is convolved another way, and is 3e-3 from itself."""
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    recorded = torch.load(RECORDING, weights_only=False)
    flow = Flow.load(Path(MODEL) / "assets" / "token2wav", steps=recorded["steps"]).cuda()
    voice = {name: value.cuda() for name, value in recorded["voice"].items()}
    start = far = flow.voice(voice["codes"], voice["speaker"], voice["mel"])
    chunks = [torch.tensor(c["codes"]).cuda() for c in recorded["chunks"]]
    for codes in chunks[:4]:
        ((_, far),) = flow.chunks([(codes, far, False)])
    rows = [(chunks[0][:11], start, False), (chunks[4], far, False), (chunks[5], far, True)]
    as_it_comes = flow.chunks(rows)
    flow.capture((1, 4), 54, 512)
    flow.chunks([(chunks[1], far, False)] * 4)
    for (mel, after), (mine, kept) in zip(flow.chunks(rows), as_it_comes, strict=True):
        torch.testing.assert_close(mel, mine, rtol=0, atol=1e-4)
        for name in ("convs", "keys"):
            torch.testing.assert_close(getattr(after, name), getattr(kept, name), rtol=0, atol=2e-4, msg=name)
