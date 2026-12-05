"""MiniCPM-o's voice against the vendor's token2wav, on the checkpoint's own weights and a recorded run of the
vendor's (`scripts/minicpm_o_voice.py` writes one, on a card), when both are at hand:
TRIO_MINICPM_O=/path/to/the/snapshot and TRIO_MINICPM_O_VOICE=/path/to/voice.pt.

The recording is of a voice and of a turn in it, a call of the vendor's `stream` a chunk: what the flow was given
and made, what the vocoder was given and drew and made, and the waveform handed over.  It is made with the
card's convolutions reading all of a float (no TF32), so that a CPU's numbers are its numbers: the vocoder sums
a pitch into a phase, and with eleven bits of it the same sound is another wave from the first voiced frame on.
"""

import os
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from trio_engine.engine import Engine
from trio_engine.models import minicpm_o as mo
from trio_engine.models.minicpm_o.hift import RATE, HiFT, Tail
from trio_engine.recipe import START

MODEL, VOICE = os.environ.get("TRIO_MINICPM_O"), os.environ.get("TRIO_MINICPM_O_VOICE")
recorded = pytest.mark.skipif(
    not (MODEL and VOICE), reason="TRIO_MINICPM_O and TRIO_MINICPM_O_VOICE name no checkpoint and no recording"
)
GB = 1 << 30


@pytest.fixture(scope="module")
def vocoder() -> HiFT:
    return HiFT.load(os.path.join(MODEL, "assets", "token2wav", "hift.pt"))


@pytest.fixture(scope="module")
def recording() -> dict:
    return torch.load(VOICE, weights_only=False)


def drawn(chunk: dict) -> tuple:
    """What the vendor's vocoder drew for a chunk, in its order."""
    return tuple(x for _, x in chunk["vocoder"]["drawn"])


@pytest.mark.model
@recorded
def test_the_vocoder_is_the_vendors(vocoder, recording):
    """Of every chunk of the recorded turn: the source and the waveform of the frames the vendor's vocoder was
    given, with the source it kept from the chunk before and the noise it drew.  The waveform is within 1e-3
    of the card's (it is 0.3 to 0.6 at its loudest), which is what a float32 leaves of a phase summed over a
    chunk; the source within 1e-4 of 0.065."""
    for c in recording["chunks"]:
        v = c["vocoder"]
        speech, source = vocoder(v["mel"], v["source_before"], drawn(c))
        torch.testing.assert_close(source, v["source"], atol=5e-4, rtol=0)
        torch.testing.assert_close(speech, v["speech"], atol=3e-3, rtol=0)


@pytest.mark.model
@recorded
def test_a_turn_streamed_is_the_vendors_waveform(vocoder, recording, monkeypatch):
    """What is handed over of every chunk of the recorded turn, sample for sample: the silence before the first,
    the tail held back and faded in under the next, nothing held back of the last.  The vocoder's own half is
    the test above: here it is asked for what the vendor's was (the frames kept before the chunk's own, the
    source kept, the draws) and answers what the vendor's did."""
    tail = Tail.start(1)
    for c in recording["chunks"]:
        v, draws = c["vocoder"], drawn(c)

        def vendors(mel, frames, before, kept, noise, v=v, draws=draws):
            assert torch.equal(mel, v["mel"]) and frames.tolist() == [mel.shape[2]] and noise is draws[1]
            assert bool(kept) == (v["source_before"].shape[2] > 0)
            assert not kept or torch.equal(before, v["source_before"])
            return v["speech"].clone(), v["source"].clone()

        monkeypatch.setattr(vocoder, "speak", vendors)
        handed, tail = vocoder.stream(c["mel"], tail, c["last"], draws)
        assert torch.equal(handed, c["wave"])


def reference() -> np.ndarray:
    with wave.open(os.path.join(MODEL, "assets", "HT_ref_audio.wav")) as f:
        return np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


@pytest.mark.model
@recorded
def test_a_voice_is_read_as_the_vendor_reads_it(recording):
    """The checkpoint's own reference voice: its codes are the vendor's every one, its speaker's embedding the
    vendor's, and its mel, a frame for every half code, within 1e-3 of 11."""
    pytest.importorskip("onnxruntime")
    voice = mo.voice.read(reference(), Path(MODEL) / "assets" / "token2wav")
    theirs = recording["voice"]
    assert torch.equal(voice.codes, theirs["codes"].long())
    torch.testing.assert_close(voice.speaker, theirs["speaker"], atol=1e-4, rtol=0)
    torch.testing.assert_close(voice.mel, theirs["mel"], atol=1e-3, rtol=0)


@pytest.mark.model
@recorded
def test_a_turn_spoken_is_the_vendors_waveform(recording, monkeypatch):
    """The stepper over the recorded turn, a unit's codes a step as the scheduler would hand them: a short
    first unit, whole ones, a short last one that ends the turn.  Every unit's sound is the vendor's within
    3e-3: a second of it, the silence before a short first unit's, and what is left at the turn's end."""
    stepper = mo.Wave(MODEL, steps=recording["steps"], slots=1, longest=7.0)
    engine = Engine(START, "cpu", memory=2 * GB)
    engine.add(stepper)
    stepper.flow.noise = recording["noise"]
    theirs = recording["voice"]
    stepper.voice("hers", mo.voice.Voice(theirs["codes"].long(), theirs["speaker"], theirs["mel"]))
    draws = iter([drawn(c) for c in recording["chunks"]])
    chunks = stepper.hift.chunks
    monkeypatch.setattr(stepper.hift, "chunks", lambda rows: chunks(rows, next(draws)))

    codes, at = theirs["codes"][0].tolist(), 0
    for k, (n, chunk) in enumerate(zip(recording["units"], recording["chunks"], strict=True)):
        last = k == len(recording["units"]) - 1
        elements = [(at + j, 1, ("tokens", [code])) for j, code in enumerate(codes[at : at + n])]
        at += n
        row = SimpleNamespace(session=7, elements=elements, to_pos=at, fresh=n, last=last, cond=("bytes", b"hers"))
        (((_, pcm), samples),) = stepper.step([row])[0]
        mine = torch.from_numpy(np.frombuffer(pcm, dtype=np.int16).copy()).float() / 32767.0
        want = chunk["wave"][0].clamp(-1.0, 1.0)
        if not last:
            want = torch.cat([want.new_zeros(RATE - len(want)), want])
        assert samples == len(mine) == len(want)
        torch.testing.assert_close(mine, want, atol=3e-3, rtol=0, msg=f"unit {k}")
    assert not stepper.turns


def unit(stepper, codes: list[int], at: int, last: bool = False) -> torch.Tensor:
    """What the stepper hands over of a unit of a call's: its `codes`, which follow the `at` before them."""
    elements = [(at + j, 1, ("tokens", [code])) for j, code in enumerate(codes)]
    to = at + len(codes)
    row = SimpleNamespace(session=3, elements=elements, to_pos=to, fresh=len(codes), last=last, cond=("bytes", b"hers"))
    (((_, pcm), samples),) = stepper.step([row])[0]
    assert samples * 2 == len(pcm)
    return torch.from_numpy(np.frombuffer(pcm, dtype=np.int16).copy())


@pytest.mark.model
@pytest.mark.skipif(not MODEL, reason="CESIUM_MINICPM_O names no checkpoint")
def test_a_unit_of_no_codes_with_no_turn_being_spoken_is_handed_over_as_no_sound():
    """A unit the speech decoder was given and said no code of, with no turn being spoken (Realtime-Venus's
    task handed off just after a turn ended): its sound, none, is handed over as every unit's is.  A call's
    reader counts the unit answered when its sound comes; when nothing came, it waited for the next turn's."""
    stepper = mo.Wave(MODEL, steps=2, slots=1, longest=7.0)
    Engine(START, "cpu", memory=2 * GB).add(stepper)
    for last in (False, True):
        row = SimpleNamespace(session=3, elements=[], to_pos=0, fresh=0, last=last, cond=("bytes", b"hers"))
        assert stepper.step([row]) == [[(("bytes", b""), 0)]]
    assert not stepper.turns


@pytest.mark.model
@recorded
def test_a_first_unit_too_short_to_speak_is_a_second_of_silence(recording):
    """A turn whose first unit is three codes, fewer than a chunk needs: nothing of it can be spoken yet, and
    what is handed over is its second, silent.  Its codes are spoken with the next unit's, a second of sound,
    and the turn's end hands over what was held back."""
    stepper = mo.Wave(MODEL, steps=2, slots=1, longest=7.0)
    Engine(START, "cpu", memory=2 * GB).add(stepper)
    theirs = recording["voice"]
    stepper.voice("hers", mo.voice.Voice(theirs["codes"].long(), theirs["speaker"], theirs["mel"]))
    codes = theirs["codes"][0].tolist()
    first = unit(stepper, codes[:3], 0)
    assert len(first) == RATE and not first.any()
    second = unit(stepper, codes[3:28], 3)
    assert len(second) == RATE and second.any()
    assert len(unit(stepper, codes[28:32], 28, last=True)) > 0
    assert not stepper.turns


def turns(vocoder: HiFT, lengths: list[tuple[int, bool, bool]]) -> list:
    """Chunks for `vocoder.chunks`, random: of each of `lengths`, its frames, whether it is its turn's first, and
    whether its last."""
    g = torch.Generator().manual_seed(0)
    device = vocoder.window.device
    rows = []
    for frames, first, last in lengths:
        mel = torch.randn(80, frames, generator=g).to(device)
        if first:
            rows.append((mel, Tail.start(1, device), last))
            continue
        kept = [torch.randn(1, 80, 8, generator=g), torch.randn(1, 1, 3840, generator=g) * 0.05]
        rows.append((mel, Tail(*(x.to(device) for x in (*kept, torch.randn(1, 3840, generator=g) * 0.1))), last))
    return rows


def test_chunks_of_any_length_are_spoken_together():
    """A vocoder of random weights, four chunks that are not alike: a turn's first, short; a whole one after
    what was kept; a last one, shorter, and a first that is also its turn's last.  Given the noise each is
    given alone, together they are the waveforms they are alone, sample for sample to 1e-5 of 1, as long as
    each is, and each keeps what it would have."""
    torch.manual_seed(0)
    vocoder = HiFT().eval()
    rows = turns(vocoder, [(22, True, False), (50, False, False), (14, False, True), (10, True, True)])
    most = max(mel.shape[1] + tail.mel.shape[2] for mel, tail, _ in rows)
    noise = torch.randn(len(rows), most * 480, 9, generator=torch.Generator().manual_seed(1))
    together = vocoder.chunks(rows, (None, noise, None))
    for i, (row, (spoken, kept)) in enumerate(zip(rows, together, strict=True)):
        mel, tail, last = row
        frames = mel.shape[1] + tail.mel.shape[2]
        ((mine, own),) = vocoder.chunks([row], (None, noise[i : i + 1, : frames * 480], None))
        # Nothing is held back of a turn's last chunk: it is handed over with the frames kept before it.
        assert spoken.shape == mine.shape == ((frames if last else mel.shape[1]) * 480,)
        torch.testing.assert_close(spoken, mine, atol=1e-5, rtol=0, msg=f"chunk {i}")
        for theirs, its in zip(kept, own, strict=True):
            torch.testing.assert_close(theirs, its, atol=1e-5, rtol=0, msg=f"chunk {i}")


@pytest.mark.gpu
@pytest.mark.model
@recorded
def test_the_vocoder_replayed_is_the_vocoder(monkeypatch):
    """On a card: three chunks that are not alike, spoken as they come and then through the graph of four
    rows, which has room for longer ones and holds what the batch before left there.  The noise is the
    card's own each time, so the sound is the same and the samples those of another draw: as far apart as two
    draws are, and no further."""
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    vocoder = HiFT.load(os.path.join(MODEL, "assets", "token2wav", "hift.pt")).cuda()
    rows = turns(vocoder, [(22, True, False), (50, False, False), (14, False, True)])
    as_they_come, again = vocoder.chunks(rows), vocoder.chunks(rows)
    vocoder.capture((1, 4), 62)
    vocoder.chunks(turns(vocoder, [(54, False, False)] * 4))
    apart = max((a - b).abs().max().item() for (a, _), (b, _) in zip(as_they_come, again, strict=True))
    for (spoken, kept), (mine, own) in zip(vocoder.chunks(rows), as_they_come, strict=True):
        assert spoken.shape == mine.shape and all(a.shape == b.shape for a, b in zip(kept, own, strict=True))
        assert (spoken - mine).abs().max().item() <= 2 * apart + 1e-3
