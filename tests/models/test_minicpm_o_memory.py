"""Realtime-Venus's memory: which seconds of a call a question recalls (`memory.Memory`), held to the vendor's own
`memory_adapter`, and a branch made of them that the backbone reads as the vendor's branch is laid out."""

import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch

from trio_engine.models.minicpm_o.memory import AUDIO_ONLY, Memory, Second

HIDDEN, FRAME, HEARD = 32, 66, 10


def call(seconds: int, seed: int = 0, every: int = 1) -> list[Second]:
    """A call's seconds, a frame in every `every`th of them: `<unit>`, the frame's 66 vectors (`<image>`, its 64,
    `</image>`) and the ear's 10, and two tokens said."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for k in range(seconds):
        framed = k % every == 0
        n = (FRAME if framed else 0) + HEARD
        vectors = torch.randn(n, HIDDEN, generator=g).to(torch.bfloat16)
        frame = slice(1, FRAME - 1) if framed else None
        audio = slice(FRAME if framed else 0, n)
        out.append(Second(k, float(k + 1), [100, *[-1] * n, 7, 101], vectors, frame, audio))
    return out


def test_a_question_recalls_the_last_frames_and_the_best_of_the_rest_in_the_order_they_came():
    """Every second since the fourth frame from the end is recalled whole, and of those before it the best
    matched, each with the audio of the second after it; nothing older than the call remembers."""
    memory = Memory(retention=60.0)
    seconds = call(90, every=2)
    for s in seconds:
        memory.add(s)
    # The question is a frame's own vectors: that second matches it best of all.
    pieces = memory.recall(seconds[40].seen[:5].float())
    units = [p.unit for p in pieces]
    assert units == sorted(units, key=lambda u: (seconds[u % AUDIO_ONLY].at, u))
    whole = [u for u in units if u < AUDIO_ONLY]
    assert set(range(82, 90)) <= set(whole), "from the fourth frame from the end, a frame every other second"
    assert 40 in whole and min(whole) >= 90 - 60
    assert AUDIO_ONLY + 41 in units, "the audio of the second after one recalled for its frame"
    audio = next(p for p in pieces if p.unit == AUDIO_ONLY + 41)
    assert torch.equal(audio.vectors, seconds[41].vectors[seconds[41].audio]) and audio.tokens == [-1] * HEARD


def vendor(name: str):
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        "inclusionAI/Realtime-Venus", f"Realtime-Venus-Omni/memory_adapter/omni_memory/duplex/engine/{name}.py"
    )
    spec = importlib.util.spec_from_file_location(f"venus_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.model
@pytest.mark.parametrize("every", [1, 3])
def test_a_question_recalls_the_seconds_the_vendors_memory_recalls_in_its_order(every):
    """The seconds recalled are the vendor's (`OmniLongTermMemory.select_from_view`, then the audio about each
    second chosen, `select_audio_neighbours`), in the vendor's order, over a call longer than it remembers and
    with more seconds than it ranks: held to the vendor's own code, from the checkpoint, with every second kept
    past the hot ones as here."""
    memory_py, audio_py = vendor("memory"), vendor("audio_context")
    retention, seconds = 400.0, call(600, seed=every, every=every)
    theirs = memory_py.OmniLongTermMemory(
        retrieval_recent_frames=4, candidate_pool_size=128, history_top_k=96, archive_retention_seconds=retention
    )
    mine, blocks = Memory(retention), []
    for s in seconds:
        mine.add(s)
        span = (s.unit * 100, s.unit * 100 + len(s.tokens))
        theirs.add_unit(
            memory_py.MemoryUnit(
                unit_id=s.unit,
                timestamp_seconds=s.at,
                visual_embeddings=s.seen,
                descriptor=None,
                kv_cache=object(),
                kv_bytes=0,
                kv_source_start=span[0],
                kv_source_end=span[1],
                kv_capture_local_start=span[0],
                kv_capture_local_end=span[1],
                keep_after_hot_window=True,
                visual_frame_count=int(s.frame is not None),
            )
        )
        blocks = [b for b in blocks if b.timestamp_seconds > s.at - retention]
        blocks.append(SimpleNamespace(source_unit_id=s.unit, timestamp_seconds=s.at,
                                      interval_start_seconds=max(0.0, s.at - 1.0), interval_end_seconds=s.at))  # fmt: skip
    for q in range(3):
        question = torch.randn(7, HIDDEN, generator=torch.Generator().manual_seed(q)).to(torch.bfloat16)
        selection = theirs.select(question)
        anchors = [u for u in selection.units if u.unit_id in set(selection.history_unit_ids)]
        neighbours = audio_py.select_audio_neighbours(
            anchor_units=anchors, full_units=selection.units, blocks=blocks, context_seconds=1.0
        )
        added = [(b.timestamp_seconds, AUDIO_ONLY + b.source_unit_id) for b in neighbours.added_blocks]
        want = [u for _, u in sorted([(u.timestamp_seconds, u.unit_id) for u in selection.units] + added)]
        assert len(selection.history_unit_ids) == 96
        assert [p.unit for p in mine.recall(question)] == want
