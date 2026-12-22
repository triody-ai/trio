"""Compare batched VAD with independent recurrent streams on changing row membership."""

from types import SimpleNamespace

import pytest
import torch

from trio_engine.amphion_batch import MelBatch, speech_batch


def test_reorder_and_join_silero():
    SpeechBlocks = pytest.importorskip("amphionlive1.speech").SpeechBlocks
    pytest.importorskip("silero_vad")
    gen = torch.Generator().manual_seed(11)
    streams = [
        SimpleNamespace(
            speech=SpeechBlocks(),
            block_rms=[],
            block_prob=[],
            model=SimpleNamespace(user_lag=1),
            spoken_turns=SimpleNamespace(observe=lambda *args: None),
            reply=None,
        )
        for _ in range(4)
    ]
    refs = [SpeechBlocks() for _ in streams]
    for ids in ((1, 0), (0, 1), (3, 1, 0, 2), (1, 3, 2), (0, 2, 1, 3)):
        # The final regrouping below also checks transitions across 512-sample boundaries.
        groups = {}
        for i in ids:
            pcm = torch.randn(1280, generator=gen) * 0.06
            groups.setdefault(streams[i].speech.window.size, []).append((streams[i], pcm, refs[i]))
        for group in groups.values():
            speech_batch([(s, pcm) for s, pcm, _ in group])
            for s, pcm, ref in group:
                [(prob, rms)] = ref.push(pcm)
                assert s.block_prob[-1] == pytest.approx(prob, abs=1e-5)
                assert s.block_rms[-1] == pytest.approx(rms, abs=1e-6)
                torch.testing.assert_close(s.speech.model._state, ref.model._state, atol=2e-5, rtol=1e-4)
                torch.testing.assert_close(s.speech.model._context, ref.model._context)


def test_mel_hop_offset_and_scatter():
    pool = SimpleNamespace(run=lambda sessions: len(sessions), chunk_mel=16, row_buckets=(1, 2, 4))
    mel = MelBatch(pool, 160, 256)
    signal = torch.zeros(4, mel.width)
    feats = torch.zeros(4, 2, 22)

    def replay():
        feats[:, :, 4:20] = signal[:, None, :16]

    mel.graphs[4] = (SimpleNamespace(replay=replay), signal, None, feats)
    sessions = [
        SimpleNamespace(
            row=i,
            chunk_ready=i != 2,
            mel_used=32,
            mel_base=24,
            mel=torch.zeros(2, 8),
            audio_base=28 * 160 - i,
            audio=torch.arange(4000).float() + 100 * i,
        )
        for i in (3, 2, 0, 1)
    ]
    assert mel(sessions) == 4
    for s in sessions:
        if s.row == 2:
            assert s.mel.size(1) == 8
        else:
            assert s.audio_base == 44 * 160
            assert s.audio[0] == 2560 + s.row * 101
            torch.testing.assert_close(s.mel[0, -16:], torch.arange(16).float() + 101 * s.row)
