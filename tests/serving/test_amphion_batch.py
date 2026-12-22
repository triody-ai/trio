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


def test_interleave_talker_frames_without_reordering_stream_or_crossing_barrier():
    from queue import Empty, Queue

    from trio_engine.amphion_batch import TalkerRounds

    q = Queue()
    rounds = TalkerRounds(q)
    a = [("msg", 1, ("frame", i)) for i in range(3)]
    b = [("msg", 2, ("frame", i)) for i in range(2)]
    ping = ("ping", 33)
    for item in [*a, *b, ping, ("open", 3)]:
        q.put(item)
    assert rounds.get() == a[0]
    assert rounds.get_nowait() == b[0]
    with pytest.raises(Empty):
        rounds.get_nowait()
    assert rounds.get_nowait() == a[1]
    assert rounds.get_nowait() == b[1]
    with pytest.raises(Empty):
        rounds.get_nowait()
    assert rounds.get() == a[2]
    assert rounds.get() == ping
    assert rounds.get() == ("open", 3)


def test_talker_releases_abandoned_lanes():
    from queue import Queue

    from trio_engine.amphion_batch import TalkerRounds

    q = Queue()
    rounds = TalkerRounds(q)
    q.put(("msg", 1, ("frame", 0)))
    q.put(("msg", 1, ("frame", 1)))
    q.put(("open", 2))
    assert rounds.get() == ("msg", 1, ("frame", 0))
    assert rounds.get_nowait() == ("open", 2)
    q.put(("close", 1))
    q.put(("msg", 2, ("frame", 0)))
    assert rounds.get() == ("close", 1)
    assert rounds.get_nowait() == ("msg", 2, ("frame", 0))


def test_vocoder_stream_state_survives_reorder_and_split():
    from trio_engine.amphion_batch import VocoderFront

    def decode(x, state):
        h, c = state
        return x + h.transpose(0, 1), (h + x.transpose(0, 1), c + 1)

    inf = SimpleNamespace(_decode_stream_latents=decode)
    streams = [SimpleNamespace(inf=inf, lstm=(torch.full((1, 1, 2), float(i)), torch.zeros(1, 1, 2))) for i in range(4)]
    voc = VocoderFront(SimpleNamespace(BUCKETS=(1, 2), run=lambda data: [y for _, y in data]))
    expected = [float(i) for i in range(4)]
    seen = [0] * 4
    for order in ((0, 2, 1), (1, 0), (3, 1, 2, 0)):
        result = voc.run([(streams[i], torch.full((1, 2, 1), float(i + 1))) for i in order])
        for output, i in zip(result, order, strict=True):
            expected[i] += i + 1
            seen[i] += 1
            assert output.shape == (1, 1, 2)
            assert output.eq(expected[i]).all()
            assert streams[i].lstm[1].eq(seen[i]).all()


def test_patch_clock_keeps_interrupts_and_never_predicts_a_future_frame():
    from trio_engine.amphion_batch import PatchClock

    class Worker:
        run_ahead_frames = 0

        def plan_frame(self, f, lag=None):
            return (None, ["yield"]) if f == 5 else ({"f": f, "lag": lag}, [])

    class Clocked(PatchClock, Worker):
        pass

    worker = Clocked()
    assert worker.plan_frame(3) == (None, [])
    assert worker.plan_frame(4, 0.1) == ({"f": 4, "lag": 0.1}, [])
    assert worker.plan_frame(5) == (None, ["yield"])
    worker.run_ahead_frames = 4
    assert worker.plan_frame(7)[0]["f"] == 7


def test_qa_drain_batches_with_upstream_long_sessions(monkeypatch):
    """Exercise real admission, audio queue, long-session attachment and Silero."""
    from queue import Queue

    pytest.importorskip("silero_vad")
    native = pytest.importorskip("amphionlive1.batched_engine")
    long_session = pytest.importorskip("amphionlive1.long_session")

    from trio_engine.amphion_batch import Ingress

    class Host(native.Engine):
        def __init__(self):
            self.encoder = SimpleNamespace(cuda_graph=False)
            self.thinker = SimpleNamespace(max_len=2048, reset_row=lambda r: None)
            self.long = long_session.BatchedLongSessions(self)
            self.model = SimpleNamespace(user_lag=1, pad_id=0, im_start=1, im_end=2, tool_call_ids=(3, 4))
            self.layout = SimpleNamespace(header_ids=[1, 5], system_ids=lambda *a, **kw: [])
            self.max_sessions = 4
            self.prefill_chunk = 64
            self.header_tail = self.talker = None
            self.idle_pause = False
            self.coalesce = 0
            self.inbox = Queue()
            self.rows = []
            self.sessions = {}

        def _best_prefix(self, ids):
            return None

    class Server(Ingress, Host):
        pass

    def encoder(*args, **kwargs):
        packets = []
        return SimpleNamespace(push=packets.append, packets=packets)

    monkeypatch.setattr(native, "PooledUserEncoder", encoder)
    server = Server()
    refs = {}

    def make_session(i):
        return native.BatchedSession(server, i, mode="qa", system_text="test")

    for i in range(3):
        server.sessions[i] = make_session(i)
        refs[i] = make_session(i)
        server.inbox.put(("open", i))
    server._drain(0)
    gen = torch.Generator().manual_seed(5)
    for group in ((2, 0), (0, 2, 1), (2, 0, 1, 2), (0, 1)):
        for sid in group:
            pcm = torch.randn(1280, generator=gen) * 0.06
            refs[sid].observe_voice(pcm)
            server.audio(sid, pcm)
        server._drain(0)
        for sid, s in server.sessions.items():
            assert len(s.encoder.packets) == len(s.block_rms)
            assert s.block_rms == pytest.approx(refs[sid].block_rms, abs=1e-6)
            assert s.block_prob == pytest.approx(refs[sid].block_prob, abs=1e-5)
    assert server.vad_batches == 3
    assert server.vad_rows == 6
