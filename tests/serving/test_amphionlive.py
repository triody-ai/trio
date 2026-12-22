"""Exercise the actual Trio scheduler with CPU doubles for the upstream CUDA batch."""

from types import SimpleNamespace

from trio_engine.amphionlive import Scheduled


class Native:
    max_sessions = 4

    def _admit(self, s):
        s.ready = True

    def _step(self, ready):
        self.batches.append([s.sid for s in ready])
        for s in ready:
            if s.fail:
                self._remove(s, [])
            elif not s.tool:
                s.f += 1

    def _remove(self, s, events):
        s.closed = True


class Server(Scheduled, Native):
    def __init__(self):
        self.batches = []


def call(sid):
    events = []
    return SimpleNamespace(sid=sid, closed=False, f=0, fail=False, tool=None, emit=events.extend, events=events)


def test_9b_thinker_batches_reordered_sessions_without_counting_tool_steps():
    server = Server()
    a, b = call(1), call(2)
    server._step([a, b])
    b.tool = True
    server._step([b, a])
    assert sorted(server.batches[0]) == [1, 2]
    assert len(server.batches) == 2
    assert [e["unit"] for e in a.events] == [0, 1]
    assert b.events == [{"type": "trio.unit.done", "unit": 0}]
    server._remove(a, [])
    b.tool = None
    server._step([b, call(3)])
    assert [e["unit"] for e in b.events] == [0, 1]


def test_failing_rows_release_capacity_without_receipts():
    server = Server()
    live = call(0)
    for sid in range(1, 20):
        other = call(sid)
        other.fail = True
        server._step([other, live])
        assert not other.events
        assert len(server.schedule.ids) == 1
    assert live.f == 19


def test_encoder_lookahead_cannot_ack_future_microphone_frames():
    server = Server()
    s = call(1)
    s.block_rms = []
    s.wants_step = lambda: s.ready
    server._admit(s)
    assert not s.wants_step()
    s.block_rms.append(0.0)
    assert s.wants_step()
    server._step([s])
    assert not s.wants_step()
    s.tool = True
    assert s.wants_step()
    server._step([s])
    assert s.events == [{"type": "trio.unit.done", "unit": 0}]


def test_header_runs_only_forced_text_without_extra_receipts():
    server = Server()
    a, b = call(1), call(2)
    a.tool = {"first_word": True}
    seen = []
    a.tool_output = lambda word: seen.append(word) or [word]
    server._emit = lambda s, events: s.emit(events)
    server.header_graph = SimpleNamespace(
        tokens=[11, 12, 13],
        accepts=lambda s: bool(s.tool),
        run=lambda rows: [(s, 17) for s in rows],
    )
    server._step([a, b])
    assert server.batches == [[2]]
    assert seen == [0, 0, 17]
    assert a.events == [17] and a.f == 0
    assert b.events == [{"type": "trio.unit.done", "unit": 0}]
