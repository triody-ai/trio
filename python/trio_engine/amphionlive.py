"""Experimental AmphionLive 1.0 Thinker on Trio, using Amphion's CUDA kernels and Dots workers.

Run as a module with AmphionLive/model_serving on PYTHONPATH. Only the engine thread
touches the scheduler. The upstream acoustic frontend owns the device rows and can
move them when a call ends, so bind the session object, never its current row index.
"""

from __future__ import annotations

from .amphion_wire import Realtime
from .engine import Engine
from .pipeline import Pipeline
from .recipe import START_STEPPER, Recipe
from .stepper import Manifest, Stepper


class Thinker(Stepper):
    def __init__(self, slots, advance):
        self.advance = advance
        self.sessions = {}
        self.manifest = Manifest(name="thinker", stride=1, max_batch_size=slots, max_num_batched_tokens=slots)

    def bind(self, binding):
        pass

    def step(self, steps):
        batch = [self.sessions[row.session] for row in steps]
        before = [s.f for s in batch]
        self.advance(batch)
        for s, frame in zip(batch, before, strict=True):
            # A tool-token step uses the Thinker too, but completes no input.
            # Dots audio is asynchronous and is measured separately.
            if not s.closed and s.f == frame + 1:
                s.emit([{"type": "trio.unit.done", "unit": frame}])
        return [[(("bytes", b""), 1)] for _ in steps]


class Schedule:
    """One outstanding decision per ready call. On the same thread as the CUDA graphs."""

    def __init__(self, slots, advance):
        self.thinker = Thinker(slots, advance)
        self.ids = {}
        self.graph = Pipeline()
        self.graph.output(self.graph.add("thinker", self.graph.input("ready", 2), outputs=("done",)))
        recipe = Recipe("amphionlive-9b", "", slots, {"thinker": dict(START_STEPPER, release="greedy")})
        # Only readiness tokens cross the arena. The model already owns its CUDA buffers.
        self.engine = Engine(recipe, "cpu", memory=8 << 20, overlap=False)
        self.engine.add(self.thinker)

    def remove(self, sid):
        key = self.ids.pop(sid, None)
        if key is not None:
            self.thinker.sessions.pop(key)
            self.engine.abort(key)

    def run(self, ready):
        pending = []
        for s in ready:
            if s.sid not in self.ids:
                key = self.engine.open(self.graph, {})
                self.ids[s.sid] = key
                self.thinker.sessions[key] = s
            pending.append((self.ids[s.sid], "ready", [(("bytes", b""), 1)]))
        self.engine.append_all(pending, strict=True)
        while self.engine.step():
            pass


class Scheduled:
    """Hook the upstream engine at its two batch boundaries: ready work and row release."""

    def _admit(self, s):
        # The encoder primes its lookahead with silence and can return two
        # frames together. Never advance decision k before packet k arrived.
        wants = s.wants_step
        s.wants_step = lambda: (s.tool is not None or s.f < len(s.block_rms)) and wants()
        super()._admit(s)

    def _step(self, ready):
        if not hasattr(self, "schedule"):
            self.schedule = Schedule(self.max_sessions, super()._step)
        self.schedule.run(ready)

    def _remove(self, s, events):
        if hasattr(self, "schedule"):
            self.schedule.remove(s.sid)
        super()._remove(s, events)


def main():
    from amphionlive1 import batched_server

    from .amphion_batch import Ingress

    class AmphionEngine(Ingress, Scheduled, batched_server.Engine):
        pass

    # Upstream builds its own argument parser, checkpoint layout and Talker pool.
    class Server(batched_server.BatchedServer):
        def __init__(self, args, **kwargs):
            # Silence after a reply is still real microphone time. Upstream's
            # idle optimization discards those frames and never receipts them.
            args.idle_pause = False
            super().__init__(args, **kwargs)

        async def handle(self, ws):
            if ws.request.path.split("?")[0] == "/v1/realtime":
                wire = Realtime(ws)
                await wire.event("session.created", session={"id": wire.session_id})
                await super().handle(wire)
            else:
                await super().handle(ws)

    original = batched_server.Engine, batched_server.BatchedServer
    try:
        batched_server.Engine, batched_server.BatchedServer = AmphionEngine, Server
        batched_server.main()
    finally:
        batched_server.Engine, batched_server.BatchedServer = original


if __name__ == "__main__":
    main()
