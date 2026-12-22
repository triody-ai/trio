"""Experimental AmphionLive 1.0 Thinker on Trio, using Amphion's CUDA kernels and Dots workers.

Run as a module with AmphionLive/model_serving on PYTHONPATH. Only the engine thread
touches the scheduler. The upstream acoustic frontend owns the device rows and can
move them when a call ends, so bind the session object, never its current row index.
"""

from __future__ import annotations

import asyncio
import json
import sys
from http import HTTPStatus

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
            self.schedule = Schedule(self.max_sessions, self._advance)
        self.schedule.run(ready)

    def _advance(self, batch):
        header = getattr(self, "header_graph", None)
        if header is None:
            return super()._step(batch)
        forced, regular = [], []
        for s in batch:
            (forced if header.accepts(s) else regular).append(s)
        if regular:
            super()._step(regular)
        for s, word in header.run(forced):
            try:
                for _ in header.tokens[:-1]:
                    s.tool_output(0)  # discarded by upstream for forced slots
                events = s.tool_output(word)
            except Exception as error:  # noqa: BLE001 - keep the other rows running
                self._fail(s, error)
                continue
            self._emit(s, events)

    def _remove(self, s, events):
        if hasattr(self, "schedule"):
            self.schedule.remove(s.sid)
        super()._remove(s, events)


def configure_talker(args, argv):
    """Isolate runtime FX tracing from the encoder, including old short-warmup commands."""
    if not args.talker_procs or not args.dots_optimize:
        return
    explicit = any(arg.split("=", 1)[0] == "--talker-mode" for arg in argv)
    if args.talker_mode == "thread" and (not explicit or args.warmup_patches < 499):
        # FX installs process-wide Module.__call__ wrappers. A cache bucket first
        # reached during a long reply can otherwise trace an unrelated NeMo call.
        print("[trio] isolating optimized Talker in a process for long calls", flush=True)
        args.talker_mode = "process"


class WorkerHealth:
    """A dead engine cannot drain its own inbox, even when HTTP still responds."""

    def worker_error(self):
        if not self.engine.thread or not self.engine.thread.is_alive():
            return "engine worker stopped"
        if self.talker and any(not worker.is_alive() for worker in self.talker.processes):
            return "talker worker stopped"
        return None

    async def process_request(self, connection, request):
        error = self.worker_error()
        if error:
            body = dict(ready=False, capacity=0, draining=True, error=error)
            return connection.respond(HTTPStatus.SERVICE_UNAVAILABLE, json.dumps(body) + "\n")
        return await super().process_request(connection, request)

    async def handle(self, ws):
        # Also cover calls waiting for admission, which have no session.ready
        # and would otherwise wait forever when the scheduling thread dies.
        handler = asyncio.create_task(self.serve_call(ws))
        try:
            while not handler.done():
                if error := self.worker_error():
                    await ws.close(code=1011, reason=error)
                    return
                await asyncio.wait([handler], timeout=1)
            await handler
        finally:
            handler.cancel()
            await asyncio.gather(handler, return_exceptions=True)

    async def serve_call(self, ws):
        if ws.request.path.split("?")[0] == "/v1/realtime":
            wire = Realtime(ws)
            await wire.event("session.created", session={"id": wire.session_id})
            await super().handle(wire)
        else:
            await super().handle(ws)


def main():
    import os

    from amphionlive1 import batched_dit, batched_dots, batched_server, batched_thinker, talker

    from .amphion_batch import Ingress, PatchClock, batched_vocoder, round_worker
    from .amphion_delta import delta
    from .amphion_dit import packed_dit
    from .amphion_header import ReplyHeader

    class AmphionEngine(Ingress, Scheduled, batched_server.Engine):
        def warm_up(self, *args, **kwargs):
            super().warm_up(*args, **kwargs)
            if self.decision_with_word and self.thinker.cuda_graph and self.native_listening is None:
                self.header_graph = ReplyHeader(self.thinker, self.layout.header_ids)
                self.header_graph.capture()
                if not self.header_graph.verify(next(iter(self.snapshots.values()))):
                    self.log("[trio] first-word check failed, falling back to sequential reply headers")
                    self.header_graph = None
                    return
                self.log(
                    f"[trio] captured {len(self.header_graph.batches)} graphs for {len(self.layout.header_ids)} header tokens"
                )

        def status(self):
            stats = super().status()
            stats.update(vad_batches=self.vad_batches, vad_rows=self.vad_rows)
            if getattr(self, "header_graph", None) is not None:
                stats["header_replays"] = self.header_graph.count
            return stats

    # Upstream builds its own argument parser, checkpoint layout and Talker pool.
    class Server(WorkerHealth, batched_server.BatchedServer):
        def __init__(self, args, **kwargs):
            # Silence after a reply is still real microphone time. Upstream's
            # idle optimization discards those frames and never receipts them.
            args.idle_pause = False
            configure_talker(args, sys.argv[1:])
            super().__init__(args, **kwargs)

    original = batched_server.Engine, batched_server.BatchedServer
    original_talker = talker.TalkerWorker
    original_dit = batched_dit.BatchedDiT
    original_dots = batched_dots.BatchedTurn, batched_dots.BatchedDotsStep
    original_delta, original_worker = batched_thinker._COMPILED, talker._pool_body
    try:
        if os.environ.get("TRIO_AMPHION_PATCH_CLOCK") == "1":

            class ClockedTalker(PatchClock, original_talker):
                pass

            talker.TalkerWorker = ClockedTalker
        if os.environ.get("TRIO_AMPHION_PACKED_DIT") == "1":
            batched_dit.BatchedDiT = packed_dit(original_dit)
        batched_dots.BatchedTurn, batched_dots.BatchedDotsStep = batched_vocoder(*original_dots)
        batched_thinker._COMPILED = delta
        talker._pool_body = round_worker(original_worker)
        batched_server.Engine, batched_server.BatchedServer = AmphionEngine, Server
        batched_server.main()
    finally:
        talker.TalkerWorker = original_talker
        batched_dit.BatchedDiT = original_dit
        batched_dots.BatchedTurn, batched_dots.BatchedDotsStep = original_dots
        batched_thinker._COMPILED, talker._pool_body = original_delta, original_worker
        batched_server.Engine, batched_server.BatchedServer = original


if __name__ == "__main__":
    main()
