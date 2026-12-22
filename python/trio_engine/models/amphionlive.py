"""Experimental AmphionLive 1.0 Thinker on Trio, using Amphion's CUDA kernels and Dots workers.

Run as a module with AmphionLive/model_serving on PYTHONPATH. Only the engine thread
touches the scheduler. The upstream acoustic frontend owns the device rows and can
move them when a call ends, so bind the session object, never its current row index.
"""

from __future__ import annotations

import asyncio
import base64
import json

from ..engine import Engine
from ..pipeline import Pipeline
from ..recipe import START_STEPPER, Recipe
from ..stepper import Manifest, Stepper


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


class Realtime:
    """QA subset of the benchmark's native protocol over the Amphion handler."""

    def __init__(self, socket):
        self.socket = socket
        self.frames = []
        self.serial = self.done = self.replies = 0
        self.ended = False
        self.drained = asyncio.Event()
        self.response = None

    async def event(self, kind, frame=None, **fields):
        self.serial += 1
        if frame is not None:
            media = {"t_start_ms": 80 * frame, "duration_ms": self.frames[frame]}
            fields["sglang"] = {"media_time": media}
        await self.socket.send(json.dumps({"type": kind, "event_id": str(self.serial), **fields}))

    async def recv(self):
        hello = json.loads(await self.socket.recv())
        if hello["type"] != "session.update":
            raise ValueError("expected session.update")
        config = hello["session"]
        self.voice = config.get("sglang", {}).get("voice", "serena")
        return json.dumps(
            {"type": "session.start", "mode": "qa", "voice": self.voice, "instructions": config.get("instructions", "")}
        )

    async def close(self, **kw):
        await self.socket.close(**kw)

    async def __aiter__(self):
        tail = b""
        async for raw in self.socket:
            msg = json.loads(raw)
            kind = msg["type"]
            if kind == "input_audio_buffer.append":
                pcm = base64.b64decode(msg["audio"], validate=True)
                if (
                    self.ended
                    or tail
                    or msg["sglang"]["seq"] != len(self.frames)
                    or not 0 < len(pcm) <= 2560
                    or len(pcm) % 2
                ):
                    raise ValueError("expected consecutive 80 ms PCM16 packets")
                self.frames.append(len(pcm) / 32)
                if len(pcm) == 2560:
                    yield pcm
                else:
                    tail = pcm
            elif kind == "sglang.input_audio.end" and not self.ended:
                self.ended = True
                if tail:
                    yield tail.ljust(2560, b"\0")
                if self.done < len(self.frames):
                    await asyncio.wait_for(self.drained.wait(), 5)
                await self.event("sglang.input_audio.drained")
            elif kind == "session.close":
                await self.event("session.closed")
                return
            else:
                raise ValueError(f"unsupported event: {kind}")

    async def send(self, message):
        if isinstance(message, bytes):
            if self.response is None:
                raise RuntimeError("audio without a reply")
            await self.event(
                "response.output_audio.delta",
                self.opened,
                response_id=self.response,
                delta=base64.b64encode(message).decode(),
            )
            return
        ev = json.loads(message)
        kind = ev["type"]
        if kind == "session.ready":
            await self.event("session.updated", session={"voice": ev["voice"]})
        elif kind == "trio.unit.done":
            if ev["unit"] != self.done:
                raise RuntimeError("out-of-order decision")
            await self.event("sglang.unit.done", self.done, unit_id=str(self.done))
            self.done += 1
            if self.ended and self.done == len(self.frames):
                self.drained.set()
        elif kind == "reply.started":
            self.replies += 1
            self.response = f"r{self.replies}"
            self.opened = ev["frame"]
            await self.event("response.created", self.opened, response={"id": self.response, "status": "in_progress"})
        elif kind == "reply.done" and self.response:
            status = "cancelled" if ev.get("reason") == "yield" else "completed"
            await self.event("response.done", response={"id": self.response, "status": status})
            self.response = None
        elif kind == "error":
            await self.event("error", error={"message": ev["message"]}, sglang={"fatal": True})


def main():
    from amphionlive1 import batched_server

    class AmphionEngine(Scheduled, batched_server.Engine):
        pass

    # Upstream builds its own argument parser, checkpoint layout and Talker pool.
    class Server(batched_server.BatchedServer):
        async def handle(self, ws):
            if ws.request.path.split("?")[0] == "/v1/realtime":
                wire = Realtime(ws)
                await wire.event("session.created", session={})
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
