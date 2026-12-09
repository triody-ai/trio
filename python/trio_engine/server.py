"""A server: a model loaded, its engine on a thread of its own, and the sessions it holds.

`Server` is what `trio serve` loads and runs: what its catalog row made of the checkpoint (`assembly.Served`), its
steppers on one engine, the calls' one clock (`beat`) and the lines that ring (`picked_up`).  `Session` is a session as the server holds it:
opened at the door, read as its events come, let go of with its reader.  What a client is given of them is not
here: the OpenAI-compatible API is `api.py`, a call is `calls.py` and the WebRTC it may come over is `rtc.py`.  They
stand on this module, and it imports none of them.
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import os
import threading
import time
import weakref
from contextlib import suppress
from dataclasses import replace
from typing import TYPE_CHECKING

from . import catalog, front
from . import pipeline as pipelines
from .engine import Clock, Engine, chunk_for
from .events import GOES_ON, Closed
from .recipe import Recipe, card, find

if TYPE_CHECKING:
    from .calls import Mic

#: A line a session, when the server lets go of it (`Session.close`): JSON, for whoever looks one up afterwards.
#: `late` is what its reader got after its time, so it counts the server's own delay with the engine's:
#: /metrics counts the engine's alone, and the two apart are the server's.  `trio serve` writes them to
#: stderr; nothing does unless told.
sessions = logging.getLogger("trio.sessions")


#: What ends a call the door let in, when the call does not: said to it as an error whose code is the word.
#: They are the call's doing or its time's, not the server's, and trying again at once changes nothing.  (A
#: call that has stopped listening, "slow", is ended too, and not told.)
ENDS = {
    "idle": "the call sent no audio for as long as a call may be silent (trio serve --idle-timeout)",
    "session_expired": "the call has lasted as long as a call may (trio serve --max-session-seconds)",
}


#: How long a line may ring: seconds from a call saying who is called to the model having read its prompt, which
#: is when it is picked up.  A server that is that long finding the time has none for the call (`late`).
RING_S = 5.0
#: Seconds between the frames of its camera a call is shown: a camera sends as it likes, and the latest is seen.
SHOWN_S = 1.0


class Server:
    def __init__(
        self,
        model: str,
        device: str = "cuda",
        memory: int | float | list = (0.9, 0.6),
        max_num_batched_tokens: int = 8192,
        dtype=None,
        pipeline: str | None = None,
        placement: list[int] | None = None,
        sessions: int | None = None,
        recipe: Recipe | None = None,
        idle_timeout: float | None = 300.0,
        max_session_seconds: float | None = None,
        ice_servers: list[str] | None = None,
        **told,
    ):
        """`pipeline`: a row of the catalog; the checkpoint's own unless said.  `placement`: each stepper's device
        (an index into `device`); by default the first stepper (the thinker) has the first device and the rest
        share the last.  `recipe`: how the model is served on this card (`trio_engine.recipe`); unless given, the
        cookbook's for the card.  `sessions`: how many may be open at once, one more refused at the door, when
        not what the recipe holds; a call has a slot set aside for each.  A call holds its
        slot while it is open, so it may not be silent for ever, nor go on for ever unless let: `idle_timeout`,
        seconds it may send no audio, and `max_session_seconds`, seconds it may last (None, or 0: any).
        `ice_servers`: the STUN and TURN servers a call over WebRTC finds its way to its caller through
        (`rtc.ice_server` reads them); unless said (None), a public STUN server's if it answers
        (`rtc.configuration`), and [] is none: the server's own addresses alone.  `told`: whatever else `trio
        serve` was told that only a row's function understands (a denoiser's `steps` and `guidance`): handed to
        it as it is."""
        self.idle_timeout, self.max_session_seconds = idle_timeout, max_session_seconds
        self.ice_servers = ice_servers
        row = catalog.BY[pipeline] if pipeline else catalog.find(model)
        if row.assemble is None:
            raise ValueError(f"{row.pipeline} is served by trio_engine.{row.server}, not by this server")
        if dtype is None and device.startswith("cpu"):
            # A stepper sizes its pages when it is made, before it knows its device: on a CPU they are float32.
            import torch

            dtype = torch.float32
        self.model = model
        self.pipeline = row.pipeline
        #: How the model is served on this card (`trio_engine.recipe`): its cookbook's, else where a tune starts from.
        #: `sessions`, when said, holds the door to that many calls instead of what the recipe holds: 0 shuts it.
        self.recipe = recipe or find(row.pipeline, card(device), row.sessions)
        if sessions is not None:
            self.recipe = replace(self.recipe, sessions=sessions)
        #: What the server is made of (`assembly.Served`): the pipeline's steppers, and what its API asks of
        #: them.  The server names none of it: what it can be asked for is what its row's function made.
        self.served = row.assemble(
            model,
            dtype=dtype,
            max_num_batched_tokens=max_num_batched_tokens,
            # A call has a slot set aside for it when the server starts, as many as the recipe holds (a door
            # shut, as many as the row's).  The door then holds what the steppers say they have
            # (`Manifest.slots`), whoever made them.
            sessions=self.recipe.sessions or row.sessions,
            **told,
        )
        steppers = self.served.steppers
        self.engine = Engine(self.recipe, device, memory, chunk_for(steppers))
        for s, (where, emit) in zip(steppers, self.served.place(len(self.engine.devices), placement)):
            self.engine.add(s, device=where, emit_device=emit)
        self.served.bound()  # what a model makes ready once its steppers hold their memory, before the first call
        #: The sessions the server holds, by the engine's name for each: held weakly, each is its reader's.
        self.held: weakref.WeakValueDictionary[int, Session] = weakref.WeakValueDictionary()
        self.allocator: dict[str, int] = {}  # the device allocator's counts when the journal was last read
        self.cpu: dict[str, float] = {}  # and each thread's CPU seconds
        #: The calls' microphones, by session, and the task that takes a frame from each on the beat (`beat`); and
        #: frames of a microphone a step of the model takes, on which the calls' steps are put in step.
        self.mics: dict[int, Mic] = {}
        self.step = _step(self.served) if self.served.duplex_pipeline is not None else 1
        #: Sessions that hear what a call hears, by the call: a branch of it, answering what it was asked.
        self.echoes: dict[int, int] = {}
        #: How a call's frames reach the engine: "beat", every call's on the one beat; or "arrival", each the
        #: moment it is whole, on the call's own phase, as an engine of requests is given them.  The second is
        #: only to measure what the beat is worth (`POST /policy`, with a journal).
        self.ingress = "beat"
        #: The calls whose lines are ringing, by session, and the task that asks the engine about them (`picked_up`).
        self.ringing: dict[int, asyncio.Future] = {}
        self.asking: asyncio.Task | None = None
        self.beating: asyncio.Task | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        #: Where the calls' beat counts from: a frame time every period from here.  The first call sets it (`beat`).
        self.epoch = time.monotonic()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self.engine.run, args=(self._stop,), name="trio-engine", daemon=True)

    def start(self) -> None:
        self.engine.on_events = self._events_from_engine
        if os.environ.get("TRIO_JOURNAL"):
            # With a journal, the collector's pauses are written down beside the steps: a step that took twice
            # its time is either the model's or the process stopping under it, and this says which.
            began: list[int] = []

            def collected(phase: str, info: dict) -> None:
                if phase == "start":
                    began.append(time.monotonic_ns())
                elif began:
                    self.engine.core.pauses.append((began.pop(), time.monotonic_ns(), info.get("generation")))

            gc.callbacks.append(collected)
        self._thread.start()

    def warm(self, words: int = 1500) -> None:
        """Before the first session: a short prompt and a long one through the pipeline the server answers with, so
        the kernels each needs (Triton compiles one per block size) are compiled now and not on someone's time."""
        served = self.served
        if served.text_pipeline is None:
            return
        for n in (8, words):  # the MoE kernel takes bigger blocks past 512 tokens
            text = served.tok.chat([{"role": "user", "content": " ".join(["page"] * n)}], add_generation_prompt=True)
            prompt = served.tok.encode(text)[: served.lm.cfg.max_position // 2]
            pipeline_, prompts, sampling, clocks, conds, inputs = served.chat(
                prompt,
                {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "max_new": 4, "eos": served.eos},
                served.voices[0] if served.omni_pipeline else None,
            )
            sampling = {node: {**s, "max_new": min(s["max_new"], 8)} for node, s in sampling.items()}
            done = threading.Event()
            self.engine.open(
                pipeline_,
                prompts,
                sampling,
                clocks,
                conds=conds,
                inputs=inputs,
                on_event=lambda e, done=done: e.kind not in GOES_ON and done.set(),
            )
            done.wait()
        self.engine.recount()  # what is counted is what was served: not these, whose first token waited for a compiler

    async def picked_up(self, call: Session) -> bool:
        """The line rings until the model has read the call's prompt, and is picked up then: whether that came
        within `RING_S`.  A caller who is told the line is up before, and speaks, is answered late from the
        first frame and stays behind, and on a server with many calls the frames it is behind by take the time
        other calls' prompts were to be read in."""
        answered = self.ringing[call.id] = asyncio.get_running_loop().create_future()
        if self.asking is None:
            self.asking = asyncio.ensure_future(self._ask())
        try:
            return await asyncio.wait_for(answered, RING_S)
        except asyncio.TimeoutError:
            return False
        finally:
            self.ringing.pop(call.id, None)

    async def _ask(self) -> None:
        """While lines ring: the engine is asked about all of them at once, a hundred times a second."""
        while self.ringing:
            ringing = [(session, answered) for session, answered in self.ringing.items() if not answered.done()]
            for (_, answered), read in zip(ringing, self.engine.prompted([session for session, _ in ringing])):
                if read:
                    answered.set_result(True)
            await asyncio.sleep(0.01)
        self.asking = None

    async def beat(self) -> None:
        """The calls' one beat.  A frame time has a beat, and on it every call gives the frame it has: they go to
        the engine together and are one batch, whenever each caller picked up and however its packets came.
        When a call's frames are given is what the scheduler dates the call by (`Engine.append_all`): this says
        when, and how the wire lies against it.  Nothing is asked of a client but its audio.  Runs while there
        are calls."""
        served = self.served
        frame, rate = served.frame, served.heard_rate or served.sample_rate
        period = frame / rate
        source = served.duplex_pipeline.inputs[0].name
        if not any(call.clocks[s].start is not None for call in self.held.values() for s in call.paced):
            # No call is dated by the beat there was, so the beat is the first call's, as the scheduler's is: half
            # a frame time after its audio came, room for the calls that picked up with it and for each one's
            # jitter.  A beat set by the server's start falls where it falls, and a call whose frames come on its
            # edge is in step only with a frame in hand.  A quarter was not room enough: sixty-four calls that
            # picked up together on twelve cores were read by the event loop over more than that, and the last
            # read came within `Mic.JITTER` of the beat, and were kept a frame in hand.
            self.epoch = time.monotonic() + period / 2 - period
        n = int((time.monotonic() - self.epoch) / period) + 1
        while self.mics:
            due = self.epoch + n * period
            await asyncio.sleep(max(0.0, due - time.monotonic()))
            now, given = time.monotonic(), []
            for session, mic in list(self.mics.items()):
                pcm, moved = mic.take(due, n)
                if pcm is None:
                    continue
                if moved or mic.heard == 1:
                    # Where the call's audio is on its clock: this much silence is in it, so its frames end
                    # that long before the ones the client counts.  Said whenever it changes.
                    asyncio.ensure_future(
                        mic.say(
                            {
                                "type": "session.updated",
                                "session": {
                                    "id": str(session),
                                    "audio_start_ms": round(-1e3 * mic.silence / 2 / rate, 3),
                                },
                            }
                        )
                    )
                if spare := mic.advice():
                    # The call's frames wait this long for the beat and need not: a client that starts them
                    # that much later is heard that much sooner.  One that does not listen loses nothing.
                    asyncio.ensure_future(
                        mic.say(
                            {
                                "type": "session.updated",
                                "session": {"id": str(session), "frame_early_ms": round(1e3 * spare, 1)},
                            }
                        )
                    )
                # A frame a position: the silence a call's first beat puts before its frame is frames too.
                frames = [pcm[i : i + mic.frame] for i in range(0, len(pcm), mic.frame)]
                if mic.shown and now - mic.showed >= SHOWN_S - period / 2:
                    # What the camera shows goes with the microphone of the moment, the latest of it once a
                    # second: the model sees a second by the frame that came in it.
                    frames[-1], mic.shown, mic.showed = frames[-1] + mic.shown, b"", now
                given.append((session, source, [(("bytes", f), 1) for f in frames]))
                if (echo := self.echoes.get(session)) is not None:
                    given.append((echo, source, [(("bytes", f), 1) for f in frames]))
            if given:
                # A call whose clocks this set (its first beat) or moved (a beat went without it) is read
                # against them from here on.
                for session, (start, slipped) in self.engine.append_all(given, at=now, quiet=due + period):
                    if (call := self.held.get(session)) is not None:
                        call.dated(start, slipped)
            n = max(n + 1, int((time.monotonic() - self.epoch) / period) + 1)
        self.beating = None

    def _events_from_engine(self, events: list[tuple]) -> None:
        """Engine thread: one wake-up of the loop per tick, not one per token."""
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._deliver, events)

    def _deliver(self, events: list[tuple]) -> None:
        for e in events:
            session = self.held.get(e.session)
            if session is not None:
                session.hear(e)

    def closing(self, seconds: float) -> None:
        """The server is leaving (`front.Leaving`), and its calls are told: how long they have, in the way a
        call is told anything about its place on the server (`session.updated`); and with no time left, that
        it is over, and why, before the socket is closed as one going away is (1001).  A request with an
        answer on its way needs no telling: it gets its answer, or the connection ends."""
        for call in list(self.held.values()):
            if call.line is None:
                continue
            if seconds > 0:
                said = _say(
                    call.line,
                    {"type": "session.updated", "session": {"id": str(call.id), "closing_ms": round(1e3 * seconds)}},
                )
            else:
                said = _say(call.line, _error("closing"), close=1001)
            asyncio.ensure_future(said)

    def close(self) -> None:
        self._stop.set()
        self._thread.join()


def _error(code: str, message: str | None = None) -> dict:
    """An error as a call is told one.  `code` says which, in a word, and `retryable` whether the same call is
    worth making again: it is when the door refused it or the server is leaving (another server takes it), and
    is not when the call or its time ended it (`ENDS`), when it sent what cannot be read ("invalid_event") or
    asked for what this model does not do ("not_supported"), after either of which the call goes on, or when
    the engine failed it ("failed")."""
    if code in front.REFUSALS:
        return {"type": "error", "error": {**front.refusal(code), "retryable": True}}
    return {
        "type": "error",
        "error": {
            "message": message or ENDS[code],
            "code": code,
            "retryable": False,
            "type": "server_error" if code == "failed" else "invalid_request_error",
        },
    }


async def _say(wire, *events: dict, close: int | None = None) -> None:
    """Say `events` to a call, and with `close` hang up with that code (a WebSocket's: over WebRTC, any code
    hangs up).  A call that has gone is not told."""
    with suppress(Exception):
        for event in events:
            await wire.send_text(json.dumps(event))
        if close is not None:
            await wire.close(code=close)


class Session:
    """A session as the server holds it: opened at the door, read as its events come, let go of with its reader.

    Making one opens it, and the door may refuse it (`Refused`): then nothing was started and nothing is held,
    which is why a session is opened before its answer is begun, while a refusal can still be the answer.
    Reading it (`async for`) gives the engine's events to the last, "finished" or "failed".  Whoever is done
    with it lets go of it (`close`), and whoever drops it has: the server knows its sessions without keeping
    them (`Server.held` is weak), so a session lives as long as someone is there to hear it, and the engine
    stops one nobody is.

    Let go of, a session leaves a line in the log (`sessions`): what it was, how long it was open, how much of
    it was read and how much of that after its time, and how it ended.

    `lag`: events it may hold unread.  An answer has an end, and unread it is no more than the answer; a call
    has none, and one whose listener has stopped reading would be held, a frame after a frame, for as long as
    the caller talks.  Past its lag such a session is let go of, "slow"."""

    def __init__(
        self,
        server: Server,
        pipeline_: pipelines.Pipeline,
        prompts: dict,
        sampling: dict | None = None,
        clocks: dict | None = None,
        conds: dict | None = None,
        inputs: dict | None = None,
        lag: int = 0,
    ):
        self.server, self.pipeline, self.prompts, self.sampling = server, pipeline_, prompts, sampling or {}
        self.events: asyncio.Queue = asyncio.Queue()
        self.lag = lag
        self.over: str | None = None
        self.open = False  # the engine has it, under `id`
        self.line = None  # a call's wire (`calls.Line`): where the server says what it has to say to it
        #: Its streams' clocks, by name: an element read after its time is late.  One with no start keeps the
        #: world's pace, and is known once the scheduler has dated the session (`dated`).
        self.clocks: dict[str, Clock] = dict(clocks or {})
        self.paced = [stream for stream, clock in self.clocks.items() if clock.start is None]
        self.began, self.positions, self.late = time.monotonic(), 0, 0
        self.slipped = 0  # a call: beats that went without it, each of which moved its clock a frame time
        self.request = front.request.get()  # the request it was opened for, by name
        server.loop = asyncio.get_running_loop()  # where the engine's events are delivered
        # Opened and held in one turn of the loop: its first event is delivered on a later one, and finds it.
        self.id = server.engine.open(pipeline_, prompts, sampling, clocks, conds=conds, inputs=inputs)
        server.held[self.id] = self
        self.open = True

    def __aiter__(self) -> Session:
        return self

    async def __anext__(self) -> tuple:
        if self.over:
            raise StopAsyncIteration
        try:
            e = await self.events.get()
        except BaseException:  # its reader was cancelled: the client has gone
            self.close()
            raise
        if e.kind == "output":
            self.positions += 1
            clock = self.clocks.get(e.stream)
            if clock is not None and clock.start is not None and time.monotonic() > clock.start + e.pos / clock.rate:
                self.late += 1
        elif e.kind not in GOES_ON:
            self.over = e.kind
            self.close()
        return e

    def dated(self, start: float, slipped: int) -> None:
        """The scheduler set the clocks that keep the world's pace, or moved them: they start at `start`, and
        `slipped` beats went without the session since they last were."""
        self.slipped += slipped
        for stream in self.paced:
            self.clocks[stream] = replace(self.clocks[stream], start=start)

    def hear(self, e: tuple) -> None:
        """An event of the engine's, for whoever reads the session."""
        if self.lag and self.events.qsize() >= self.lag:
            self.close("slow")
            if self.line is not None:  # it is not listening, and is not told: the line is hung up
                asyncio.ensure_future(_say(self.line, close=1008))
        else:
            self.events.put_nowait(e)

    def close(self, how: str = "aborted") -> None:
        """Let go of it, once: the server holds it no more, and the engine stops it if it has not ended.  `how`:
        why, if it had not, in a word: it is counted and logged as over by that, and whoever was still reading
        it reads, last, that it was closed."""
        if self.open:
            self.open = False
            self.server.held.pop(self.id, None)
            if not self.over:
                self.server.engine.abort(self.id, how)
                self.events.put_nowait(Closed("closed", self.id, how))
            sessions.info(
                json.dumps(
                    {
                        "session": self.id,
                        "request": self.request,
                        "pipeline": self.server.pipeline,
                        "seconds": round(time.monotonic() - self.began, 3),
                        "positions": self.positions,
                        "late": self.late,
                        "slipped": self.slipped,
                        "ended": self.over or how,
                    }
                )
            )

    __del__ = close


def _lm(pipeline_: pipelines.Pipeline) -> str:
    """The language model's node: the writer of the pipeline's first output, its text."""
    return pipeline_.writer(pipeline_.outputs[0]).name


def _step(served) -> int:
    """Frames of a call's microphone a step of the model takes: the stride of the node that reads it, or one."""
    source = served.duplex_pipeline.inputs[0].name
    reader = next(n for n in served.duplex_pipeline.nodes if any(s.name == source for s in n.inputs))
    manifest = next(s.manifest for s in served.steppers if s.manifest.name == reader.stepper)
    return manifest.stride or 1


def _audio(pipeline_: pipelines.Pipeline) -> str:
    """What is heard of a pipeline that speaks: its last output, after its text."""
    return pipeline_.outputs[-1].name
