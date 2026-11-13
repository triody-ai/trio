"""OpenAI-compatible HTTP server.

The engine runs on its own thread.  Each HTTP request becomes one engine
session; events come back through an asyncio queue.  The server owns
text: tokenizing, chat templates, stop strings, detokenizing.  The engine
only ever sees tokens.
"""

from __future__ import annotations

import asyncio
import base64
import gc
import io
import json
import logging
import math
import os
import sys
import threading
import time
import uuid
import weakref
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import replace

import numpy as np
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState

from . import catalog, front
from . import pipeline as pipelines
from .audio import decode_wav, resample
from .engine import Clock, Engine, Refused, chunk_for
from .models import decoder
from .tokenizer import Detokenizer, Tokenizer

#: When a spoken answer's playback is taken to start, after its session; every sample is due
#: then plus its place in the speech, and the deadline is inherited up the graph.  The scheduler
#: then serves first the stream about to run dry, and a new session's first words.
PLAYBACK_S = 0.3

#: A line a session, when the server lets go of it (`Session.close`): JSON, for whoever looks one up afterwards.
#: `late` is what its reader got after its time, so it counts the server's own delay with the engine's:
#: /metrics counts the engine's alone, and the two apart are the server's.  `cesium serve` writes them to
#: stderr; nothing does unless told.
sessions = logging.getLogger("cesium.sessions")

#: Seconds of what the model said that a call may leave unread before it is taken to have stopped listening.
LAG_S = 2.0

#: What ends a call the door let in, when the call does not: said to it as an error whose code is the word.
#: They are the call's doing or its time's, not the server's, and trying again at once changes nothing.  (A
#: call that has stopped listening, "slow", is ended too, and not told.)
ENDS = {
    "idle": "the call sent no audio for as long as a call may be silent (cesium serve --idle-timeout)",
    "session_expired": "the call has lasted as long as a call may (cesium serve --max-session-seconds)",
}

#: Calls a full-duplex server takes at once unless told (`cesium serve --sessions`): each has a slot set aside
#: for it when the server starts.
CALLS = 64

#: How long a line may ring: seconds from a call saying who is called to the model having read its prompt, which
#: is when it is picked up.  A server that is that long finding the time has none for the call (`late`).
RING_S = 5.0


class Server:
    def __init__(
        self,
        model: str,
        device: str = "cuda",
        memory: int | float | list = (0.9, 0.6),
        max_num_batched_tokens: int = 8192,
        dtype=None,
        pipeline: str | None = None,
        steps: int = 50,
        guidance: float = 4.0,
        placement: list[int] | None = None,
        sessions: int | None = None,
        idle_timeout: float | None = 300.0,
        max_session_seconds: float | None = None,
    ):
        """`pipeline`: a row of the catalog; the checkpoint's own unless said.  `placement`: each stepper's device
        (an index into `device`); by default the first stepper (the thinker) has the first device and the rest
        share the last.  `sessions`: how many may be open at once; one more is refused at the door.  Unless
        said, as many as come; of calls, which each have a slot set aside for them, `CALLS`.  A call holds its
        slot while it is open, so it may not be silent for ever, nor go on for ever unless let: `idle_timeout`,
        seconds it may send no audio, and `max_session_seconds`, seconds it may last (None, or 0: any)."""
        self.idle_timeout, self.max_session_seconds = idle_timeout, max_session_seconds
        pipeline = catalog.BY[pipeline].pipeline if pipeline else catalog.find(model).pipeline
        if dtype is None and device.startswith("cpu"):
            # A stepper sizes its pages when it is made, before it knows its device: on a CPU they are float32.
            import torch

            dtype = torch.float32
        self.model = model
        self.pipeline = pipeline
        self.text_pipeline = self.speech_pipeline = self.image_pipeline = self.omni_pipeline = None
        #: Spoken answers: the voices, the audio's rate, the system prompt the model speaks under (if it needs one).
        self.voices: list[str] = []
        self.sample_rate = 24000
        self.system_prompt: str | None = None
        self.media_pipelines: dict[
            bool, pipelines.Pipeline
        ] = {}  # the pipelines taking clips and images, by whether the answer is spoken
        steppers = []
        if pipeline in ("llm", "orpheus", "qwen-omni", "qwen3-omni"):
            self.lm = decoder(model, dtype=dtype, max_num_batched_tokens=max_num_batched_tokens)
            self.tok = Tokenizer(self.lm.path)
            self.eos = sorted(self.tok.eos | set(self.lm.cfg.eos))
            self.text_pipeline = pipelines.llm(self.lm.manifest.name)
            steppers.append(self.lm)
        if pipeline == "orpheus":
            from .models.snac import OrpheusCodes, Snac

            steppers += [OrpheusCodes(), Snac()]
            self.speech_pipeline = pipelines.orpheus(lm=self.lm.manifest.name)
        if pipeline == "qwen-omni":
            from .models.qwen_omni import Encoder, Talker, Token2Wav

            self.talker = Talker(model, dtype=dtype, max_num_batched_tokens=max_num_batched_tokens)
            self.wav = Token2Wav(model)
            self.encoder = Encoder(model, dtype=dtype)
            steppers += [self.talker, self.wav, self.encoder]
            self.omni_pipeline = pipelines.qwen_omni()
            from .models.qwen_omni import SAMPLE_RATE, SYSTEM_PROMPT

            self.voices, self.sample_rate, self.system_prompt = self.wav.names, SAMPLE_RATE, SYSTEM_PROMPT
            encoder = self.encoder.manifest.name
            self.media_pipelines = {
                False: pipelines.llm(self.lm.manifest.name, encoder=encoder),
                True: pipelines.qwen_omni(encoder=encoder),
            }
        if pipeline == "qwen3-omni":
            from .models import qwen3_omni

            self.talker = qwen3_omni.Talker(model, dtype=dtype, max_num_batched_tokens=max_num_batched_tokens)
            self.wav = qwen3_omni.Code2Wav(model)
            steppers += [self.talker, self.wav]
            self.omni_pipeline = pipelines.qwen3_omni()
            # transformers speaks as Ethan unless told otherwise; so does a session that names no voice.
            names = sorted(self.talker.speakers, key=lambda n: n != "ethan")
            self.voices, self.sample_rate = [n.capitalize() for n in names], qwen3_omni.SAMPLE_RATE
            c = qwen3_omni.config(self.lm.path)
            self.turns = (c["im_start_token_id"], c["user_token_id"])
        if pipeline == "dit":
            from .models.dit import Dit
            from .models.vae import VaeDecoder

            steppers += [Dit(model, dtype=dtype, steps=steps, guidance=guidance), VaeDecoder(model, dtype=dtype)]
            self.image_pipeline = pipelines.diffusion("dit", decoder="vae")
        #: Full duplex: the pipeline a call runs on and its model, behind /v1/realtime, and the samples in a
        #: frame of a call.  What a call is given and what it hears are the pipeline's to name.
        self.duplex_pipeline = self.duplex = None
        self.frame = 0
        if pipeline == "personaplex":
            from .models import moshi

            sessions = sessions or CALLS  # a slot each, in the model's batch and in the codec's two ends
            self.duplex = moshi.Moshi(model, dtype=dtype, max_batch_size=sessions)
            steppers += [
                moshi.MimiEncoder(model, slots=sessions),
                self.duplex,
                moshi.MimiDecoder(model, slots=sessions),
            ]
            self.duplex_pipeline = pipelines.personaplex()
            self.sample_rate, self.frame = moshi.SAMPLE_RATE, moshi.FRAME
            self.voices = (
                sorted(f.stem for f in (self.duplex.path / "voices").rglob("*.pt"))
                if (self.duplex.path / "voices").exists()
                else []
            )
        self.engine = Engine(device, memory, chunk_for(steppers), sessions=sessions)
        last = len(self.engine.devices) - 1
        where = [p % (last + 1) for p in placement] if placement else [min(i, 1) * last for i in range(len(steppers))]
        for i, s in enumerate(steppers):
            # The thinker's vectors are written where the talker reads them.
            self.engine.add(s, device=where[i], emit_device=where[1] if i == 0 and len(steppers) > 1 else None)
        #: The sessions the server holds, by the engine's name for each: held weakly, each is its reader's.
        self.held: weakref.WeakValueDictionary[int, Session] = weakref.WeakValueDictionary()
        #: The calls' microphones, by session, and the task that takes a frame from each on the beat (`beat`).
        self.allocator: dict[str, int] = {}  # the device allocator's counts when the journal was last read
        self.cpu: dict[str, float] = {}  # and each thread's CPU seconds
        self.mics: dict[int, Mic] = {}
        #: The calls whose lines are ringing, by session, and the task that asks the engine about them (`picked_up`).
        self.ringing: dict[int, asyncio.Future] = {}
        self.asking: asyncio.Task | None = None
        self.beating: asyncio.Task | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        #: Where the calls' beat counts from: a frame time every period from here.
        self.epoch = time.monotonic()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self.engine.run, args=(self._stop,), name="cesium-engine", daemon=True)

    def start(self) -> None:
        # The engine thread and the event loop share the interpreter; a long
        # switch interval would hand each of them the lock in 5 ms slices.
        sys.setswitchinterval(0.0005)
        # Everything loaded so far stays: a full collection over the weights' and graphs' objects would stop the
        # engine for the length of a frame, and the per-session objects die young.
        gc.collect()
        gc.freeze()
        # And nothing is collected while a session is open.  The collector stops every thread: a collection of
        # the second generation took 25 to 50 ms here, once in thirty seconds, under whatever step was running,
        # and a hundred calls were late together for a frame time or two.  What a session makes dies when its
        # count falls; the cycles left over are swept when nobody is on the line (`rest`).
        gc.disable()
        self.engine.on_events = self._events_from_engine
        if os.environ.get("CESIUM_JOURNAL"):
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
        if self.text_pipeline is None:
            return
        for n in (8, words):  # the MoE kernel takes bigger blocks past 512 tokens
            text = self.tok.chat([{"role": "user", "content": " ".join(["page"] * n)}], add_generation_prompt=True)
            prompt = self.tok.encode(text)[: self.lm.cfg.max_position // 2]
            pipeline_, prompts, sampling, clocks, conds, inputs = _request(
                self, prompt, {"max_tokens": 4, "temperature": 0}, self.voices[0] if self.omni_pipeline else None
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
                on_event=lambda e: e[0] != "output" and done.set(),  # noqa: B023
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
        """The calls' one clock.  A frame time has a beat, and on it every call gives the frame it has: they go to
        the engine together and are one batch, whenever each caller picked up and however its packets came.
        Nothing is asked of a client but its audio.  Runs while there are calls."""
        frame, rate = self.frame, self.sample_rate
        period = frame / rate
        source, audio = self.duplex_pipeline.inputs[0].name, _audio(self.duplex_pipeline)

        def date(session: int, mic: Mic, clock: Clock, slipped: int = 0) -> None:
            """The call's clock, for the engine and for whoever reads the call."""
            mic.clock = clock
            self.engine.clock(session, source, clock)
            self.engine.clock(session, audio, clock)
            if (call := self.held.get(session)) is not None:
                call.clocks[audio], call.slipped = clock, call.slipped + slipped

        n = int((time.monotonic() - self.epoch) / period) + 1
        while self.mics:
            await asyncio.sleep(max(0.0, self.epoch + n * period - time.monotonic()))
            now, given = time.monotonic(), []
            for session, mic in list(self.mics.items()):
                pcm, moved = mic.take()
                if pcm is None:
                    continue
                if mic.heard == 1:
                    # The call's clock starts on its first beat: frame f is given at start + f periods and its
                    # answer is due a period later.  The lead is the wire's (8 ms to a client beside the engine,
                    # measured): the answer is to be heard by then, not made by then.
                    date(session, mic, Clock(now + period, 1 / period, lead=period / 8))
                elif (slipped := round((now + period - mic.clock.start) / period) - (mic.heard - 1)) > 0:
                    # A beat went without the call (its frame came late, or the beat itself did), so this frame
                    # is given that much later than its clock said, and every frame after it.  The clock is the
                    # call's and moves with it.  Left where it was, each of the call's frames would be due
                    # before it could be answered: the scheduler would stop holding a batch for a call it took
                    # to be late already, and what the wire was late by would be counted the engine's for the
                    # rest of the call.
                    date(session, mic, replace(mic.clock, start=mic.clock.start + slipped * period), slipped)
                if moved or mic.heard == 1:
                    # Where the call's audio is on that clock: this much silence is in it, so its frames end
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
                given.append((session, source, [(("bytes", pcm), 1)]))
            if given:
                self.engine.append_all(given)
            n = max(n + 1, int((time.monotonic() - self.epoch) / period) + 1)
        self.beating = None

    def _events_from_engine(self, events: list[tuple]) -> None:
        """Engine thread: one wake-up of the loop per tick, not one per token."""
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._deliver, events)

    def _deliver(self, events: list[tuple]) -> None:
        for e in events:
            session = self.held.get(e[1])
            if session is not None:
                session.hear(e)

    def rest(self) -> None:
        """A session has ended: with nobody on the line, the cycles the sessions left are swept."""
        if not self.held:
            gc.collect()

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

    def open(self, pipeline_: pipelines.Pipeline, prompt: list[int], media: list) -> tuple[list[int], dict, list[int]]:
        """The prompt with each clip's and image's token opened into its placeholders; the media as the pipeline's input; the images' grids."""
        tokens = {self.encoder.audio_token, self.encoder.image_token}
        if [t for t in prompt if t in tokens] != [m.token for m in media]:
            raise ValueError("the prompt's clips and images do not match the ones given")
        if any(m.tokens < 1 for m in media):
            raise ValueError("a clip is too short to hear")
        left = iter(media)
        opened = [x for t in prompt for x in ([-1] * next(left).tokens if t in tokens else [t])]
        inputs = {"media": [(("bytes", m.payload), m.tokens) for m in media]}
        return opened, inputs, [d for m in media if m.grid for d in m.grid]

    def omni_request(
        self,
        pipeline_: pipelines.Pipeline,
        prompt: list[int],
        sampling: dict,
        voice: str,
        inputs: dict | None,
        grids: list[int],
    ) -> tuple:
        """What to open for text and speech from one chat prompt: pipeline, prompts, sampling, clocks, conds, inputs."""
        if self.pipeline == "qwen3-omni":
            return self._omni3_request(prompt, sampling, voice)
        speaker = self.wav.speakers[voice]
        # The talker's prompt is the thinker's plus two; its codes must fit its context too.
        room = self.talker.lm.cfg.max_position - (len(prompt) + 2)
        if room < 1:
            raise TooLong(
                f"prompt ({len(prompt)}) leaves the talker no room in its context of {self.talker.lm.cfg.max_position}"
            )
        talker = {**self.talker.sampling, "max_new": min(self.talker.sampling["max_new"], room)}
        t, k, w = self.lm.manifest.name, self.talker.manifest.name, self.wav.manifest.name
        return (
            pipeline_,
            {t: ("tokens", prompt), k: ("tokens", [-1] * (len(prompt) + 2))},
            {t: sampling, k: talker},
            {f"{w}.audio": self.playback()},
            {t: ("tokens", [speaker["bos_token"], *grids]), w: ("tokens", [self.wav.names.index(voice)])},
            inputs,
        )

    def playback(self) -> Clock:
        """The clock of speech asked for now: it starts playing PLAYBACK_S from now."""
        return Clock(start=time.monotonic() + PLAYBACK_S, rate=self.sample_rate, lead=0.05)

    def _omni3_request(self, prompt: list[int], sampling: dict, voice: str) -> tuple:
        """Qwen3-Omni: the talker hears the user turns (each from its <|im_start|> to the next) and then the
        answer; its prompt is those positions and the nine the thinker adds around the first token."""
        start, user = self.turns
        marks = [i for i, t in enumerate(prompt) if t == start] + [len(prompt)]
        spans = [x for a, b in zip(marks, marks[1:]) if a + 1 < len(prompt) and prompt[a + 1] == user for x in (a, b)]
        heard = sum(b - a for a, b in zip(spans[::2], spans[1::2])) + 9
        room = self.talker.lm.cfg.max_position - heard
        if room < 1:
            raise TooLong(
                f"the user turns ({heard - 9}) leave the talker no room in its context of {self.talker.lm.cfg.max_position}"
            )
        talker = {**self.talker.sampling, "max_new": min(self.talker.sampling["max_new"], room)}
        t, k, w = self.lm.manifest.name, self.talker.manifest.name, self.wav.manifest.name
        return (
            self.omni_pipeline,
            {t: ("tokens", prompt), k: ("tokens", [-1] * heard)},
            {t: {**sampling, "max_new": max(2, sampling["max_new"])}, k: talker},
            {f"{w}.audio": self.playback()},
            {t: ("tokens", [*prompt[-3:], *spans]), k: ("tokens", [self.talker.speakers[voice.lower()]])},
            None,
        )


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


async def _say(ws: WebSocket, *events: dict, close: int | None = None) -> None:
    """Say `events` to a call, and with `close` hang up with that code.  A call that has gone is not told."""
    with suppress(Exception):
        for event in events:
            await ws.send_text(json.dumps(event))
        if close is not None:
            await ws.close(code=close)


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
        self.over: str | None = None  # how it ended, once its last event has been read: "finished" or "failed"
        self.open = False  # the engine has it, under `id`
        self.line: WebSocket | None = None  # a call's socket: where the server says what it has to say to it
        #: Its streams' clocks, by name: an element read after its time is late.  A call's is set at its first frame.
        self.clocks: dict[str, Clock] = dict(clocks or {})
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
        if e[0] == "output":
            self.positions += 1
            clock = self.clocks.get(e[2])
            if clock is not None and time.monotonic() > clock.start + e[3] / clock.rate:
                self.late += 1
        else:
            self.over = e[0]
            self.close()
        return e

    def hear(self, e: tuple) -> None:
        """An event of the engine's, for whoever reads the session."""
        if self.lag and self.events.qsize() >= self.lag:
            self.close("slow")
            if self.line is not None:  # it is not listening, and is not told: the socket closes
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
                self.events.put_nowait(("closed", self.id, how))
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
            self.server.rest()

    __del__ = close


def _sampling(body: dict, eos: list[int]) -> dict:
    return {
        "temperature": float(body.get("temperature", 1.0)),
        "top_p": float(body.get("top_p", 1.0)),
        "top_k": int(body.get("top_k", -1)),
        "max_new": int(body.get("max_tokens") or body.get("max_completion_tokens") or 256),
        "eos": [] if body.get("ignore_eos") else eos,
    }


def _stops(body: dict) -> list[str]:
    stop = body.get("stop") or []
    return [stop] if isinstance(stop, str) else list(stop)


class Completion:
    """Text accumulated for one session, with stop-string handling.

    The last `hold` characters are kept back until it is clear they do
    not begin a stop string.
    """

    def __init__(self, server: Server, stops: list[str]):
        self.detok = Detokenizer(server.tok)
        self.stops = stops
        self.hold = max((len(s) - 1 for s in stops), default=0)
        self.text = ""
        self.sent = 0
        self.tokens = 0
        self.finish: str | None = None

    def push(self, token: int) -> str:
        self.tokens += 1
        piece = self.detok.push(token)
        if not piece:
            return ""
        self.text += piece
        for s in self.stops:
            i = self.text.find(s, max(0, self.sent - self.hold))
            if i >= 0:
                self.finish = "stop"
                self.text = self.text[:i]
                return self._emit(i)
        return self._emit(len(self.text) - self.hold)

    def flush(self) -> str:
        return self._emit(len(self.text))

    def _emit(self, upto: int) -> str:
        if upto <= self.sent:
            return ""
        out = self.text[self.sent : upto]
        self.sent = upto
        return out


class TooLong(ValueError):
    pass


def _clip(server: Server, audio):
    """An input_audio part's WAV as the encoder's element."""
    if not isinstance(audio, dict) or not isinstance(audio.get("data"), str):
        raise ValueError("input_audio needs base64 WAV in data")
    if audio.get("format", "wav") != "wav":
        raise ValueError("input_audio.format must be wav")
    x, rate = decode_wav(base64.b64decode(audio["data"]))
    if len(x) > server.encoder.seconds * rate:
        raise ValueError(f"a clip is longer than the {server.encoder.seconds} s the encoder takes")
    return server.encoder.clip(resample(x, rate, server.encoder.rate))


def _image(server: Server, image):
    """An image_url part's data URL as the encoder's element: decoded, turned upright, resized to the processor's size."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    url = image.get("url") if isinstance(image, dict) else image
    if not isinstance(url, str) or not url.startswith("data:"):
        raise ValueError("image_url must be a data URL (data:image/png;base64,...)")
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))).convert("RGB")
    except Image.DecompressionBombError:
        raise ValueError("image_url holds an image too large to decode") from None
    except (UnidentifiedImageError, OSError, IndexError):
        raise ValueError("image_url does not hold an image") from None
    h, w = server.encoder.fit(img.height, img.width)
    return server.encoder.image(np.asarray(img.resize((w, h), Image.Resampling.BICUBIC)))


def _media(server: Server, messages: list) -> tuple[list, list]:
    """The messages with OpenAI's input_audio and image_url parts as the template's audio and image parts, and those as elements."""
    if not isinstance(messages, list) or not all(
        isinstance(m, dict) and isinstance(m.get("role"), str) for m in messages
    ):
        raise ValueError("messages must be a list of objects with a role")
    out, media = [], []
    for m in messages:
        if isinstance(m.get("content"), list):
            parts = []
            for part in m["content"]:
                if not isinstance(part, dict):
                    raise ValueError("a content part must be an object")
                kind = part.get("type")
                if kind in ("video", "video_url", "input_video") or "video" in part:
                    raise ValueError("video input is not supported")
                if kind in ("input_audio", "image_url"):
                    if not server.media_pipelines:
                        raise ValueError(
                            f"{server.model} takes no clips or images (Qwen2.5-Omni does: cesium serve {catalog.BY['qwen-omni'].model})"
                        )
                    if kind == "input_audio":
                        media.append(_clip(server, part.get("input_audio")))
                        part = {"type": "audio"}
                    else:
                        media.append(_image(server, part.get("image_url")))
                        part = {"type": "image"}
                parts.append(part)
            m = {**m, "content": parts}
        out.append(m)
    return out, media


def _request(server: Server, prompt: list[int], body: dict, voice: str | None, media: list = ()) -> tuple:
    """What one chat or completion opens to the engine; raises ValueError before anything is sent."""
    sampling = _sampling(body, server.eos)
    inputs, grids = None, []
    if media:
        pipeline_ = server.media_pipelines[voice is not None]
        prompt, inputs, grids = server.open(pipeline_, prompt, media)
    else:
        pipeline_ = server.text_pipeline if voice is None else server.omni_pipeline
    limit = server.lm.cfg.max_position
    if not (body.get("max_tokens") or body.get("max_completion_tokens")) and len(prompt) < limit:
        # An answer nobody put a length on is as long as the default, or as the context has room for.
        sampling["max_new"] = min(sampling["max_new"], limit - len(prompt))
    if len(prompt) + sampling["max_new"] > limit:
        raise TooLong(f"prompt ({len(prompt)}) plus max_tokens ({sampling['max_new']}) exceeds the context of {limit}")
    if voice is not None:
        return server.omni_request(pipeline_, prompt, sampling, voice, inputs, grids)
    lm = _lm(pipeline_)
    return pipeline_, {lm: ("tokens", prompt)}, {lm: sampling}, None, {lm: ("tokens", grids)} if grids else None, inputs


def _lm(pipeline_: pipelines.Pipeline) -> str:
    """The language model's node: the writer of the pipeline's first output, its text."""
    return pipeline_.writer(pipeline_.outputs[0]).name


def _audio(pipeline_: pipelines.Pipeline) -> str:
    """What is heard of a pipeline that speaks: its last output, after its text."""
    return pipeline_.outputs[-1].name


async def _run(server: Server, request: Request, session: Session, body: dict):
    """Drive one generation; yields (delta_text, finish_reason | None, tokens so far, pcm | None).

    Text comes as it is generated.  With a voice, the speech comes in
    chunks of its own, each a little behind the text, the last one possibly
    after the text's finish.
    """
    text = session.pipeline.outputs[0].name
    sampling = session.sampling[_lm(session.pipeline)]
    speaking = len(session.prompts) > 1  # a talker node has a prompt too
    c = Completion(server, _stops(body))
    text_done = False
    how = "aborted"  # unless the answer ends of itself, short of the session: the client went
    try:
        async for e in session:
            if e[0] == "output" and e[2] != text:
                yield "", None, c.tokens, e[5][1]
                if await request.is_disconnected():
                    return
            elif e[0] == "output":
                token = e[5][1][0]
                if token in sampling["eos"]:
                    text_done = True
                    yield c.flush(), "stop", c.tokens, None
                    if not speaking:
                        how = "finished"
                        return
                    continue
                delta = c.push(token)
                if c.finish:
                    yield delta, "stop", c.tokens, None
                    how = "finished"
                    return
                if delta:
                    yield delta, None, c.tokens, None
                if await request.is_disconnected():
                    return
            elif e[0] == "finished":
                if not text_done:
                    yield c.flush(), "length" if c.tokens >= sampling["max_new"] else "stop", c.tokens, None
            else:
                raise RuntimeError(e[2])
    finally:
        session.close(how)  # an answer that stops short of the session (a stop string, a client gone) ends it


def _sse(obj) -> bytes:
    return f"data: {json.dumps(obj)}\n\n".encode()


def wav_header(rate: int, channels: int = 1, bits: int = 16, data_bytes: int = 0xFFFFFFFF - 44) -> bytes:
    """A RIFF header; the default length means "until the stream ends"."""
    block = channels * bits // 8
    return b"".join(
        [
            b"RIFF",
            (data_bytes + 36).to_bytes(4, "little"),
            b"WAVE",
            b"fmt ",
            (16).to_bytes(4, "little"),
            (1).to_bytes(2, "little"),
            channels.to_bytes(2, "little"),
            rate.to_bytes(4, "little"),
            (rate * block).to_bytes(4, "little"),
            block.to_bytes(2, "little"),
            bits.to_bytes(2, "little"),
            b"data",
            data_bytes.to_bytes(4, "little"),
        ]
    )


@contextmanager
def serving(a) -> Iterator[tuple]:
    """A model as `cesium serve` serves it, from its arguments, loaded and warm: (the app, its engine)."""
    server = Server(
        a.model,
        a.device,
        a.memory,
        a.max_num_batched_tokens,
        pipeline=a.pipeline,
        steps=a.steps,
        guidance=a.guidance,
        sessions=a.sessions,
        idle_timeout=a.idle_timeout,
        max_session_seconds=a.max_session_seconds,
    )
    server.start()
    server.warm()
    try:
        yield create_app(server, a.api_key), server.engine
    finally:
        server.close()


def refuse(message: str, status: int = 400) -> JSONResponse:
    """A request refused, in OpenAI's shape: its clients show the message."""
    return JSONResponse({"error": {"message": message, "type": "invalid_request_error"}}, status_code=status)


def create_app(server: Server, api_key: str | None = None) -> Starlette:
    def no_text():
        return refuse("server has no language model")

    async def models(_: Request):
        pipelines = [
            name
            for name, p in (
                ("text", server.text_pipeline),
                ("speech", server.speech_pipeline),
                ("image", server.image_pipeline),
                ("omni", server.omni_pipeline),
            )
            if p
        ]
        inputs = [
            name
            for name, p in (
                ("text", server.text_pipeline),
                ("audio", server.media_pipelines),
                ("image", server.media_pipelines),
            )
            if p
        ]
        if server.duplex_pipeline is not None:
            pipelines.append("realtime")
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {
                        "id": server.model,
                        "object": "model",
                        "owned_by": "cesium",
                        "pipelines": pipelines,
                        "inputs": inputs,
                        "voices": server.voices,
                    }
                ],
            }
        )

    async def chat(request: Request):
        if server.text_pipeline is None:
            return no_text()
        body = await request.json()
        voice = fmt = None
        try:
            # Decoding and resampling media is work: off the event loop, so other streams keep flowing.
            messages, media = await asyncio.to_thread(_media, server, body.get("messages"))
        except ValueError as e:
            return refuse(str(e))
        if "audio" in (body.get("modalities") or []):
            # OpenAI's audio chat: the text goes into the audio transcript, the speech is base64 in the message.
            if server.omni_pipeline is None:
                return refuse(
                    f"{server.model} does not speak (an omni model does: cesium serve {catalog.BY['qwen3-omni'].model})"
                )
            if _stops(body):
                return refuse("stop strings cannot cut speech")
            audio = body.get("audio") or {}
            fmt = audio.get("format", "wav")
            if fmt not in ("wav", "pcm16"):
                return refuse("audio.format must be wav or pcm16")
            want = str(audio.get("voice", server.voices[0]))
            voice = next((n for n in server.voices if n.lower() == want.lower()), None)
            if voice is None:
                return refuse(f"audio.voice must be one of {server.voices}")
            if server.system_prompt and not any(m["role"] == "system" for m in messages):
                messages = [{"role": "system", "content": server.system_prompt}, *messages]
        text = server.tok.chat(messages, add_generation_prompt=True)
        prompt = server.tok.encode(text)
        try:
            submission = _request(server, prompt, body, voice, media)
        except ValueError as e:
            return refuse(str(e))
        opened = Session(server, *submission)
        n_prompt = len(opened.prompts[_lm(opened.pipeline)][1])  # with the clips' and images' positions
        session = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        aid = f"audio_{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        def encode(pcm: bytes, header: bytes = b"") -> str:
            return base64.b64encode(header + pcm).decode()

        def chunk(delta: dict, finish, modality: str | None = None):
            # `modality` says what a chunk carries, as vLLM-Omni's server and benchmark client have it.
            out = {
                "id": session,
                "object": "chat.completion.chunk",
                "created": created,
                "model": server.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            return out if modality is None else {**out, "modality": modality}

        if body.get("stream"):

            async def stream():
                yield _sse(chunk({"role": "assistant", "content": ""}, None))
                finish = "stop"
                async for delta, f, _, pcm in _run(server, request, opened, body):
                    if delta:
                        yield _sse(
                            chunk(
                                {"content": delta} if voice is None else {"audio": {"id": aid, "transcript": delta}},
                                None,
                                "text",
                            )
                        )
                    if pcm is not None:
                        # A streamed wav chunk is a file of its own, so a player (or a benchmark) can take each as it comes.
                        header = wav_header(server.sample_rate, data_bytes=len(pcm)) if fmt == "wav" else b""
                        yield _sse(chunk({"audio": {"id": aid, "data": encode(pcm, header)}}, None, "audio"))
                    finish = f or finish
                yield _sse(chunk({}, finish))
                yield b"data: [DONE]\n\n"

            return StreamingResponse(stream(), media_type="text/event-stream")

        text, finish, n, speech = "", "stop", 0, b""
        async for delta, f, n, pcm in _run(server, request, opened, body):  # noqa: B007  (the last n is the count)
            text += delta
            finish = f or finish
            speech += pcm or b""
        message = {"role": "assistant", "content": text}
        if voice is not None:
            header = wav_header(server.sample_rate, data_bytes=len(speech)) if fmt == "wav" else b""
            message = {
                "role": "assistant",
                "content": None,
                "audio": {"id": aid, "data": encode(speech, header), "transcript": text},
            }
        return JSONResponse(
            {
                "id": session,
                "object": "chat.completion",
                "created": created,
                "model": server.model,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": n_prompt, "completion_tokens": n, "total_tokens": n_prompt + n},
            }
        )

    async def completions(request: Request):
        if server.text_pipeline is None:
            return no_text()
        body = await request.json()
        p = body["prompt"]
        prompt = p if isinstance(p, list) else server.tok.encode(p)
        try:
            submission = _request(server, prompt, body, None)
        except TooLong as e:
            return refuse(str(e))
        opened = Session(server, *submission)
        session = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        def obj(text, finish, kind="text_completion"):
            return {
                "id": session,
                "object": kind,
                "created": created,
                "model": server.model,
                "choices": [{"index": 0, "text": text, "finish_reason": finish}],
            }

        if body.get("stream"):

            async def stream():
                async for delta, finish, _, _ in _run(server, request, opened, body):
                    if delta or finish:
                        yield _sse(obj(delta, finish))
                yield b"data: [DONE]\n\n"

            return StreamingResponse(stream(), media_type="text/event-stream")

        text, finish = "", "stop"
        async for delta, f, _, _ in _run(server, request, opened, body):
            text += delta
            finish = f or finish
        return JSONResponse(obj(text, finish))

    async def speech(request: Request):
        if server.speech_pipeline is None:
            return refuse("server has no speech pipeline")
        from .models.snac import ORPHEUS_SAMPLING, SAMPLE_RATE, orpheus_prompt

        body = await request.json()
        prompt = orpheus_prompt(server.tok, body["input"], body.get("voice", "tara"))
        sampling = dict(ORPHEUS_SAMPLING)
        for k in ("temperature", "top_p", "repetition_penalty"):
            if k in body:
                sampling[k] = float(body[k])
        fmt = body.get("response_format", "wav")
        if fmt not in ("wav", "pcm"):
            return refuse("response_format must be wav or pcm")
        # Every sample inherits a deadline from when playback starts.
        clocks = {server.speech_pipeline.outputs[0].name: server.playback()}
        lm = server.lm.manifest.name
        opened = Session(server, server.speech_pipeline, {lm: ("tokens", prompt)}, {lm: sampling}, clocks)

        async def stream():
            if fmt == "wav":
                yield wav_header(SAMPLE_RATE)
            async for e in opened:
                if e[0] == "output":
                    yield e[5][1]
                elif e[0] == "failed":
                    raise RuntimeError(e[2])

        return StreamingResponse(stream(), media_type=f"audio/{fmt}")

    async def images(request: Request):
        if server.image_pipeline is None:
            return refuse("server has no image pipeline")
        body = await request.json()
        # Class-conditional DiT: the prompt is an ImageNet class index.
        try:
            label = int(body["prompt"])
        except (KeyError, ValueError):
            return refuse("prompt must be an ImageNet class index")
        n = int(body.get("n", 1))
        seed = body.get("seed")
        results = [None] * n
        # Every picture's session is opened before any is waited for: refused one, the request is refused, and
        # the ones that were opened are dropped with the list.
        opened = [
            Session(
                server, server.image_pipeline, {"dit": ("tokens", [label] if seed is None else [label, int(seed) + i])}
            )
            for i in range(n)
        ]

        async def one(i: int):
            async for e in opened[i]:
                if e[0] == "output":
                    results[i] = base64.b64encode(e[5][1]).decode()
                elif e[0] == "failed":
                    raise RuntimeError(e[2])

        await asyncio.gather(*(one(i) for i in range(n)))
        return JSONResponse({"created": int(time.time()), "data": [{"b64_json": r} for r in results]})

    async def realtime(ws: WebSocket):
        """A call, over a WebSocket, in the shape of the OpenAI Realtime protocol: the client sends
        `session.update` {voice, instructions}, then `input_audio_buffer.append` {audio} (base64 PCM16, 24 kHz,
        mono) as it is heard; the server sends `response.output_audio.delta` {delta} (base64 PCM16) and
        `response.output_audio_transcript.delta` {delta} as the model speaks.  Full duplex: both flow at once.
        `input_audio_buffer.commit` ends the call; so does hanging up."""
        if server.duplex_pipeline is None:
            await ws.close(code=1008, reason="server has no full-duplex model")
            return
        await ws.accept()
        duplex, period = server.duplex, server.frame / server.sample_rate
        lm, source = _lm(server.duplex_pipeline), server.duplex_pipeline.inputs[0].name
        # What the line can be asked for, before it is asked: the model's own account of itself.
        await ws.send_text(
            json.dumps(
                {
                    "type": "session.created",
                    "session": {
                        "object": "realtime.session",
                        "model": server.model,
                        "voices": server.voices,
                        "capabilities": duplex.capabilities,
                    },
                }
            )
        )
        call: Session | None = None  # the call, from when it says who is being called until it hangs up
        listener: asyncio.Task | None = None  # reads the call out to its client (`duplex_out`)

        def microphone() -> Mic:
            return Mic(2 * server.frame, lambda event: ws.send_text(json.dumps(event)), period)

        mic = microphone()  # a call's own: a line that makes another call has another
        since = time.monotonic()  # when the line last began something: it opened, a call began on it, or hung up

        def hang_up() -> None:
            """The call gives no more: what it gave and no beat has taken goes in, and its microphone closes.
            The call is then its listener's, which hears the model out and lets go of it."""
            nonlocal call, since
            server.mics.pop(call.id, None)
            rest = [(("bytes", pcm), 1) for pcm in mic.rest()]
            if rest:
                server.engine.append_all([(call.id, source, rest)])
            server.engine.close(call.id, source)
            call, since = None, time.monotonic()

        async def watch() -> None:
            """What a line may not do for ever: say nothing, and go on.  It sleeps until the sooner of the two
            could be so and looks then, so a frame that comes costs it nothing."""
            while True:
                now = time.monotonic()
                quiet = max(since, mic.last[1]) + (server.idle_timeout or math.inf) - now
                left = call.began + (server.max_session_seconds or math.inf) - now if call is not None else math.inf
                if quiet <= 0:
                    if call is not None:
                        call.close("idle")
                    return await _say(ws, _error("idle"), close=1008)
                if left <= 0:
                    # Told, the call is hung up on as it would hang up itself: the model is heard out first.
                    heard_out = listener
                    await _say(ws, _error("session_expired"))
                    hang_up()
                    await asyncio.wait([heard_out], timeout=front.GRACE)
                    return await _say(ws, close=1000)
                await asyncio.sleep(min(quiet, left, 3600.0))

        watching = asyncio.ensure_future(watch())
        try:
            while ws.application_state == WebSocketState.CONNECTED:  # until the server hangs up, or the client does
                text = await ws.receive_text()
                try:
                    msg = json.loads(text)
                    kind = msg["type"]
                except (ValueError, TypeError, KeyError):
                    await _say(ws, _error("invalid_event", "a message is a JSON object with a type"))
                    continue
                if call is not None and not call.open:
                    call = None  # the server let go of it (it failed): the line is free for another
                if kind == "session.update" and call is None:
                    said = msg.get("session", {})
                    voice = said.get("voice") or (server.voices[0] if server.voices else "NATF2")
                    prompt, cond = duplex.prompt(voice, said.get("instructions", ""))
                    temperature = float(said.get("temperature", duplex.sampling["temperature"]))
                    sampling = {**duplex.sampling, "temperature": temperature}
                    if server.max_session_seconds:
                        # A call that may last only so long says only so many frames, and the door owes it only
                        # their memory, not a whole window's: a server of short calls holds more of them.
                        sampling["max_new"] = math.ceil(server.max_session_seconds / period)
                    try:
                        # What it may leave unread: `LAG_S` of frames, on each of the streams it reads.
                        call = Session(
                            server,
                            server.duplex_pipeline,
                            {lm: ("tokens", prompt)},
                            {lm: sampling},
                            conds={lm: cond},
                            lag=round(LAG_S / period) * len(server.duplex_pipeline.outputs),
                        )
                    except Refused as refused:
                        # One call more than the server keeps on time is refused here, alone: the calls that
                        # are open do not hear of it.  1013, try again later: here, or at another server.
                        await _say(ws, _error(refused.args[0]), close=1013)
                        return
                    call.line, since, mic = ws, call.began, microphone()
                    if not await server.picked_up(call):
                        # Let in, and no time found to read its prompt: it is refused after all, as late as
                        # a line may ring, and the calls that are talking were not made late for it.
                        call.close("late")
                        call = None
                        await _say(ws, _error("late"), close=1013)
                        return
                    listener = asyncio.ensure_future(duplex_out(ws, call, duplex))
                    watching.cancel()  # a call has begun, and may have an end sooner than the line's silence
                    watching = asyncio.ensure_future(watch())
                    await ws.send_text(
                        json.dumps({"type": "session.updated", "session": {"id": str(call.id), "voice": voice}})
                    )
                elif kind == "input_audio_buffer.append" and call is not None:
                    try:
                        mic.push(base64.b64decode(msg["audio"]))
                    except (KeyError, TypeError, ValueError):
                        await _say(
                            ws, _error("invalid_event", "input_audio_buffer.append carries audio: PCM16 in base64")
                        )
                        continue
                    if call.id not in server.mics:  # the beat takes it from here
                        server.mics[call.id] = mic
                        if server.beating is None:
                            server.beating = asyncio.ensure_future(server.beat())
                elif kind == "input_audio_buffer.commit" and call is not None:
                    hang_up()
                elif kind in ("input_audio_buffer.append", "input_audio_buffer.commit"):
                    pass  # audio to no call: what a client was still sending as its call ended
                # Whatever else is asked is not done, and is said not to be: a client that was told nothing
                # would take silence for consent.  The call goes on.
                elif kind == "session.update":
                    await _say(
                        ws,
                        _error(
                            "not_supported",
                            "a call's session is what it began with: its voice, its instructions "
                            "and its temperature are not changed while it is open",
                        ),
                    )
                elif kind == "response.cancel":
                    await _say(
                        ws,
                        _error(
                            "not_supported",
                            "the model yields on its own when it is spoken over: there is no response to cancel",
                        ),
                    )
                else:
                    await _say(ws, _error("not_supported", f"{kind} is not an event this model takes"))
        except WebSocketDisconnect:
            pass
        finally:
            watching.cancel()
            if call is not None:
                server.mics.pop(call.id, None)
                call.close()

    async def journal(request: Request):
        """What the engine did since this was last asked (cesium/bench/explain.py: summary), and a fresh page.  Only
        on a server started with CESIUM_JOURNAL set: the journal keeps what every batch made."""
        from .bench.explain import summary

        core = server.engine.core
        with server.engine.lock:
            out = summary(core) if core.recording else None
            core.start()
        import torch

        if out is not None:
            # What each thread of this process spent on a CPU since last asked, as the kernel counts it: the
            # event loop's share and the steppers' are one interpreter's, and this is how much each took of it.
            from pathlib import Path

            tick, now = os.sysconf("SC_CLK_TCK"), {}
            for t in threading.enumerate():
                try:
                    f = Path(f"/proc/self/task/{t.native_id}/stat").read_text().rsplit(")", 1)[1].split()
                    now[t.name] = now.get(t.name, 0.0) + (int(f[11]) + int(f[12])) / tick
                except (OSError, IndexError, ValueError):
                    pass
            out["cpu_seconds"] = {
                n: round(v - server.cpu.get(n, 0.0), 2) for n, v in now.items() if v - server.cpu.get(n, 0.0) >= 0.05
            }
            server.cpu = now
        if out is not None and torch.cuda.is_available():
            stats = torch.cuda.memory_stats()
            now = {k: stats.get(k, 0) for k in ("num_device_alloc", "num_alloc_retries", "num_ooms")}
            out["allocator"] = {k: v - server.allocator.get(k, 0) for k, v in now.items()}  # since last asked
            server.allocator = now
        return JSONResponse(out)

    app = front.app(
        server.engine,
        [
            *([Route("/journal", journal)] if os.environ.get("CESIUM_JOURNAL") else []),
            Route("/v1/models", models),
            Route("/v1/chat/completions", chat, methods=["POST"]),
            Route("/v1/completions", completions, methods=["POST"]),
            Route("/v1/audio/speech", speech, methods=["POST"]),
            Route("/v1/images/generations", images, methods=["POST"]),
            WebSocketRoute("/v1/realtime", realtime),
        ],
        api_key,
    )
    app.state.closing = server.closing
    return app


class Mic:
    """A call's microphone as the server hears it: PCM16 as it comes in, a frame as each beat takes one.

    Where a call's frames begin is the server's to say.  On the call's first beat what has come is short of a
    frame, and the frame is made up with silence before it: from then on a frame's worth has come by every
    beat, and the call is in step having waited for nothing.

    Packets do not keep time, so being in step is kept up, a beat at a time, by what the call has in hand
    beyond a frame: its `margin`.  A beat that finds the call a little short does not go without it: the frame
    is made up with silence, and what comes late is in hand from then on, so the margin grows by what the
    network was late by and no more.  A call is also told how long its frames wait for the beat (`advice`): a
    client that starts them that much later has them come just before it, whatever its path, and one that
    sends a whole frame at a time, which the server cannot cut, is in step that way and no other.  What a call holds beyond its margin (a burst, a beat it missed) is let go.
    A call on a steady path holds next to nothing and one on a bad path pays for its own path; neither waits
    for the other.  A client that sends a whole frame at a time has nothing to trim and waits out its phase.

    A beat that goes without the call is a miss, and a call that has missed twice is kept a frame in hand.  The
    beat a call gives nothing to while it starts its frames later, as it was just told to after one late
    message, is not one."""

    #: How fresh a call's last message may be at its first beat and still be counted on: a message that came
    #: this close to the beat will, another time, come after it.
    JITTER = 0.005
    #: Beats between looks at what a call holds and has not needed: five seconds.
    WINDOW = 64

    def __init__(self, frame: int, say=None, period: float = 0.08):
        self.frame = frame  # bytes
        self.period = period  # seconds a frame, and a beat
        self.guard = self.JITTER  # how long before a beat the call's frame is to be whole: its path's jitter, as met
        self.missed: float | None = None  # the beat that went without the call, until its frame comes
        self.misses = 0
        self.owed = 0.0  # advice that will not wait for eight beats to agree
        self.once = (
            False  # the beat it missed was one late message and not its path grown longer: the next came in time
        )
        self.turning = 0.0  # until when a beat the call gives nothing to is its turning as it was told, not a miss
        self.say = say  # tells the client something, once it is known
        self.clock: Clock | None = None  # the call's, from its first beat: where its frames are due (`Server.beat`)
        self.pcm = bytearray()
        self.last = (0, 0.0)  # the last message: its bytes and when it came
        self.heard = 0  # frames taken
        self.margin = 0  # bytes beyond a frame the call is to have in hand at a beat
        self.spare: int | None = None  # the least it had in hand beyond a frame, at the beats since the last look
        self.beats = 0
        self.silence = 0  # bytes of silence put into its audio, less the audio let go: where its frames are
        self.whole: float | None = None  # when the frame the next beat takes became whole
        self.early: float | None = None  # the least a frame was whole before its beat, over the beats `told` counts
        self.told = 0

    def push(self, pcm: bytes) -> None:
        before = len(self.pcm)
        self.pcm += pcm
        self.last = (len(pcm), time.monotonic())
        if before < self.frame <= len(self.pcm):
            self.whole = self.last[1]
            if self.missed is not None:
                # The frame a beat went without, and how long after that beat it came: the call's path is that
                # much worse than was allowed for.  A call that listens starts its frames later by what brings
                # the next one that far before a beat; a call that has missed twice is not listening, and is
                # kept a frame in hand from here, which costs it a frame time and not a beat now and again.
                late, self.missed = self.last[1] - self.missed, None
                self.guard = min(self.period / 2, max(self.guard, late + self.JITTER))
                self.owed = max(0.0, self.period - late - self.guard)
                if self.misses > 1:
                    self.margin = self.frame

    def advice(self) -> float:
        """Seconds the call's frames come before they are taken that they need not: what a client that listens
        starts its frames later by, once, to be heard that much sooner.  0 while there is nothing to say: eight
        beats have to agree, and what is left after is the jitter it rode out."""
        if self.owed:
            spare, self.owed, self.early, self.told = self.owed, 0.0, None, -8
            if self.once:
                # The advice is sized for a path grown longer, whose next frame is as late as the one that
                # missed: held back, it comes before the beat after.  This call's next frame was in time, so
                # held back it comes after that beat, and one beat finds nothing of it.  That beat is this
                # advice's doing.  Counted as the call's second miss it cost a call that listened a frame in
                # hand for the rest of its life, for one late message.
                self.once, self.turning = False, time.monotonic() + 8 * self.period
            return spare
        if self.told < 8 or self.early is None or self.early - self.guard < 0.008:
            return 0.0
        spare, self.early, self.told = self.early - self.guard, None, -8  # and time for the client to act on it
        return spare

    def take(self) -> tuple[bytes | None, int]:
        """This beat's frame, and by how many bytes the call's frames moved against its audio in making it
        (silence put in, less audio let go); or None, when not half a frame has come: the beat goes without it."""
        moved = 0
        if not self.heard:
            if not self.pcm:
                return None, 0
            size, came = self.last
            self.margin = min(len(self.pcm), size, self.frame // 2) & ~1 if time.monotonic() - came < self.JITTER else 0
            n = min(self.frame, len(self.pcm) - self.margin)
            moved = self.frame - n
            pcm = bytes(moved) + bytes(self.pcm[:n])
        else:
            over = len(self.pcm) - self.frame  # in hand beyond a frame
            if over < -(self.frame // 2):
                if time.monotonic() < self.turning:
                    self.turning = 0.0  # the one beat its turning costs
                elif self.missed is None:
                    self.missed, self.misses = time.monotonic(), self.misses + 1
                return None, 0
            while over - self.margin >= self.frame:  # a whole frame it has no use for: a beat it missed
                del self.pcm[: self.frame]
                moved, over = moved - self.frame, over - self.frame
                self.once = True  # and the frame after it is here already
            self.spare, self.beats = over if self.spare is None else min(self.spare, over), self.beats + 1
            if self.beats >= self.WINDOW:
                drop = max(0, self.spare - self.margin) & ~1  # held at every beat of the window, and never needed
                del self.pcm[:drop]
                moved, over, self.spare, self.beats = moved - drop, over - drop, None, 0
            if over < 0:  # short: made up with silence, and what was late is the call's margin from here
                moved, self.margin, self.spare, self.beats = moved - over, min(self.frame, self.margin - over), None, 0
            n = min(self.frame, len(self.pcm))
            pcm = bytes(self.pcm[:n]) + bytes(self.frame - n)
        del self.pcm[:n]
        self.heard += 1
        self.silence += moved
        if self.whole is not None and not moved:
            self.early = min(self.early if self.early is not None else 1.0, time.monotonic() - self.whole)
            self.told += 1
        else:
            self.early, self.told = None, min(self.told, 0)  # a beat that moved the call says nothing of its phase
        self.whole = self.whole if len(self.pcm) >= self.frame else None
        return pcm, moved

    def rest(self) -> list[bytes]:
        """The whole frames left, when the call is over."""
        frames = [bytes(self.pcm[i : i + self.frame]) for i in range(0, len(self.pcm) - self.frame + 1, self.frame)]
        self.pcm.clear()
        return frames


async def duplex_out(ws: WebSocket, call: Session, duplex) -> None:
    """What the model says on a call, to the client as it comes: its audio, and its words."""
    text, audio = call.pipeline.outputs[0].name, _audio(call.pipeline)
    try:
        async for e in call:
            if e[0] == "output":
                if e[2] == audio:
                    await ws.send_text(
                        json.dumps({"type": "response.output_audio.delta", "delta": base64.b64encode(e[5][1]).decode()})
                    )
                elif e[2] == text:
                    t = e[5][1][0]
                    if t not in duplex.wordless:
                        await ws.send_text(
                            json.dumps({"type": "response.output_audio_transcript.delta", "delta": duplex.piece(t)})
                        )
            elif e[0] == "failed":
                await ws.send_text(json.dumps(_error("failed", e[2])))
                await ws.send_text(json.dumps({"type": "response.done"}))
            elif e[0] == "finished":
                await ws.send_text(json.dumps({"type": "response.done"}))
            # Closed by the server, which has said why to whoever is there to hear it.
    except Exception:  # noqa: BLE001  (the client went away)
        pass
    finally:
        call.close()
