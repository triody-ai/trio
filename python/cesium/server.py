"""A server: a model loaded, its engine on a thread of its own, and the sessions it holds.

`Server` is what `cesium serve` loads and runs: the steppers of the checkpoint's pipeline on one engine, the
calls' one clock (`beat`) and the lines that ring (`picked_up`).  `Session` is a session as the server holds it:
opened at the door, read as its events come, let go of with its reader.  What a client is given of them is not
here: the OpenAI-compatible API is `api.py` and a call over /v1/realtime is `calls.py`.  Both stand on this
module, and it imports neither.
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import os
import sys
import threading
import time
import weakref
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import replace
from typing import TYPE_CHECKING

from starlette.websockets import WebSocket

from . import catalog, front
from . import pipeline as pipelines
from .engine import Clock, Engine, chunk_for
from .models import decoder
from .tokenizer import Tokenizer

if TYPE_CHECKING:
    from .calls import Mic

#: When a spoken answer's playback is taken to start, after its session; every sample is due
#: then plus its place in the speech, and the deadline is inherited up the graph.  The scheduler
#: then serves first the stream about to run dry, and a new session's first words.
PLAYBACK_S = 0.3


#: A line a session, when the server lets go of it (`Session.close`): JSON, for whoever looks one up afterwards.
#: `late` is what its reader got after its time, so it counts the server's own delay with the engine's:
#: /metrics counts the engine's alone, and the two apart are the server's.  `cesium serve` writes them to
#: stderr; nothing does unless told.
sessions = logging.getLogger("cesium.sessions")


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
        from .api import _request  # the API stands on this module: here, not at the top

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
                on_event=lambda e, done=done: e[0] != "output" and done.set(),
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


class TooLong(ValueError):
    pass


def _lm(pipeline_: pipelines.Pipeline) -> str:
    """The language model's node: the writer of the pipeline's first output, its text."""
    return pipeline_.writer(pipeline_.outputs[0]).name


def _audio(pipeline_: pipelines.Pipeline) -> str:
    """What is heard of a pipeline that speaks: its last output, after its text."""
    return pipeline_.outputs[-1].name


@contextmanager
def serving(a) -> Iterator[tuple]:
    """A model as `cesium serve` serves it, from its arguments, loaded and warm: (the app, its engine)."""
    from .api import create_app  # the API stands on this module: here, not at the top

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
