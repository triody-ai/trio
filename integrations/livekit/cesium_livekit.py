"""cesium as a LiveKit realtime model: a full-duplex call on a cesium server, from a LiveKit agent.

    from cesium_livekit import RealtimeModel

    session = AgentSession(llm=RealtimeModel(base_url="http://localhost:8000", voice="NATF2"))

It is a client like any other.  Nothing here imports cesium, and nothing of it is in the wheel: it reaches a
server through `/v1/realtime` and nothing else, as a stranger would.  The room's audio (WebRTC, Opus, 48 kHz)
is LiveKit's; what crosses to the server is what the server speaks, PCM16 at 24 kHz in frames of 80 ms, and
the resampling between the two is done here.

A full-duplex model has no turns: it listens and speaks at once, and yields on its own when spoken over.  So
there is nothing here to interrupt, cancel or truncate, and the model's speech is one generation a call, open
from its first frame to its last.  What the model can be asked for is what the server says it can when the
line opens (`session.created`), and the session reports that and nothing more.

It needs `livekit-agents` (which brings `aiohttp`).
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time
from dataclasses import dataclass, field, fields
from typing import Literal

import aiohttp
import numpy as np
from livekit import rtc
from livekit.agents import APIConnectionError, llm, utils
from livekit.agents.types import NOT_GIVEN, NotGivenOr

logger = logging.getLogger("cesium_livekit")

SAMPLE_RATE = 24000  # what a cesium server hears and speaks at, unless its line says otherwise
FRAME = 1920  # samples in a frame of a call, unless its line says otherwise: 80 ms
#: A picture of the room's camera as it goes up: no larger than a model that sees looks at.
LOOK = utils.images.EncodeOptions(
    format="JPEG", resize_options=utils.images.ResizeOptions(width=600, height=600, strategy="scale_aspect_fit")
)
RETRY_S = (1.0, 30.0)  # the wait before calling again, doubling from the first to the second

#: What a full-duplex model is before its server has said: it speaks, and may be spoken over.
DUPLEX = llm.RealtimeCapabilities(
    message_truncation=False,
    turn_detection=False,
    user_transcription=False,
    auto_tool_reply_generation=False,
    audio_output=True,
    manual_function_calls=False,
    supports_overlapping_speech=True,
)


@dataclass
class _Options:
    url: str  # ws(s)://host:port/v1/realtime
    api_key: str | None
    voice: str | None
    instructions: str
    temperature: float | None


@dataclass
class _Generation:
    """What the model says on a call: one message, its words and its audio as they come."""

    id: str
    messages: utils.aio.Chan[llm.MessageGeneration] = field(default_factory=utils.aio.Chan)
    functions: utils.aio.Chan[llm.FunctionCall] = field(default_factory=utils.aio.Chan)
    text: utils.aio.Chan[str] = field(default_factory=utils.aio.Chan)
    audio: utils.aio.Chan[rtc.AudioFrame] = field(default_factory=utils.aio.Chan)
    said: str = ""

    def close(self) -> None:
        for ch in (self.text, self.audio, self.functions, self.messages):
            ch.close()


class Refused(APIConnectionError):
    """The server did not take the call, or let go of it, and said why: `code` is the word it gave."""

    def __init__(self, error: dict):
        super().__init__(f"{error.get('code')}: {error.get('message')}", retryable=bool(error.get("retryable")))
        self.code = error.get("code")


class RealtimeModel(llm.RealtimeModel):
    """A full-duplex model on a cesium server (`cesium serve nvidia/personaplex-7b-v1`)."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        voice: str | None = None,
        instructions: str = "",
        temperature: float | None = None,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """`base_url`: the server, or a balancer before several ($CESIUM_API_BASE, or http://localhost:8000).
        `api_key`: the server's, if it asks for one ($CESIUM_API_KEY).  `voice`: one of the server's
        (`GET /v1/models` lists them; its first unless said).  `instructions`: who the model is.  An agent's
        own instructions take their place when a session starts."""
        super().__init__(capabilities=DUPLEX)
        base = (base_url or os.environ.get("CESIUM_API_BASE") or "http://localhost:8000").rstrip("/")
        if not base.startswith(("http://", "https://", "ws://", "wss://")):
            raise ValueError(f"base_url is a URL, like http://localhost:8000; got {base!r}")
        scheme, address = base.split("://", 1)
        self._opts = _Options(
            f"{'wss' if scheme in ('https', 'wss') else 'ws'}://{address}/v1/realtime",
            api_key or os.environ.get("CESIUM_API_KEY"),
            voice,
            instructions,
            temperature,
        )
        self._http_session, self._owned = http_session, False

    @property
    def model(self) -> str:
        return "cesium-realtime"

    @property
    def provider(self) -> str:
        return "cesium"

    def _http(self) -> aiohttp.ClientSession:
        if self._http_session is None:
            self._http_session, self._owned = aiohttp.ClientSession(), True
        return self._http_session

    def session(self, *, turn_detection_disabled: bool = False) -> RealtimeSession:
        return RealtimeSession(self)  # a full-duplex model detects no turns: there is nothing to disable

    async def aclose(self) -> None:
        if self._owned and self._http_session is not None:
            await self._http_session.close()


class RealtimeSession(llm.RealtimeSession):
    """A call on a cesium server: the room's audio up, the model's down, both at once.

    The call is made when there is something to say on it, the first audio, so that it begins with the agent's
    instructions and not with the model's default and then again.  A server that refuses the call or lets go
    of it says whether another try is worth it: where it is (the server was full, or is leaving), the call is
    made again, at the same address, which may be another server's by then.
    """

    def __init__(self, realtime_model: RealtimeModel) -> None:
        super().__init__(realtime_model)
        self._opts = _Options(**vars(realtime_model._opts))
        self._capabilities = realtime_model.capabilities
        self._chat_ctx, self._tools = llm.ChatContext.empty(), llm.ToolContext.empty()
        #: What the server hears at, the samples of it a frame is, and what it speaks at: the line says them
        #: when it opens (`session.created`), and until it has they are what PersonaPlex's are.
        self._heard_rate, self._frame, self._said_rate = SAMPLE_RATE, FRAME, SAMPLE_RATE
        #: Times a second the model looks at what it is shown, 0 if it does not see; when it was last shown
        #: something; and whether it stops speaking when asked.  The line says the first and the last.
        self._looks, self._shown, self._stops = 0.0, 0.0, False
        self._resampler: rtc.AudioResampler | None = None
        self._frames = utils.audio.AudioByteStream(SAMPLE_RATE, 1, samples_per_channel=FRAME)
        self._up: asyncio.Queue[str] = asyncio.Queue()  # what goes to the server
        self._skip = 0  # bytes of audio to let go of, once, to be on the server's beat (`frame_early_ms`)
        self._generation: _Generation | None = None
        self._restart = asyncio.Event()  # the call is to be made again: its instructions changed
        self._closed = False
        self._task: asyncio.Task | None = None

    # ----- what the session is -----

    @property
    def capabilities(self) -> llm.RealtimeCapabilities:
        """What the server said the model can do when the line opened; until then, what a full-duplex model can."""
        return self._capabilities

    @property
    def chat_ctx(self) -> llm.ChatContext:
        return self._chat_ctx.copy()

    @property
    def tools(self) -> llm.ToolContext:
        return self._tools

    # ----- audio up -----

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        if self._closed:
            return
        if self._task is None:  # the first audio: the call is made
            self._task = asyncio.create_task(self._call(), name="cesium_livekit.call")
        if self._resampler is None and (frame.sample_rate, frame.num_channels) != (self._heard_rate, 1):
            self._resampler = rtc.AudioResampler(
                input_rate=frame.sample_rate, output_rate=self._heard_rate, num_channels=frame.num_channels
            )
        for heard in self._resampler.push(frame) if self._resampler else [frame]:
            pcm = _mono(heard)
            drop = min(self._skip, len(pcm)) & ~1
            self._skip -= drop
            for whole in self._frames.push(pcm[drop:]):
                self._up.put_nowait(
                    json.dumps(
                        {"type": "input_audio_buffer.append", "audio": base64.b64encode(bytes(whole.data)).decode()}
                    )
                )

    def push_video(self, frame: rtc.VideoFrame) -> None:
        """The room's camera, to a model that sees.  It looks at the last picture it was shown, so many times a
        second: it is shown one twice as often, and the frames between are let go of here."""
        now = time.monotonic()
        if self._closed or not self._looks or now - self._shown < 0.5 / self._looks:
            return
        self._shown = now
        image = base64.b64encode(utils.images.encode(frame, LOOK)).decode()
        self._up.put_nowait(json.dumps({"type": "input_image_buffer.append", "image": image}))

    def commit_audio(self) -> None:
        pass  # a microphone that stays open has nothing to commit: on this server, commit hangs up

    def clear_audio(self) -> None:
        pass

    # ----- what a full-duplex model is not asked -----

    def generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> asyncio.Future[llm.GenerationCreatedEvent]:
        raise llm.RealtimeError("a full-duplex model speaks when it will: it cannot be asked for a reply")

    def interrupt(self) -> None:
        """The model yields on its own when it is spoken over; one that also stops when asked is asked."""
        if self._stops and not self._closed:
            self._up.put_nowait(json.dumps({"type": "response.cancel"}))

    def truncate(
        self,
        *,
        message_id: str,
        modalities: list[Literal["text", "audio"]],
        audio_end_ms: int,
        audio_transcript: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        pass

    async def update_instructions(self, instructions: str) -> None:
        """Who the model is is said once, when a call begins: a call under way is made again with the new."""
        if instructions != self._opts.instructions:
            self._opts.instructions = instructions
            if self._task is not None:
                self._restart.set()

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        self._chat_ctx = chat_ctx.copy()  # kept for the agent; the model is not told

    async def update_tools(self, tools: list[llm.Tool]) -> None:
        pass  # the model calls none

    def update_options(self, *, tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN) -> None:
        pass

    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            if self._task is not None:  # the line drops, and the server ends the call
                await utils.aio.cancel_and_wait(self._task)
            self._end_generation()

    # ----- the call -----

    @utils.log_exceptions(logger=logger)
    async def _call(self) -> None:
        """Make the call, and again for as long as that is worth it."""
        wait = RETRY_S[0]
        while not self._closed:
            self._restart.clear()
            try:
                began = time.perf_counter()
                await self._line(began)
                wait = RETRY_S[0]
                if self._closed or not self._restart.is_set():
                    return  # hung up, or the model ended the call
                self.emit("session_reconnected", llm.RealtimeSessionReconnectedEvent())
            except Exception as e:  # noqa: BLE001  (said to the agent, which decides)
                error = (
                    e
                    if isinstance(e, APIConnectionError)
                    else APIConnectionError(f"the call to {self._opts.url} failed: {e}")
                )
                again = isinstance(e, (aiohttp.ClientError, asyncio.TimeoutError)) or getattr(e, "retryable", False)
                self.emit(
                    "error",
                    llm.RealtimeModelError(
                        timestamp=time.time(), label=self._realtime_model.label, error=error, recoverable=again
                    ),
                )
                if not again or self._closed:
                    return
                await asyncio.sleep(wait)
                wait = min(2 * wait, RETRY_S[1])
            finally:
                self._end_generation()

    async def _line(self, began: float) -> None:
        """One call, from the line's opening to its end: what the server says first, who is called, and then
        both ways at once until one side is done."""
        headers = {"Authorization": f"Bearer {self._opts.api_key}"} if self._opts.api_key else None
        async with self._realtime_model._http().ws_connect(self._opts.url, headers=headers) as ws:
            created = await self._expect(ws, "session.created")
            hears, speaks = created["session"].get("input_audio", {}), created["session"].get("output_audio", {})
            rates = hears.get("rate", SAMPLE_RATE), hears.get("frame", FRAME), speaks.get("rate", SAMPLE_RATE)
            if rates != (self._heard_rate, self._frame, self._said_rate):
                # Another model's rates than the ones taken for granted: what was resampled before the line
                # opened is at the wrong one, and is no part of a call that had not begun.
                self._heard_rate, self._frame, self._said_rate = rates
                self._resampler = None
                self._frames = utils.audio.AudioByteStream(rates[0], 1, samples_per_channel=rates[1])
                while not self._up.empty():
                    self._up.get_nowait()
            self._looks = float((created["session"].get("video") or {}).get("rate", 0.0))
            self._stops = bool(created["session"].get("cancel", False))
            said = created["session"].get("capabilities", {})
            self._capabilities = llm.RealtimeCapabilities(
                **{f.name: bool(said.get(f.name, False)) for f in fields(llm.RealtimeCapabilities)}
            )
            session = {"instructions": self._opts.instructions}
            if self._opts.voice is not None:
                session["voice"] = self._opts.voice
            if self._opts.temperature is not None:
                session["temperature"] = self._opts.temperature
            await ws.send_str(json.dumps({"type": "session.update", "session": session}))
            await self._expect(ws, "session.updated")
            self._report_connection_acquired(time.perf_counter() - began)
            up = asyncio.create_task(self._send(ws))
            down = asyncio.create_task(self._receive(ws))
            restart = asyncio.create_task(self._restart.wait())
            try:
                done, _ = await asyncio.wait([up, down, restart], return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                await utils.aio.cancel_and_wait(up, down, restart)

    @staticmethod
    async def _expect(ws: aiohttp.ClientWebSocketResponse, kind: str) -> dict:
        """The next event of `kind`; an error in its place is the server's refusal."""
        while True:
            message = await ws.receive()
            if message.type != aiohttp.WSMsgType.TEXT:
                raise APIConnectionError(f"the server closed the line before {kind} ({ws.close_code})")
            event = json.loads(message.data)
            if event["type"] == "error":
                raise Refused(event["error"])
            if event["type"] == kind:
                return event

    async def _send(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        while True:
            await ws.send_str(await self._up.get())

    async def _receive(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        async for message in ws:
            if message.type != aiohttp.WSMsgType.TEXT:
                continue
            event = json.loads(message.data)
            kind = event["type"]
            if kind == "response.output_audio.delta":
                pcm = base64.b64decode(event["delta"])
                self._speaking().audio.send_nowait(
                    rtc.AudioFrame(
                        data=pcm, sample_rate=self._said_rate, num_channels=1, samples_per_channel=len(pcm) // 2
                    )
                )
            elif kind == "response.output_audio_transcript.delta":
                generation = self._speaking()
                generation.said += event["delta"]
                generation.text.send_nowait(event["delta"])
            elif kind == "session.updated":
                told = event["session"]
                if "frame_early_ms" in told:
                    # The call's frames wait this long for the server's beat and need not: started that much
                    # later, once, they are heard that much sooner.
                    self._skip += int(told["frame_early_ms"] * self._heard_rate / 1e3) * 2
                if "closing_ms" in told:
                    logger.warning("the server is leaving: the call is cut off in %.0f s", told["closing_ms"] / 1e3)
            elif kind == "error":
                if event["error"].get("code") == "not_supported":
                    logger.warning("the server does not do that: %s", event["error"].get("message"))
                else:
                    raise Refused(event["error"])
            elif kind == "response.done":
                return
        if ws.close_code not in (1000, None):
            raise APIConnectionError(
                f"the server closed the line ({ws.close_code})", retryable=ws.close_code in (1001, 1013)
            )

    # ----- what the model says -----

    def _speaking(self) -> _Generation:
        """The call's generation, begun at the first of what the model says."""
        if self._generation is None:
            generation = self._generation = _Generation(utils.shortuuid("cesium-"))
            modalities: asyncio.Future[list[Literal["text", "audio"]]] = asyncio.Future()
            modalities.set_result(["audio", "text"])
            generation.messages.send_nowait(
                llm.MessageGeneration(
                    message_id=generation.id,
                    text_stream=generation.text,
                    audio_stream=generation.audio,
                    modalities=modalities,
                )
            )
            self.emit(
                "generation_created",
                llm.GenerationCreatedEvent(
                    message_stream=generation.messages,
                    function_stream=generation.functions,
                    user_initiated=False,
                    response_id=generation.id,
                ),
            )
        return self._generation

    def _end_generation(self) -> None:
        generation, self._generation = self._generation, None
        if generation is not None:
            generation.close()
            if generation.said:
                self._chat_ctx.add_message(role="assistant", content=generation.said, id=generation.id)


def _mono(frame: rtc.AudioFrame) -> bytes:
    """A frame's PCM16 as one channel: the first, of a frame that has several."""
    data = bytes(frame.data)
    return data if frame.num_channels == 1 else np.frombuffer(data, dtype=np.int16)[:: frame.num_channels].tobytes()
