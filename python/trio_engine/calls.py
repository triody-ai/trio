"""Full-duplex calls, in the shape of the OpenAI Realtime protocol.

A call comes over one of two wires: a WebSocket (/v1/realtime, `realtime` here), the wire of a client beside the
server, or WebRTC (/v1/realtime/calls, `rtc.py`), the wire of a browser across the internet.  Either way it is a
`Line`: who is let in, what a call is told, and how it ends, whatever carries it.  `Mic` is a call's microphone
as the server hears it, a frame as each beat takes one (the beat is `Server.beat`), and `duplex_out` is what the
model says on a call, to the client as it comes.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from functools import partial
from typing import Protocol, runtime_checkable

from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState

from . import front
from .engine import Clock, Refused
from .server import SHOWN_S, Server, Session, _audio, _error, _lm, _say

#: Seconds of what the model said that a call may leave unread before it is taken to have stopped listening.
LAG_S = 2.0


@runtime_checkable
class Duplex(Protocol):
    """What a line asks of the model on it, and all it asks: a model that takes calls says these, by these
    names (`Served.duplex`).  It imports nothing of this module to do so."""

    #: A frame of its voice leaves for every frame of microphone, on the microphone's clock; or it takes
    #: turns, speaks when it has something to say, and can be asked to stop (`response.cancel`).
    paced: bool
    #: A call may show it what a camera shows (`Sees`).
    sees: bool
    #: A call may say who it is (`instructions`); or it is who its checkpoint is, and refuses a role.
    instructions: bool
    #: What a call may ask of it, in the words voice-agent frameworks ask in (LiveKit's RealtimeCapabilities).
    capabilities: dict
    #: The tokens of its text that are no word: a transcript leaves them out.
    wordless: frozenset

    def open(self, voice: str, instructions: str = "") -> tuple[dict, dict, dict]:
        """A call in `voice`, the model told it is `instructions`: the prompts, the sampling and the conds it
        is opened with, each by the stepper it is for.  A ValueError says what is wrong with the asking."""

    def words(self) -> Callable[[int], str | None]:
        """A call's reader of its text: given each token it says, the words that token completes, if any."""


@runtime_checkable
class Delegates(Protocol):
    """What a line asks besides of a model that hands tasks off as it speaks, and is told their results."""

    #: What it may ask a call to do, as a Realtime session says its tools: the function a task is a call of.
    tools: list

    def tasks(self) -> Callable[[list[int]], tuple[list[int], list[str]]]:
        """A call's reader of what it hands off: given its text's tokens as they come, those the call hears,
        and the tasks completed by them, in words."""

    def told(self, output: str) -> bytes:
        """A task's result, as the model reads it: an element of the call's stream `told`.  A ValueError says
        why it is not told."""

    async def errands(self, call: str) -> Errands | None:
        """What does call `call`'s tasks on the server, when the server was told to (`trio serve --delegate`);
        None when its client does them."""


@runtime_checkable
class Remembers(Protocol):
    """What a line asks besides of a model that keeps what a call heard and saw, and may be asked of it in words.
    A question is answered on a branch of the call: a session of its own, opened on what the question recalls,
    that hears what the call hears until it has answered, while what the call says meanwhile is held back."""

    def asked(self, call: int, opened: tuple[dict, dict, dict], text: str) -> tuple[dict, dict, dict, bytes]:
        """A question of call `call`, opened with `opened` (`Duplex.open`): the prompts, sampling and conds of the
        branch that answers it, and the question as the branch is told it.  A ValueError says why it is not
        asked."""

    def branched(self, branch: int | None, call: int, conds: dict) -> None:
        """The branch `asked` made of `call` with `conds` was opened as session `branch`; or None, it was not,
        and nothing is kept for it."""


class Errands(Protocol):
    """What does a call's tasks beside it on the server: told what the call heard, saw and said and each task
    asked of it, it gives back each result as a client would, as a function call's output."""

    def heard(self, pcm: bytes) -> None: ...

    def shown(self, image: bytes) -> None: ...

    def said(self, words: str) -> None: ...

    def played(self) -> None:
        """All the model said has gone out as sound."""

    def turned(self) -> None:
        """The model's turn is over."""

    def ask(self, call_id: str, task: str) -> None: ...

    def results(self) -> AsyncIterator[tuple]:
        """Each result as it comes: the call id of the task it answers, its output, and, where whoever did the
        task says, whether it did (`ok`) or could not (`error`)."""

    async def close(self) -> None: ...


@runtime_checkable
class Sees(Protocol):
    """What a line asks besides of a model that sees: what a camera sent, made the frame its eye reads."""

    def frame(self, image: bytes) -> bytes:
        """An image as an event carries one (a JPEG, a PNG)."""

    def picture(self, pixels) -> bytes:
        """A frame of a video track, [height, width, 3] of uint8."""


async def realtime(server: Server, ws: WebSocket):
    """A call, over a WebSocket, in the shape of the OpenAI Realtime protocol: the client sends
    `session.update` {voice, instructions}, then `input_audio_buffer.append` {audio} (base64 PCM16, mono, at the
    rate `session.created` names: 24 kHz unless the model hears another) as it is heard; the server sends
    `response.output_audio.delta` {delta} (base64 PCM16) and `response.output_audio_transcript.delta` {delta} as
    the model speaks.  Full duplex: both flow at once.
    `input_audio_buffer.commit` ends the call; so does hanging up."""
    if server.served.duplex_pipeline is None:
        return await front.hang_up(ws.receive, ws.send, "server has no full-duplex model")
    await ws.accept()
    line = Line(server, ws)
    await line.greet()
    try:
        while ws.application_state == WebSocketState.CONNECTED:
            if not await line.read(await ws.receive_text()):
                return
    except WebSocketDisconnect:
        pass
    finally:
        line.close()


#: What a client may ask that is not done, and is said not to be: a client that was told nothing would take
#: silence for consent.  The call goes on.
NOT_DONE = {
    "session.update": "a call's session is what it began with: its voice, its instructions "
    "and its temperature are not changed while it is open",
    # Of a model that says a frame for every frame it hears.  One that takes turns has a turn to cut (`cancel`).
    "response.cancel": "the model yields on its own when it is spoken over: there is no response to cancel",
}


async def _delta(wire, pcm: bytes) -> None:
    """The model's voice as a WebSocket carries it: an event of base64 PCM16."""
    await wire.send_text(json.dumps({"type": "response.output_audio.delta", "delta": base64.b64encode(pcm).decode()}))


class Line:
    """A line: one wire, and the call on it, from when it says who is being called until it hangs up.  A line
    may make one call after another; it may not say nothing for ever, nor go on for ever (`watch`).

    The wire is whatever says a call's events and hangs up on it, `send_text(str)` and `close(code)`: a WebSocket
    is one as it is.  `speak(pcm)` is how the model's voice goes out on it: as events on a WebSocket (the
    default), as an audio track over WebRTC, which holds what it has not played yet and lets go of it when told
    to (`hush`).  The microphone comes in by `heard`, however the wire carried it."""

    def __init__(self, server: Server, wire, speak=None, hush=None):
        self.server, self.served, self.wire = server, server.served, wire
        self.speak = speak or (lambda pcm: _delta(wire, pcm))
        self.hush = hush or (lambda: None)  # drops what `speak` was given and has not played, where it keeps any
        self.duplex = self.served.duplex
        self.period = self.served.frame / (self.served.heard_rate or self.served.sample_rate)
        self.lm, self.source = _lm(self.served.duplex_pipeline), self.served.duplex_pipeline.inputs[0].name
        self.call: Session | None = None
        self.up = False  # the call on it is picked up: the model has read its prompt (`Server.picked_up`)
        self.listener: asyncio.Task | None = None  # reads the call out to its client (`duplex_out`)
        self.mic = self.microphone()  # a call's own: a line that makes another call has another
        # What the model answered of the call, unit by unit, where it answers a unit at a time (`Duplex.units`);
        # and the results of tasks the client gave and the model has not been told, in order, each with the
        # function call it is the output of.
        self.units = None
        self.results: deque[tuple[str, bytes]] = deque()
        #: The task each function call asked, by its call id: a result is told with the task it answers.
        self.handed: dict[str, str] = {}
        #: What does the call's tasks on the server, if anything does (`Delegates.errands`), and what reads
        #: its results into the call.
        self.errands: Errands | None = None
        self.doing: asyncio.Task | None = None
        #: What the call was opened with (`Duplex.open`), and the branch answering a question of it, if one is
        #: (`Remembers`), and what reads the branch out.
        self.opened: tuple[dict, dict, dict] | None = None
        self.branch: Session | None = None
        self.answering: asyncio.Task | None = None
        self.asking = False  # a question is being recalled, and has no branch yet
        self.since = time.monotonic()  # when the line last began something: it opened, a call began on it, or hung up
        self.event: str | None = None  # the `event_id` of the client's event being done, which an error answers
        self.watching = asyncio.ensure_future(self.watch())

    async def greet(self) -> None:
        """What the line can be asked for, before it is asked: the model's own account of itself."""
        server = self.server
        session = {
            "object": "realtime.session",
            "model": server.model,
            "voices": self.served.voices,
            "capabilities": self.served.duplex.capabilities,
            "instructions": self.served.duplex.instructions,
            # PCM16, one channel, both ways: the rate a call's microphone is sent at and the samples of it a
            # beat takes, and the rate of what it hears.
            "input_audio": {
                "rate": self.served.heard_rate or self.served.sample_rate,
                "frame": self.served.frame,
            },
            "output_audio": {"rate": self.served.sample_rate},
            # What a call may be asked beside: to be shown what a camera shows, so many times a second
            # (`input_image_buffer.append`), and to stop speaking (`response.cancel`).
            "video": {"rate": 1 / SHOWN_S} if self.served.duplex.sees else None,
            "cancel": not self.served.duplex.paced,
            # What it may ask a call to do as it speaks (`response.output_item.done`, a function call), whose
            # result the call tells it (`conversation.item.create`, a function call's output).
            "tools": self.duplex.tools if isinstance(self.duplex, Delegates) else [],
        }
        await self.wire.send_text(json.dumps({"type": "session.created", "session": session}))

    def microphone(self) -> Mic:
        say = lambda event: self.wire.send_text(json.dumps(event))  # noqa: E731
        return Mic(2 * self.served.frame, say, self.period, self.server.step)

    async def read(self, text: str) -> bool:
        """One message of the client's, as the wire carried it.  Whether the line goes on (`take`)."""
        self.event = None
        try:
            msg = json.loads(text)
            kind = msg["type"]
        except (ValueError, TypeError, KeyError):
            await self.refuse("invalid_event", "a message is a JSON object with a type")
            return True
        self.event = msg.get("event_id")
        return await self.take(kind, msg)

    async def refuse(self, code: str, why: str, event: str | None = None) -> None:
        """What the client sent is not done, and it is told why while the call goes on: with the `event_id` it gave
        the event (the one being done, unless said), as OpenAI's Realtime API answers one, so that a client knows
        which of its events it was."""
        error = _error(code, why)
        if (event := event or self.event) is not None:
            error["error"]["event_id"] = event
        await _say(self.wire, error)

    async def take(self, kind: str, msg: dict) -> bool:
        """One message of the client's, done.  Whether the line goes on: it does not past a call it could not
        begin."""
        if self.call is not None and not self.call.open:
            self.call, self.up = None, False  # the server let go of it (it failed): the line is free for another
        on_a_call = self.call is not None
        if kind == "session.update" and not on_a_call:
            return await self.begin(msg.get("session", {}))
        if kind == "input_audio_buffer.append" and on_a_call:
            await self.hear(msg)
        elif kind == "input_audio_buffer.commit" and on_a_call:
            self.hang_up()
        elif kind == "input_image_buffer.append" and on_a_call and self.duplex.sees:
            await self.see(msg)
        elif kind == "response.cancel" and on_a_call and not self.duplex.paced:
            await self.cancel()
        elif kind == "conversation.item.create" and on_a_call and (text := _question(msg)) is not None:
            if isinstance(self.duplex, Remembers):
                await self.ask(text)
            else:
                await self.refuse("not_supported", "this model is asked nothing in words: it hears its call")
        elif kind == "conversation.item.create" and on_a_call and isinstance(self.duplex, Delegates):
            await self.tell(msg)
        elif kind in ("input_audio_buffer.append", "input_audio_buffer.commit", "input_image_buffer.append"):
            if kind == "input_image_buffer.append" and on_a_call:
                await self.refuse("not_supported", "this model does not see: it is sent audio alone")
            # Otherwise audio, or a frame, to no call: what a client was still sending as its call ended.
        else:
            why = NOT_DONE.get(kind, f"{kind} is not an event this model takes")
            await self.refuse("not_supported", why)
        return True

    async def begin(self, said: dict) -> bool:
        """A call begins: who is called (a voice, its instructions), let in at the door or refused there, and
        picked up when the model has read its prompt.  Whether it began."""
        server, duplex, lm, period = self.server, self.duplex, self.lm, self.period
        voice = said.get("voice") or (self.served.voices[0] if self.served.voices else "NATF2")
        try:
            told = duplex.open(voice, said.get("instructions", ""))
        except ValueError as err:
            await self.refuse("invalid_event", str(err))
            return True
        # The model says what each of its steppers is told; the pipeline, which node is which stepper's.
        nodes = self.served.duplex_pipeline.nodes
        prompts, sampling, conds = ({n.name: by[n.stepper] for n in nodes if n.stepper in by} for by in told)
        sampling[lm]["temperature"] = float(said.get("temperature", sampling[lm]["temperature"]))
        if server.max_session_seconds and duplex.paced:
            # A call that may last only so long says only so many frames, and the door owes it only
            # their memory, not a whole window's: a server of short calls holds more of them.
            sampling[lm]["max_new"] = math.ceil(server.max_session_seconds / period)
        # The call keeps the world's pace: its microphone comes a frame a period, and is dated when its first
        # frame is given.  The lead is the wire's (8 ms to a client beside the engine, measured): an answer is to
        # be heard by its time, not made by it.  What the model says is dated with the microphone where a frame
        # of it leaves for every frame heard; where it does not (a model that answers a second with a second of
        # sound, or with nothing), what it says is due when what it was made of is, and has no clock of its own.
        beat = Clock(None, 1 / period, lead=period / 8)
        clocks = {self.source: beat, **({_audio(self.served.duplex_pipeline): beat} if duplex.paced else {})}
        try:
            # What it may leave unread: `LAG_S` of frames, on each of the streams it reads.
            call = Session(
                server,
                self.served.duplex_pipeline,
                prompts,
                sampling,
                clocks,
                conds=conds,
                lag=round(LAG_S / period) * len(self.served.duplex_pipeline.outputs),
            )
        except Refused as refused:
            # One call more than the server keeps on time is refused here, alone: the calls that
            # are open do not hear of it.  1013, try again later: here, or at another server.
            await _say(self.wire, _error(refused.args[0]), close=1013)
            return False
        self.call, self.opened = call, told
        call.line, self.since, self.mic = self.wire, call.began, self.microphone()
        if not await server.picked_up(call):
            # Let in, and no time found to read its prompt: it is refused after all, as late as
            # a line may ring, and the calls that are talking were not made late for it.
            call.close("late")
            self.call = None
            await _say(self.wire, _error("late"), close=1013)
            return False
        self.up = True
        self.units, self.results = (duplex.units() if hasattr(duplex, "units") else None), deque()
        self.handed = {}
        self.errands = await duplex.errands(str(call.id)) if isinstance(duplex, Delegates) else None
        if self.errands is not None:
            self.doing = asyncio.ensure_future(self.done(self.errands))
        self.listener = asyncio.ensure_future(
            duplex_out(
                self.wire,
                call,
                duplex,
                self.speak,
                self.units,
                self.tell_now,
                self.errands,
                lambda: self.branch,
                handed=self.handed.__setitem__,
            )
        )
        self.watching.cancel()  # a call has begun, and may have an end sooner than the line's silence
        self.watching = asyncio.ensure_future(self.watch())
        await self.wire.send_text(
            json.dumps({"type": "session.updated", "session": {"id": str(call.id), "voice": voice}})
        )
        return True

    async def see(self, msg: dict) -> None:
        """What the call's camera shows now, as an event says it: an image (a JPEG, a PNG) in base64.  It is
        made the frame the model reads off the loop, and the latest a call has is what its next second is
        shown (`Server.beat`): a camera may send as often as it likes, and is seen once a second."""
        try:
            image = base64.b64decode(msg["image"])
            self.mic.shown = await asyncio.get_running_loop().run_in_executor(None, self.duplex.frame, image)
            if self.errands is not None:
                self.errands.shown(image)
        except Exception:  # noqa: BLE001  (whatever an image decoder says of what is no image)
            why = "input_image_buffer.append carries image: a JPEG or a PNG in base64"
            await self.refuse("invalid_event", why)

    async def ask(self, text: str) -> None:
        """A question in words of what the call heard and saw (`Remembers`): it is answered on a branch of the
        call, opened on what the question recalls, which hears the call from here until it has answered and is let
        go of then; what the call says meanwhile is held back, as the vendor's server pauses its live output during
        an answer.  One question at a time.  A branch is a session like a call, and the door may refuse it: the
        question is refused then, and the call goes on as it was."""
        if self.branch is not None or self.asking:
            return await self.refuse("conversation_already_has_active_response", "a question is being answered")
        # Recalled and read while the line goes on hearing the call.
        self.asking = True
        self.answering = asyncio.ensure_future(self.branch_for(text, self.event))

    async def branch_for(self, text: str, event: str | None) -> None:
        server, call, duplex = self.server, self.call, self.duplex
        try:
            asked = await asyncio.get_running_loop().run_in_executor(None, duplex.asked, call.id, self.opened, text)
        except ValueError as err:
            return await self.refuse("invalid_event", str(err), event)
        finally:
            self.asking = False
        if self.call is not call:
            return duplex.branched(None, call.id, asked[2])
        nodes = self.served.duplex_pipeline.nodes
        prompts, sampling, conds = ({n.name: by[n.stepper] for n in nodes if n.stepper in by} for by in asked[:3])
        beat = Clock(None, 1 / self.period, lead=self.period / 8)
        try:
            branch = Session(
                server,
                self.served.duplex_pipeline,
                prompts,
                sampling,
                {self.source: beat},
                conds=conds,
                lag=round(LAG_S / self.period) * len(self.served.duplex_pipeline.outputs),
            )
        except Refused as refused:
            duplex.branched(None, call.id, asked[2])
            return await self.refuse(refused.args[0], "no room to answer a question now; the call goes on", event)
        duplex.branched(branch.id, call.id, asked[2])
        server.engine.append(branch.id, "told", [(("bytes", asked[3]), 1)])
        self.branch = branch
        if not await server.picked_up(branch) or self.branch is not branch:
            if self.branch is branch:
                self.unbranch(call)
            return await self.refuse("late", "the question was not read in time; the call goes on", event)
        server.echoes[call.id] = branch.id
        item = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}
        await self.wire.send_text(json.dumps({"type": "conversation.item.created", "item": item}))
        # What the branch says, to the client as the call's would go, until it has said all of its turn; then it
        # is let go of, and what the call says is heard again.
        try:
            await duplex_out(self.wire, branch, self.duplex, self.speak, answer=True)
        finally:
            if self.branch is branch:
                self.unbranch(call)

    def unbranch(self, call: Session) -> None:
        """The question is answered, given up (`response.cancel`), or the call is over: its branch is let go of."""
        self.server.echoes.pop(call.id, None)
        branch, self.branch = self.branch, None
        if branch is not None:
            branch.close()

    async def tell(self, msg: dict) -> None:
        """What a call tells the model: the result of a task it handed off, as an event says a function call's
        output.  It is made what the model reads off the loop, and the model is told it as soon as it may be
        (`tell_now`)."""
        item = msg.get("item") or {}
        if item.get("type") != "function_call_output" or not isinstance(item.get("output"), str):
            why = "conversation.item.create carries a function_call_output: the result of a task, as output"
            return await self.refuse("invalid_event", why)
        call_id = str(item.get("call_id", ""))
        try:
            told = await self._vectors(item["output"], call_id)
        except ValueError as err:
            return await self.refuse("invalid_event", str(err))
        self.results.append((call_id, told))
        self.tell_now()

    async def done(self, errands: Errands) -> None:
        """What does the call's tasks on the server gives back each result as a client would (`tell`), and the
        model is told it as soon as it may be."""
        async for got in errands.results():
            call_id, output, *more = got
            try:
                told = await self._vectors(output, call_id, more[0] if more else "ok")
            except ValueError as err:
                await _say(self.wire, _error("invalid_event", f"a result of {call_id} is not told: {err}"))
                continue
            self.results.append((call_id, told))
            self.tell_now()

    async def _vectors(self, output: str, call_id: str, status: str = "ok") -> bytes:
        """`output` as the model reads it, off the loop: with the task `call_id` asked, where the checkpoint's
        result carries it."""
        return await asyncio.get_running_loop().run_in_executor(
            None,
            partial(
                self.duplex.told,
                output,
                query=self.handed.get(call_id, ""),
                task_id=call_id,
                status=status,
            ),
        )

    def tell_now(self) -> None:
        """The next result the model was given goes in, if the model may be told one now: by its own server's
        rule (`Answers.quiet`), at once if it is listening and has answered all it heard, and otherwise when
        it next is.  It is read then, between two seconds, as the vendor's server reads one.  The client hears
        that it went in (`conversation.item.created`): what the model says next is its answer."""
        call, units = self.call, self.units
        if call is None or not self.results or units is None or not units.quiet(self.mic.heard):
            return
        call_id, told = self.results.popleft()
        units.told()
        self.server.engine.append(call.id, "told", [(("bytes", told), 1)])
        item = {"type": "function_call_output", "call_id": call_id}
        asyncio.ensure_future(self.wire.send_text(json.dumps({"type": "conversation.item.created", "item": item})))

    async def hear(self, msg: dict) -> None:
        """A piece of the call's microphone, as an event says it."""
        try:
            pcm = base64.b64decode(msg["audio"])
        except (KeyError, TypeError, ValueError):
            await self.refuse("invalid_event", "input_audio_buffer.append carries audio: PCM16 in base64")
            return
        self.heard(pcm)

    def heard(self, pcm: bytes) -> None:
        """A piece of the call's microphone, PCM16: kept until the beat takes a frame of it (`Server.beat`).  Audio
        to no call is what a client was still sending as its call ended, or before it began, and goes nowhere."""
        server, call = self.server, self.call
        if call is None or not call.open:
            return
        self.mic.push(pcm)
        if self.errands is not None:
            self.errands.heard(pcm)
        if server.ingress == "arrival":
            if frames := self.mic.arrived():
                given = [(call.id, self.source, [(("bytes", f), 1) for f in frames])]
                if (echo := server.echoes.get(call.id)) is not None:
                    given.append((echo, self.source, given[0][2]))
                for session, (start, slipped) in server.engine.append_all(given, at=time.monotonic()):
                    if (held := server.held.get(session)) is not None:
                        held.dated(start, slipped)
            return
        if call.id not in server.mics:  # the beat takes it from here
            server.mics[call.id] = self.mic
            if server.beating is None:
                server.beating = asyncio.ensure_future(server.beat())

    async def cancel(self) -> None:
        """The caller has heard enough of what the model is saying: the stream of it is closed from this end
        (`Engine.close`), and nothing more of the turn is made by any node behind it.  The model is told with
        its next step, and ends its turn as it would have ended one itself.  What was said already and has not
        been played is let go where the wire holds any (`hush`), and is the client's to drop otherwise.  What
        is being said is the answer to a question, if one is: the question is given up, and the call is heard
        again."""
        if self.branch is not None:
            self.unbranch(self.call)
        else:
            self.server.engine.close(self.call.id, _audio(self.served.duplex_pipeline))
        self.hush()
        await self.wire.send_text(json.dumps({"type": "response.cancelled"}))

    def hang_up(self) -> None:
        """The call gives no more: what it gave and no beat has taken goes in, and its microphone closes.
        The call is then its listener's, which hears the model out and lets go of it."""
        server, call = self.server, self.call
        server.mics.pop(call.id, None)
        self.unbranch(call)
        rest = [(("bytes", pcm), 1) for pcm in self.mic.rest()]
        if rest:
            server.engine.append_all([(call.id, self.source, rest)])
        for given in self.served.duplex_pipeline.inputs:
            server.engine.close(call.id, given.name)
        if self.errands is not None:
            self.doing.cancel()
            asyncio.ensure_future(self.errands.close())
            self.errands = self.doing = None
        self.call, self.up, self.since = None, False, time.monotonic()

    async def watch(self) -> None:
        """What a line may not do for ever: say nothing, and go on.  It sleeps until the sooner of the two
        could be so and looks then, so a frame that comes costs it nothing."""
        server, wire = self.server, self.wire
        while True:
            now, call = time.monotonic(), self.call
            quiet = max(self.since, self.mic.last[1]) + (server.idle_timeout or math.inf) - now
            left = call.began + (server.max_session_seconds or math.inf) - now if call is not None else math.inf
            if quiet <= 0:
                if call is not None:
                    call.close("idle")
                return await _say(wire, _error("idle"), close=1008)
            if left <= 0:
                # Told, the call is hung up on as it would hang up itself: the model is heard out first.
                heard_out = self.listener
                await _say(wire, _error("session_expired"))
                self.hang_up()
                await asyncio.wait([heard_out], timeout=front.GRACE)
                return await _say(wire, close=1000)
            await asyncio.sleep(min(quiet, left, 3600.0))

    def close(self) -> None:
        """The line is gone: nobody watches it, and the call that was on it is let go of."""
        self.watching.cancel()
        if self.call is not None:
            self.server.mics.pop(self.call.id, None)
            self.unbranch(self.call)
            self.call.close()


class Mic:
    """A call's microphone as the server hears it: PCM16 as it comes in, a frame as each beat takes one.

    Where a call's frames begin is the server's to say.  On the call's first beat what has come is short of a
    frame, and the frame is made up with silence before it: from then on a frame's worth has come by every
    beat, and the call is in step having waited for nothing.  A model that takes several frames a step (a
    second of them) is in step with the server too: frames of silence go before the call's first, so that its
    steps end on the beats every call's do and are one batch with theirs, however far apart the calls picked
    up.  The call's first step is that much sooner, and that much of it silence.

    Packets do not keep time, so being in step is kept up, a beat at a time, by what the call has in hand
    beyond a frame: its `margin`.  A beat that finds the call a little short does not go without it: the frame
    is made up with silence, and what comes late is in hand from then on, so the margin grows by what the
    network was late by and no more.  A call is also told how long its frames wait for the beat (`advice`): a
    client that starts them that much later has them come just before it, whatever its path, and one that
    sends a whole frame at a time, which the server cannot cut, is in step that way and no other.  What a call
    holds beyond its margin (a burst) is let go.
    A call on a steady path holds next to nothing and one on a bad path pays for its own path; neither waits
    for the other.  A client that sends a whole frame at a time has nothing to trim and waits out its phase.

    A beat that goes without the call is a miss.  The frame it went without is kept when it comes, not let go:
    the model hears all the call said, and the call has a frame in hand from then on, so the next frame as late
    costs it no beat.  A call told to start its frames later, and doing so, gives that frame to the beat its
    turning leaves without one, and is in step with nothing in hand."""

    #: How fresh a call's last message may be at its first beat and still be counted on: a message that came
    #: this close to the beat will, another time, come after it.
    JITTER = 0.005
    #: What the call's camera last showed and no second has been shown yet, as the model reads a frame; and when
    #: one last was.  A model that sees is given it with a frame of microphone, once a second (`Server.beat`).
    shown, showed = b"", 0.0
    #: Seconds between looks at what a call holds and has not needed, in beats of the model's own frame time.
    WINDOW_S = 5.0

    def __init__(self, frame: int, say=None, period: float = 0.08, step: int = 1):
        self.frame = frame  # bytes
        self.period = period  # seconds a frame, and a beat
        self.step = step  # frames a step of the model takes
        self.guard = self.JITTER  # how long before a beat the call's frame is to be whole: its path's jitter, as met
        self.missed: float | None = None  # the beat that went without the call, until its frame comes
        self.misses = 0
        self.owed = 0.0  # advice that will not wait for eight beats to agree
        self.say = say  # tells the client something, once it is known
        self.pcm = bytearray()
        self.last = (0, 0.0)  # the last message: its bytes and when it came
        self.came: list[tuple[float, int]] = []  # the messages no beat has looked at yet: when each came, its bytes
        self.heard = 0  # frames taken
        self.margin = 0  # bytes beyond a frame the call is to have in hand at a beat
        self.spare: int | None = None  # the least it had in hand beyond a frame, at the beats since the last look
        self.beats = 0
        self.silence = 0  # bytes of silence put into its audio, less the audio let go: where its frames are
        self.whole: float | None = None  # when the frame the next beat takes became whole
        self.early: float | None = None  # the least a frame was whole before its beat, over the beats `told` counts
        self.told = 0

    def push(self, pcm: bytes, at: float | None = None) -> None:
        """A message of the call's, come `at` (now)."""
        before = len(self.pcm)
        self.pcm += pcm
        self.last = (len(pcm), time.monotonic() if at is None else at)
        self.came.append(self.last[::-1])
        if before < self.frame <= len(self.pcm):
            self.whole = self.last[1]
            if self.missed is not None:
                # The frame a beat went without, and how long after that beat it came: the call's path is that
                # much worse than was allowed for.  The frame is kept, a frame in hand from here: it costs the
                # call a frame time and not a beat now and again, nor what it said.  A call that listens starts
                # its frames later by what brings the next one that far before a beat (`advice`), and the beat
                # its turning leaves without a frame takes the one in hand.
                late, self.missed = self.last[1] - self.missed, None
                self.guard = min(self.period / 2, max(self.guard, late + self.JITTER))
                self.owed = max(0.0, self.period - late - self.guard)
                self.margin = self.frame

    def advice(self) -> float:
        """Seconds the call's frames come before they are taken that they need not: what a client that listens
        starts its frames later by, once, to be heard that much sooner.  0 while there is nothing to say: eight
        beats have to agree, and what is left after is the jitter it rode out."""
        if self.owed:
            spare, self.owed, self.early, self.told = self.owed, 0.0, None, -8
            return spare
        if self.told < 8 or self.early is None or self.early - self.guard < 0.008:
            return 0.0
        spare, self.early, self.told = self.early - self.guard, None, -8  # and time for the client to act on it
        return spare

    def take(self, at: float | None = None, beat: int = 0) -> tuple[bytes | None, int]:
        """This beat's frame, and by how many bytes the call's frames moved against its audio in making it
        (silence put in, less audio let go); or None, when not half a frame has come: the beat goes without it.
        `beat` is the beat's number: on the call's first, its frame has the frames of silence before it that put
        its steps on the beats every call's end on, those whose number is one short of a multiple of a step.

        `at` is when the beat was due (now).  What came after it is the next beat's, however late the server is
        to this one: a server that looks late finds the next frame of every call whose frames come just after
        its beat, and read by when it looked, each of them would have a frame too many, be let go of one, and go
        without at the next beat on time.  The server's lateness is no miss of the call's."""
        at = time.monotonic() if at is None else at
        had = [(t, size) for t, size in self.came if t <= at]
        self.came = self.came[len(had) :]
        have = len(self.pcm) - sum(size for _, size in self.came)  # what had come by `at`
        moved = 0
        if not self.heard:
            if have <= 0:
                return None, 0
            came, size = had[-1]
            self.margin = min(have, size, self.frame // 2) & ~1 if at - came < self.JITTER else 0
            n = min(self.frame, have - self.margin)
            moved = self.frame - n + beat % self.step * self.frame
            pcm = bytes(moved) + bytes(self.pcm[:n])
        else:
            over = have - self.frame  # in hand beyond a frame
            if over < -(self.frame // 2):
                if self.missed is None:
                    self.missed, self.misses = at, self.misses + 1
                return None, 0
            while over - self.margin >= self.frame:  # a whole frame beyond its margin: a burst it has no use for
                del self.pcm[: self.frame]
                moved, over = moved - self.frame, over - self.frame
            self.spare, self.beats = over if self.spare is None else min(self.spare, over), self.beats + 1
            if self.beats >= max(1, round(self.WINDOW_S / self.period)):
                drop = max(0, self.spare - self.margin) & ~1  # held at every beat of the window, and never needed
                del self.pcm[:drop]
                moved, over, self.spare, self.beats = moved - drop, over - drop, None, 0
            if over < 0:  # short: made up with silence, and what was late is the call's margin from here
                moved, self.margin, self.spare, self.beats = moved - over, min(self.frame, self.margin - over), None, 0
            n = min(self.frame, have)
            pcm = bytes(self.pcm[:n]) + bytes(self.frame - n)
        del self.pcm[:n]
        self.heard += 1
        self.silence += moved
        if self.whole is not None and not moved:
            self.early = min(self.early if self.early is not None else 1.0, max(0.0, at - self.whole))
            self.told += 1
        else:
            self.early, self.told = None, min(self.told, 0)  # a beat that moved the call says nothing of its phase
        self.whole = self.whole if len(self.pcm) >= self.frame else None
        return pcm, moved

    def arrived(self) -> list[bytes]:
        """The whole frames come, taken as they are: no beat, no silence, nothing let go (`Server.ingress`)."""
        n = len(self.pcm) // self.frame * self.frame
        frames = [bytes(self.pcm[i : i + self.frame]) for i in range(0, n, self.frame)]
        del self.pcm[:n]
        self.came.clear()  # no beat looks at them
        self.heard += len(frames)
        return frames

    def rest(self) -> list[bytes]:
        """The whole frames left, when the call is over, less what silence its frames were made up with: a call
        is answered a frame for every frame it sent.  The silence put in at its first beat and at a late one
        moved its frames on, and what it said last was a frame more than it sent (a client counting frames, as
        vLLM-Omni's does, saw 376 for 375: a/real-fix)."""
        end = len(self.pcm) - max(0, self.silence)
        frames = [bytes(self.pcm[i : i + self.frame]) for i in range(0, end - self.frame + 1, self.frame)]
        self.pcm.clear()
        self.came.clear()
        return frames


def _question(msg: dict) -> str | None:
    """The words of a message a client adds to the conversation (`conversation.item.create`, a user's message of
    `input_text`), or None for any other item."""
    item = msg.get("item") or {}
    if item.get("type") != "message" or item.get("role", "user") != "user":
        return None
    words = [c.get("text") for c in item.get("content") or [] if c.get("type") == "input_text"]
    return "".join(w for w in words if isinstance(w, str)) or None


def _asked(call: Session, n: int, task: str) -> dict:
    """The `n`th task a call's model hands off, as a Realtime session asks a client to call a function."""
    item = {
        "id": f"item_{call.id}_{n}",
        "type": "function_call",
        "status": "completed",
        "call_id": f"call_{call.id}_{n}",
        "name": "delegate",
        "arguments": json.dumps({"task": task}),
    }
    return {"type": "response.output_item.done", "item": item}


async def duplex_out(
    wire,
    call: Session,
    duplex,
    speak,
    units=None,
    more=lambda: None,
    errands=None,
    held=lambda: None,
    answer=False,
    handed=None,
) -> None:
    """What the model says on a call, to the client as it comes: its audio (`speak`), and its words; and, where
    the model answers a unit at a time, when each is answered (`units`).  `more` is told whenever the model has
    said more, or more of what it said has sound.  What does the call's tasks on the server (`errands`), if
    anything does, is told each and what the model said.  `handed(call_id, task)` is told each task, so a result
    can be read with the task it answers.  While `held()` says so (a question of the call is being answered),
    what the model says is read and not sent.  `answer`: the session is a branch answering a question, and is
    read until it has said all of its turn."""
    text, audio = call.pipeline.outputs[0].name, _audio(call.pipeline)
    word = duplex.words()
    tasks = duplex.tasks() if isinstance(duplex, Delegates) else None
    asked = 0
    # A model that answers the microphone a unit at a time (MiniCPM-o: a second) may say when each unit is
    # answered, as SGLang-Omni's `sglang.unit.done` does: what a client times the server by when the model
    # listens and says nothing.  The unit is the server's, counted from the silence `audio_start_ms` put first.
    # And when it has stopped speaking, as OpenAI's Realtime API says a response's audio is done: where a client's
    # playing of a turn ends, when nothing more of it is coming.
    turns = duplex.turns() if hasattr(duplex, "turns") else None
    try:
        async for e in call:
            if e.kind == "output" and held():
                if units is not None and e.stream in (audio, text):
                    units.audio() if e.stream == audio else units.text(e.data, e.pos)
                continue
            if e.kind == "output":
                if e.stream == audio and e.data:  # a unit's sound may be none, and then nothing is played
                    await speak(e.data)
                elif e.stream == text:
                    heard = e.data
                    if tasks is not None:
                        heard, done = tasks(e.data)
                        for task in done:
                            asked += 1
                            ask = _asked(call, asked, task)
                            await wire.send_text(json.dumps(ask))
                            if handed is not None:
                                handed(ask["item"]["call_id"], task)
                            if errands is not None:
                                errands.ask(ask["item"]["call_id"], task)
                    said = "".join(word(t) or "" for t in heard if t not in duplex.wordless)
                    if said and errands is not None:
                        errands.said(said)
                    if said:
                        await wire.send_text(
                            json.dumps({"type": "response.output_audio_transcript.delta", "delta": said})
                        )
                if units is not None and e.stream in (audio, text):
                    turn = units.talking or units.answering
                    for k in units.audio() if e.stream == audio else units.text(e.data, e.pos):
                        await wire.send_text(json.dumps({"type": "trio.unit.done", "unit": k}))
                    if errands is not None:
                        if e.stream == audio and not units.spoken:
                            errands.played()
                        if turn and not (units.talking or units.answering):
                            errands.turned()
                kind = "audio" if e.stream == audio else "text" if e.stream == text else None
                if turns is not None and kind and turns(kind, e.data):
                    await wire.send_text(json.dumps({"type": "response.output_audio.done"}))
                    if answer:
                        await wire.send_text(json.dumps({"type": "response.done"}))
                        return
                if e.stream in (audio, text):
                    more()
            elif e.kind == "cut" and units is not None and e.stream == text:
                units.cut(e.pos)
            elif e.kind == "failed":
                await wire.send_text(json.dumps(_error("failed", e.reason)))
                await wire.send_text(json.dumps({"type": "response.done"}))
            elif e.kind == "finished":
                for k in units.end() if units is not None else ():
                    await wire.send_text(json.dumps({"type": "trio.unit.done", "unit": k}))
                await wire.send_text(json.dumps({"type": "response.done"}))
            # Closed by the server, which has said why to whoever is there to hear it.
    except Exception:  # noqa: BLE001  (the client went away)
        pass
    finally:
        call.close()
