"""Full-duplex calls over /v1/realtime: a WebSocket in the shape of the OpenAI Realtime protocol.

`realtime` is the handler of a server's lines: who is let in, what a call is told, and how it ends.  `Mic` is a
call's microphone as the server hears it, a frame as each beat takes one (the beat is `Server.beat`), and
`duplex_out` is what the model says on a call, to the client as it comes.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import time

from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState

from . import front
from .engine import Clock, Refused
from .server import Server, Session, _audio, _error, _lm, _say

#: Seconds of what the model said that a call may leave unread before it is taken to have stopped listening.
LAG_S = 2.0


def realtime(server: Server):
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

    return realtime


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
