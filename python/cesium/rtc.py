"""Calls over WebRTC: /v1/realtime/calls, as the OpenAI Realtime API takes a browser's call.

A WebSocket is the wire of a client beside the server.  Across the internet it is not on time: it is TCP, and on a
long path one lost packet holds back every packet after it until it is sent again, so a microphone's frames come
hundreds of milliseconds late all at once, and a call misses the beats they were for.  WebRTC carries audio over
UDP: a lost packet is lost, and what comes after it is not held back.

The client POSTs its SDP offer, `application/sdp`, or `multipart/form-data` with `sdp` and a JSON `session`; it
is answered with the server's (201, `application/sdp`, its `Location` the call's).  The audio is an Opus track
each way.  The events are JSON on the data channel the client opens, and are /v1/realtime's to the letter
(`calls.realtime`), but for the audio, which is the tracks': the call begins with `session.update` (or with the
`session` the offer came with, as the channel opens), and hangs up as the peer connection closes.

What a call hears is put where its RTP timestamps say (`Ear`): a packet lost is silence in its place, so a call is
not moved by it, and a packet late is late, which `calls.Mic` rides out as it rides out any wire's.  What it says
is a track that plays the model's audio at the pace it is played, and silence when there is none (`Voice`).  The
jitter of the way down, its losses and the echo of the caller's room are the browser's to take out, and WebRTC
has what does.

`ice_server` reads `cesium serve --ice-server`.  A server that cannot be reached over UDP (a pod behind a TCP
proxy, a node behind a login node) is reached through a TURN relay: what the relay is to the server may be TCP,
since what is between them is a data center; what is between the relay and the caller is UDP.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
import uuid
from fractions import Fraction
from urllib.parse import unquote, urlsplit

import av
import numpy as np
from aioice import stun
from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription
from aiortc.jitterbuffer import JitterBuffer, JitterFrame
from aiortc.mediastreams import MediaStreamError, MediaStreamTrack
from starlette.requests import Request
from starlette.responses import Response

from .calls import Line
from .server import SHOWN_S, Server

#: Seconds of audio a packet carries, the way down: WebRTC's usual.
PTIME = 0.02
#: Seconds a peer has from its offer to being connected: past them its caller found no way to the server, and
#: what was set up for it is let go.
CONNECT_S = 30.0
#: The longest hole in a caller's audio that is made up with silence.  A longer one is a caller who sent nothing
#: for a while (muted, or a network that dropped it), and what was missed then is not owed to the call: it is a
#: frame it misses, as it would over any wire.
HOLE_S = 0.5
#: RTP's audio clock for Opus: a packet's timestamp counts samples at this rate, whatever was sampled.
OPUS_RATE = 48000
#: The STUN server a server asks for its public address, unless told what to ask (`cesium serve --ice-server`).
STUN = "stun:stun.l.google.com:19302"
#: Seconds it has to answer, the first time it is asked.  A server whose network lets no UDP out to it (a node of
#: a cluster) would otherwise wait out aioice's retries, ten seconds, before every answer it gave a caller.
STUN_S = 1.0


def ice_server(url: str) -> RTCIceServer:
    """One of `cesium serve --ice-server`: `stun:HOST[:PORT]`, or a TURN relay with its credentials in the URL as
    `turn:USER:PASS@HOST[:PORT][?transport=tcp]` (`turns:` over TLS), as coturn writes them."""
    scheme, rest = url.split(":", 1)
    if scheme not in ("stun", "stuns", "turn", "turns"):
        raise ValueError(f"an ICE server is a stun: or turn: URL, not {url!r}")
    username = credential = None
    if "@" in rest:
        user, rest = rest.rsplit("@", 1)
        username, _, credential = user.partition(":")
        username, credential = unquote(username), unquote(credential)
    if scheme.startswith("turn") and not (username and credential):
        raise ValueError(f"a TURN server needs its credentials: turn:USER:PASS@HOST, not {url!r}")
    urlsplit(f"{scheme}://{rest}")  # a host that cannot be read is said so here, not at the first call
    return RTCIceServer(urls=f"{scheme}:{rest}", username=username, credential=credential)


async def configuration(server: Server) -> RTCConfiguration:
    """What a call's peer connection finds its way with: the ICE servers the server was told of; unless told,
    `STUN` if it answered when it was first asked, and otherwise the server's own addresses alone."""
    if server.ice_servers is not None:
        return RTCConfiguration([ice_server(url) for url in server.ice_servers])
    global _stun
    if _stun is None:
        _stun = asyncio.ensure_future(answers(STUN, STUN_S))
    return RTCConfiguration([ice_server(STUN)] if await _stun else [])


_stun: asyncio.Future | None = None  # whether `STUN` answered, asked once a process


async def answers(url: str, within: float) -> bool:
    """Whether the STUN server at `url` answers a binding request within `within` seconds."""
    host, _, port = url.split(":", 1)[1].partition(":")
    loop = asyncio.get_running_loop()
    answered = loop.create_future()

    class Asking(asyncio.DatagramProtocol):
        def datagram_received(self, data, addr) -> None:
            if not answered.done():
                answered.set_result(True)

        def error_received(self, exc) -> None:  # nobody there: the port was refused
            if not answered.done():
                answered.set_result(False)

    transport = None
    try:
        transport, _ = await asyncio.wait_for(
            loop.create_datagram_endpoint(Asking, remote_addr=(host, int(port or 3478))), within
        )
        transport.sendto(bytes(stun.Message(message_method=stun.Method.BINDING, message_class=stun.Class.REQUEST)))
        return await asyncio.wait_for(answered, within)
    except (OSError, asyncio.TimeoutError):
        return False
    finally:
        if transport is not None:
            transport.close()


class Prompt:
    """In place of aiortc's audio jitter buffer, which gives nothing after a lost packet until sixteen more have
    come (320 ms): the stall a call over WebRTC is to be rid of.  A packet is given as it comes; one older than a
    packet given already is let go, its place silence by then (`Ear`).  A call's jitter is `calls.Mic`'s to ride
    out, and a packet is never held for another."""

    capacity = 16  # what aiortc asks of a jitter buffer; nothing is held here
    #: aiortc 1.17 asks for the frames a packet completes, a list, and says whether the packet was sent again;
    #: before it, for the one frame or none.
    frames = "retransmitted" in inspect.signature(JitterBuffer.add).parameters

    def __init__(self):
        self.last: int | None = None

    def take(self, packet) -> JitterFrame | None:
        """The packet as a frame; None for one given already, or older than one that was."""
        if self.last is not None and not 0 < (packet.sequence_number - self.last) % (1 << 16) < (1 << 15):
            return None
        self.last = packet.sequence_number
        return JitterFrame(data=packet._data, timestamp=packet.timestamp)

    def add(self, packet, retransmitted: bool = False) -> tuple[bool, list[JitterFrame] | JitterFrame | None]:
        frame = self.take(packet)
        return False, ([frame] if frame else []) if self.frames else frame


def prompt(receiver) -> None:
    """Give an audio receiver's packets as they come (`Prompt`).  aiortc keeps its jitter buffer in a private
    attribute; one of another name is another aiortc, and is said so here rather than left to stall calls."""
    name = "_RTCRtpReceiver__jitter_buffer"
    if not hasattr(receiver, name):
        raise RuntimeError(f"aiortc {aiortc_version()} keeps no jitter buffer where cesium puts its own")
    setattr(receiver, name, Prompt())


def aiortc_version() -> str:
    import aiortc

    return aiortc.__version__


class Ear:
    """A caller's audio as its call hears it: each decoded frame put where its timestamp says, as PCM16 at the
    call's rate, one channel.  A hole before a frame is silence: a packet that was lost has a place, and the
    call is not moved by it.  A frame before the end of what was heard was heard already, or its place was."""

    def __init__(self, rate: int):
        self.rate = rate
        self.next: int | None = None  # the timestamp the next frame begins at
        self.resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)

    def hear(self, frame: av.AudioFrame) -> bytes:
        pcm = b""
        if self.next is not None:
            hole = frame.pts - self.next
            if hole < 0:
                return b""
            if hole:
                pcm = bytes(2 * round(min(hole / OPUS_RATE, HOLE_S) * self.rate))
        self.next = frame.pts + frame.samples * OPUS_RATE // frame.sample_rate
        frame.pts = None  # the resampler keeps time of its own
        for f in self.resampler.resample(frame):
            pcm += f.to_ndarray().tobytes()
        return pcm


class Voice(MediaStreamTrack):
    """The model's voice, as a track: its audio as it comes (`say`), given a packet's worth at a time at the pace
    it is played, and silence when there is none.  A frame of the model's that comes as the last of the one before
    is played is a packet late once: what was silence then is the voice's lead from there on, and it is not late
    again."""

    kind = "audio"

    def __init__(self, rate: int):
        super().__init__()
        self.rate, self.samples = rate, round(PTIME * rate)
        self.pcm = bytearray()
        self.start: float | None = None
        self.pts = 0

    def say(self, pcm: bytes) -> None:
        self.pcm += pcm

    def hush(self) -> None:
        """What was said and not yet played is not played."""
        self.pcm.clear()

    async def recv(self) -> av.AudioFrame:
        if self.readyState != "live":
            raise MediaStreamError
        if self.start is None:
            self.start = time.monotonic()
        else:
            self.pts += self.samples
            await asyncio.sleep(self.start + self.pts / self.rate - time.monotonic())
        size = 2 * self.samples
        piece = bytes(self.pcm[:size]).ljust(size, b"\0")
        del self.pcm[:size]
        frame = av.AudioFrame.from_ndarray(np.frombuffer(piece, np.int16)[None], format="s16", layout="mono")
        frame.pts, frame.sample_rate, frame.time_base = self.pts, self.rate, Fraction(1, self.rate)
        return frame


class Channel:
    """A call's wire over WebRTC (`calls.Line`): its events go out on the data channel, and hanging up is closing
    the peer connection.  The code a WebSocket would close with has no place here: the event before it says why."""

    def __init__(self, pc: RTCPeerConnection, channel):
        self.pc, self.channel = pc, channel

    async def send_text(self, text: str) -> None:
        if self.channel.readyState == "open":
            self.channel.send(text)

    async def close(self, code: int = 1000) -> None:
        await self.pc.close()


async def offer(server: Server, request: Request) -> Response:
    """POST /v1/realtime/calls: a caller's SDP offer, answered with the server's, and a call set up to begin."""
    from .api import refuse

    if server.served.duplex_pipeline is None:
        return refuse("server has no full-duplex model", 404)
    kind = request.headers.get("content-type", "").split(";")[0].strip()
    session = None
    if kind == "multipart/form-data":
        form = await request.form()
        sdp = form.get("sdp")
        try:
            session = json.loads(form["session"]) if "session" in form else None
        except ValueError:
            return refuse("session is a JSON object")
    elif kind == "application/sdp":
        sdp = (await request.body()).decode()
    else:
        return refuse("a call is an SDP offer: application/sdp, or multipart/form-data with sdp and session", 415)
    if not isinstance(sdp, str) or "m=audio" not in sdp:
        return refuse("the offer has no audio to call with")

    pc = RTCPeerConnection(await configuration(server))
    voice, rate = Voice(server.served.sample_rate), server.served.heard_rate or server.served.sample_rate
    call = Call(server, pc, voice, session)

    @pc.on("track")  # said as the offer is read: before it is
    def heard(track) -> None:
        if track.kind == "audio":
            call.run(call.listen(track, Ear(rate)))
        elif track.kind == "video" and hasattr(server.served.duplex, "picture"):
            call.run(call.watch(track))

    @pc.on("datachannel")
    def opened(channel) -> None:
        call.open(channel)

    @pc.on("connectionstatechange")
    async def state() -> None:
        if pc.connectionState in ("failed", "closed"):
            call.close()
            await pc.close()

    try:
        await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type="offer"))
    except ValueError as err:
        await pc.close()
        return refuse(f"the offer cannot be read: {err}")
    for transceiver in pc.getTransceivers():
        if transceiver.kind == "audio":
            transceiver.sender.replaceTrack(voice)
            transceiver.direction = "sendrecv"
            prompt(transceiver.receiver)  # before its first packet, which comes once the answer is taken

    await pc.setLocalDescription(await pc.createAnswer())  # every candidate is in it: aiortc does not trickle
    call.run(call.connect())
    return Response(
        pc.localDescription.sdp,
        status_code=201,
        media_type="application/sdp",
        headers={"Location": f"/v1/realtime/calls/{call.id}"},
    )


class Call:
    """What a caller over WebRTC has on the server: its peer connection, and the line on it (`calls.Line`) from
    when its data channel opens until it closes."""

    def __init__(self, server: Server, pc: RTCPeerConnection, voice: Voice, session: dict | None):
        self.server, self.pc, self.voice, self.session = server, pc, voice, session
        self.id = f"rtc_{uuid.uuid4().hex}"
        self.line: Line | None = None
        self.said: asyncio.Queue = asyncio.Queue()  # the caller's events, read in the order they came
        self.tasks: set[asyncio.Task] = set()

    def run(self, coroutine) -> None:
        """A task of the call's: it ends with the call, if it has not ended before."""
        task = asyncio.ensure_future(coroutine)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    def open(self, channel) -> None:
        """The data channel is the line: the call is told what it can ask for, and begins when it asks."""

        async def speak(pcm: bytes) -> None:
            self.voice.say(pcm)

        self.line = Line(self.server, Channel(self.pc, channel), speak, self.voice.hush)
        if self.session is not None:  # the offer said who is called: as if the caller's first event had
            self.said.put_nowait(json.dumps({"type": "session.update", "session": self.session}))

        @channel.on("message")
        def said(text) -> None:
            if isinstance(text, str):
                self.said.put_nowait(text)

        @channel.on("close")
        def closed() -> None:
            self.run(self.pc.close())

        if channel.readyState == "open":
            self.run(self.read())
        else:
            channel.on("open", lambda: self.run(self.read()))

    async def read(self) -> None:
        """The line, told what it can ask for, then each of the caller's events in turn, until one it does not
        go on past."""
        line = self.line
        try:
            await line.greet()
            while await line.read(await self.said.get()):
                pass
        finally:  # and a line that broke is hung up, as a WebSocket whose handler raised is closed
            await self.pc.close()

    async def listen(self, track, ear: Ear) -> None:
        """The caller's audio, into its call as it comes, from when the call is picked up.  A microphone over
        WebRTC is on from the start; what it heard while the line rang is not the call's, whose clock would
        start at it and be behind from its first frame (`Server.picked_up`)."""
        try:
            while True:
                pcm = ear.hear(await track.recv())
                if pcm and self.line is not None and self.line.up:
                    self.line.heard(pcm)
        except MediaStreamError:
            pass

    async def watch(self, track) -> None:
        """The caller's camera, where the model sees.  A camera sends thirty frames a second and the model is
        shown one: twice in the time between two it is shown, a frame is made what the model reads, off the
        loop, and is the call's latest (`Server.beat` gives it with the microphone); the rest are let go as
        they come."""
        loop, last = asyncio.get_running_loop(), 0.0
        try:
            while True:
                frame = await track.recv()
                now = time.monotonic()
                if self.line is None or not self.line.up or now - last < SHOWN_S / 2:
                    continue
                last = now
                pixels = frame.to_ndarray(format="rgb24")
                self.line.mic.shown = await loop.run_in_executor(None, self.server.served.duplex.picture, pixels)
        except MediaStreamError:
            pass

    async def connect(self) -> None:
        """A caller who finds no way to the server in `CONNECT_S` is let go of."""
        await asyncio.sleep(CONNECT_S)
        if self.pc.connectionState != "connected":
            await self.pc.close()

    def close(self) -> None:
        """The peer connection is gone: the line is let go of, and with it its call."""
        if self.line is not None:
            self.line.close()
            self.line = None
        self.voice.stop()
        for task in list(self.tasks):
            if task is not asyncio.current_task():
                task.cancel()
