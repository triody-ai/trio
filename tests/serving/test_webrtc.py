"""Calls over WebRTC (/v1/realtime/calls), on the tiny PersonaPlex of `test_realtime.py`'s calls: a caller made
with aiortc dials the server over UDP on this machine.  A call over WebRTC is the same call as one over a
WebSocket, its events the same events; what is under test is that, and that a packet the network loses does not
move the call."""

import asyncio
import json
import socket
import time
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("moshi")
pytest.importorskip("aiortc")

import av
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError, MediaStreamTrack
from aiortc.rtp import RtpPacket

from cesium import rtc
from cesium.front import REFUSALS
from support.calls import emptied
from support.serving import session_log


class Microphone(MediaStreamTrack):
    """A caller's microphone: 20 ms of a tone at a time, at the pace it is spoken."""

    kind = "audio"

    def __init__(self):
        super().__init__()
        self.start, self.pts = None, 0

    async def recv(self):
        if self.start is None:
            self.start = time.monotonic()
        else:
            self.pts += 960
            await asyncio.sleep(self.start + self.pts / 48000 - time.monotonic())
        t = (self.pts + np.arange(960)) / 48000
        tone = (3000 * np.sin(2 * np.pi * 440 * t)).astype(np.int16)
        frame = av.AudioFrame.from_ndarray(tone[None], format="s16", layout="mono")
        frame.pts, frame.sample_rate, frame.time_base = self.pts, 48000, Fraction(1, 48000)
        return frame


class Caller:
    """A caller over WebRTC, as a browser is one: a microphone, a data channel named as OpenAI's are, an offer
    POSTed.  `events` is what the server said on the channel; `heard` how many packets of its voice came."""

    def __init__(self, client):
        self.client = client
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.pc.addTrack(Microphone())
        self.channel = self.pc.createDataChannel("oai-events")
        self.events: asyncio.Queue = asyncio.Queue()
        self.channel.on("message", lambda m: self.events.put_nowait(json.loads(m)))
        self.heard = 0
        self.pc.on("track", lambda track: asyncio.ensure_future(self.listen(track)))

    async def listen(self, track) -> None:
        try:
            while True:
                await track.recv()
                self.heard += 1
        except MediaStreamError:
            pass

    async def dial(self, session: dict | None = None) -> int:
        """POST the offer, and take the answer: the status it came with."""
        await self.pc.setLocalDescription(await self.pc.createOffer())
        sdp = self.pc.localDescription.sdp
        if session is None:
            post = dict(content=sdp, headers={"Content-Type": "application/sdp"})
        else:
            post = dict(files={"sdp": (None, sdp), "session": (None, json.dumps(session))})
        answer = await asyncio.to_thread(self.client.post, "/v1/realtime/calls", **post)
        if answer.status_code == 201:
            assert answer.headers["content-type"].startswith("application/sdp")
            assert answer.headers["location"].startswith("/v1/realtime/calls/rtc_")
            await self.pc.setRemoteDescription(RTCSessionDescription(sdp=answer.text, type="answer"))
        return answer.status_code

    async def said(self, kind: str, within: float = 30.0) -> dict:
        """The next event of `kind` the server says."""

        async def next_of_kind() -> dict:
            while (event := await self.events.get())["type"] != kind:
                pass
            return event

        return await asyncio.wait_for(next_of_kind(), within)

    def say(self, event: dict) -> None:
        self.channel.send(json.dumps(event))

    async def hang_up(self) -> None:
        await self.pc.close()


def dialing(client, *steps):
    """Run a caller's steps, each a coroutine function of a `Caller`, on a loop of the test's: the server's is the
    test client's, and the two talk over UDP as a browser and a server do."""

    async def run():
        caller = Caller(client)
        try:
            for step in steps:
                await step(caller)
        finally:
            await caller.hang_up()

    asyncio.run(run())


def test_a_call_over_webrtc_is_the_call_over_a_websocket(calls):
    client, server = calls
    server.ice_servers = []  # the machine's own addresses: no STUN server to ask, in a test
    got = {}

    async def call(caller):
        assert await caller.dial() == 201
        created = await caller.said("session.created")
        assert created["session"]["voices"] == ["TEST"]
        caller.say({"type": "session.update", "session": {"voice": "TEST"}})
        got["updated"] = await caller.said("session.updated")
        got["words"] = await caller.said("response.output_audio_transcript.delta")
        begun = caller.heard
        await asyncio.sleep(1.0)
        got["voice"] = caller.heard - begun
        caller.say({"type": "response.cancel"})  # what it does not do, it says it does not
        got["refusal"] = await caller.said("error")

    with session_log() as lines:
        dialing(client, call)
        assert emptied(server)  # hanging up is closing the peer connection: the server lets go
        written = time.monotonic() + 30
        while not lines and time.monotonic() < written:
            time.sleep(0.01)
    assert got["updated"]["session"]["voice"] == "TEST"
    assert got["words"]["delta"].startswith(" t")
    assert 40 <= got["voice"] <= 60  # 20 ms a packet, at the pace it is played: a second is fifty
    assert got["refusal"]["error"]["code"] == "not_supported"
    (line,) = lines
    assert line["pipeline"] == "personaplex" and line["ended"] == "aborted" and line["positions"] > 0


def test_an_offer_may_say_who_is_called(calls):
    """OpenAI's other way to call: the session in the POST beside the offer, and the call begun as the channel
    opens, with nothing more said."""
    client, server = calls
    server.ice_servers = []
    got = {}

    async def call(caller):
        assert await caller.dial({"voice": "TEST", "temperature": 0.5}) == 201
        await caller.said("session.created")
        got["updated"] = await caller.said("session.updated")

    dialing(client, call)
    assert got["updated"]["session"]["voice"] == "TEST"
    assert emptied(server)


def test_a_call_more_than_the_server_holds_is_refused_alone(calls):
    client, server = calls
    server.ice_servers = []
    got = {}

    async def three(_):
        callers = [Caller(client) for _ in range(3)]
        try:
            for caller in callers:
                assert await caller.dial() == 201
                await caller.said("session.created")
                caller.say({"type": "session.update", "session": {}})
            for caller in callers[:2]:
                await caller.said("session.updated")
            third = callers[2]
            got["refused"] = (await third.said("error"))["error"]
            closed = time.monotonic() + 10  # and hung up on
            while third.pc.connectionState != "closed" and time.monotonic() < closed:
                await asyncio.sleep(0.05)
            got["state"] = third.pc.connectionState
            got["open"] = len(server.engine)
        finally:
            for caller in callers:
                await caller.hang_up()

    dialing(client, three)
    assert got["refused"] == {
        "message": REFUSALS["sessions"],
        "type": "server_error",
        "code": "sessions",
        "retryable": True,
    }
    assert got["state"] == "closed" and got["open"] == 2
    assert emptied(server)


def test_a_lost_packet_is_silence_in_its_place(calls, monkeypatch):
    """One packet in five lost on the way up: what the call hears is as long as what was said, silence where a
    packet was lost, and the call goes on."""
    client, server = calls
    server.ice_servers = []
    take = rtc.Prompt.take

    def lossy(self, packet):
        return None if packet.sequence_number % 5 == 2 else take(self, packet)

    monkeypatch.setattr(rtc.Prompt, "take", lossy)
    heard, hear = [], rtc.Ear.hear

    def counted(self, frame):
        heard.append(hear(self, frame))
        return heard[-1]

    monkeypatch.setattr(rtc.Ear, "hear", counted)
    got = {}

    async def call(caller):
        assert await caller.dial() == 201
        await caller.said("session.created")
        caller.say({"type": "session.update", "session": {}})
        await caller.said("session.updated")
        begun = time.monotonic()
        n = len(heard)
        await asyncio.sleep(1.0)
        got["heard"] = sum(map(len, heard[n:])) / 2 / server.served.sample_rate
        got["took"] = time.monotonic() - begun
        got["words"] = await caller.said("response.output_audio_transcript.delta")

    dialing(client, call)
    assert abs(got["heard"] - got["took"]) < 0.1  # a fifth of it lost, and none of its time
    assert emptied(server)


def test_an_offer_that_is_not_one_is_refused(calls):
    client, _ = calls
    assert client.post("/v1/realtime/calls", content="hello", headers={"Content-Type": "text/plain"}).status_code == 415
    no_audio = "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\n"
    answer = client.post("/v1/realtime/calls", content=no_audio, headers={"Content-Type": "application/sdp"})
    assert answer.status_code == 400 and "audio" in answer.json()["error"]["message"]


def packet(seq: int) -> RtpPacket:
    p = RtpPacket(sequence_number=seq, timestamp=960 * seq)
    p._data = bytes([seq % 256])
    return p


def test_a_packet_is_given_as_it_comes():
    """aiortc's buffer holds every packet after a lost one until sixteen have come; this one holds none, and lets
    go of one older than one given, across the wrap of a sequence number."""
    prompt = rtc.Prompt()
    given = [prompt.take(packet(s)) for s in (65533, 65534, 0, 65535, 1, 1, 3, 2, 4)]
    assert [f and f.timestamp // 960 for f in given] == [65533, 65534, 0, None, 1, None, 3, None, 4]


def tone(pts: int, samples: int = 960) -> av.AudioFrame:
    frame = av.AudioFrame.from_ndarray(np.full((1, 2 * samples), 1000, np.int16), format="s16", layout="stereo")
    frame.pts, frame.sample_rate, frame.time_base = pts, 48000, Fraction(1, 48000)
    return frame


def test_a_hole_in_what_is_heard_is_silence_as_long_as_it():
    """Each frame is put where its timestamp says: a packet lost leaves silence as long as it was, so what is
    heard is as long as what was said; one that comes after its place was made silence is let go; and a hole
    longer than `HOLE_S` (a caller who sent nothing a while) is not owed to the call."""

    def heard(*packets):
        ear = rtc.Ear(24000)
        return [ear.hear(tone(960 * k)) for k in packets]

    whole, holed = heard(0, 1, 2, 3), heard(0, 1, 3, 2)
    assert abs(sum(map(len, holed[:3])) - sum(map(len, whole))) <= 16  # but for what the resampler holds
    assert holed[2][: 2 * 480] == bytes(2 * 480) and any(holed[2][2 * 480 :])  # 20 ms of silence, then the frame
    assert holed[3] == b""
    assert len(heard(0, 500)[1]) <= 2 * round(rtc.HOLE_S * 24000) + 2 * 480


def test_a_voice_is_played_at_its_pace_and_is_silence_without_words():
    async def run():
        voice = rtc.Voice(24000)
        voice.say(bytes(range(256)) * 15)  # 80 ms of it
        begun = time.monotonic()
        frames = [await voice.recv() for _ in range(10)]
        took = time.monotonic() - begun
        return frames, took

    frames, took = asyncio.run(run())
    assert 0.17 <= took <= 0.25  # ten packets of 20 ms: the first at once, the last 180 ms after it
    assert [f.samples for f in frames] == [480] * 10 and [f.pts for f in frames] == [480 * k for k in range(10)]
    assert any(frames[0].to_ndarray().ravel()) and not any(frames[-1].to_ndarray().ravel())


def test_a_stun_server_that_does_not_answer_is_not_waited_for(monkeypatch):
    """A server told of no ICE server asks a public STUN server for its address, once, and calls without one if
    it does not answer: a node that lets no UDP out does not wait seconds before every answer it gives."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as quiet:  # a port that takes a request and says nothing
        quiet.bind(("127.0.0.1", 0))
        monkeypatch.setattr(rtc, "STUN", f"stun:127.0.0.1:{quiet.getsockname()[1]}")
        monkeypatch.setattr(rtc, "_stun", None)
        server = SimpleNamespace(ice_servers=None)

        async def twice():
            begun = time.monotonic()
            first = await rtc.configuration(server)
            took = time.monotonic() - begun
            second = await rtc.configuration(server)
            return first, took, second, time.monotonic() - begun - took

        first, took, second, again = asyncio.run(twice())
    assert first.iceServers == second.iceServers == []
    assert took < rtc.STUN_S + 0.5 and again < 0.01  # asked once, and not again
    assert asyncio.run(rtc.configuration(SimpleNamespace(ice_servers=[]))).iceServers == []


@pytest.mark.parametrize(
    "url, said",
    [
        ("stun:stun.cloudflare.com:3478", ("stun:stun.cloudflare.com:3478", None, None)),
        (
            "turn:me:s%40cret@relay.example:3478?transport=tcp",
            ("turn:relay.example:3478?transport=tcp", "me", "s@cret"),
        ),
    ],
)
def test_an_ice_server_is_read_from_its_url(url, said):
    server = rtc.ice_server(url)
    assert (server.urls, server.username, server.credential) == said


@pytest.mark.parametrize("url", ["http://relay.example", "turn:relay.example:3478"])
def test_an_ice_server_that_cannot_be_used_is_said_so(url):
    with pytest.raises(ValueError):
        rtc.ice_server(url)


def test_a_camera_is_seen_a_frame_at_a_time_and_the_rest_let_go(monkeypatch):
    """A video track gives thirty frames a second; a model that sees is shown what one of them is as the model
    reads a frame, the latest, and no more often than twice in the time between two it is shown."""

    class Camera:
        sent = 0

        async def recv(self):
            if self.sent == 12:
                raise MediaStreamError
            self.sent += 1
            await asyncio.sleep(0.01)
            return av.VideoFrame.from_ndarray(np.full((48, 64, 3), self.sent, dtype=np.uint8), format="rgb24")

    made = []

    def picture(pixels) -> bytes:
        made.append(pixels.shape)
        return bytes([int(pixels[0, 0, 0])])

    monkeypatch.setattr(rtc, "SHOWN_S", 0.1)
    mic = SimpleNamespace(shown=b"")
    call = rtc.Call.__new__(rtc.Call)
    call.server = SimpleNamespace(served=SimpleNamespace(duplex=SimpleNamespace(picture=picture)))
    call.line = SimpleNamespace(up=True, mic=mic)
    asyncio.run(call.watch(Camera()))
    # Twelve frames in a little over a tenth of a second: the first, and those a twentieth of a second on.
    assert made and set(made) == {(48, 64, 3)} and 2 <= len(made) <= 4
    assert 1 < mic.shown[0] <= 12
