"""The client: opens a workload's sessions against a server and writes down when each position arrived.

    python -m cesium.bench.client --url http://localhost:8000 --model NAME --workload chat --sessions 32

Only what comes off the wire is timed, so this measures cesium, vLLM or anything else that speaks the same API
the same way.  Streaming must be real: a server that sends everything at once is late on every position but
the last.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import gc
import json
import os
import time
import uuid
from dataclasses import dataclass, field, replace

import httpx

from .ruler import Record, read
from .workload import Session, Workload

#: What a server that asks for a key is asked with: $CESIUM_API_KEY, the server's `cesium serve --api-key`.
KEY = {"Authorization": f"Bearer {os.environ['CESIUM_API_KEY']}"} if os.environ.get("CESIUM_API_KEY") else {}


@dataclass
class Run:
    records: list[Record] = field(default_factory=list)
    text: dict[int, str] = field(default_factory=dict)  # what each session said, for the audits
    truncated: dict[int, float] = field(default_factory=dict)
    failed: dict[int, str] = field(default_factory=dict)
    lag: list[float] = field(default_factory=list)  # a call: how late the client itself gave each frame of microphone
    pcm: list[bytes] = field(default_factory=list)  # the first session's audio, to listen to


def _body(w: Workload, model: str, s: Session) -> tuple[str, dict]:
    if w.endpoint == "videos":
        return "/v1/videos", {"model": model, "prompt": s.input, **w.request}
    if w.endpoint == "images":
        return "/v1/images/generations", {"model": model, "prompt": s.input, **w.request}
    if w.endpoint == "speech":
        return "/v1/audio/speech", {"model": model, "input": s.input, **w.request}
    if w.endpoint == "chat":
        system = [{"role": "system", "content": w.system}] if w.system else []
        return "/v1/chat/completions", {
            "model": model,
            "messages": system + [{"role": "user", "content": s.input}],
            "stream": True,
            **w.request,
        }
    return "/v1/completions", {"model": model, "prompt": s.input, "stream": True, **w.request}


def _deltas(line: str) -> tuple[str, bytes]:
    """The text and the audio of one server-sent line, in OpenAI's shape or vLLM-Omni's (audio in `content`)."""
    if not line.startswith("data: ") or line == "data: [DONE]":
        return "", b""
    chunk = json.loads(line[6:])
    if not chunk.get("choices"):
        return "", b""
    choice = chunk["choices"][0]
    delta = choice.get("delta") or {}
    audio, content = delta.get("audio") or {}, delta.get("content") or choice.get("text") or ""
    if chunk.get("modality") == "audio" and content:
        audio, content = {"data": content}, ""
    pcm = base64.b64decode(audio["data"]) if audio.get("data") else b""
    return content or audio.get("transcript") or "", pcm[44:] if pcm[:4] == b"RIFF" else pcm


class Frames:
    """The frames a fragmented mp4 has brought so far, counted as its bytes come: a frame is played once the
    fragment that holds it is whole, a moof (which counts its samples) and its mdat.  A server that puts several
    frames in a fragment is counted as late as its viewer would see them."""

    def __init__(self):
        self.header = b""  # the next box's, as far as it has come
        self.box, self.left = b"", 0  # the box being read, and how much of it is still to come
        self.moof = b""
        self.samples = 0  # the frames of the fragment whose mdat comes next

    def __call__(self, data: bytes) -> int:
        done = 0
        while data:
            if not self.left:
                take = data[: 8 - len(self.header)]
                self.header, data = self.header + take, data[len(take) :]
                if len(self.header) < 8:
                    break
                self.left, self.box = int.from_bytes(self.header[:4], "big") - 8, self.header[4:]
                self.header, self.moof = b"", b""
                continue
            take = data[: self.left]
            data, self.left = data[len(take) :], self.left - len(take)
            if self.box == b"moof":
                self.moof += take
            if self.left:
                continue
            if self.box == b"moof":
                at = self.moof.find(b"trun")  # its type, flags, then its sample count
                self.samples = int.from_bytes(self.moof[at + 8 : at + 12], "big") if at >= 0 else 1
            elif self.box == b"mdat":
                done, self.samples = done + self.samples, 0
        return done


async def video(client: httpx.AsyncClient, url: str, body: dict, arrived, s: Session, opened: float, run: Run, i: int):
    """A video asked for, then its mp4 read as it plays: every frame a position of `video` when its fragment is
    whole."""
    r = await client.post(url + "/v1/videos", json=body, timeout=600)
    r.raise_for_status()
    frames = Frames()
    async with client.stream("GET", f"{url}/v1/videos/{r.json()['id']}/content", timeout=600) as r:
        r.raise_for_status()
        async for piece in r.aiter_bytes():
            if s.truncate is not None and time.perf_counter() - opened >= s.truncate:
                run.truncated[i] = time.perf_counter() - opened
                break
            arrived("video", frames(piece))


async def session(
    client: httpx.AsyncClient, url: str, model: str, w: Workload, i: int, s: Session, t0: float, run: Run
) -> None:
    await asyncio.sleep(max(0.0, t0 + s.at - time.perf_counter()))
    path, body = _body(w, model, s)
    opened = time.perf_counter()
    pos = {"text": 0, "audio": 0, "image": 0, "video": 0}
    said: list[str] = []

    def arrived(stream: str, n: int) -> None:
        if n:
            run.records.append(Record(i, stream, pos[stream], time.perf_counter() - opened, n))
            pos[stream] += n

    try:
        if w.endpoint == "videos":
            return await video(client, url, body, arrived, s, opened, run, i)
        async with client.stream("POST", url + path, json=body, timeout=600) as r:
            r.raise_for_status()
            if w.endpoint == "images":  # whole or not at all: one position, due when its clock starts
                await r.aread()
                arrived("image", 1)
                return
            stream = r.aiter_bytes() if w.endpoint == "speech" else r.aiter_lines()
            async for piece in stream:
                if s.truncate is not None and time.perf_counter() - opened >= s.truncate:
                    run.truncated[i] = time.perf_counter() - opened
                    break  # leaving the block closes the connection: an HTTP client's truncate
                words, pcm = ("", piece) if w.endpoint == "speech" else _deltas(piece)
                if i == 0:
                    run.pcm.append(pcm)
                said.append(words)
                arrived("text", 1 if words else 0)
                arrived("audio", len(pcm) // 2)
    except httpx.HTTPError as e:
        run.failed[i] = f"{type(e).__name__}: {e}"
    run.text[i] = "".join(said)


def _voiced(pcm: bytes, level: int) -> bool:
    """Whether a frame of PCM16 has a voice in it: its mean magnitude is over `level`.  The model sends a frame
    every frame, silence too, so "the model answered" is the first frame that is not silence."""
    samples = memoryview(pcm[: len(pcm) & ~1]).cast("h")[
        ::32
    ]  # a glance is enough, and the client must not be what is slow
    return len(samples) > 0 and sum(map(abs, samples)) / len(samples) > level


# A byte of noise as a sample of PCM16 under 64, its low byte and its high.
_LOW = bytes(((b & 127) - 64) & 255 for b in range(256))
_HIGH = bytes(255 * ((b & 127) < 64) for b in range(256))


def quiet_room(who: str, samples: int) -> bytes:
    """A quiet room, PCM16: noise under 64, `who`'s own.  The library makes it, a call's worth at once: made a
    sample at a time here, sixty-four callers' rooms took longer than their calls take to be picked up."""
    import random

    raw, pcm = random.Random(who).randbytes(samples), bytearray(2 * samples)
    pcm[0::2], pcm[1::2] = raw.translate(_LOW), raw.translate(_HIGH)
    return bytes(pcm)


def _microphone(w: Workload, s: Session) -> list[str]:
    """The call's microphone, a message a chunk (a frame unless the workload says less): the workload's clip (a
    mono PCM16 wav, the same for every caller), or with none a quiet room, each caller's own."""
    import wave

    frame, rate, seconds = w.request.get("frame", 1920), w.request.get("rate", 24000), w.request["seconds"]
    chunk = w.request.get("chunk", frame)
    samples = int(seconds * rate / frame) * frame
    if w.request.get("clip"):
        with wave.open(w.request["clip"]) as f:
            pcm = f.readframes(samples)
        pcm += bytes(2 * samples - len(pcm))
    else:
        pcm = quiet_room(s.input, samples)
    return [
        json.dumps(
            {"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm[2 * k : 2 * (k + chunk)]).decode()}
        )
        for k in range(0, samples, chunk)
    ]


CALL = (
    "frame",
    "rate",
    "seconds",
    "voiced",
    "clip",
    "settle",
    "grace",
    "chunk",
    "listens",
)  # the request's fields that are the client's own


async def call(url: str, w: Workload, i: int, s: Session, t0: float, run: Run, mic: list[str]) -> None:
    """A call over /v1/realtime: the microphone a frame at a time as a clock gives it, the model's frames written
    down as they come, both at once.  The line is opened when the session comes in; its clock, the microphone's,
    starts `settle` seconds later (the ring before anyone picks up: the model reads its system prompt), at the
    same instant for calls that came in together, as a server slicing PCM on one clock has them.  A truncate is
    the caller going quiet: the microphone stops, the line stays open, and what still comes is the stop delay."""
    import websockets

    await asyncio.sleep(max(0.0, t0 + s.at - time.perf_counter()))
    rate = w.request.get("rate", 24000)
    period = w.request.get("chunk", w.request.get("frame", 1920)) / rate  # the microphone's: a message every so long
    session = {k: v for k, v in w.request.items() if k not in CALL} | {"instructions": s.input}
    opened = t0 + s.at + w.request.get("settle", 0.0)
    heard = 0
    try:
        keyed = {"additional_headers": KEY} if KEY else {}
        async with websockets.connect(url.replace("http", "ws", 1) + "/v1/realtime", max_size=None, **keyed) as ws:
            await ws.send(json.dumps({"type": "session.update", "session": session}))
            while (msg := json.loads(await ws.recv())).get("type") != "session.updated":
                if msg.get("type") == "error":  # refused at the door: the reason in a word, where the server gives one
                    run.failed[i] = f"refused: {msg['error'].get('code') or msg['error']['message']}"
                    return
            opened = max(opened, time.perf_counter())

            clock = [opened]  # when the call's first frame starts: the server may ask for it later

            async def speak() -> None:
                for k, frame in enumerate(mic):
                    await asyncio.sleep(
                        max(0.0, clock[0] + (k + 1) * period - time.perf_counter())
                    )  # a frame is given when it is whole
                    if s.truncate is not None and time.perf_counter() - clock[0] >= s.truncate:
                        run.truncated[i] = time.perf_counter() - clock[0]
                        break
                    run.lag.append(time.perf_counter() - clock[0] - (k + 1) * period)
                    await ws.send(frame)
                await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

            speaking = asyncio.ensure_future(speak())
            said = []
            before = 0.0  # how long before the call's own frames the server's begin, once it has said
            # The line is given a few seconds past the call's length to say it is done; a server that never does
            # is hung up on, and the records say what came.
            try:
                while True:
                    try:
                        raw = await asyncio.wait_for(
                            ws.recv(),
                            max(0.0, clock[0] + len(mic) * period + w.request.get("grace", 5.0) - time.perf_counter()),
                        )
                    except asyncio.TimeoutError:
                        run.failed.setdefault(i, "the line stayed open past the end of the call")
                        break
                    except websockets.ConnectionClosed:
                        break
                    msg = json.loads(raw)
                    if (
                        msg["type"] == "session.updated"
                        and "frame_early_ms" in msg.get("session", {})
                        and w.request.get("listens")
                    ):
                        # The server says the call's frames wait for it and need not.  A caller that listens (the
                        # workload says whether these do; most clients will not) starts them that much later from
                        # here.  They are the call's own frames still, and the clock they are read against moves
                        # with them.
                        clock[0] += msg["session"]["frame_early_ms"] / 1e3
                    elif msg["type"] == "session.updated" and "audio_start_ms" in msg.get("session", {}):
                        # The server cut its frames to its own beat and put silence before the call's audio: its
                        # frame k ends that much before the call's own, and is due when the call had sent that
                        # far, a whole message at a time.  Without this the ruler would read the server early.
                        before = (-msg["session"]["audio_start_ms"] / 1e3) // period * period
                    elif msg["type"] == "response.output_audio.delta":
                        at = time.perf_counter() - clock[0] + before
                        run.records.append(Record(i, "audio", heard, at))
                        if s.truncate is not None and _voiced(
                            base64.b64decode(msg["delta"]), w.request.get("voiced", 500)
                        ):
                            run.records.append(
                                Record(i, "voice", heard, at)
                            )  # the frames with someone speaking in them
                        heard += 1
                    elif msg["type"] == "response.output_audio_transcript.delta":
                        said.append(msg["delta"])
                    elif msg["type"] == "error":
                        run.failed[i] = msg["error"]["message"]
                    elif msg["type"] == "response.done":
                        break
            finally:
                if speaking.done() and not speaking.cancelled() and speaking.exception() is not None:
                    run.failed[i] = f"microphone: {speaking.exception()!r}"
                speaking.cancel()
            run.text[i] = "".join(said)
    except (OSError, websockets.WebSocketException) as e:
        run.failed[i] = f"{type(e).__name__}: {e}"


async def drive(url: str, model: str, w: Workload, sessions: list[Session]) -> Run:
    """The workload's sessions against a server, and what came back.  The collector is off meanwhile: a pause of
    the client's own (tens of milliseconds, once its records are many) reads as every session late together."""
    was = gc.isenabled()
    gc.disable()
    try:
        return await _drive(url, model, w, sessions)
    finally:
        if was:
            gc.enable()


async def _drive(url: str, model: str, w: Workload, sessions: list[Session]) -> Run:
    run = Run()
    if w.endpoint == "realtime":
        # The microphones are made before the calls' time starts: what a room takes to make is the client's,
        # and taken out of a call's `settle` it has the callers speak while the model still reads its prompt.
        shared = _microphone(w, sessions[0]) if w.request.get("clip") else None
        mics = [shared or _microphone(w, s) for s in sessions]
        t0 = time.perf_counter()
        await asyncio.gather(*(call(url, w, i, s, t0, run, mic) for (i, s), mic in zip(enumerate(sessions), mics)))
        run.records.sort(key=lambda r: (r.session, r.stream, r.pos))
        return run
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=0)
    async with httpx.AsyncClient(limits=limits, headers=KEY) as client:
        t0 = time.perf_counter()
        await asyncio.gather(*(session(client, url, model, w, i, s, t0, run) for i, s in enumerate(sessions)))
    run.records.sort(key=lambda r: (r.session, r.stream, r.pos))
    return run


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--model", required=True)
    p.add_argument("--workload", default="chat")
    p.add_argument("--sessions", type=int, default=32)
    p.add_argument("--records", help="write every record here, a JSON object a line")
    p.add_argument("--wav", help="write the first session's audio here")
    p.add_argument(
        "--set", action="append", default=[], metavar="KEY=JSON", help="a field of every request, over the workload's"
    )
    p.add_argument("--text", nargs="+", help="the inputs, in place of the workload's")
    p.add_argument("--system", help="a system message before every input (chat)")
    a = p.parse_args(argv)
    w = Workload.load(a.workload)
    request = w.request | {k: json.loads(v) for k, v in (kv.split("=", 1) for kv in a.set)}
    w = replace(w, request=request, inputs=tuple(a.text or w.inputs), system=a.system)
    run = asyncio.run(drive(a.url, a.model, w, w.sessions(a.sessions, uuid.uuid4().hex)))
    if a.wav and run.pcm:
        import wave

        with wave.open(a.wav, "wb") as f:
            f.setparams((1, 2, int(w.clocks["audio"].rate), 0, "NONE", "NONE"))
            f.writeframes(b"".join(run.pcm))
    if a.records:
        with open(a.records, "w") as f:
            f.writelines(json.dumps(r.json()) + "\n" for r in run.records)
    out = {
        "workload": w.name,
        "hash": w.hash,
        "failed": run.failed,
        **read(run.records, w.clocks, a.sessions, run.truncated),
    }
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
