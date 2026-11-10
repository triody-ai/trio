"""The client: opens a workload's sessions against a server and writes down when each position arrived.

    python -m omni.bench.client --url http://localhost:8000 --model NAME --workload chat --sessions 32

Only what comes off the wire is timed, so this measures omni, vLLM or anything else that speaks the same API
the same way.  Streaming must be real: a server that sends everything at once is late on every position but
the last.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import time
import uuid
from dataclasses import dataclass, field, replace

import httpx

from .ruler import Record, read
from .workload import Session, Workload


@dataclass
class Run:
    records: list[Record] = field(default_factory=list)
    text: dict[int, str] = field(default_factory=dict)  # what each session said, for the audits
    truncated: dict[int, float] = field(default_factory=dict)
    failed: dict[int, str] = field(default_factory=dict)
    pcm: list[bytes] = field(default_factory=list)  # the first session's audio, to listen to


def _body(w: Workload, model: str, s: Session) -> tuple[str, dict]:
    if w.endpoint == "images":
        return "/v1/images/generations", {"model": model, "prompt": s.input, **w.request}
    if w.endpoint == "speech":
        return "/v1/audio/speech", {"model": model, "input": s.input, **w.request}
    if w.endpoint == "chat":
        system = [{"role": "system", "content": w.system}] if w.system else []
        return "/v1/chat/completions", {"model": model, "messages": system + [{"role": "user", "content": s.input}], "stream": True,
                                        **w.request}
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


async def session(client: httpx.AsyncClient, url: str, model: str, w: Workload, i: int, s: Session, t0: float, run: Run) -> None:
    await asyncio.sleep(max(0.0, t0 + s.at - time.perf_counter()))
    path, body = _body(w, model, s)
    opened = time.perf_counter()
    pos = {"text": 0, "audio": 0, "image": 0}
    said: list[str] = []

    def arrived(stream: str, n: int) -> None:
        if n:
            run.records.append(Record(i, stream, pos[stream], time.perf_counter() - opened, n))
            pos[stream] += n

    try:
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
    samples = memoryview(pcm[: len(pcm) & ~1]).cast("h")
    return len(samples) > 0 and sum(map(abs, samples)) / len(samples) > level


async def call(url: str, w: Workload, i: int, s: Session, t0: float, run: Run) -> None:
    """A call over /v1/realtime: the microphone a frame at a time as a clock gives it, the model's frames written
    down as they come, both at once.  The session's clock starts with the microphone.  A truncate is the caller
    going quiet: the microphone stops, the line stays open, and what still comes is the stop delay."""
    import random

    import websockets

    await asyncio.sleep(max(0.0, t0 + s.at - time.perf_counter()))
    frame, rate, seconds = w.request.get("frame", 1920), w.request.get("rate", 24000), w.request["seconds"]
    noise = random.Random(s.input)  # a room, not a voice: quiet noise, every caller's their own
    session = {k: v for k, v in w.request.items() if k not in ("frame", "rate", "seconds", "voiced")} | {"instructions": s.input}
    heard = 0
    try:
        async with websockets.connect(url.replace("http", "ws", 1) + "/v1/realtime", max_size=None) as ws:
            await ws.send(json.dumps({"type": "session.update", "session": session}))
            while json.loads(await ws.recv()).get("type") != "session.updated":
                pass
            opened = time.perf_counter()

            async def speak() -> None:
                for k in range(int(seconds * rate / frame)):
                    await asyncio.sleep(max(0.0, opened + (k + 1) * frame / rate - time.perf_counter()))  # a frame is given when it is whole
                    if s.truncate is not None and time.perf_counter() - opened >= s.truncate:
                        run.truncated[i] = time.perf_counter() - opened
                        break
                    pcm = b"".join(noise.randrange(-64, 64).to_bytes(2, "little", signed=True) for _ in range(frame))
                    await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()}))
                await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

            speaking = asyncio.ensure_future(speak())
            said = []
            try:
                async for raw in ws:
                    msg = json.loads(raw)
                    if msg["type"] == "response.output_audio.delta":
                        at = time.perf_counter() - opened
                        run.records.append(Record(i, "audio", heard, at))
                        if _voiced(base64.b64decode(msg["delta"]), w.request.get("voiced", 500)):
                            run.records.append(Record(i, "voice", heard, at))  # the frames with someone speaking in them
                        heard += 1
                    elif msg["type"] == "response.output_audio_transcript.delta":
                        said.append(msg["delta"])
                    elif msg["type"] == "error":
                        run.failed[i] = msg["error"]["message"]
                    elif msg["type"] == "response.done":
                        break
            finally:
                speaking.cancel()
            run.text[i] = "".join(said)
    except (OSError, websockets.WebSocketException) as e:
        run.failed[i] = f"{type(e).__name__}: {e}"


async def drive(url: str, model: str, w: Workload, sessions: list[Session]) -> Run:
    run = Run()
    if w.endpoint == "realtime":
        t0 = time.perf_counter()
        await asyncio.gather(*(call(url, w, i, s, t0, run) for i, s in enumerate(sessions)))
        run.records.sort(key=lambda r: (r.session, r.stream, r.pos))
        return run
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=0)
    async with httpx.AsyncClient(limits=limits) as client:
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
    p.add_argument("--set", action="append", default=[], metavar="KEY=JSON", help="a field of every request, over the workload's")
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
    out = {"workload": w.name, "hash": w.hash, "failed": run.failed, **read(run.records, w.clocks, a.sessions, run.truncated)}
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
