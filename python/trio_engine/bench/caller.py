"""The caller: a table of calls (arrivals.py) dialled into a realtime server, open loop, every byte timed.

    python -m trio_engine.bench.caller --wire trio --url ws://127.0.0.1:8000 --table load-128.json \\
        --clip mic24k.wav --out RUN/

One client for every server: what differs is the wire (`WIRES`), a few lines each, never the clock or the
arithmetic.  Three rules, each a bug an earlier driver had:

* No barrier.  The parent fixes one start on CLOCK_MONOTONIC (the machine's, not a process's) and every worker
  dials its calls at start + `at`.  A worker that dies takes its own calls with it and nobody waits on it.
* Nothing is kept in memory that a crash would lose: a call's record is a line of its worker's file the moment
  the call is over.  The run says how many calls it was given; the reader counts what is missing as failed.
* The caller times itself.  Every frame records when it was due, when its send began and when it ended; a run
  whose sends were late measured the caller, and the reader throws it out.  The collector is off, the
  microphone is encoded before the start, and an audio packet is counted from its base64 length, not decoded.

A call is dialled at its time, says hello, and its clock starts when the server picks it up: packet k of its
microphone is sent when it is whole, at pick-up + (k + 1) packets.  AmphionLive uses 80 ms packets on both systems.
Other wires use 20 ms packets as in WebRTC's Opus, whatever the model's frame size.
The server decides how to assemble frames.  A model that hands tasks off (`response.output_item.done`, a function call) is
given each result back `--task` seconds after it asked, as a client that does the task would
(`conversation.item.create`), and the server says when the result went in (`conversation.item.created`); with
`--camera` every call shows the camera's picture once a second (`input_image_buffer.append`), as the vendor's
client does.  When the microphone ends, the call hangs up as soon as it is whole by the
reader's rule (every unit answered; every frame back but the last DEFICIT, or the last packet's worth), or
after `--drain` seconds, whichever comes first: every server is held exactly as long as it needs, and none
longer because it never sends what the reader does not ask of it.  At the table's `until` the calls still on
the line, none of them measured, are hung up on (`cut`).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import gc
import json
import math
import multiprocessing as mp
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import websockets

from . import arrivals

try:  # a third of json's time to make and read an event: the caller's own time is what it must not measure
    from orjson import dumps, loads
except ImportError:  # the same bytes on the wire, slower

    def dumps(o) -> bytes:
        return json.dumps(o, separators=(",", ":")).encode()

    loads = json.loads


#: Frames a paced call may still be owed at hang-up and be whole: what a server had not yet stepped when the
#: microphone ended (vLLM-Omni's bar).  One that sends several frames a packet may owe a packet's worth.
DEFICIT = 4
#: Seconds of microphone a message, on every wire.
PACKET_S = 0.020


def units_owed(packets: int, packet: int, per: int, ms: float, rate: int) -> int:
    """Units of `per` samples a call of `packets` packets is owed: those whose last sample it sent, cut where
    the server said its units begin (`ms`, its `audio_start_ms`: silence put before the call's audio
    negative), as the reader counts them (goodcall.united)."""
    return max(0, (packets * packet - round(ms * rate / 1000)) // per)


@dataclass(frozen=True)
class Wire:
    """How one server is spoken to.  `heard` maps an event to ("audio", samples), ("unit", index), ("shift",
    ms: the silence the server put before the call's audio, which moves its units), ("task", call id: a task
    the model handed off), ("told", call id: its result went in) or ("error", text); anything else is
    ignored."""

    name: str
    query: str  # after the URL's path
    rate: int  # microphone samples a second
    packet: int  # microphone samples a message
    paced: bool  # a frame of voice back for every frame in: the call is owed len(mic) // frame frames
    frame: int  # output samples a frame, of a paced wire
    unit: float  # seconds of microphone a unit, of a wire that answers units (0: none)
    text: bool = True  # its messages are JSON text; else binary, which `listener` reads
    #: Frames of microphone a paced server reads as the past and answers nothing for, from the call's first: its
    #: frame k answers the microphone's k + skips, which the call says as a shift (`goodcall.last_packet`).
    skips: int = 0

    def hello(self, voice: str, persona: str) -> list[bytes]:
        raise NotImplementedError

    def packets(self, mic: np.ndarray, n: int) -> list[bytes]:
        """The first `n` microphone messages, prepared before the call starts."""
        return [self.append(k, mic[k * self.packet : (k + 1) * self.packet]) for k in range(n)]

    def listener(self):
        """A call's reader of what the server sends it, as events: one a call, for a wire whose reading keeps
        state."""
        return loads

    def picked(self, ev: dict) -> bool:
        raise NotImplementedError

    def refused(self, ev: dict) -> str | None:
        if ev.get("type") == "error":
            e = ev.get("error") or {}
            return str(e.get("code") or e.get("message") or "error")
        return None

    def append(self, k: int, pcm16: np.ndarray) -> bytes:
        return dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm16.tobytes()).decode()})

    def bye(self) -> list[bytes]:
        return []

    def result(self, call_id: str, output: str) -> bytes:
        return dumps({"type": "conversation.item.create",
                      "item": {"type": "function_call_output", "call_id": call_id, "output": output}})  # fmt: skip

    def shown(self, image: str) -> bytes:
        return dumps({"type": "input_image_buffer.append", "image": image})

    def heard(self, ev: dict) -> tuple[str, object] | None:
        kind = ev.get("type")
        if kind in ("response.output_audio.delta", "response.audio.delta"):
            return "audio", b64_bytes(ev.get("delta") or "") // 2
        if kind == "error":
            return "error", json.dumps(ev.get("error"))[:300]
        return None


def b64_bytes(s: str) -> int:
    """The bytes a base64 string holds, without decoding it."""
    return len(s) * 3 // 4 - s[-2:].count("=") if s else 0


class Trio(Wire):
    """trio's /v1/realtime (calls.py): PCM16 at the model's rate, picked up by the `session.updated` that names
    the voice (its greeting, `session.created`, is not), goodbye a `commit`.  A model that answers units says
    `trio.unit.done`; the silence its beat put before the call's audio is `audio_start_ms`."""

    def hello(self, voice, persona):
        return [dumps({"type": "session.update", "session": {"voice": voice, "instructions": persona}})]

    def picked(self, ev):
        return ev.get("type") == "session.updated" and "voice" in (ev.get("session") or {})

    def bye(self):
        return [dumps({"type": "input_audio_buffer.commit"})]

    def heard(self, ev):
        kind = ev.get("type")
        if kind == "trio.unit.done":
            return "unit", ev["unit"]
        if kind == "session.updated" and "audio_start_ms" in (ev.get("session") or {}):
            return "shift", ev["session"]["audio_start_ms"]
        item = ev.get("item") or {}
        if kind == "response.output_item.done" and item.get("type") == "function_call":
            return "task", item["call_id"]
        if kind == "conversation.item.created" and item.get("type") == "function_call_output":
            return "told", item["call_id"]
        return super().heard(ev)


class VllmOmni(Wire):
    """vLLM-Omni's duplex /v1/realtime, as its own PersonaPlex load driver speaks it (personaplex_realtime_duplex.py
    at e9f3873): float32 frames, picked up by `session.created`, goodbye `session.close`."""

    model = "nvidia/personaplex-7b-v1"

    def hello(self, voice, persona):
        session = {
            "model": self.model,
            "modalities": ["audio", "text"],
            "input_audio_format": "pcm_f32le",
            "output_audio_format": "pcm16",
            "voice": voice if voice.endswith(".pt") else voice + ".pt",
            "instructions": persona,
            "turn_detection": None,
            "extra_body": {"auto_response": True},
        }
        return [dumps({"type": "session.update", "session": session})]

    def picked(self, ev):
        return ev.get("type") == "session.created"

    def append(self, k, pcm16):
        f32 = (pcm16.astype("<f4") / 32768.0).tobytes()
        return dumps(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(f32).decode(),
                "format": "pcm_f32le",
                "sample_rate_hz": self.rate,
                "duration_ms": round(1000 * self.packet / self.rate),
            }
        )

    def bye(self):
        return [dumps({"type": "session.close"})]


class Haru(VllmOmni):
    """Both servers return frame zero in response to a discarded first append."""

    model = "higurashi-ai/Haru-4B"

    def hello(self, voice, persona):
        session = {
            "model": self.model,
            "modalities": ["audio", "text"],
            "input_audio_format": "pcm_f32le",
            "output_audio_format": "pcm16",
            "instructions": persona,
            "turn_detection": None,
            "temperature": 0.7,
            "extra_body": {"auto_response": True, "dry": False, "top_k": 25},
        }
        return [dumps({"type": "session.update", "session": session})]

    async def prime(self, ws, parse):
        await ws.send(self.append(0, np.zeros(self.frame, dtype="<i2")), text=True)
        while True:
            event = parse(await ws.recv())
            if why := self.refused(event):
                raise ValueError(why)
            heard = self.heard(event)
            if heard and heard[0] == "audio":
                if heard[1] != self.frame:
                    raise ValueError("expected one Haru frame at startup")
                return


class SglangOmni(Wire):
    """SGLang-Omni's /v1/realtime for MiniCPM-o (its benchmarks/duplex/client.py at ae65c7c): every event has an
    `event_id`, audio is PCM16 at 16 kHz in packets numbered and dated (`sglang.seq`, `t_start_ms`),
    picked up by `session.updated`, a unit answered is `sglang.unit.done` dated by its media time, goodbye
    `sglang.input_audio.end` then `session.close`.  No voice: the server's own reference recording."""

    def hello(self, voice, persona):
        return [dumps({"type": "session.update", "event_id": "s0", "session": {"output_modalities": ["audio"]}})]

    def picked(self, ev):
        return ev.get("type") == "session.updated"

    def append(self, k, pcm16):
        ms = 1000 * k * self.packet / self.rate
        return dumps(
            {
                "type": "input_audio_buffer.append",
                "event_id": f"a{k}",
                "audio": base64.b64encode(pcm16.tobytes()).decode(),
                "sglang": {"seq": k, "t_start_ms": ms},
            }
        )

    def bye(self):
        return [dumps({"type": "sglang.input_audio.end", "event_id": "e0"}),
                dumps({"type": "session.close", "event_id": "c0"})]  # fmt: skip

    def heard(self, ev):
        if ev.get("type") == "sglang.unit.done":
            media = ev["sglang"]["media_time"]
            if media["duration_ms"] <= 0:
                return None
            return "unit", round(media["t_start_ms"] / 1000 / self.unit)
        return super().heard(ev)


#: What a task's result says, given back (`--task`): a sentence, as the vendor's harness gives one.
RESULT = "The weather in Singapore is sunny and 31 degrees."


class SglangAmphion(SglangOmni):
    def hello(self, voice, persona):
        session = {"output_modalities": ["audio"], "sglang": {"voice": voice}}
        if persona:
            session["instructions"] = persona
        return [dumps({"type": "session.update", "event_id": "s0", "session": session})]


class Kyutai(Wire):
    """kyutai's own Moshi server (`python -m moshi.server`, moshi 0.2.13), as its client speaks it: a call a
    connection on /api/chat, every message binary, a kind byte and then Ogg Opus at 24 kHz both ways (1 audio,
    2 text), picked up by its handshake (0), goodbye the socket closed.  Its Opus writer, sphn's, makes a page
    of 40 ms: a message every 20 ms carries what the writer has made by then, every other one nothing, and the
    page that completes a frame of 80 ms leaves with the packet that completes it.  The server reads a call's
    first frame as the past and answers it with nothing (`skips`).  It takes one call at a time: the next waits
    for the line, unanswered."""

    def hello(self, voice, persona):
        return []

    def picked(self, ev):
        return ev.get("type") == "kyutai.handshake"

    def refused(self, ev):
        return None

    def packets(self, mic, n):
        import sphn

        writer = sphn.OpusStreamWriter(self.rate)
        out = []
        for k in range(n):
            pcm = mic[k * self.packet : (k + 1) * self.packet].astype(np.float32) / 32768.0
            page = writer.append_pcm(pcm)
            out.append(b"\x01" + page if len(page) else b"")
        return out

    def listener(self):
        import sphn

        reader = sphn.OpusStreamReader(self.rate)

        def parse(raw: bytes) -> dict:
            kind, body = raw[:1], raw[1:]
            if kind == b"\x00":
                return {"type": "kyutai.handshake"}
            if kind == b"\x01":
                return {"type": "kyutai.audio", "samples": int(reader.append_bytes(body).shape[-1])}
            if kind == b"\x02":
                return {"type": "kyutai.text", "text": body.decode(errors="replace")}
            return {}

        return parse

    def heard(self, ev):
        if ev.get("type") == "kyutai.audio" and ev["samples"]:
            return "audio", ev["samples"]
        return None


PERSONAPLEX = dict(rate=24_000, packet=round(24_000 * PACKET_S), paced=True, frame=1920, unit=0.0)
MINICPM_O = dict(rate=16_000, packet=round(16_000 * PACKET_S), paced=False, frame=0, unit=1.0)
AMPHION = dict(rate=16_000, packet=1280, paced=False, frame=0, unit=0.080)
WIRES: dict[str, Wire] = {
    **{
        name: Haru(
            name, f"?duplex=1&model={Haru.model}&autostart=0", rate=24000, packet=3200, paced=True, frame=3200, unit=0.0
        )
        for name in ("trio-haru", "vllm-omni-haru")
    },
    "trio-amphionlive": SglangAmphion("trio-amphionlive", "", **AMPHION),
    "sglang-amphionlive": SglangAmphion("sglang-amphionlive", "", **AMPHION),
    "trio": Trio("trio", "", **PERSONAPLEX),
    "trio-moshi": Trio("trio-moshi", "", **PERSONAPLEX),
    "kyutai": Kyutai("kyutai", "", **PERSONAPLEX, text=False, skips=1),
    "vllm-omni": VllmOmni("vllm-omni", f"?duplex=1&model={VllmOmni.model}&autostart=0", **PERSONAPLEX),
    "trio-minicpm-o": Trio("trio-minicpm-o", "", **MINICPM_O),
    "sglang-omni": SglangOmni("sglang-omni", "", **MINICPM_O),
}


def microphone(path: str, rate: int) -> np.ndarray:
    """A mono PCM16 wav at the wire's rate, as int16."""
    with wave.open(path) as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, rate):
            raise SystemExit(f"{path}: want mono PCM16 at {rate} Hz")
        return np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")


@dataclass(frozen=True)
class Plan:
    wire: str
    url: str
    clip: str
    voice: str
    persona: str
    drain: float
    start: float  # CLOCK_MONOTONIC: when the run's second 0 is
    calls: list  # [(index, arrivals.Call)]
    out: str
    until: float  # seconds after the start: who is still on the line is hung up on
    task: float | None = None  # seconds a task takes before its result is given back; None: never given
    camera: str | None = None  # an image in base64 the camera shows once a second; None: no camera


def r4(x: float) -> float:
    return round(x, 4)


async def dial(plan: Plan, wire: Wire, packets: list[bytes], i: int, c: arrivals.Call, out) -> None:
    t = lambda: time.monotonic() - plan.start  # noqa: E731
    rec: dict = {"call": i, "at": c.at, "seconds": c.seconds, "measured": c.measured}
    sends, audio, units, shifts, errors, hearings = [], [], [], [], [], []
    tasks, given, told = [], [], []  # (call id, when): a task asked, its result given back, gone in
    owed = int(c.seconds * wire.rate) // wire.packet  # packets of microphone
    await asyncio.sleep(max(0.0, plan.start + c.at - time.monotonic()))
    rec["dialled"] = r4(t())
    try:
        # websockets 15+ otherwise sends even localhost through macOS system proxies.
        from urllib.parse import urlsplit

        local = urlsplit(plan.url).hostname in ("127.0.0.1", "::1", "localhost")
        options = {"proxy": None} if local and int(websockets.__version__.split(".")[0]) >= 15 else {}
        async with websockets.connect(
            plan.url + wire.query,
            max_size=None,
            compression=None,
            ping_interval=None,
            open_timeout=60,
            close_timeout=5,
            **options,
        ) as ws:
            if isinstance(wire, SglangAmphion):
                greeting = loads(await asyncio.wait_for(ws.recv(), 5))
                if greeting.get("type") != "session.created":
                    rec["refused"] = wire.refused(greeting) or "missing session.created"
                    return
            for m in wire.hello(plan.voice, plan.persona):
                await ws.send(m, text=True)
            parse = wire.listener()
            async with asyncio.timeout(120):
                while True:
                    ev = parse(await ws.recv())
                    if (why := wire.refused(ev)) is not None:
                        rec["refused"] = why
                        return
                    if wire.picked(ev):
                        break
                if isinstance(wire, Haru):
                    # Include prompt latency in ringing, not the steady-state p99.
                    rec["created"] = r4(t())
                    await wire.prime(ws, parse)
            picked = time.monotonic()
            rec["picked"] = r4(picked - plan.start)
            if wire.skips:  # the frames it lets go, said as a server that says so would
                shifts.append((r4(t()), 1000 * wire.skips * wire.frame / wire.rate))
            frames_owed = owed * wire.packet // wire.frame if wire.paced else 0
            per = round(wire.unit * wire.rate)
            done = asyncio.Event()
            got, big, said = [0], [0], [0.0]  # samples heard; the most a message brought; the server's shift

            async def give(call_id: str) -> None:  # the task is done: its result goes back
                await asyncio.sleep(plan.task)
                await ws.send(wire.result(call_id, RESULT), text=True)
                given.append((call_id, r4(t())))

            def answered() -> None:  # every unit owed, where the server says its units begin
                if wire.unit and len(units) >= units_owed(owed, wire.packet, per, said[0], wire.rate):
                    done.set()

            async def hear() -> None:
                async for raw in ws:
                    ev = parse(raw)
                    h = wire.heard(ev)
                    if h is None:
                        continue
                    now = r4(t())
                    if h[0] == "audio" and h[1]:
                        audio.append((now, h[1]))
                        got[0], big[0] = got[0] + h[1], max(big[0], h[1])
                        # Whole by the reader's rule: hung up on at once, as one that answers every frame is.
                        if (
                            frames_owed
                            and got[0] >= (frames_owed - max(DEFICIT, -(-big[0] // wire.frame))) * wire.frame
                        ):
                            done.set()
                    elif h[0] == "unit":
                        units.append((h[1], now))
                        answered()
                    elif h[0] == "shift":
                        shifts.append((now, h[1]))
                        said[0] = h[1]
                        answered()
                    elif h[0] == "task":
                        tasks.append((h[1], now))
                        if plan.task is not None:
                            hearings.append(asyncio.ensure_future(give(h[1])))
                    elif h[0] == "told":
                        told.append((h[1], now))
                    elif h[0] == "error":
                        errors.append((now, h[1]))

            hearing = asyncio.ensure_future(hear())
            hearings.append(hearing)
            period = wire.packet / wire.rate
            every = round(1 / period)  # packets a second: what the camera shows goes with the first of each
            for k in range(owed):
                due = picked + (k + 1) * period
                await asyncio.sleep(max(0.0, due - time.monotonic()))
                began = time.monotonic()
                if plan.camera is not None and k % every == 0:
                    await ws.send(wire.shown(plan.camera), text=True)
                if packets[k]:
                    await ws.send(packets[k], text=wire.text)
                sends.append((r4(due - plan.start), r4(began - plan.start), r4(time.monotonic() - plan.start)))
                if hearing.done():
                    break
            if not (frames_owed or wire.unit):
                done.set()
            answered()
            try:
                await asyncio.wait_for(done.wait(), plan.drain)
            except TimeoutError:
                pass
            rec["drained"] = r4(t())
            for m in wire.bye():
                await ws.send(m, text=wire.text)
            hearing.cancel()
    except asyncio.CancelledError:
        rec["cut"] = True
    except websockets.InvalidStatus as e:  # refused before the line opened (HTTP 503 at a door)
        rec["refused"] = f"http {e.response.status_code}"
    except (OSError, TimeoutError, websockets.WebSocketException) as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        for h in hearings:  # what ended the call's listening or giving, if not its hanging up, is its error
            if h.done() and not h.cancelled() and h.exception() is not None:
                rec.setdefault("error", f"listening: {type(h.exception()).__name__}: {h.exception()}"[:300])
            h.cancel()
        rec.update(sends=sends, audio=audio, units=units, shifts=shifts, errors=errors, ended=r4(t()))
        if tasks:
            rec.update(tasks=tasks, given=given, told=told)
        out.write(dumps(rec) + b"\n")
        out.flush()


async def stalls(plan: Plan, every: float, seen: list) -> None:
    """How late the worker's loop wakes: a sleep of `every` that takes longer is the loop busy or the process
    stopped.  The sends say it too; this says it when no send was due."""
    while True:
        a = time.monotonic()
        await asyncio.sleep(every)
        seen.append(time.monotonic() - a - every)


def prepare_packets(wire: Wire, clip: str, calls: list) -> dict[int, list[bytes]]:
    """A single WAV is shared. A directory assigns <global call index>.wav before worker sharding."""

    def encode(path, seconds):
        mic = microphone(str(path), wire.rate)
        if not len(mic):
            raise SystemExit(f"{path}: empty microphone")
        n = int(seconds * wire.rate) // wire.packet
        return wire.packets(np.tile(mic, max(1, math.ceil(n * wire.packet / len(mic)))), n)

    root = Path(clip)
    if root.is_dir():
        return {i: encode(root / f"{i}.wav", c.seconds) for i, c in calls}
    shared = encode(root, max((c.seconds for _, c in calls), default=0.0))
    return dict.fromkeys((i for i, _ in calls), shared)


def worker(plan: Plan) -> None:
    import uvloop

    wire = WIRES[plan.wire]
    packets = prepare_packets(wire, plan.clip, plan.calls)
    gc.collect()
    gc.freeze()
    gc.disable()

    async def main() -> None:
        late: list[float] = []
        watch = asyncio.ensure_future(stalls(plan, 0.01, late))
        with open(plan.out, "wb") as out:
            calls = [asyncio.ensure_future(dial(plan, wire, packets[i], i, c, out)) for i, c in plan.calls]
            _, left = await asyncio.wait(calls, timeout=max(0.0, plan.start + plan.until - time.monotonic()))
            for task in left:
                task.cancel()
            await asyncio.gather(*left, return_exceptions=True)
        watch.cancel()
        x = np.array(late or [0.0]) * 1e3
        loop = {"p50": round(float(np.percentile(x, 50)), 2), "p99": round(float(np.percentile(x, 99)), 2)}
        where = Path(plan.out).with_name(Path(plan.out).name.replace("calls-", "loop-").replace(".jsonl", ".json"))
        where.write_text(json.dumps({**loop, "max": round(float(x.max()), 2)}))

    uvloop.run(main())


def run(a: argparse.Namespace) -> int:
    about, calls = arrivals.load(a.table)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("calls-*.jsonl*")) or (out / "run.json").exists():
        raise SystemExit(f"{out}: already holds a run")
    peak, ends = 0, []
    for c in calls:  # the most calls open at once, were every call let in
        ends = [e for e in ends if e > c.at] + [c.at + c.seconds]
        peak = max(peak, len(ends))
    k = a.workers or max(2, math.ceil(peak / a.per_worker))
    start = time.monotonic() + a.lead
    camera = base64.b64encode(Path(a.camera).read_bytes()).decode() if a.camera else None
    plans = [
        Plan(a.wire, a.url, a.clip, a.voice, a.persona, a.drain, start,
             [(i, c) for i, c in enumerate(calls) if i % k == j], str(out / f"calls-{j}.jsonl"),
             about.get("until", math.inf), a.task, camera)
        for j in range(k)
    ]  # fmt: skip
    meta = {
        "table": about | {"path": a.table, "calls": len(calls), "measured": sum(c.measured for c in calls)},
        "wire": a.wire,
        "packet": WIRES[a.wire].packet,
        "url": a.url,
        "clip": a.clip,
        "voice": a.voice,
        "persona": a.persona,
        "drain": a.drain,
        "task": a.task,
        "camera": a.camera,
        "peak": peak,
        "workers": k,
        "note": dict(kv.split("=", 1) for kv in a.note),
        "started": time.time() + a.lead,
    }
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(p,)) for p in plans]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    meta["exit"] = [p.exitcode for p in procs]
    meta["ended"] = time.time()
    # Written once the run is over, and whole: a directory without it is a run that was stopped, not a run.
    (out / "run.json.tmp").write_text(json.dumps(meta, indent=1))
    (out / "run.json.tmp").rename(out / "run.json")
    return max(abs(c or 0) for c in meta["exit"])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--wire", choices=sorted(WIRES), required=True)
    p.add_argument("--url", required=True, help="ws://host:port/v1/realtime")
    p.add_argument("--table", required=True, help="arrivals.py's table")
    p.add_argument(
        "--clip",
        required=True,
        help="the microphone: looped mono PCM16 at the wire's rate, one WAV or a directory of <call index>.wav",
    )
    p.add_argument("--voice")
    p.add_argument("--persona")
    p.add_argument("--drain", type=float, default=5.0, help="seconds a call waits for what it is owed")
    p.add_argument("--task", type=float, help="seconds a task the model hands off takes, its result then given back")
    p.add_argument("--camera", help="an image (a JPEG, a PNG) every call's camera shows, once a second")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=0, help="processes; 0: one for every --per-worker calls at the peak")
    p.add_argument("--per-worker", type=int, default=24)
    p.add_argument("--lead", type=float, default=3.0, help="seconds from now to the run's second 0")
    p.add_argument("--note", action="append", default=[], metavar="KEY=VALUE")
    args = p.parse_args(argv)
    amphion = args.wire.endswith("-amphionlive")
    if args.voice is None:
        args.voice = "" if args.wire.endswith("-haru") else ("serena" if amphion else "NATF2")
    if args.persona is None:
        args.persona = "" if amphion or args.wire.endswith("-haru") else "You are a concise and helpful assistant."
    sys.exit(run(args))


if __name__ == "__main__":
    main()
