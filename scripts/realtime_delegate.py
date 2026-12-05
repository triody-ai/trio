"""A call that hands a task off, driven as taco drives one: the microphone always open, a line said, the task the
model hands off taken as a function call, its result told back, and what the model says of it heard.

The call is a plan of steps, said in order while the microphone sends silence between them:

    say:NAME          LINES/NAME.wav, said into the call as a person would say it, in real time
    quiet:S           S seconds of silence
    until:delegate:S  silence until the model hands a task off, S seconds at most
    until:quiet:S     silence until the model has spoken and stopped, S seconds at most
    tell:TEXT         the last task's result, as a function call's output (`conversation.item.create`)

    python scripts/realtime_delegate.py --lines lines/ --out run/ \\
        say:nanchang until:delegate:15 quiet:5 tell:南昌今天多云，十八到二十四度。 until:quiet:20

What is written to --out: every event with when it came (`events.jsonl`), the call as it was heard (`call.wav`,
the microphone on the left and the model on the right, each where it was on the clock), and what was read of it
(`summary.json`): the tasks handed off, what the model said and when, and how long after each line, and after
each result, its first sound came.  `--expect` exits non-zero unless a task was handed off and the model spoke
after every result it was told.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import time
import wave
from pathlib import Path

import numpy as np
import websockets

#: How long the model says nothing before what it said is taken as over.
SPOKEN_S = 1.5
#: Errors the call goes on after.
GOES_ON = ("not_supported", "invalid_event")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("plan", nargs="+", help="the call's steps, in order (above)")
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--lines", type=Path, required=True, help="a directory of WAVs, mono PCM16 at the rate heard")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--voice")
    p.add_argument("--instructions")
    p.add_argument("--expect", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    summary = asyncio.run(call(a))
    (a.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if a.expect and not (summary["tasks"] and all(t["first_sound_s"] is not None for t in summary["told"])):
        raise SystemExit(1)


class Heard:
    """What came down the line, as it came."""

    def __init__(self, start: float):
        self.start = start
        self.events: list[dict] = []
        self.tasks: list[dict] = []
        self.said: list[dict] = []  # a turn of the model's: when it began and ended, and its words
        self.audio: list[tuple[float, bytes]] = []
        self.done: list[float] = []  # where the server said a turn's sound was all sent
        self.last_sound = -1.0
        self.over = asyncio.Event()

    def now(self) -> float:
        return time.monotonic() - self.start

    def take(self, event: dict) -> None:
        t = self.now()
        kind = event.get("type")
        logged = {k: v for k, v in event.items() if k != "delta" or kind != "response.output_audio.delta"}
        self.events.append({"t": round(t, 3), **logged})
        if kind == "response.output_audio.delta":
            pcm = base64.b64decode(event["delta"])
            self.audio.append((t, pcm))
            if not self.said or t - self.last_sound > SPOKEN_S:
                self.said.append({"start": round(t, 2), "end": round(t, 2), "text": ""})
            self.last_sound = t
            self.said[-1]["end"] = round(t, 2)
        elif kind == "response.output_audio_transcript.delta":
            if not self.said or t - self.last_sound > SPOKEN_S:
                self.said.append({"start": round(t, 2), "end": round(t, 2), "text": ""})
            self.said[-1]["text"] += event["delta"]
        elif kind == "response.output_audio.done":
            self.done.append(round(t, 2))
        elif kind == "response.output_item.done" and event["item"].get("type") == "function_call":
            item = event["item"]
            self.tasks.append({"t": round(t, 2), "call_id": item["call_id"], **json.loads(item["arguments"])})
        elif kind == "response.done" or (kind == "error" and event["error"].get("code") not in GOES_ON):
            self.over.set()

    def first_sound_after(self, t: float) -> float | None:
        return next((round(at - t, 2) for at, _ in self.audio if at >= t), None)


async def call(a) -> dict:
    url = a.url.replace("http", "ws", 1) + "/v1/realtime"
    async with websockets.connect(url, max_size=None) as ws:
        line = json.loads(await ws.recv())["session"]
        rate, frame, said_rate = line["input_audio"]["rate"], line["input_audio"]["frame"], line["output_audio"]["rate"]
        session = {k: v for k, v in (("voice", a.voice), ("instructions", a.instructions)) if v}
        await ws.send(json.dumps({"type": "session.update", "session": session}))
        while (event := json.loads(await ws.recv()))["type"] != "session.updated":
            if event["type"] == "error":
                raise SystemExit(f"refused: {event['error']}")
        heard = Heard(time.monotonic())
        sent: list[tuple[float, bytes]] = []
        lines: list[dict] = []
        told: list[dict] = []

        async def receive() -> None:
            async for message in ws:
                heard.take(json.loads(message))

        async def frames(pcm: bytes) -> None:
            pcm += bytes(-len(pcm) % (2 * frame))
            for k in range(0, len(pcm), 2 * frame):
                # A frame when a microphone would have it, and no sooner.
                due = heard.start + (len(sent) * frame) / rate
                await asyncio.sleep(max(0.0, due - time.monotonic()))
                piece = pcm[k : k + 2 * frame]
                sent.append((heard.now(), piece))
                audio = base64.b64encode(piece).decode()
                await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": audio}))

        silence = bytes(2 * frame)

        async def until(done, most: float) -> None:
            end = heard.now() + most
            while not done() and heard.now() < end and not heard.over.is_set():
                await frames(silence)

        receiving = asyncio.ensure_future(receive())
        try:
            for step in a.plan:
                verb, _, arg = step.partition(":")
                if verb == "say":
                    with wave.open(str(a.lines / f"{arg}.wav")) as f:
                        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, rate):
                            raise SystemExit(f"{arg}.wav is to be mono PCM16 at {rate} Hz")
                        pcm = f.readframes(f.getnframes())
                    begun = heard.now()
                    await frames(pcm)
                    lines.append({"line": arg, "start": round(begun, 2), "end": round(heard.now(), 2)})
                elif verb == "quiet":
                    await until(lambda: False, float(arg))
                elif verb == "until":
                    what, _, most = arg.partition(":")
                    most = float(most or 20)
                    if what == "delegate":
                        n = len(heard.tasks)
                        await until(lambda: len(heard.tasks) > n, most)
                    elif what == "quiet":
                        t0 = heard.now()
                        await until(lambda: heard.last_sound > t0 and heard.now() - heard.last_sound > SPOKEN_S, most)
                    else:
                        raise SystemExit(f"until what? {step}")
                elif verb == "tell":
                    call_id = heard.tasks[-1]["call_id"] if heard.tasks else "call_none"
                    item = {"type": "function_call_output", "call_id": call_id, "output": arg}
                    event = f"told_{len(told)}"
                    await ws.send(json.dumps({"type": "conversation.item.create", "event_id": event, "item": item}))
                    told.append({"t": round(heard.now(), 2), "event_id": event, "call_id": call_id, "output": arg})
                else:
                    raise SystemExit(f"no such step: {step}")
                if heard.over.is_set():
                    break
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            await asyncio.wait_for(heard.over.wait(), 10)
        except asyncio.TimeoutError:
            pass
        finally:
            receiving.cancel()

    with open(a.out / "events.jsonl", "w") as f:
        for e in heard.events:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    _tape(a.out / "call.wav", sent, rate, heard.audio, said_rate)
    for entry in lines:
        entry["first_sound_s"] = heard.first_sound_after(entry["end"])
    for entry in told:
        entry["first_sound_s"] = heard.first_sound_after(entry["t"])
        entry["said_after"] = [s for s in heard.said if s["end"] >= entry["t"]]
    errors = [e["error"] for e in heard.events if e.get("type") == "error"]
    return {
        "lines": lines,
        "tasks": heard.tasks,
        "told": told,
        "said": heard.said,
        "done": heard.done,
        "errors": errors,
    }


def _tape(path: Path, sent, rate: int, audio, said_rate: int) -> None:
    """Both sides of the call on one clock, at the model's rate: the microphone left, the model right."""
    end = max([t for t, _ in sent] + [t for t, _ in audio] + [0.0]) + 2.0
    out = np.zeros((int(end * said_rate) + said_rate, 2), dtype=np.int16)
    for t, pcm in sent:
        x = np.frombuffer(pcm, dtype=np.int16)
        x = np.interp(np.arange(0, len(x), rate / said_rate), np.arange(len(x)), x).astype(np.int16)
        k = int(t * said_rate)
        out[k : k + len(x), 0] = x[: len(out) - k]
    # The model's sound is played from when it came, or from where the last piece left off.
    k = 0
    for t, pcm in audio:
        x = np.frombuffer(pcm, dtype=np.int16)
        k = max(k, int(t * said_rate))
        out[k : k + len(x), 1] = x[: len(out) - k]
        k += len(x)
    with wave.open(str(path), "wb") as f:
        f.setparams((2, 2, said_rate, 0, "NONE", "NONE"))
        f.writeframes(out.tobytes())


if __name__ == "__main__":
    main()
