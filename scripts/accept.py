"""On time, or refused: the sentence a server in production is held to (plan/PRODUCTION.md), put to one that is
running calls.

    cesium serve nvidia/personaplex-7b-v1 --sessions 64 &
    python scripts/accept.py --calls 80                       # more calls than it holds
    python scripts/accept.py --calls 64 --then 64 --after 25  # a second wave while the first is talking
    python scripts/accept.py --calls 64 --then 64 --after 25 --then-settle 0  # and speaking as it picks up
    python scripts/accept.py --calls 64 --scrape 5            # with /metrics read five times a second
    python scripts/accept.py --calls 64 --seconds 3600        # an hour of calls

Calls are made as `cesium bench` makes them (the `call` workload, callers out of step with `--spread`), and read
by the same ruler.  Every caller is in the same quiet room and sends 20 ms of it at a time, as the playground
does: a room each would be the client's work while another wave talks, and a client that sends a whole frame at
a time waits out its phase with the server's beat, up to a frame, which is its own lateness and not the
server's (`--message-ms 80` to see it).  What is said of a run:

- how many calls were let in, and how many refused, by the door's reason;
- of the calls let in, how many were on time at each of the ruler's tolerances, and how late a frame was;
- what the server counted meanwhile (`/metrics`, before and after): sessions opened, refused and over, frames
  handed over and those after their time, preemptions, and the arena;
- with `--scrape`, what it counted on the way (`during`): the calls open, the arena held and the frames late at
  every reading, thinned to sixty.  An hour of calls whose arena is the same at five minutes and at sixty has a
  memory that is flat.

The sentence holds when every call was let in or refused, and every call let in was on time: `kept`.  The client
is on the server's machine and takes its cores; `client_lag` is how late the client itself gave its frames, and a
run in which that is not small says nothing of the server.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
import time
import uuid
import wave
from collections import Counter
from dataclasses import replace

import httpx

from cesium.bench.client import drive, quiet_room
from cesium.bench.ruler import lateness, on_time, spread
from cesium.bench.workload import Workload

STREAM = 'stream="mimi_dec.pcm"'


def counted(text: str) -> dict[str, float]:
    """What a scrape of /metrics said, sample by sample."""
    return {
        name: float(value)
        for name, value in (line.rsplit(" ", 1) for line in text.splitlines() if not line.startswith("#"))
    }


def since(before: dict, after: dict) -> dict:
    """What the server counted between two scrapes: the counts that say whether it kept its word."""
    grew = {k: after[k] - before.get(k, 0.0) for k in after if k.endswith("_total") or "_total{" in k}
    return {
        "opened": grew.get("cesium:sessions_opened_total"),
        "refused": {k.split('"')[1]: v for k, v in grew.items() if k.startswith("cesium:sessions_refused_total") and v},
        "closed": {k.split('"')[1]: v for k, v in grew.items() if k.startswith("cesium:sessions_closed_total") and v},
        "frames": grew.get(f"cesium:positions_total{{{STREAM}}}"),
        "frames_late": grew.get(f"cesium:positions_late_total{{{STREAM}}}"),
        "preemptions": grew.get("cesium:preemptions_total"),
        "arena_used_gib": {
            k.split('"')[1]: round(v / (1 << 30), 2)
            for k, v in after.items()
            if k.startswith("cesium:arena_used_bytes")
        },
        "arena_gib": {
            k.split('"')[1]: round(v / (1 << 30), 2) for k, v in after.items() if k.startswith("cesium:arena_bytes")
        },
        "sessions_open_after": after.get("cesium:sessions"),
    }


def reading(run, w: Workload, asked: int) -> dict:
    """A wave of calls as the ruler reads it: who was let in, who was refused and why, and whether the ones let in
    were on time."""
    let_in = len({r.session for r in run.records})
    refused = Counter(why.removeprefix("refused: ") for why in run.failed.values() if why.startswith("refused: "))
    failed = {i: why for i, why in run.failed.items() if not why.startswith("refused: ")}
    late = spread(lateness(run.records, w.clocks))
    return {
        "asked": asked,
        "let_in": let_in,
        "refused": dict(refused),
        "failed": failed,
        "on_time": dict(zip(("tight", "frame", "loose"), on_time(run.records, w.clocks, asked))),
        "frames": len(run.records),
        "lateness_ms": {k: None if v is None else round(1e3 * v, 1) for k, v in late.items()},
        "client_lag_ms": {k: None if v is None else round(1e3 * v, 1) for k, v in spread(run.lag).items()},
    }


async def main(a: argparse.Namespace, room) -> dict:
    w = Workload.load("call-spread" if a.spread else "call")
    rate = w.request["rate"]
    with wave.open(room, "wb") as f:  # the callers' one room, as long as the longest call
        f.setparams((1, 2, rate, 0, "NONE", "NONE"))
        f.writeframes(quiet_room("accept", int(max(a.seconds, a.then_seconds if a.then else 0) * rate)))
    room.flush()
    w = replace(w, request=w.request | {"clip": room.name, "chunk": round(rate * a.message_ms / 1e3)})
    headers = {"Authorization": f"Bearer {os.environ['CESIUM_API_KEY']}"} if os.environ.get("CESIUM_API_KEY") else {}
    seen: list[tuple] = []  # (seconds in, calls open, arena held in GiB, frames late so far), a scrape each

    async with httpx.AsyncClient(base_url=a.url, headers=headers, timeout=30) as http:

        async def metrics() -> dict[str, float]:
            return counted((await http.get("/metrics")).text)

        async def scraping() -> None:
            while True:
                m = await metrics()
                held = sum(v for k, v in m.items() if k.startswith("cesium:arena_used_bytes"))
                seen.append(
                    (
                        round(time.monotonic() - began, 1),
                        int(m["cesium:sessions"]),
                        round(held / (1 << 30), 3),
                        int(
                            m.get(f"cesium:positions_late_total{{{STREAM}}}", 0)
                            - before.get(f"cesium:positions_late_total{{{STREAM}}}", 0)
                        ),
                    )
                )
                await asyncio.sleep(1 / a.scrape)

        async def ring(calls: int, seconds: float, after: float, settle: float | None = None):
            await asyncio.sleep(after)
            this = replace(w, request=w.request | {"seconds": seconds} | ({} if settle is None else {"settle": settle}))
            return this, await drive(a.url, a.model, this, this.sessions(calls, uuid.uuid4().hex))

        ready = (await http.get("/ready")).json()
        before = await metrics()
        began = time.monotonic()
        watcher = asyncio.ensure_future(scraping()) if a.scrape else None
        waves = [ring(a.calls, a.seconds, 0.0)] + (
            [ring(a.then, a.then_seconds, a.after, a.then_settle)] if a.then else []
        )
        ran = await asyncio.gather(*waves)
        if watcher is not None:
            watcher.cancel()
        await asyncio.sleep(2)  # the lines are down, and the server has let go of the calls
        try:
            after = await metrics()
        except httpx.HTTPError:
            after = None  # the server has gone, as one told to leave while its calls talked does

    read = [reading(run, this, calls) for (this, run), calls in zip(ran, [a.calls, a.then])]
    out = {
        "url": a.url,
        "workload": w.name,
        "ready_before": ready,
        "seconds": round(time.monotonic() - began, 1),
        "waves": read,
        "server": since(before, after) if after else None,
        "scrapes": len(seen),
        "during": seen[:: max(1, len(seen) // 60)],
    }
    # Every call was let in or refused, and every call let in was on time, a frame time's tolerance.
    out["kept"] = all(
        r["let_in"] + sum(r["refused"].values()) == r["asked"]
        and not r["failed"]
        and r["on_time"]["frame"] == r["let_in"]
        for r in read
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--model", default="nvidia/personaplex-7b-v1")
    p.add_argument("--calls", type=int, required=True, help="calls made together")
    p.add_argument("--seconds", type=float, default=30.0, help="how long each talks")
    p.add_argument("--then", type=int, default=0, help="a second wave of this many")
    p.add_argument("--after", type=float, default=25.0, help="seconds after the first: while it is talking")
    p.add_argument("--then-seconds", type=float, default=30.0)
    p.add_argument(
        "--then-settle",
        type=float,
        help="seconds a caller of the second wave waits before speaking, where the workload "
        "has 15: 0 is a caller that speaks as it picks up, its prompt unread",
    )
    p.add_argument("--spread", action="store_true", help="callers out of step (the call-spread workload)")
    p.add_argument("--message-ms", type=float, default=20.0, help="how much of the microphone a message carries")
    p.add_argument("--scrape", type=float, default=0.0, help="read /metrics this many times a second meanwhile")
    p.add_argument("--out", help="write the result here")
    a = p.parse_args()
    with tempfile.NamedTemporaryFile(suffix=".wav") as room:
        result = asyncio.run(main(a, room))
    text = json.dumps(result, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    print(text)
