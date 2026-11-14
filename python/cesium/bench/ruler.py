"""One record, two ways to read it (plan/BENCH.md: 一份记录, 两种读法).

A record is an arrival: `(session, stream, pos, t, n)`, `n` positions from
`pos` on, `t` seconds on the client's clock after its session opened.  A
stream's clock is not in the record; the workload gives it, so one run can
be read against several.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import NamedTuple


class Record(NamedTuple):
    session: int
    stream: str
    pos: int
    t: float
    n: int = 1

    def json(self) -> dict:
        d = {"session": self.session, "stream": self.stream, "pos": self.pos, "t": round(self.t, 6)}
        return d if self.n == 1 else d | {"n": self.n}


@dataclass(frozen=True)
class Clock:
    """Position p is due at `start + p / rate`.  For text a (TTFT, TPOT) target is a clock: `start` the first,
    `rate` one over the second.  `tolerance`: how late is late, three grades (C50 / C100 / C200)."""

    start: float
    rate: float
    tolerance: tuple[float, float, float] = (0.05, 0.1, 0.2)

    def due(self, pos: int) -> float:
        return self.start + pos / self.rate


def by_stream(records: list[Record]) -> dict[tuple[int, str], list[Record]]:
    out: dict[tuple[int, str], list[Record]] = defaultdict(list)
    for r in records:
        out[r.session, r.stream].append(r)
    return out


def quantile(xs: list[float], q: float) -> float | None:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def spread(xs: list[float]) -> dict:
    xs = [x for x in xs if x is not None]
    return {
        "p50": quantile(xs, 0.5),
        "p95": quantile(xs, 0.95),
        "p99": quantile(xs, 0.99),
        "max": max(xs, default=None),
    }


# ----- the new readings: lateness, sessions on time, capacity -----


def lateness(records: list[Record], clocks: dict[str, Clock]) -> list[float]:
    """`t - (start + pos / rate)`, one per arrival: its first position is the one due soonest."""
    return [r.t - clocks[r.stream].due(r.pos) for r in records if r.stream in clocks]


def on_time(records: list[Record], clocks: dict[str, Clock], sessions: int) -> list[int]:
    """At each grade of tolerance, how many of `sessions` had no position later than it.  A session that sent
    nothing on a clocked stream is not on time."""
    worst: dict[int, list[float]] = {}
    for r in records:
        if r.stream in clocks:
            c = clocks[r.stream]
            late = r.t - c.due(r.pos)
            w = worst.setdefault(r.session, [float("-inf")] * 3)
            for g in range(3):
                w[g] = max(w[g], late - c.tolerance[g])
    return [sum(1 for w in worst.values() if w[g] <= 0) for g in range(3)] if sessions else [0, 0, 0]


def late(records: list[Record], clocks: dict[str, Clock]) -> list[dict]:
    """At each grade of tolerance: how many arrivals there were, how many were late, and the last position any
    session was late at (None when none was).  "No frame late after the first three" is read here."""
    out = [{"arrivals": 0, "late": 0, "last": None, "where": {}} for _ in range(3)]
    for r in records:
        if r.stream in clocks:
            c = clocks[r.stream]
            for g in range(3):
                out[g]["arrivals"] += 1
                if r.t - c.due(r.pos) > c.tolerance[g]:
                    out[g]["late"] += 1
                    out[g]["last"] = max(out[g]["last"] or 0, r.pos)
                    out[g]["where"][r.pos] = out[g]["where"].get(r.pos, 0) + 1
    for g in out:  # where: the positions most sessions were late at, most first; a few, not a histogram
        g["where"] = dict(sorted(g["where"].items(), key=lambda kv: -kv[1])[:24])
    return out


def capacity(runs: list[tuple[int, list[int]]]) -> list[int]:
    """The most sessions at once that were all on time, at each grade: `runs` is [(sessions, on_time), ...]."""
    return [max((n for n, ok in runs if ok[g] == n), default=0) for g in range(3)]


# ----- the old readings, as `vllm bench serve` defines them -----


def ttft(rs: list[Record]) -> float:
    return rs[0].t


def itl(rs: list[Record]) -> list[float]:
    return [b.t - a.t for a, b in zip(rs, rs[1:])]


def tpot(rs: list[Record]) -> float | None:
    n = rs[-1].pos + rs[-1].n
    return (rs[-1].t - rs[0].t) / (n - 1) if n > 1 else None


def e2el(rs: list[Record]) -> float:
    return rs[-1].t


def rtf(rs: list[Record], rate: float) -> float | None:
    """Time generating over seconds of audio."""
    n = rs[-1].pos + rs[-1].n
    return rs[-1].t / (n / rate) if n else None


# ----- full duplex, also readings (Full-Duplex-Bench) -----


def response_delay(rs: list[Record], stopped: float) -> float | None:
    """From the user going quiet to the model's next position."""
    return next((r.t - stopped for r in rs if r.t >= stopped), None)


def stop_delay(rs: list[Record], truncated: float) -> float:
    """From `truncate` leaving the client to the last position arriving: 0 if nothing came after."""
    return max(0.0, rs[-1].t - truncated) if rs else 0.0


def read(
    records: list[Record], clocks: dict[str, Clock], sessions: int, truncated: dict[int, float] | None = None
) -> dict:
    """Every reading of one run."""
    streams = by_stream(records)
    out: dict = {
        "sessions": sessions,
        "on_time": on_time(records, clocks, sessions),
        "lateness": spread(lateness(records, clocks)),
        "streams": {},
    }
    for name in sorted({s for _, s in streams}):
        each = [rs for (_, s), rs in streams.items() if s == name]
        c = clocks.get(name)
        d = {
            "ttft": spread([ttft(rs) for rs in each]),
            "itl": spread([x for rs in each for x in itl(rs)]),
            "tpot": spread([tpot(rs) for rs in each]),
            "e2el": spread([e2el(rs) for rs in each]),
            "positions": sum(rs[-1].pos + rs[-1].n for rs in each),
        }
        d["per_second"] = d["positions"] / max(e2el(rs) for rs in each)  # all sessions open together: output throughput
        if c is not None:
            # Each session's latest position on this stream, soonest first: on_time against any other clock or
            # tolerance is read from these, without the records.
            d["worst"] = sorted(round(max(r.t - c.due(r.pos) for r in rs), 4) for rs in each)
        if c is not None and c.rate >= 1000:  # samples: audio
            d["rtf"] = spread([rtf(rs, c.rate) for rs in each])
        out["streams"][name] = d
    if truncated and any(s == "voice" for _, s in streams):  # a call: the caller went quiet, the model answers
        out["response_delay"] = spread([response_delay(streams.get((s, "voice"), []), t) for s, t in truncated.items()])
    if truncated:
        out["stop_delay"] = spread(
            [stop_delay([r for r in records if r.session == s], t) for s, t in truncated.items()]
        )
    return out


def composition_error(predicted: float, measured: float) -> float | None:
    """How far the layers' numbers, composed, miss the measurement (plan/BENCH.md: 组合误差)."""
    return abs(predicted - measured) / measured if measured else None
