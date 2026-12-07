"""When calls come and how long they talk: the load good calls are read under (plan/GOODCALL.md).

    python -m trio_engine.bench.arrivals --load 128 --seed 1 > load-128.json     # Poisson, 128 calls open on average
    python -m trio_engine.bench.arrivals --serial 8 --seconds 60 > floor.json   # one call at a time: the model's floor

Calls come as a Poisson process from an empty server.  Each talks a log-normal time, clamped to
[shortest, longest]: `longest` is what the context every compared system is given holds, so no call outlives
it.  Calls that come in the first `warm` seconds fill the server and are not read; those that come in the next
`window` seconds are (`measured`).  Calls keep coming until the last measured one can have ended, so the load
a measured call sees is the load all the way through; at `until` the caller hangs up on whoever is left, none
of them measured.  A table is data: every system is driven by the same one.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Call:
    at: float  # seconds after the run starts
    seconds: float  # of microphone
    measured: bool  # it came inside the window


@dataclass(frozen=True)
class Durations:
    median: float = 45.0
    sigma: float = 0.6  # of the log of a call's seconds
    shortest: float = 10.0
    longest: float = 200.0

    def draw(self, rng: random.Random) -> float:
        return min(self.longest, max(self.shortest, rng.lognormvariate(math.log(self.median), self.sigma)))

    def mean(self) -> float:
        """What a call lasts on average, clamped: exact, so the same load is the same rate on every machine."""
        mu, s, a, b = math.log(self.median), self.sigma, self.shortest, self.longest
        cdf = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))  # noqa: E731
        inside = math.exp(mu + s * s / 2) * (cdf((math.log(b) - mu - s * s) / s) - cdf((math.log(a) - mu - s * s) / s))
        return inside + a * cdf((math.log(a) - mu) / s) + b * (1 - cdf((math.log(b) - mu) / s))


def poisson(load: float, durations: Durations, warm: float, window: float, seed: int) -> list[Call]:
    """`load` calls open on average (Erlangs): a rate of load / mean seconds."""
    rng, rate = random.Random(seed), load / durations.mean()
    calls, t, end = [], 0.0, warm + window + durations.longest
    while (t := t + rng.expovariate(rate)) < end:
        calls.append(Call(round(t, 4), round(durations.draw(rng), 3), warm <= t < warm + window))
    return calls


def serial(n: int, seconds: float, gap: float) -> list[Call]:
    """`n` calls, each alone on the server: the next comes `gap` seconds after the last has ended."""
    return [Call(round(i * (seconds + gap), 4), seconds, True) for i in range(n)]


#: Seconds past a measured call's end it may still be on the line: picked up late, owed its last frames.
SLACK = 30.0


def table(calls: list[Call], **about) -> dict:
    """The calls, and `until`: when the last measured call has ended for sure."""
    until = max((c.at + c.seconds for c in calls if c.measured), default=0.0) + SLACK
    return {**about, "until": round(until, 3), "calls": [[c.at, c.seconds, c.measured] for c in calls]}


def load(path: str) -> tuple[dict, list[Call]]:
    with open(path) as f:
        d = json.load(f)
    return {k: v for k, v in d.items() if k != "calls"}, [Call(*row) for row in d["calls"]]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--load", type=float, help="calls open on average (Erlangs)")
    p.add_argument("--serial", type=int, help="instead: this many calls, one at a time")
    p.add_argument("--seconds", type=float, default=60.0, help="of a --serial call")
    p.add_argument("--gap", type=float, default=3.0, help="between --serial calls")
    p.add_argument("--warm", type=float, default=120.0)
    p.add_argument("--window", type=float, default=300.0)
    p.add_argument("--median", type=float, default=Durations.median)
    p.add_argument("--sigma", type=float, default=Durations.sigma)
    p.add_argument("--shortest", type=float, default=Durations.shortest)
    p.add_argument("--longest", type=float, default=Durations.longest)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args(argv)
    if a.serial:
        print(json.dumps(table(serial(a.serial, a.seconds, a.gap), kind="serial", seconds=a.seconds)))
        return
    if a.load is None:
        p.error("--load or --serial")
    d = Durations(a.median, a.sigma, a.shortest, a.longest)
    calls = poisson(a.load, d, a.warm, a.window, a.seed)
    about = dict(kind="poisson", load=a.load, rate=a.load / d.mean(), warm=a.warm, window=a.window, seed=a.seed)
    print(json.dumps(table(calls, **about, durations=asdict(d))))


if __name__ == "__main__":
    main()
