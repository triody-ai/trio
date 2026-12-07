"""Replay: a journal run again through a fresh scheduler, on a clock that is only a number (plan/BENCH.md: 回放).

No device and no model: a step costs what the cost model fit to the journal says, and makes what the journal
says it made.  The same inputs give the same run, every time, in seconds; a different policy, a cheaper step
(`cost`) or more sessions (`sessions`) give the run that would have been.
"""

from __future__ import annotations

import heapq
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .._core import PyScheduler
from ..recipe import Knobs, turned
from . import ruler
from .ruler import Record


def fit(journal) -> dict[int, np.ndarray]:
    """Per stepper, seconds a batch takes as `a + b rows + c tokens`: cost is additive in rows (core/src/cost.rs)."""
    by = defaultdict(list)
    for stepper, sessions, tokens, start, end, _ in journal.steps:
        by[stepper].append((1.0, len(sessions), tokens, (end - start) / 1e9))
    out = {}
    for stepper, rows in by.items():
        m = np.array(rows)
        coef, *_ = np.linalg.lstsq(m[:, :3], m[:, 3], rcond=None)
        out[stepper] = np.append(coef, m[:, 3].min())  # never cheaper than the cheapest step seen
    return out


def pages(core, out):
    """`out` with every page payload's pages taken afresh: a stepper allocates what it emits, and here nothing
    else stands in for it."""
    if isinstance(out, tuple) and len(out) == 3 and out[0] == "pages":
        return ("pages", out[1], core.alloc(out[1], len(out[2])))
    if isinstance(out, list | tuple):
        return type(out)(pages(core, x) for x in out)
    return out


#: What the scheduler ran every stepper by before knobs were its recipe's (2026-12-03), as it held them then:
#: a journal kept before then is replayed by these.  Not where a recipe starts (`recipe.START_STEPPER`), which
#: may move; these do not.
BEFORE = Knobs(
    release="hold",
    window_ms=None,
    guard_ms=None,
    sessions=None,
    samples=256,
    least=16,
    quantile=0.99,
    forget=0.995,
    clamp=2.0,
    settle=0.1,
    scale=1.0,
    admit_late=False,
)


def produces(r) -> bool:
    if r.kind == "autoregressive":
        return r.sample
    return r.kind == "window" or r.denoise_step + 1 == r.num_inference_steps


def replay(
    journal,
    sessions: int | None = None,
    cost: dict[str, float] | None = None,
    pattern: int | None = None,
    stagger: float = 0.0,
    policy: dict | None = None,
    jitter: float = 0.0,
    seed: int = 0,
) -> list[Record]:
    """The records of the journal's run, replayed.  `cost`: by stepper name, what to multiply its steps' cost by.
    `sessions`: that many, the journal's first `pattern` (all of them unless said) taken round and round, each
    round `stagger` seconds after the one before.  `policy`: knobs (`trio_engine.recipe.Knobs`, by name) every stepper
    is run by, over those the run was.  `jitter`: every input after a session's open comes up to that many seconds late, at random
    from `seed`, and no input overtakes the one before it."""
    core = PyScheduler(*journal.new)
    for name, a, kw in journal.setup:
        if name == "register" and len(a) == 1 and "knobs" not in kw:
            a = (a[0], BEFORE)  # kept before knobs were: what the scheduler held then
        getattr(core, name)(*a, **kw)
    names = journal.names()
    kept = vars(journal).get("knobs")  # a journal loaded from disk has the knobs its run ended with
    for i in names:
        knobs = Knobs(**(kept[i] if kept else core.knobs(i)))
        for change in (vars(journal).get("policy"), policy):  # one kept before knobs had a policy for all
            if change:
                knobs = turned(knobs, **change)
        core.set_knobs(i, knobs)
    rng = np.random.default_rng(seed)
    model = fit(journal)
    scale = {i: (cost or {}).get(n, 1.0) for i, n in names.items()}

    # What each session was told, relative to its open; and what each of its steps made, in order.
    opens = [(ns, a, kw) for ns, name, a, kw in journal.inputs if name == "open"][:pattern]
    after = defaultdict(list)
    for ns, name, a, kw in journal.inputs:
        if name != "open":
            after[a[0]].append((ns, name, a, kw))
    made = defaultdict(list)
    for stepper, ids, _, _, _, outputs in journal.steps:
        for session, out in zip(ids, outputs):
            if out is not None:
                made[session, stepper].append(out)
    t0 = opens[0][0]
    todo: list[tuple] = []  # (ns, order, call)
    source, opened = {}, {}
    for i in range(sessions or len(opens)):
        ns, a, kw = opens[i % len(opens)]
        at = ns - t0 + (i // len(opens)) * (opens[-1][0] - t0 + int(stagger * 1e9))
        sid, (_, pipeline, prompts, sampling, clocks, conds, now, inputs) = i + 1, a
        clocks = {
            s: (None if start is None else start - now + at, rate, lead) for s, (start, rate, lead) in clocks.items()
        }
        source[sid], opened[sid] = a[0], at
        todo.append((at, len(todo), ("open", (sid, pipeline, prompts, sampling, clocks, conds, at, inputs))))
        last = at
        for ns2, name, a2, _ in after[a[0]]:
            late = int(rng.uniform(0, jitter) * 1e9) if jitter else 0
            last = max(last, at + ns2 - ns + late)
            if name == "clock" and a2[2][0] is not None:  # its start is a time of day: moved with the session
                a2 = (a2[0], a2[1], (a2[2][0] - ns + at, *a2[2][1:]))
            elif name == "append" and len(a2) > 3:  # and so is when it was given, which may date the session
                a2 = (*a2[:3], a2[3] - ns + at)
            todo.append((last, len(todo), (name, (sid, *a2[1:]))))
    heapq.heapify(todo)

    records: list[Record] = []
    flying: list[tuple] = []  # (lands ns, id, batch, seconds)
    free = defaultdict(int)  # worker -> when it is free
    taken = defaultdict(int)
    now = 0
    while todo or flying or len(core):
        soonest = [t[0] for t in (todo[:1] + flying[:1])] + ([w] if (w := core.wake_ns()) is not None else [])
        if not soonest:
            break  # sessions the journal never finished
        now = max(now, min(soonest))
        while todo and todo[0][0] <= now:
            _, _, (name, a) = heapq.heappop(todo)
            getattr(core, name)(*a)
        while flying and flying[0][0] <= now:
            _, _, batch, seconds = heapq.heappop(flying)
            outs = []
            for r in batch.steps:
                key = (source.get(r.session), batch.stepper)
                have = made[key]
                outs.append(
                    pages(core, have[min(taken[r.session, batch.stepper], len(have) - 1)])
                    if produces(r) and have
                    else None
                )
                taken[r.session, batch.stepper] += produces(r)
            core.complete(batch.id, outs, seconds)
        for b in core.schedule(now):
            a, per_row, per_token, least = model[b.stepper]
            seconds = (
                max(least, a + per_row * len(b.steps) + per_token * sum(len(r.tokens) for r in b.steps))
                * scale[b.stepper]
            )
            worker = journal.workers.get(b.stepper, 0)
            lands = max(now, free[worker]) + int(seconds * 1e9)
            free[worker] = lands
            heapq.heappush(flying, (lands, b.id, b, seconds))
        for e in core.events(now):
            if e.kind == "output":
                records.append(Record(e.session, e.stream, e.pos, (now - opened[e.session]) / 1e9, e.len))
    return records


def keep(journal, clocks: dict[str, ruler.Clock], levels: list[int], stagger: float, path: str, recorded: dict) -> dict:
    """A run kept, for the schedulers after it to be held to: its journal at `path`.journal, and at `path`.json
    where it was recorded and what its replay gives at each of `levels` sessions.  A change to the scheduler
    that makes a kept run later than it was is one `held` shows, on a CPU, in seconds."""
    said = {
        "recorded": recorded,
        "clocks": {stream: [c.start, c.rate, list(c.tolerance)] for stream, c in clocks.items()},
        "stagger": stagger,
        "levels": levels,
    }
    journal.save(f"{path}.journal")
    Path(f"{path}.json").write_text(json.dumps(said | {"on_time": {}}))
    said["on_time"] = held(path)[0]
    lines = ",\n".join(f" {json.dumps(key)}: {json.dumps(value)}" for key, value in said.items())
    Path(f"{path}.json").write_text("{\n" + lines + "\n}\n")  # a key a line: a changed reading is a changed line
    return said


def held(path: str) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """A kept run replayed through the scheduler as it is now, and as it was when it was kept: at each number of
    sessions, how many are on time at each grade of tolerance."""
    from ..journal import Journal

    said = json.loads(Path(f"{path}.json").read_text())
    journal = Journal.load(f"{path}.journal")
    clocks = {
        stream: ruler.Clock(start, rate, tuple(grades)) for stream, (start, rate, grades) in said["clocks"].items()
    }
    now = {
        str(n): ruler.on_time(replay(journal, n, pattern=1, stagger=said["stagger"]), clocks, n) for n in said["levels"]
    }
    return now, said["on_time"]
