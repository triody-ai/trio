"""The journal: everything the engine told the scheduler, and when.

The scheduler is a function of what it is told (sessions, input, what each
batch made and how long it took) and of the clock it is handed.  So a
journal of those calls is the whole run: read one way it says where a
position's time went (bench/explain.py), replayed into a fresh scheduler
on a clock of its own it is the run again, on a CPU, in seconds
(bench/replay.py).  Setup is always kept (a few calls); the run only
between `start` and `stop`.
"""

from __future__ import annotations

import pickle
import time

SETUP = {"pool", "page_class", "reserve", "release", "alloc", "free", "register", "observe"}
INPUT = {"open", "append", "close", "truncate", "abort", "clock", "quiet"}


class Journal:
    def __init__(self, core, *new):
        self.core = core
        self.new = new  # the scheduler's own arguments
        self.setup: list[tuple] = []  # (name, args, kwargs), in order
        self.workers: dict[int, object] = {}  # stepper -> what runs it; steppers that share one never overlap
        self.recording = False
        self.sealed = False  # setup is over at the first session
        self.clear()

    def clear(self) -> None:
        self.inputs: list[tuple] = []  # (ns, name, args, kwargs)
        self.batches: dict[int, tuple] = {}  # id -> (stepper, [session of each row], tokens)
        self.steps: list[tuple] = []  # (stepper, sessions, tokens, start ns, end ns, outputs)
        self.outputs: list[tuple] = []  # (ns, session, stream, pos, n)
        self.pauses: list[tuple] = []  # (start ns, end ns, generation): the collector's, when someone writes them here
        self.least_free: int | None = None  # chunks no page class held, at the tightest tick
        self.refused: list[tuple] = []  # (ns, the round the door foresaw): a session refused for time, and why

    def start(self) -> None:
        self.clear()
        self.recording = True

    def stop(self) -> None:
        self.recording = False

    def __len__(self) -> int:
        return len(self.core)

    def __getattr__(self, name: str):
        call = getattr(self.core, name)
        if name in SETUP:
            return call if self.sealed else lambda *a, **kw: (self.setup.append((name, a, kw)), call(*a, **kw))[1]
        if name == "open":
            self.sealed = True
        if not self.recording or name not in INPUT:
            return call

        def told(*a, **kw):
            # What the scheduler would not take changed nothing and is no part of the run: a session the door
            # refused, a frame past a stream's buffer.
            now = time.monotonic_ns()
            try:
                out = call(*a, **kw)
            except Exception as e:
                # No part of the run, but the one thing that says why the door said no to time.
                if name == "open" and e.args == ("late",):
                    self.refused.append((now, self.core.late()))
                raise
            self.inputs.append((now, name, a, kw))
            return out

        return told

    def schedule(self, now_ns: int) -> list:
        batches = self.core.schedule(now_ns)
        if self.recording:
            free = self.core.free_chunks()
            self.least_free = free if self.least_free is None else min(self.least_free, free)
            for b in batches:
                self.batches[b.id] = (b.stepper, [r.session for r in b.steps], sum(len(r.tokens) for r in b.steps))
        return batches

    def complete(self, batch: int, outputs, elapsed: float) -> None:
        self.core.complete(batch, outputs, elapsed)
        if self.recording and batch in self.batches:
            end = time.monotonic_ns()
            self.steps.append((*self.batches.pop(batch), end - int(elapsed * 1e9), end, outputs))

    def events(self) -> list:
        now = time.monotonic_ns()  # when they are handed over: what comes after its time is late from here
        events = self.core.events(now)
        if self.recording:
            self.outputs.extend((now, e.session, e.stream, e.pos, e.len) for e in events if e.kind == "output")
        return events

    def names(self) -> dict[int, str]:
        """Stepper -> its name, in the order they were registered."""
        return dict(enumerate(getattr(a[0], "name", a[0]) for name, a, _ in self.setup if name == "register"))

    def save(self, path: str) -> None:
        """The run, and each stepper's knobs when saved (`PyScheduler.knobs`): a replay starts from them."""
        kept = {
            k: getattr(self, k) for k in ("new", "setup", "workers", "inputs", "steps", "outputs", "pauses", "refused")
        }
        kept["flying"] = dict(self.batches)  # sent and not back yet: what a run that stopped was waiting on
        kept["knobs"] = [self.core.knobs(i) for i in range(len(self.names()))] if self.core is not None else None
        with open(path, "wb") as f:
            pickle.dump(kept, f)

    @classmethod
    def load(cls, path: str) -> Journal:
        j = cls(None)
        j.policy = None  # one kept before knobs were: one policy for every stepper, or none before that
        j.knobs = None
        with open(path, "rb") as f:
            vars(j).update(pickle.load(f))
        return j
