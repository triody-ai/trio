"""mini-cesium: a real-time inference engine in one file.

This is the file that Part II of zero-to-cesium builds chapter by chapter. It uses only the Python standard
library and runs on a laptop:

    python mini_cesium.py

It holds cesium's four data structures (Clock and Stream, Arena, Stepper, Pipeline), a scheduler and an
engine loop. The models are fake and do no matrix multiplication; time is virtual, and the seconds a batch
takes come from the fake model's cost function, so every run gives the same result. Real cesium writes the
scheduler in Rust (core/src/sched/) and the models in Python; here everything is Python, with names kept
as close to the real code as possible so the two can be read side by side.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

INF = float("inf")

# ---------------------------------------------------------------------------
# 1. Streams and clocks (core/src/stream.rs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Clock:
    """A stream's clock: position p is used (played, shown, run) at start + p / rate; lead is a margin for itself."""

    start: float
    rate: float
    lead: float = 0.0

    def time(self, pos: int) -> float:
        return self.start + pos / self.rate

    def deadline(self, pos: int) -> float:
        return self.time(pos) - self.lead


class Full(Exception):
    """The writer is buffer positions ahead of the slowest reader, or the stream is closed."""


class Stream:
    """Data in position order: one writer, any number of readers. The buffer is the only flow control.

    Simplified: an element takes one position, and elements that have been read are kept (real cesium drops the
    elements every reader has read and none looks back at, and gives their pages back).
    """

    def __init__(self, name: str, buffer: int, readers: int, clock: Clock | None = None):
        self.name, self.buffer, self.clock = name, buffer, clock
        self.items: list = []
        self.cursors = [0] * max(readers, 1)  # the next position each reader will read
        self.closed = False

    @property
    def head(self) -> int:
        """The next position the writer will write."""
        return len(self.items)

    def credit(self) -> int:
        """How many positions the writer may still write: it may not be more than buffer ahead of the slowest reader."""
        return self.buffer - (self.head - min(self.cursors))

    def push(self, x) -> int:
        if self.closed or self.credit() < 1:
            raise Full(self.name)
        self.items.append(x)
        return self.head - 1

    def pending(self, reader: int) -> int:
        return self.head - self.cursors[reader]

    def close(self) -> None:
        self.closed = True

    def truncate(self, pos: int) -> None:
        """Drop everything from pos on: the writer writes again from pos, and readers past it go back to pos."""
        del self.items[pos:]
        self.closed = False
        self.cursors = [min(c, pos) for c in self.cursors]


def earliest(a: float | None, b: float | None) -> float | None:
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


# ---------------------------------------------------------------------------
# 2. Pages (core/src/page.rs)
# ---------------------------------------------------------------------------


class Arena:
    """Device memory cut into pages of one size. The arena only keeps the books and never touches bytes: which
    page is free, and how many hold each page.

    The content index records "the KV computed from this run of tokens" by a hash of its content, and the next
    session with the same prefix refers to the same page: that is the prefix cache.
    """

    def __init__(self, pages: int):
        self.free_pages = list(range(pages - 1, -1, -1))
        self.refs = [0] * pages
        self.index: dict[int, int] = {}  # content hash -> page; the index itself holds one reference to each page

    def available(self) -> int:
        return len(self.free_pages)

    def alloc(self, n: int) -> list[int] | None:
        """n pages, each held once. If short, evict index entries nobody uses; if still short, return None and
        change nothing."""
        while len(self.free_pages) < n and self.evict_one():
            pass
        if len(self.free_pages) < n:
            return None
        pages = [self.free_pages.pop() for _ in range(n)]
        for p in pages:
            self.refs[p] = 1
        return pages

    def share(self, page: int) -> None:
        self.refs[page] += 1

    def free(self, pages: list[int]) -> None:
        for p in pages:
            self.refs[p] -= 1
            if self.refs[p] == 0:
                self.free_pages.append(p)

    def insert(self, key: int, page: int) -> None:
        if key not in self.index:
            self.share(page)
            self.index[key] = page

    def lookup(self, key: int) -> int | None:
        return self.index.get(key)

    def evict_one(self) -> bool:
        """Evict an entry only the index holds. A dict keeps insertion order: the oldest goes (real cesium: LRU)."""
        for key, page in self.index.items():
            if self.refs[page] == 1:
                del self.index[key]
                self.free([page])
                return True
        return False


def block_keys(tokens: list[int], per_page: int, seed=0) -> list[int]:
    """The content hash of each full page, each page chained to the one before: the same key means the same seed
    (stepper) and the same tokens from the start through this page."""
    keys, parent = [], seed
    for b in range(len(tokens) // per_page):
        parent = hash((parent, *tokens[b * per_page : (b + 1) * per_page]))
        keys.append(parent)
    return keys


# ---------------------------------------------------------------------------
# 3. Stepper (python/cesium/stepper.py)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Manifest:
    """Everything a stepper tells the scheduler: how it advances, and what it needs.

    Real cesium has three ways to advance: autoregressive, a window, denoising. This file implements the first two.
    """

    name: str
    autoregressive: bool = False
    stride: int = 0  # window: each step takes stride new positions
    tokens_per_page: int = 4  # autoregressive: positions one page of KV holds
    max_num_batched_tokens: int = 64  # positions one batch may compute
    max_batch_size: int = 8  # rows one batch may hold
    period: float = 0.0  # what a step is expected to take: deadlines inherit upstream through it
    own_worker: bool = False  # runs on a worker of its own, not queued behind the other steppers of its device


@dataclass
class Step:
    """One session's share of a batch."""

    session: int
    node: int
    tokens: list[int] = field(default_factory=list)  # autoregressive: the tokens this step computes
    start: int = 0  # the position of the first of them
    pages: list[int] = field(default_factory=list)  # page table: the KV of position p is in pages[p // tokens_per_page]
    sample: bool = False  # whether this step samples once it is computed
    elements: list = field(default_factory=list)  # the input this step read


class Stepper:
    """The only interface a model implements. It never chooses which steps run or when, nor allocates device memory."""

    manifest: Manifest

    def step(self, steps: list[Step]) -> list:
        """Advance each step of the batch. Autoregressive: the sampled token (None if none); a window: what it made."""
        raise NotImplementedError

    def seconds(self, rows: int, tokens: int) -> float:
        """How long this batch takes on the "GPU". Only the engine uses it, to move virtual time on; the scheduler
        never sees it and has to learn it."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 4. Pipeline (core/src/pipeline.rs, python/cesium/pipeline.py)
# ---------------------------------------------------------------------------


@dataclass
class Node:
    name: str
    stepper: str
    input: str | None  # reads at most one stream
    outputs: tuple[str, ...]


@dataclass
class Pipeline:
    """Nodes and streams, as plain data. A stream is named "node.output"; one no node writes is given by the client."""

    nodes: list[Node] = field(default_factory=list)
    buffers: dict[str, int] = field(default_factory=dict)  # stream name -> buffer
    outputs: list[str] = field(default_factory=list)  # the streams the client reads

    def input(self, name: str, buffer: int = 1 << 20) -> str:
        self.buffers[name] = buffer
        return name

    def add(self, stepper: str, input: str | None = None, outputs=("out",), buffer: int = 1 << 20, name=None):
        name = name or stepper
        made = tuple(f"{name}.{o}" for o in outputs)
        for s in made:
            self.buffers[s] = buffer
        self.nodes.append(Node(name, stepper, input, made))
        return made[0] if len(made) == 1 else made

    def output(self, *streams: str) -> None:
        self.outputs += streams

    def writer(self, stream: str) -> int | None:
        return next((i for i, n in enumerate(self.nodes) if stream in n.outputs), None)

    def readers(self, stream: str) -> list[int]:
        return [i for i, n in enumerate(self.nodes) if n.input == stream]

    def explain(self, manifests: dict[str, Manifest]) -> str:
        lines = []
        for n in self.nodes:
            m = manifests[n.stepper]
            how = "autoregressive" if m.autoregressive else f"stride {m.stride}"
            reads = f"<- {n.input}" if n.input else ""
            lines.append(f"{n.name:9} {how:15} {reads:18} -> {', '.join(n.outputs)}")
        lines.append(f"{'outputs':9} {', '.join(self.outputs)}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 5. The scheduler (core/src/sched/)
# ---------------------------------------------------------------------------


@dataclass
class Autoregressive:
    """An autoregressive node's state. One that reads no stream runs its prompt, then samples a token at a time; one
    that reads a stream samples a token for every input position it reads."""

    tokens: list[int]  # the prompt, plus what has been sampled
    max_new: int | None  # the most it says; None: a node that reads a stream says until its input ends (_settle)
    eos: tuple[int, ...] = ()
    computed: int = 0  # positions whose KV is already in pages
    generated: int = 0
    pages: list[int] = field(default_factory=list)
    keys: list[int] = field(default_factory=list)  # the content hash of each full page of the prompt
    indexed: int = 0  # pages already published to the index
    consumed: int = 0  # a node that reads a stream: input positions read
    done: bool = False


@dataclass
class Window:
    consumed: int = 0
    done: bool = False


@dataclass
class Session:
    id: int
    pipeline: Pipeline
    streams: dict[str, Stream]
    nodes: list
    arrival: float


@dataclass
class Batch:
    id: int
    stepper: str
    steps: list[Step]
    due: float  # the earliest deadline: the engine orders batches by it


class Refused(Exception):
    """The door did not let this session in; the argument is the reason."""


class CostModel:
    """A step's cost is additive over what is in the batch: time ≈ w0 + w1·rows + w2·tokens. Every batch that
    runs is one more sample, fitted online.

    Real cesium (core/src/cost.rs) uses five features and recursive least squares that forgets by direction;
    this file uses ordinary least squares, on the same idea.
    """

    def __init__(self):
        self.xx = [[1e-6 if i == j else 0.0 for j in range(3)] for i in range(3)]  # a little ridge: never singular
        self.xy = [0.0, 0.0, 0.0]
        self.n = 0

    def update(self, rows: int, tokens: int, seconds: float) -> None:
        x = (1.0, rows, tokens)
        for i in range(3):
            self.xy[i] += x[i] * seconds
            for j in range(3):
                self.xx[i][j] += x[i] * x[j]
        self.n += 1

    def predict(self, rows: int, tokens: int) -> float | None:
        if self.n < 6:
            return None
        w = _solve(self.xx, self.xy)
        return max(0.0, w[0] + w[1] * rows + w[2] * tokens)


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination, 3×3."""
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        for r in range(3):
            if r != c:
                f = m[r][c] / m[c][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [m[i][3] / m[i][i] for i in range(3)]


GUARD = 0.008  # the margin left for prediction error when a batch is held (real cesium: HOLD_GUARD_NS, 8 ms)


class Scheduler:
    """Does one thing: keeps every stream's clock on time. Each round, for each stepper, it orders the runnable
    nodes by deadline and packs them into a batch.

    policy="edf" is what cesium does: earliest deadline first, the deadlines inherited from the clocks.
    policy="fcfs" is the control: first come, first served, blind to the clocks.
    hold=True: when every candidate has a deadline and more input is still to come from the world, a batch waits
    until it cannot wait any longer, so that the inputs of one beat ride together.
    """

    def __init__(self, arena: Arena, policy: str = "edf", hold: bool = False, max_sessions: int | None = None):
        self.arena, self.policy, self.hold, self.max_sessions = arena, policy, hold, max_sessions
        self.manifests: dict[str, Manifest] = {}
        self.cost: dict[str, CostModel] = {}
        self.busy: dict[str, bool] = {}
        self.sessions: dict[int, Session] = {}
        self.events: list[tuple] = []  # (session, stream, position, value, time)
        self.wake: float | None = None  # the latest time a held batch can be sent
        self.ids = itertools.count()

    def register(self, m: Manifest) -> None:
        self.manifests[m.name] = m
        self.cost[m.name] = CostModel()
        self.busy[m.name] = False

    # ----- The door: sessions come in here (core/src/sched/door.rs) -----

    def open(self, sid: int, pipeline: Pipeline, prompts: dict, sampling: dict, clocks: dict, now: float) -> None:
        if self.max_sessions is not None and len(self.sessions) >= self.max_sessions:
            raise Refused("sessions")
        streams = {}
        for name, buffer in pipeline.buffers.items():
            readers = len(pipeline.readers(name)) + (name in pipeline.outputs)
            streams[name] = Stream(name, buffer, readers, clocks.get(name))
        nodes = []
        for node in pipeline.nodes:
            m = self.manifests[node.stepper]
            if not m.autoregressive:
                nodes.append(Window())
                continue
            tokens = list(prompts.get(node.name, []))
            s = sampling.get(node.name, {})
            keys = block_keys(tokens, m.tokens_per_page, seed=node.stepper)  # two models, one prompt: not the same KV
            nodes.append(Autoregressive(tokens, s.get("max_new"), tuple(s.get("eos", ())), keys=keys))
        session = Session(sid, pipeline, streams, nodes, now)
        if self._fed(session) and clocks:  # no clock, no beat, and nothing can be late
            # A session the world still feeds (a call) cannot wait: predict whether, with it, a round of one step
            # per stepper still fits in a beat.
            beat = min(1 / c.rate - c.lead for c in clocks.values())
            if (round_ := self._round(session)) is not None and round_ + GUARD > beat:
                raise Refused("late")
        self.sessions[sid] = session

    def _fed(self, s: Session) -> bool:
        return any(s.pipeline.writer(n) is None and not st.closed for n, st in s.streams.items())

    def _round(self, extra: Session) -> float | None:
        rows: dict[str, int] = {}
        for s in [*self.sessions.values(), extra]:
            for node, st in zip(s.pipeline.nodes, s.nodes):
                if not st.done:
                    rows[node.stepper] = rows.get(node.stepper, 0) + 1
        total = 0.0
        for name in {n.stepper for n in extra.pipeline.nodes}:
            t = self.cost[name].predict(rows[name], rows[name])
            if t is None:
                return None  # no samples yet, so no prediction: it can only be let in
            total += t
        return total

    def append(self, sid: int, stream: str, x) -> None:
        self.sessions[sid].streams[stream].push(x)

    def close(self, sid: int, stream: str) -> None:
        self.sessions[sid].streams[stream].close()

    # ----- Deadlines (core/src/sched/deadline.rs) -----

    def deadline(self, s: Session, n: int, pos: int) -> float | None:
        """When node n must produce position pos: the earliest of what depends on it and what it depends on."""
        return earliest(self._down(s, n, pos), self._up(s, n, pos))

    def _down(self, s: Session, n: int, pos: int) -> float | None:
        """Downstream: the deadline of the reader's step that uses pos, a step of the reader early. This is how a
        listener's clock reaches up the pipeline."""
        out = s.pipeline.nodes[n].outputs[0]
        clock = s.streams[out].clock
        d = clock.deadline(pos) if clock else None
        for m in s.pipeline.readers(out):
            spec = self.manifests[s.pipeline.nodes[m].stepper]
            q = pos // spec.stride * spec.stride if spec.stride else pos  # the first position the reader's step makes
            dm = self._down(s, m, q)
            if dm is not None:
                d = earliest(d, dm - spec.period)
        return d

    def _up(self, s: Session, n: int, pos: int) -> float | None:
        """Upstream: when the input this step reads is due; a microphone's clock reaches down. Input and output
        positions correspond one to one here."""
        src = s.pipeline.nodes[n].input
        if src is None:
            return None
        clock = s.streams[src].clock
        d = clock.deadline(pos) if clock else None
        w = s.pipeline.writer(src)
        if w is not None:
            d = earliest(d, self._up(s, w, pos))
        return d

    # ----- A round (core/src/sched/tick.rs) -----

    def runnable(self, s: Session, n: int) -> bool:
        node, st = s.pipeline.nodes[n], s.nodes[n]
        m = self.manifests[node.stepper]
        if st.done or s.streams[node.outputs[0]].credit() < (m.stride or 1):  # room for the most a step can write
            return False
        if node.input is None:
            return st.computed < len(st.tokens)
        src = s.streams[node.input]
        pending = src.pending(s.pipeline.readers(node.input).index(n))
        if m.autoregressive:
            return pending > 0
        return pending >= m.stride or (src.closed and pending > 0)

    def schedule(self, now: float) -> list[Batch]:
        self._settle()
        self.wake = None
        batches = []
        for name, m in self.manifests.items():
            if not self.busy[name] and (b := self._pack(name, m, now)) is not None:
                batches.append(b)
        return batches

    def _settle(self) -> None:
        """A node whose input has closed and been read out has nothing to read and nothing to say: finish it."""
        for s in list(self.sessions.values()):
            for n, node in enumerate(s.pipeline.nodes):
                st = s.nodes[n]
                if not st.done and node.input is not None:
                    src = s.streams[node.input]
                    if src.closed and src.pending(s.pipeline.readers(node.input).index(n)) == 0:
                        self._finish(s, n)

    def _candidates(self, name: str) -> list[tuple]:
        cands = []
        for s in self.sessions.values():
            for n, node in enumerate(s.pipeline.nodes):
                if node.stepper == name and self.runnable(s, n):
                    d = self.deadline(s, n, s.streams[node.outputs[0]].head)
                    cands.append((INF if d is None else d, s.arrival, s.id, n))
        if self.policy == "edf":
            cands.sort()  # earliest deadline first; no deadline goes last; equal deadlines first come, first served
        else:
            cands.sort(key=lambda c: (c[1], c[2], c[3]))  # first come, first served, blind to the clocks
        return cands

    def _pack(self, name: str, m: Manifest, now: float) -> Batch | None:
        cands = self._candidates(name)
        if not cands:
            return None
        chosen = cands[: m.max_batch_size]
        due = min(c[0] for c in chosen)
        if self.hold and due < INF and all(c[0] < INF for c in cands) and self._coming(name):
            # Faster than the clock is worth nothing: while the earliest deadline has room, wait for the world's
            # next inputs to ride along.
            predicted = self.cost[name].predict(len(chosen), len(chosen))
            if predicted is None:
                # No prediction: use the promised period. With neither, there is no telling how long to wait: don't.
                predicted = m.period or None
            if predicted is not None and (go := due - predicted - GUARD) > now:
                self.wake = go if self.wake is None else min(self.wake, go)
                return None
        steps, room = [], m.max_num_batched_tokens
        for _, _, sid, n in chosen:
            step = self._make_step(self.sessions[sid], n, m, room)
            if step is not None:
                steps.append(step)
                room -= max(len(step.tokens), 1)
            if room <= 0:
                break
        if not steps:
            return None
        self.busy[name] = True
        return Batch(next(self.ids), name, steps, due)

    def _coming(self, name: str) -> bool:
        """Steps of this stepper still to come from the world: a node not done nor runnable, below an open client stream
        with a clock."""
        for s in self.sessions.values():
            for n, node in enumerate(s.pipeline.nodes):
                if node.stepper == name and not s.nodes[n].done and not self.runnable(s, n) and self._from_world(s, n):
                    return True
        return False

    def _from_world(self, s: Session, n: int) -> bool:
        src = s.pipeline.nodes[n].input
        if src is None:
            return False
        w = s.pipeline.writer(src)
        if w is None:
            return not s.streams[src].closed and s.streams[src].clock is not None
        return self._from_world(s, w)

    def _make_step(self, s: Session, n: int, m: Manifest, room: int) -> Step | None:
        node, st = s.pipeline.nodes[n], s.nodes[n]
        if not m.autoregressive:
            src = s.streams[node.input]
            take = min(m.stride, src.head - st.consumed)
            return Step(s.id, n, elements=src.items[st.consumed : st.consumed + take])
        if node.input is not None:
            # An autoregressive node that reads a stream: read an input position, compute a position, sample a token.
            src = s.streams[node.input]
            tokens, sample, elements = [-1], True, [src.items[st.consumed]]
        else:
            self._resume(st, m)
            k = min(len(st.tokens) - st.computed, room)  # prefill is a step of n tokens; n is the scheduler's choice
            tokens, elements = st.tokens[st.computed : st.computed + k], []
            sample = st.computed + k == len(st.tokens)
        need = -(-(st.computed + len(tokens)) // m.tokens_per_page) - len(st.pages)
        if need > 0:
            pages = self.arena.alloc(need)
            if pages is None:
                return None  # no pages: this step waits (real cesium preempts the most recently admitted session)
            st.pages += pages
        return Step(s.id, n, tokens, st.computed, list(st.pages), sample, elements)

    def _resume(self, st: Autoregressive, m: Manifest) -> None:
        """Before the first step: take the prompt's leading pages another session computed. The last token is
        always computed again, for its logits."""
        if st.computed or st.pages:
            return
        for key in st.keys:
            page = self.arena.lookup(key)
            if page is None:
                break
            self.arena.share(page)
            st.pages.append(page)
        st.computed = min(len(st.pages) * m.tokens_per_page, len(st.tokens) - 1)
        st.indexed = len(st.pages)

    # ----- Completion: a batch's outputs written back to the streams (core/src/sched/complete.rs) -----

    def complete(self, batch: Batch, outputs: list, seconds: float, now: float) -> None:
        self.busy[batch.stepper] = False
        tokens = sum(max(len(st.tokens), 1) for st in batch.steps)
        self.cost[batch.stepper].update(len(batch.steps), tokens, seconds)
        for step, out in zip(batch.steps, outputs):
            s = self.sessions.get(step.session)
            if s is None:
                continue  # aborted while it ran
            node, st = s.pipeline.nodes[step.node], s.nodes[step.node]
            m = self.manifests[node.stepper]
            if m.autoregressive:
                st.computed += len(step.tokens)
                if node.input is not None:
                    self._read(s, step.node, 1)
                self._publish(st, m)
                if step.sample:
                    st.tokens.append(out)
                    st.generated += 1
                    self._say(s, node.outputs[0], out, now)
                    if st.generated == st.max_new or out in st.eos:
                        self._finish(s, step.node)
            else:
                self._read(s, step.node, len(step.elements))
                for x in out:
                    self._say(s, node.outputs[0], x, now)

    def _read(self, s: Session, n: int, k: int) -> None:
        node, st = s.pipeline.nodes[n], s.nodes[n]
        st.consumed += k
        s.streams[node.input].cursors[s.pipeline.readers(node.input).index(n)] = st.consumed

    def _publish(self, st: Autoregressive, m: Manifest) -> None:
        """Publish the prompt's newly full pages to the index, so later sessions find them by content."""
        while st.indexed < min(st.computed // m.tokens_per_page, len(st.keys)):
            self.arena.insert(st.keys[st.indexed], st.pages[st.indexed])
            st.indexed += 1

    def _say(self, s: Session, stream: str, x, now: float) -> None:
        out = s.streams[stream]
        pos = out.push(x)
        if stream in s.pipeline.outputs:  # the client is the stream's last reader: hand it over, its cursor follows
            self.events.append((s.id, stream, pos, x, now))
            out.cursors[-1] = out.head

    def _finish(self, s: Session, n: int) -> None:
        st = s.nodes[n]
        st.done = True
        for o in s.pipeline.nodes[n].outputs:
            s.streams[o].close()
        if isinstance(st, Autoregressive):
            self.arena.free(st.pages)
            st.pages = []
        if all(x.done for x in s.nodes):
            del self.sessions[s.id]

    # ----- Truncation: barge-in and rollback (core/src/sched/rewind.rs) -----

    def truncate(self, sid: int, stream: str, pos: int) -> None:
        """Drop a stream from pos on: its writer, and every node downstream, go back with it."""
        s = self.sessions[sid]
        self._rewind(s, s.pipeline.writer(stream), pos)

    def _rewind(self, s: Session, n: int, pos: int) -> None:
        node, st = s.pipeline.nodes[n], s.nodes[n]
        m = self.manifests[node.stepper]
        if m.stride:
            pos = pos // m.stride * m.stride  # a window starts again from the start of one of its steps
        for o in node.outputs:
            s.streams[o].truncate(pos)
        if isinstance(st, Autoregressive):
            del st.tokens[len(st.tokens) - st.generated + pos :]
            st.generated = min(st.generated, pos)
            if not st.pages:
                st.computed = 0  # its pages went back when it finished: start over (the index may have the prompt's)
            elif node.input is None:
                st.computed = min(st.computed, len(st.tokens) - 1)  # the last token kept is computed again, for logits
            else:
                st.computed = min(st.computed, pos)  # a node that reads a stream: one input position a step
            keep = -(-st.computed // m.tokens_per_page)
            self.arena.free(st.pages[keep:])
            del st.pages[keep:]
            st.indexed = min(st.indexed, keep)
        if node.input is not None:
            st.consumed = min(st.consumed, pos)
            s.streams[node.input].cursors[s.pipeline.readers(node.input).index(n)] = st.consumed
        st.done = False
        for m_ in s.pipeline.readers(node.outputs[0]):
            self._rewind(s, m_, pos)


# ---------------------------------------------------------------------------
# 6. The engine (python/cesium/engine.py): ask the scheduler what to run, run it, report the result
# ---------------------------------------------------------------------------


class Engine:
    """The engine loop on virtual time: ask the scheduler what to run, hand it to a worker, report the result
    back when it is done, ask again.

    A "GPU" has one worker, which runs one batch at a time; a stepper whose manifest says own_worker has a worker
    of its own and runs beside the others (real cesium: a thread and a set of CUDA streams).
    """

    def __init__(self, scheduler: Scheduler):
        self.sched = scheduler
        self.steppers: dict[str, Stepper] = {}
        self.free: dict[str, float] = {}  # worker -> when it is free
        self.now = 0.0
        self.batches = 0
        self._timeline: list = []
        self._order = itertools.count()

    def add(self, stepper: Stepper) -> None:
        self.steppers[stepper.manifest.name] = stepper
        self.sched.register(stepper.manifest)

    def at(self, t: float, fn) -> None:
        """At virtual time t, do fn(engine): open a session, give a frame of microphone, report a batch done..."""
        heapq.heappush(self._timeline, (t, next(self._order), fn))

    def run(self, until: float = 600.0) -> None:
        while True:
            while self._timeline and self._timeline[0][0] <= self.now:
                heapq.heappop(self._timeline)[2](self)
            for b in sorted(self.sched.schedule(self.now), key=lambda b: b.due):
                self._launch(b)
            nxt = min(self._timeline[0][0] if self._timeline else INF, self.sched.wake or INF)
            if nxt == INF or nxt > until:
                return  # no input to come, no batch running, no batch held
            self.now = max(self.now, nxt)

    def _launch(self, b: Batch) -> None:
        stepper = self.steppers[b.stepper]
        worker = b.stepper if stepper.manifest.own_worker else "device"
        start = max(self.now, self.free.get(worker, 0.0))
        outputs = stepper.step(b.steps)
        took = stepper.seconds(len(b.steps), sum(max(len(s.tokens), 1) for s in b.steps))
        self.free[worker] = start + took
        self.batches += 1
        self.at(start + took, lambda e: e.sched.complete(b, outputs, took, e.now))


# ---------------------------------------------------------------------------
# 7. Models that do no math
# ---------------------------------------------------------------------------


class Thinker(Stepper):
    """Autoregressive: the next token is the last plus one. A batch costs a fixed overhead plus a little a row and
    a little a token."""

    manifest = Manifest("thinker", autoregressive=True, max_batch_size=8, period=0.024)

    def step(self, steps):
        return [st.tokens[-1] + 1 if st.sample else None for st in steps]

    def seconds(self, rows, tokens):
        return 0.012 + 0.001 * rows + 0.0001 * tokens


class Talker(Stepper):
    """Reads the thinker's text and says one frame of codes for every token it reads."""

    manifest = Manifest("talker", autoregressive=True, max_batch_size=8, period=0.012)

    def step(self, steps):
        return [2 * st.elements[0] for st in steps]

    def seconds(self, rows, tokens):
        return 0.006 + 0.0005 * rows


class Vocoder(Stepper):
    """A window: four frames of codes a step, each frame of codes turned into a frame of audio."""

    manifest = Manifest("vocoder", stride=4, max_batch_size=8, period=0.008, own_worker=True)

    def step(self, steps):
        return [[f"pcm{c}" for c in st.elements] for st in steps]

    def seconds(self, rows, tokens):
        return 0.004 + 0.0005 * rows


def spoken() -> Pipeline:
    """thinker -> talker -> vocoder: an answer spoken aloud, a Qwen3-Omni in miniature."""
    p = Pipeline()
    text = p.add("thinker", outputs=("text",))
    codes = p.add("talker", text, outputs=("codes",))
    p.output(text, p.add("vocoder", codes, outputs=("audio",)))
    return p


FRAME = 0.08  # a frame is 80 ms, Mimi's 12.5 Hz
PLAYBACK_S = 0.3  # an answer starts playing 0.3 s after its session opens (PLAYBACK_S, python/cesium/assembly.py)


class Encoder(Stepper):
    manifest = Manifest("mimi_enc", stride=1, max_num_batched_tokens=256, max_batch_size=256, period=0.004)

    def step(self, steps):
        return [list(st.elements) for st in steps]

    def seconds(self, rows, tokens):
        return 0.002 + 0.00005 * rows


class Duplex(Stepper):
    """Full duplex's backbone: a step reads a frame of the user and says one. It steps every 80 ms, speech or not."""

    manifest = Manifest("moshi", autoregressive=True, max_num_batched_tokens=256, max_batch_size=256, period=0.03)

    def step(self, steps):
        return [st.elements[0] for st in steps]

    def seconds(self, rows, tokens):
        return 0.018 + 0.0002 * rows


class Decoder(Stepper):
    manifest = Manifest(
        "mimi_dec", stride=1, max_num_batched_tokens=256, max_batch_size=256, period=0.004, own_worker=True
    )

    def step(self, steps):
        return [list(st.elements) for st in steps]

    def seconds(self, rows, tokens):
        return 0.002 + 0.00005 * rows


def personaplex() -> Pipeline:
    """mic -> mimi_enc -> moshi -> mimi_dec -> pcm: a call."""
    p = Pipeline()
    heard = p.add("mimi_enc", p.input("mic", buffer=64), outputs=("codes",), buffer=64)
    said = p.add("moshi", heard, outputs=("codes",))
    p.output(p.add("mimi_dec", said, outputs=("pcm",), buffer=64))
    return p


# ---------------------------------------------------------------------------
# 8. Experiments
# ---------------------------------------------------------------------------


def answers(n: int, policy: str, every: float = 0.0, words: int = 40) -> dict:
    """n spoken answers, one every `every` seconds (by default all at once). Measures the first audio (open to the
    first frame of audio) and the late frames (handed over after their playback time)."""
    sched = Scheduler(Arena(4096), policy=policy)
    engine = Engine(sched)
    for s in (Thinker(), Talker(), Vocoder()):
        engine.add(s)
    clocks = {}

    def opener(i):
        def open_(e):
            clocks[i] = Clock(start=e.now + PLAYBACK_S, rate=1 / FRAME)
            sched.open(
                i,
                spoken(),
                {"thinker": [1, 2, 3, 4, 5, 6, 7]},
                {"thinker": {"max_new": words}},
                {"vocoder.audio": clocks[i]},
                e.now,
            )

        return open_

    for i in range(n):
        engine.at(i * every, opener(i))
    engine.run()
    first, late = {}, 0
    for sid, stream, pos, _, t in sched.events:
        if stream == "vocoder.audio":
            first.setdefault(sid, t - (clocks[sid].start - PLAYBACK_S))
            late += t > clocks[sid].time(pos)
    ranked = sorted(first.values())
    return {"first_p50": ranked[len(ranked) // 2], "first_max": ranked[-1], "late": late, "frames": n * words}


def warm(engine: Engine) -> None:
    """Before the door opens, run batches of a few sizes so the cost models have samples (real cesium warms up too)."""
    for name, stepper in engine.steppers.items():
        for rows in range(1, 9):
            engine.sched.cost[name].update(rows, rows, stepper.seconds(rows, rows))


def calls(n: int, hold: bool, seconds: float = 4.0) -> dict:
    """n calls, starting at different times within a frame. Measures late frames and batches in a frame time."""
    sched = Scheduler(Arena(1 << 16), policy="edf", hold=hold)
    engine = Engine(sched)
    for s in (Encoder(), Duplex(), Decoder()):
        engine.add(s)
    warm(engine)
    clocks, frames = {}, int(seconds / FRAME)

    def caller(i, phase):
        def open_(e):
            # Frame f is given at start + (f-1) frames, and its answer is heard by start + f frames at the latest
            # (the beat of python/cesium/server.py)
            clocks[i] = Clock(start=e.now + FRAME, rate=1 / FRAME, lead=FRAME / 8)
            sched.open(
                i,
                personaplex(),
                {},
                {},
                {"mic": clocks[i], "mimi_dec.pcm": clocks[i]},
                e.now,
            )

        def speak(f):
            def say(e):
                sched.append(i, "mic", f"frame{f}")
                if f == frames - 1:
                    sched.close(i, "mic")

            return say

        engine.at(phase, open_)
        for f in range(frames):
            engine.at(phase + f * FRAME, speak(f))

    for i in range(n):
        caller(i, i * FRAME / n)
    engine.run()
    late = sum(t > clocks[sid].time(pos) for sid, stream, pos, _, t in sched.events if stream == "mimi_dec.pcm")
    return {"late": late, "frames": n * frames, "batches_per_frame": engine.batches / frames}


def demo() -> None:
    print("== A pipeline ==")
    print(spoken().explain({m.manifest.name: m.manifest for m in (Thinker(), Talker(), Vocoder())}))

    print("\n== Deadlines inherited upstream from the playback clock ==")
    sched = Scheduler(Arena(64))
    for s in (Thinker(), Talker(), Vocoder()):
        sched.register(s.manifest)
    sched.open(
        0,
        spoken(),
        {"thinker": [1, 2, 3]},
        {"thinker": {"max_new": 8}},
        {"vocoder.audio": Clock(start=0.3, rate=12.5)},
        0.0,
    )
    s = sched.sessions[0]
    for n, node in enumerate(s.pipeline.nodes):
        print(f"{node.name:8} deadline of position 0: {sched.deadline(s, n, 0):.3f} s")

    print("\n== Prefix cache: one prompt, and the second session refers to the pages the first computed ==")
    sched = Scheduler(Arena(64))
    sched.register(Thinker.manifest)
    one = Pipeline()
    one.output(one.add("thinker", outputs=("text",)))
    prompt = list(range(10))
    for sid in (0, 1):
        sched.open(sid, one, {"thinker": prompt}, {"thinker": {"max_new": 1}}, {}, 0.0)
        (batch,) = sched.schedule(0.0)
        step = batch.steps[0]
        print(f"session {sid}: this step computed {len(step.tokens)} tokens, from position {step.start}")
        sched.complete(batch, Thinker().step(batch.steps), 0.01, 0.01)

    print("\n== Truncation: the thinker's text goes back to position 2, and the talker and vocoder follow ==")
    sched = Scheduler(Arena(64))
    engine = Engine(sched)
    for st in (Thinker(), Talker(), Vocoder()):
        engine.add(st)
    sched.open(0, spoken(), {"thinker": [1, 2, 3]}, {"thinker": {"max_new": 10}}, {}, 0.0)
    streams = sched.sessions[0].streams

    def show(when):
        print(f"{when:6}", "  ".join(f"{k} {v.items}" for k, v in streams.items()))

    for _ in range(6):
        for b in sched.schedule(engine.now):
            sched.complete(b, engine.steppers[b.stepper].step(b.steps), 0.01, engine.now)
    show("before")
    sched.truncate(0, "thinker.text", 2)
    show("after")

    print("\n== Spoken answers: earliest deadline first (edf) against first come, first served (fcfs) ==")
    print(f"{'answers':>7} {'policy':>6} {'first p50':>10} {'first max':>10} {'late frames':>13}")
    for n in (8, 16, 24, 32):
        for policy in ("fcfs", "edf"):
            r = answers(n, policy)
            print(f"{n:>7} {policy:>6} {r['first_p50']:>9.2f}s {r['first_max']:>9.2f}s {r['late']:>6} / {r['frames']}")

    print("\n== Full duplex: holding batches (hold) against sending as soon as there is work ==")
    print(f"{'calls':>5} {'hold':>5} {'late frames':>13}  {'batches a frame time':>20}")
    for n in (8, 32, 64):
        for hold in (False, True):
            r = calls(n, hold)
            print(f"{n:>5} {hold!s:>5} {r['late']:>6} / {r['frames']:<6} {r['batches_per_frame']:>20.1f}")

    print("\n== The door: a call that would make everyone late is not let in ==")
    sched = Scheduler(Arena(1 << 16), policy="edf", hold=True)
    engine = Engine(sched)
    for st in (Encoder(), Duplex(), Decoder()):
        engine.add(st)
    warm(engine)
    clock = Clock(start=FRAME, rate=1 / FRAME, lead=FRAME / 8)
    opened = 0
    try:
        while True:
            sched.open(opened, personaplex(), {}, {}, {"mic": clock, "mimi_dec.pcm": clock}, 0.0)
            opened += 1
    except Refused as why:
        print(f"opened {opened} calls; call {opened + 1} was refused: {why}")


if __name__ == "__main__":
    demo()
