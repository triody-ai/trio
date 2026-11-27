# Chapter 7 Hands-on: Building mini-cesium from Scratch

The first six chapters covered the four data structures, a session's journey, scheduling, memory, the door and barge-in, and each one ended by reading a small part of mini-cesium. This chapter puts the parts together from the beginning: one file of about 1,000 lines that uses only the Python standard library, has cesium's four data structures, a scheduler and an engine loop, and runs in a few seconds on a laptop.

Once it is written, you can answer the question the course opened with: what the previous generation of inference engines lacked, what cesium adds, and where the effect of adding it comes from.

The whole file is [`code/mini_cesium.py`](../code/mini_cesium.py). Start a new empty file and write it section by section along with this chapter, running each section's check as you finish it; if you get stuck, compare with the whole file.

This is the same approach as [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) and [Mini-SGLang](https://lmsys.org/blog/2025-12-17-minisgl/), which explain a large language model engine with a small, complete implementation. The difference is that mini-cesium's models are fake, and all the space this saves goes to scheduling: what it has to explain is not how to compute a step fast, but whose step to compute next.

## 1 Learning objectives

After this chapter you will be able to:

1. Write the six classes `Clock`, `Stream`, `Arena`, `Manifest`, `Stepper` and `Pipeline` without looking at the source.
2. Write a scheduler that orders by deadline, holds batches and has a door, and a discrete-event engine loop.
3. Put together a spoken answer and a full-duplex call from three models that do no math.
4. Run the three experiments (EDF against FCFS, holding against not holding, the door) and explain every number.
5. Say where each simplification of mini-cesium against real cesium is, and what completing it would take.

## 2 The rules of the game

mini-cesium makes two agreements that keep it to one file and a few seconds:

- **The models are fake.** A stepper's `step` does no matrix multiplication; it produces tokens by a rule ("the last plus one", "times two"). It also has a `seconds(rows, tokens)` that says how long the batch takes on the GPU.
- **Time is virtual.** The engine does not really wait; it moves the clock forward by `seconds`. So every run gives the same result, and the three experiments together take a few seconds.

Only the engine sees `seconds`. The scheduler cannot see it and, as in real cesium, has to learn the cost from the batches that have run. The whole experiment rests on this: the scheduler is in the same position as on a real GPU.

It simplifies in eight places:

| | Real cesium | mini-cesium |
|---|---|---|
| Language | Scheduler in Rust, models in Python | All Python |
| Ways to advance | Autoregressive, window, denoising | Autoregressive, window |
| Stream elements | An element can take several positions; elements that have been read are dropped and their pages returned | One element, one position; elements that have been read are kept |
| Arena | Chunks, page classes, pools; an LRU index | One page class; eviction in insertion order |
| Prefix cache | The prompt and the tokens said go into the hash chain; the seed is the stepper and its cond | The prompt only; the seed is the stepper's name only |
| Out of memory | Preemption, failure, the door's memory account | The step waits |
| Truncation | Checks first whether it can truncate | Truncates directly |
| Cost model | Five features, recursive least squares that forgets by direction | Three features, ordinary least squares |

The quiz in Section 12.2 asks you to put several of these back.

The file has eight sections, one for each of the eight steps below:

| Section | Contents | Lines | Counterpart |
|---|---|---:|---|
| 1 | Streams and clocks | 75 | `core/src/stream.rs` |
| 2 | Pages | 70 | `core/src/page.rs` |
| 3 | Stepper | 50 | `python/cesium/stepper.py` |
| 4 | Pipeline | 55 | `core/src/pipeline.rs`, `python/cesium/pipeline.py` |
| 5 | Scheduler | 425 | `core/src/sched/`, `core/src/cost.rs` |
| 6 | Engine | 50 | `python/cesium/engine.py` |
| 7 | Fake models | 100 | `python/cesium/models/` |
| 8 | Experiments | 170 | `python/cesium/bench/` |

The scheduler is four tenths of the file, as in real cesium: it is the heart of the system.

## 3 Step one: streams and clocks

A clock is three numbers. Position p is consumed at `start + p / rate`, and `lead` is the margin it keeps for itself:

```python
@dataclass(frozen=True)
class Clock:
    start: float
    rate: float
    lead: float = 0.0

    def time(self, pos: int) -> float:
        return self.start + pos / self.rate

    def deadline(self, pos: int) -> float:
        return self.time(pos) - self.lead
```

A stream is a list plus one cursor per reader. A bounded buffer is the only flow control: the writer may be at most `buffer` positions ahead of the slowest reader.

```python
class Stream:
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

    def truncate(self, pos: int) -> None:
        """Drop everything from pos on: the writer writes again from pos, and readers past it go back to pos."""
        del self.items[pos:]
        self.closed = False
        self.cursors = [min(c, pos) for c in self.cursors]
```

Add `pending(reader)` (how many positions this reader has not read yet), `close()`, and `earliest(a, b)`, which takes the earlier of two optional deadlines.

**Check.**

```python
s = Stream("lm.text", buffer=2, readers=1)
s.push("a")
s.push("b")
assert s.credit() == 0  # two positions ahead of the reader: full
s.cursors[0] = 1  # the reader read one
assert s.credit() == 1
s.truncate(1)
assert s.items == ["a"] and s.cursors == [1]
assert abs(Clock(start=0.3, rate=12.5, lead=0.01).deadline(5) - 0.69) < 1e-9
```

## 4 Step two: pages

The arena only keeps the books: which page is free, how many hold each page, and an index from content hash to page.

```python
class Arena:
    def __init__(self, pages: int):
        self.free_pages = list(range(pages - 1, -1, -1))
        self.refs = [0] * pages
        self.index: dict[int, int] = {}  # content hash -> page; the index itself holds one reference to each page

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
```

`available` is the length of the free list (a page only the index holds does not count as free); `share` adds a reference; `free` takes one away and returns the page to the free list at zero; `insert` records a page and adds a reference for the index; `lookup` looks one up; `evict_one` evicts an entry that only the index still holds. Each is three to five lines; write them after Chapter 5's `page.rs`.

Each page's hash is chained to the one before, so the same key means the same stepper and the same tokens from the start through this page. The chain starts from the stepper's name: when two models read the same prompt, the KV they compute is not the same, and they cannot share it.

```python
def block_keys(tokens: list[int], per_page: int, seed=0) -> list[int]:
    keys, parent = [], seed
    for b in range(len(tokens) // per_page):
        parent = hash((parent, *tokens[b * per_page : (b + 1) * per_page]))
        keys.append(parent)
    return keys
```

**Check.**

```python
a = Arena(4)
p = a.alloc(2)
keys = block_keys([1, 2, 3, 4, 5, 6, 7, 8, 9], 4)  # 9 tokens, 2 full pages
a.insert(keys[0], p[0])  # the first page goes into the index
a.free(p)  # the session ends
assert a.available() == 3 and a.lookup(keys[0]) == p[0]  # that page is still in the cache
assert a.alloc(4) is not None and a.lookup(keys[0]) is None  # when pages are needed, the cache gives way first
```

## 5 Step three: Stepper

The `Manifest` is everything a stepper tells the scheduler:

```python
@dataclass(frozen=True)
class Manifest:
    name: str
    autoregressive: bool = False
    stride: int = 0  # window: each step takes stride new positions
    tokens_per_page: int = 4  # autoregressive: positions one page of KV holds
    max_num_batched_tokens: int = 64  # positions one batch may compute
    max_batch_size: int = 8  # rows one batch may hold
    period: float = 0.0  # what a step is expected to take: deadlines inherit upstream through it
    own_worker: bool = False  # runs on a worker of its own, not queued behind the other steppers of its device
```

A `Step` is one session's share of a batch: the tokens to compute, the position of the first, the page table, whether to sample, and the input elements it read. A `Stepper` has only two methods:

```python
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
```

A real stepper also has `bind` (take weights and views of its page classes from the arena) and `end` (drop what it kept for a session when the session is over). mini-cesium has no device memory and needs neither.

## 6 Step four: Pipeline

A pipeline is plain data: a list of nodes, each stream's buffer, and which streams the client reads. `add` returns the names of the node's output streams, `node.output`:

```python
    def add(self, stepper: str, input: str | None = None, outputs=("out",), buffer: int = 1 << 20, name=None):
        name = name or stepper
        made = tuple(f"{name}.{o}" for o in outputs)
        for s in made:
            self.buffers[s] = buffer
        self.nodes.append(Node(name, stepper, input, made))
        return made[0] if len(made) == 1 else made
```

Add `input` (a stream the client gives), `output`, `writer(stream)`, `readers(stream)` and an `explain` for printing.

**Check.** Step seven writes `spoken()`, a Qwen3-Omni in miniature. Print it then:

```text
thinker   autoregressive                     -> thinker.text
talker    autoregressive  <- thinker.text    -> talker.codes
vocoder   stride 4        <- talker.codes    -> vocoder.audio
outputs   thinker.text, vocoder.audio
```

## 7 Step five: the scheduler

This is the longest step. Write it in the order a session goes through the scheduler: through the door, deadlines, ordering and packing a batch, making a step, completion, truncation.

### 7.1 Node state

```python
@dataclass
class Autoregressive:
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
```

A `Session` is an id, a pipeline, its own streams, each node's state and its arrival time. A `Batch` is one stepper's set of steps, with its earliest deadline `due`.

### 7.2 The door

```python
    def open(self, sid: int, pipeline: Pipeline, prompts: dict, sampling: dict, clocks: dict, now: float) -> None:
        if self.max_sessions is not None and len(self.sessions) >= self.max_sessions:
            raise Refused("sessions")
        streams = {}
        for name, buffer in pipeline.buffers.items():
            readers = len(pipeline.readers(name)) + (name in pipeline.outputs)
            streams[name] = Stream(name, buffer, readers, clocks.get(name))
        ...
        session = Session(sid, pipeline, streams, nodes, now)
        if self._fed(session) and clocks:  # no clock, no beat, and nothing can be late
            # A session the world still feeds (a call) cannot wait: predict whether, with it, a round of one step
            # per stepper still fits in a beat.
            beat = min(1 / c.rate - c.lead for c in clocks.values())
            if (round_ := self._round(session)) is not None and round_ + GUARD > beat:
                raise Refused("late")
        self.sessions[sid] = session
```

The door has two checks. The first only counts sessions. The second applies only to a session the world is still feeding (`_fed`: a stream the client gives is still open). `_round` adds the new session to the rows each stepper already has, uses the cost model to predict how long one step of each takes, and adds them up; if this round plus the margin `GUARD` does not fit in a beat, the session is refused with `late`. While the cost model has no samples it cannot predict, and the door can only let the session in, as Chapter 6 said.

Note line 6 as well: for a stream the client reads, the client counts as a reader too. Its cursor follows as events are handed over (`_say` in Section 7.6), so the stream's buffer also bounds how far the writer runs ahead of the client.

### 7.3 Deadlines

Two directions, and the earlier one wins:

```python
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
```

`_up` is the mirror image: if the input position this step reads has a clock, take its deadline, then keep going up through the input stream's writer. It assumes each node's input and output positions correspond one to one; real cesium converts between them with each node's `in_of` and `out_of`.

Each level up subtracts the length of one of the reader's steps, `spec.period`. Every fake model in mini-cesium promises one in its manifest. When real cesium has no promise, it uses the cost model's prediction for a step with one row for every session (`period` in Chapter 4's code walkthrough). This number decides how far ahead upstream has to run, and so how long a batch can be held, which is why Section 9 writes out each fake model's value.

**Check.** With the three fake models of step seven, one answer, and a playback clock that starts at 0.3 seconds and runs at 12.5 frames a second:

```python
sched = Scheduler(Arena(64))
for st in (Thinker(), Talker(), Vocoder()):
    sched.register(st.manifest)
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
    print(f"{node.name:8} {sched.deadline(s, n, 0):.3f} s")
```

```text
thinker  0.280 s
talker   0.292 s
vocoder  0.300 s
```

The vocoder's frame 0 plays at 0.3 seconds; the talker has to be one vocoder step (8 milliseconds) ahead of it, and the thinker one talker step (12 milliseconds) ahead of that.

### 7.4 A round

Each round, for each stepper that is not busy, order the candidates and pack a batch:

```python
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
```

EDF and FCFS differ only in the sort key. That one line is the whole variable of the first experiment.

```python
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
```

The middle part is holding, the variable of the second experiment. When every candidate has a deadline, more input is still to come from the world (`_coming`), and the earliest deadline still has room, the batch is not sent: the scheduler records the latest time it should be sent, `wake`, and leaves the waiting to the engine. To know how long it can wait, it has to know how long the batch will take: it asks the cost model first, falls back to the `period` the manifest promises while the model has no samples, and does not wait if it has neither, just like the real `starts_by` in `sched/tick.rs`.

`runnable` decides whether a node can take a step now: it is not done, its output stream has room (an autoregressive step writes one position and needs room for one; a window step writes up to `stride` and needs room for `stride`), and it has something to compute (prompt tokens not yet computed, or unread positions in its input stream; a window needs a whole `stride`, or an input that has closed).

### 7.5 Making a step

```python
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
```

There are three kinds of step. A window reads `stride` input positions. An autoregressive node that reads a stream reads one input position and computes one position. An autoregressive node that reads no stream first looks in the cache (`_resume`), then computes as much of the prompt as it can, and samples only once the prompt is computed. Prefill and decode are no different: both "compute k tokens", and k is decided by the token budget left. Last, pages are added for the positions the step will write; if there are none to take, the step is not made.

### 7.6 Completion

```python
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
```

`self.cost[batch.stepper].update` is where the cost model learns: every batch that has run is a sample. `_publish` records the prompt's newly full pages in the index, so later sessions can find them by content. `_say` pushes an output onto its stream; if the client reads that stream, it records an event (session, stream, position, value, time) and moves the client's cursor along. `_finish` closes the node's output streams and gives back its pages; when every node is done, the session is over. A node finishes in three cases: it has said `max_new` tokens, it has said `eos`, or the stream it reads has closed and it has read all of it. The last is checked by `_settle` at the start of every round: the talker is given no `max_new`, so once the thinker is done and `thinker.text` closes, the talker finishes after reading the last word, and the vocoder follows with its last step.

### 7.7 Truncation

```python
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
            ...  # take back computed positions and return the pages no longer needed
        if node.input is not None:
            st.consumed = min(st.consumed, pos)
            s.streams[node.input].cursors[s.pipeline.readers(node.input).index(n)] = st.consumed
        st.done = False
        for m_ in s.pipeline.readers(node.outputs[0]):
            self._rewind(s, m_, pos)
```

It has the same structure as `rewind` in Chapter 6's `rewind.rs`: truncate its own outputs, roll itself back, move its input cursor back, and recurse into every reader.

### 7.8 The cost model

```python
class CostModel:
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
```

It accumulates `XᵀX` and `Xᵀy`, and to predict it solves a 3×3 linear system (`_solve`, Gaussian elimination). It does not predict with fewer than 6 samples: until then the door and holding have no effect.

## 8 Step six: the engine

The engine is a discrete-event loop: a heap ordered by time, holding "at time t, do this" (open a session, give a frame of microphone, report that a batch has finished).

```python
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
```

Each turn of the loop does three things: it handles the events that are due, asks the scheduler for batches and sends them, and moves the clock to the next event or to the time a held batch must be sent. A "GPU" is one worker that runs one batch at a time; an `own_worker` stepper has a worker of its own and runs beside the others. In real cesium each device has a worker thread, and a worker that finishes a step calls the scheduler itself; here one loop and a virtual clock simulate the same thing.

## 9 Step seven: the fake models

A spoken answer is three models:

```python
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
```

The shape of the cost functions follows the roofline of [Part I Chapter 2](../part1/ch2-gpus.md): a fixed overhead (reading the weights once, launching the kernels), plus a little for each row and each token. A thinker batch holds at most 8 rows, and that is where the "capacity" of the first experiment comes from.

A full-duplex call is also three models, in the pipeline `mic -> mimi_enc -> moshi -> mimi_dec -> pcm` (`personaplex()`; the buffers of `mic`, `mimi_enc.codes` and `mimi_dec.pcm` are all 64):

| Stepper | How it advances | Promised `period` | Most a batch holds | Cost of a batch |
|---|---|---:|---:|---|
| `mimi_enc` (`Encoder`) | Window, `stride=1` | 4 ms | 256 rows | 2 ms + 0.05 ms a row |
| `moshi` (`Duplex`) | Autoregressive, reads a frame and says a frame | 30 ms | 256 rows | 18 ms + 0.2 ms a row |
| `mimi_dec` (`Decoder`) | Window, `stride=1`, its own worker | 4 ms | 256 rows | 2 ms + 0.05 ms a row |

A promised period is roughly a step at full load (a `moshi` step with 64 rows takes 30.8 milliseconds). It decides how far ahead upstream must run, and so how long a batch can be held.

**Check.** Run one spoken answer:

```python
e = Engine(Scheduler(Arena(4096)))
for s in (Thinker(), Talker(), Vocoder()):
    e.add(s)
e.at(
    0.0,
    lambda e: e.sched.open(
        0,
        spoken(),
        {"thinker": [1, 2, 3]},
        {"thinker": {"max_new": 20}},
        {"vocoder.audio": Clock(PLAYBACK_S, 1 / FRAME, lead=FRAME / 4)},
        e.now,
    ),
)
e.run()
for sid, stream, pos, x, t in e.sched.events[:6]:
    print(f"{t * 1e3:6.1f} ms  {stream:14} pos {pos}")
```

```text
  13.3 ms  thinker.text   pos 0
  26.4 ms  thinker.text   pos 1
  46.0 ms  thinker.text   pos 2
  65.6 ms  thinker.text   pos 3
  85.2 ms  thinker.text   pos 4
  96.2 ms  vocoder.audio  pos 0
```

## 10 Step eight: the experiments

`python mini_cesium.py` runs `demo()`, which prints seven parts. The first four have appeared in earlier chapters: the pipeline, deadlines inherited upstream, the prefix cache, truncation. Here we look at the last three: the two controlled experiments and the door.

### 10.1 Earliest deadline first against first come, first served

`answers(n, policy)`: n spoken answers arrive at once, all with the prompt `[1, 2, 3, 4, 5, 6, 7]` (the first page of four tokens is the same for all of them); each says 40 words, and the clock of `vocoder.audio` is `Clock(start=arrival + 0.3, rate=12.5)` with a `lead` of 0. It measures two things: **first audio** (from arrival to the first frame of audio handed over; p50 is the n/2-th after sorting), and **late frames** (frames handed over after their playback time `time(p)`).

```text
answers policy  first p50  first max   late frames
      8   fcfs      0.16s      0.16s      0 / 320
      8    edf      0.16s      0.16s      0 / 320
     16   fcfs      1.39s      1.39s    176 / 640
     16    edf      0.28s      0.28s      0 / 640
     24   fcfs      1.39s      2.62s    496 / 960
     24    edf      0.28s      0.41s    632 / 960
     32   fcfs      2.62s      3.86s    816 / 1280
     32    edf      0.41s      0.53s   1144 / 1280
```

**With 8 answers, the two are the same.** A thinker batch holds 8 rows, nobody has to queue, and the order does not matter.

**With 16 answers, the difference appears.** FCFS always serves the first 8 to arrive until they have said all 40 words, and only then do the other 8 start: their first audio waits 1.39 seconds, far past the playback time of 0.3 seconds, so 176 frames are late. What EDF does can be read directly from the thinker's batches:

```text
    sent   sessions   deadline
   0.0 ms   0–7      0.28 s
  25.6 ms   0–7      0.28 s
  46.4 ms   0–7      0.28 s
  77.2 ms   0–7      0.28 s
 108.0 ms   8–15     0.28 s
   ...
 202.0 ms   8–15     0.28 s
 232.8 ms   0–7      0.60 s
```

Once the first 8 have said 4 words, enough for the vocoder to make its first piece of audio (its window is 4), their next word does not play until frame 4, and its deadline moves from 0.28 seconds to 0.60 seconds. The other 8 have not said a word yet, and their deadline is still 0.28 seconds, so the thinker turns to them. The two groups take turns, each saying only as much as the next piece of audio needs, and even the slowest first audio is 0.28 seconds, with no frame late. **The same compute and the same batch size; only the sort key changed.**

(The first step of the second 8 computed only 3 tokens, not 7: the first page of the prompt was in the prefix cache, computed by the first 8.)

**With 24 and 32 answers, EDF is late too, and with more late frames than FCFS.** The machine has run out of capacity: more words have to be said each second than the thinker can say. EDF cannot create compute; what it does is spread the lateness. Counting the lateness of every frame of every session:

| Answers | Policy | Sessions with late frames | Late frames | Latest frame | Lateness of all frames added up |
|---:|---|---:|---:|---:|---:|
| 24 | FCFS | 16 | 496 | 2.32 s | 515 s |
| 24 | EDF | 24 | 632 | 0.53 s | 124 s |
| 32 | FCFS | 24 | 816 | 3.56 s | 1331 s |
| 32 | EDF | 32 | 1144 | 1.77 s | 919 s |

FCFS lets the first 8 finish on time and pushes all the lateness onto those who came later, who wait more than two seconds before they hear the first word. EDF has every session chase its own deadlines; under overload none of them catches up, so everyone has a few frames a little late: more frames are late, but each is late by less. The latest frame goes from 2.32 seconds to 0.53 seconds, the lateness of all frames added up is a quarter of FCFS's (24 answers) and seven tenths (32 answers), and first audio comes 5 to 7 times sooner.

This is EDF's old weakness under overload. The optimality of Liu and Layland, cited in [Chapter 4](ch4-clocks-and-scheduling.md), assumes a schedule exists that meets every deadline; when none does, EDF can make one task after another miss, which the real-time scheduling literature calls the domino effect. So the benefit of EDF has to be read from the right measurements: on first audio, the worst frame and the lateness added up, it is far better; counted as "how many frames were on time", FCFS has more under overload. Both are late: when capacity runs out, what to do is Chapter 6's answer, refusing at the door.

This experiment has a counterpart in a real benchmark: Qwen3-Omni-30B-A3B on two H100s with 16 answers at once, cesium's first audio is 0.14 seconds and vLLM-Omni's is 1.19 seconds ([Chapter 8](ch8-against-vllm-omni-and-sglang-omni.md)).

### 10.2 Holding against sending as soon as there is work

`calls(n, hold)`: n calls, call i starting at `i × 80 / n` milliseconds, so the starts are spread evenly over one frame (80 milliseconds). No call has a prompt; from its start, its microphone gives one frame every 80 milliseconds, and closes after 50 frames (4 seconds). `mic` and `mimi_dec.pcm` share one clock, `Clock(start=start + 80 ms, rate=12.5, lead=10 ms)`, so the answer to frame k has to be said within one frame of its arrival. Before the door opens, `warm` gives each stepper's cost model one sample each of 1 to 8 rows: these are the warm-up steps real cesium runs when it starts. The samples have to cover different numbers of rows: from batches of 1 row alone, a cost model cannot tell the fixed overhead from the cost a row, and its prediction for 100 rows is a guess. It measures the late frames and the batches per frame time (the total of the three steppers' batches ÷ 50 frames).

```text
calls  hold   late frames  batches a frame time
    8 False     40 / 400                    11.9
    8  True      0 / 400                     8.0
   32 False    634 / 1600                   11.0
   32  True      0 / 1600                    8.8
   64 False   2539 / 3200                    9.8
   64  True      0 / 3200                    9.6
```

To read this table, first do the arithmetic. `mimi_enc` and `moshi` share a worker, and their fixed overheads add up to 20 milliseconds a batch (2 + 18), however many rows it holds; each row adds 0.25 milliseconds. A frame is 80 milliseconds, so the fixed overhead this worker can pay in one frame time has a ceiling.

**8 calls.** Without holding, whenever one call's frame arrives the scheduler sends a batch with whatever calls are there: each stepper runs 4.0 batches per frame time, each with only 2 rows. The fixed overhead alone is 4 × 20 = 80 milliseconds, the whole of a frame goes to sending batches, and each frame is later than the one before. With holding, a batch waits until "the earliest deadline, less the predicted time, less 8 milliseconds", and the calls that arrive before then ride along: 2.7 batches per frame time, 3 rows each, and the worker is busy only 56 milliseconds a frame, leaving 24 milliseconds to spare.

**64 calls.** Both run 3.2 to 3.3 batches per frame time, around 20 rows each, and the worker is busy almost every millisecond. The version that does not hold runs 0.1 batches more per frame, 2 milliseconds more, and that is enough to make the queue grow without end: 2,539 of 3,200 frames are late. The version that holds just fits. When running close to capacity, an extra batch costs the most.

This is Chapter 4's "faster than the clock is worth nothing": sending a batch early makes nobody more on time; it only makes those who arrive later wait one more batch, and makes the machine pay the fixed overhead once more. SGLang-Omni does the same thing with a hand-tuned wait (`gather_window_ms`); cesium derives its wait from deadlines and cost. In the real benchmark, 64 PersonaPlex calls with staggered phases run 1.9 batches per frame time, with no frame late from frame 4 on (`bench/results/personaplex`).

### 10.3 The door

```text
opened 133 calls; call 134 was refused: late
```

The door's prediction comes from the same `warm`. A round is one step of each of the three steppers: 22 milliseconds of fixed overhead (2 + 18 + 2), plus 0.3 milliseconds a call (0.05 + 0.2 + 0.05). The beat is a frame less the clock's lead, 80 − 10 = 70 milliseconds, and with 8 milliseconds kept for prediction error, a round can take at most 62 milliseconds. 133 calls is 61.9 milliseconds and fits; a 134th would make it 62.2 milliseconds, so the door says no before it comes in, rather than letting it in and making all 134 late.

`_round` adds up the three steppers as if they ran one after another. Real cesium's `round` (in `sched/door.rs`) adds up the steppers of each worker and takes the largest worker, since workers run at the same time; here `mimi_dec` has its own worker, so real cesium would count 20 milliseconds plus 0.25 a call, and mini-cesium's door is the more cautious of the two.

`_round` also assumes each stepper runs one batch a beat, holding every call. In this experiment every call shares one clock, and the assumption holds. In Section 10.2 the calls are spread across a frame and a beat runs more than three batches, so the same assumption would be optimistic. The real server lines up every call's frames to one beat before handing them to the engine (`Server.beat` in Chapter 6), which keeps the assumption true while serving.

## 11 mini-cesium against real cesium

| mini-cesium | Real cesium | What the real one adds |
|---|---|---|
| `Clock`, `Stream` | `core/src/stream.rs` | Elements that take several positions; `keeps` (lookback); elements every reader has read are dropped and their pages returned; `released` readers |
| `Arena`, `block_keys` | `core/src/page.rs`, `open` in `autoregressive.rs` | Chunks, page classes, pools; LRU; `fits`; a seed for the hash chain from the stepper and its cond |
| `Manifest`, `Stepper` | `python/cesium/stepper.py`, `Manifest` in `sched/mod.rs` | Denoising; `lookback`, `first`; `emit`, `emit_beside`, `state_pages`, `sliding_window`, `decode_steps`, `per_element`, `chunk_rows`, `position_rows`, `slots` and more |
| `Pipeline` | `core/src/pipeline.rs`, `python/cesium/pipeline.py` | `validate`; a denoising node reads several streams; conds |
| `Scheduler.open`, `_round` | `sched/door.rs` | Closing; the steppers' slots; the memory account (`owed`); `beat` counted from the readers' strides; a round counted by worker |
| `deadline`, `_down`, `_up` | `sched/deadline.rs` | Position conversion by `in_of`, `out_of`; the cost model when there is no `period`; `after_batch` |
| `_candidates`, `_pack`, `_coming` | `sched/tick.rs` | `left_out`; the ordering of chunk programs and `ahead`; `starts_by`; a step left out of the batch gives back its pages (`unmake_step`) |
| `Autoregressive`, `Window`, `_make_step`, `_resume` | `sched/node.rs`, `sched/autoregressive.rs`, `window.rs` | `node.rs` holds a node's state whichever way it advances and asks that way; multi-step decode; emitted pages; sliding windows; prompts with placeholders that read pages |
| `complete`, `_say`, `_publish` | `sched/complete.rs` | Events carry `due` and `opened`; counts; read elements give back their pages (`release_elements`); a failed batch (`fail_batch`) |
| `truncate`, `_rewind` | `sched/rewind.rs` | `rewindable`; a window's `made_of` and `made_from`; preemption (`preempt`) |
| `CostModel` | `core/src/cost.rs`, `as_run` in `sched/mod.rs` | Five features; forgetting by direction; cost counted at the size the CUDA graph actually runs |
| `Engine` | `python/cesium/engine.py` | Real threads and CUDA streams; a worker that finishes a step calls the scheduler itself |

One way to read this table: every row of mini-cesium has a counterpart in real cesium, and almost everything real cesium adds is there to deal with real hardware (multi-step decode, the steps of CUDA graph sizes, pages across devices) and real models (emitted pages, recurrent state, sliding windows, denoising). The skeleton of the scheduling is the same.

## 12 Summary and quiz

### 12.1 Summary

In about 1,000 lines, mini-cesium runs the argument of this course:

- **Four data structures follow from one sentence.** Streams and clocks, pages, steppers and pipelines each follow directly from "the real world is streams with clocks".
- **Deadlines are derived from clocks, not carried by requests.** A player's clock is inherited upstream along the pipeline, a microphone's is inherited downstream, and `deadline` takes the earlier of the two.
- **With deadlines as the sort key, the same compute gives first audio five times sooner, and no frame is late.** Past capacity, EDF spreads the lateness instead of making later arrivals wait.
- **How long to hold is derived, not tuned.** Waiting until the latest start lets inputs that arrive at different times ride together, pays the fixed overhead fewer times, and brings late frames to zero.
- **The door makes "on time" a promise.** If a round no longer fits in a beat, a session is refused at the door, and those already inside are not affected.

None of these five depends on any particular model. The next chapter sets them against vLLM-Omni and SGLang-Omni one by one, to see where the previous generation of engines lacks them, and what cesium still lacks.

### 12.2 Quiz

In order of difficulty. Each can be done on mini-cesium alone, and each has a reference answer in real cesium.

1. **Tokens said go into the hash chain.** Make `complete` append a new token to `st.keys` after an autoregressive node that **reads no stream** samples it (see `say` in `autoregressive.rs`; the chain's seed is the stepper's name). On truncation, `_rewind` must also cut `st.keys` back to `len(st.tokens) // tokens_per_page`, or the index will record new content under the keys of the old (see `hashes.truncate` in `rewind` in the same file). Write a two-turn conversation where the second turn's prompt is the first turn's prompt plus its answer, and check that it hits what the first turn said.
2. **LRU.** Change the `Arena`'s eviction to evict the entry used least recently: `lookup` refreshes its time (see `lookup` and `evict_one` in `page.rs`). Construct an example where eviction in insertion order and LRU eviction pick different pages.
3. **Checking truncation.** Give `truncate` a `rewindable`: a node that writes more than one stream and an autoregressive node that reads a stream cannot be truncated, and if one node downstream cannot, nothing changes (see `rewindable` in `rewind.rs` and `node.rs`, and `restartable` in `autoregressive.rs`). Truncate `thinker.text` of a `spoken()` answer; it should be refused. Section 7.7 does roll the talker back in mini-cesium; why can real cesium not? (Hint: "elements that have been read are dropped and their pages returned" in the table of Section 2, and why a node that reads pages cannot start over, from Chapter 5.) With the check in place, the truncation in `demo()` is refused too; replace it with a thinker → vocoder pipeline.
4. **Preemption.** First build a scene like Chapter 5's `pages.py` with an arena of only 8 pages: two sessions speaking together, not enough pages. Unchanged, mini-cesium gets stuck here: all 8 pages are taken, and neither can go on. Then, when `_make_step` gets no pages and the node is already running (look at `computed > 0` before `_resume`; otherwise a session that has just found its prompt in the cache would count as running too), pick the most recently admitted session that has no node reading a stream, has computed something, and has no step packed into a batch this round; give back all its pages, set `computed` to zero (see `preempt` in `rewind.rs` and `forget` in `autoregressive.rs`), and try again. Check that the most recently admitted one gives way and computes again from the start once pages free up. What happens if the last condition is left out? (Real cesium also has a last resort when nothing can be preempted: `evict_for` in `rewind.rs` fails the newest session that holds pages.)
5. **The door's memory account.** Give `Manifest` an `emit`: this stepper hands over pages (say, the codes PersonaPlex's `mimi_enc` hands to the language model). Give `open` a third check: when a session the world feeds comes to the door, add up the pages every session may still take, which for a window node with `emit` is as many as its output stream's buffer; if that is more than `arena.available()`, refuse with `memory` (see `admit` and `owed` in `door.rs`, and `fits` in `page.rs`). Real `owed` counts only what a manifest bounds: a sliding window of KV, resident state, a stream of pages no longer than its buffer. Why is a node that keeps every position it computes owed nothing?
6. **Denoising.** Add a third way to advance: `Manifest(num_inference_steps=20)`, a node that takes 20 steps before it hands over one position on its output stream. In real cesium the node is done once it hands that position over; here, let it go on to the next frame after each one. How much earlier than the frame's deadline must its k-th step be due? (Hint: `after_batch` in Chapter 4.) As in Section 10.2, open two sessions whose every frame's condition comes from the world, with `hold=True`, give the output a clock for frames coming out, and check that every frame is handed over before its clock; then run again without `after_batch` and see which frames are late.
7. **Forgetting by direction.** First change `CostModel` to recursive least squares as in `cost.rs` (keep the weights `w` and the information matrix `seen`, and update once per sample), then add two kinds of forgetting: ordinary exponential forgetting, and forgetting only the directions a new sample covers (see `update` in `cost.rs` and its test `an_hour_of_one_batch_forgets_nothing_of_the_others`). Use `warm` to show it 1 to 8 rows, let the server run batches of 8 rows for an hour, then ask it how long 1 row takes. In mini-cesium exponential forgetting does not last more than a few minutes: a decode batch always has as many rows as tokens, only one direction keeps getting samples, the others are forgotten completely, and `seen` becomes singular. Why does forgetting by direction not?
8. **A real model.** Replace `Thinker` with a two-layer transformer written in PyTorch: the KV lives in a tensor of `[layers, 2, pages, positions per page, dim]` with as many pages as the `Arena` (mini-cesium has no `bind`, so pass it to the stepper yourself), read and written by `Step.pages` and `Step.start`. With the same model run without a cache over the whole sequence as the reference, check that the tokens said are identical after a chunked prompt, a batch of several rows, and a prefix hit. Change no line of the scheduler. This is cesium's stepper interface.

## References

- [cesium source: `core/src/sched/` (door, deadline, tick, complete, rewind, node, and the three ways to advance)](https://github.com/justkyriecai/cesium/tree/main/core/src/sched)
- [cesium source: `core/src/cost.rs` (the cost model that forgets by direction)](https://github.com/justkyriecai/cesium/blob/main/core/src/cost.rs)
- [cesium source: `python/cesium/engine.py` (the engine loop and workers)](https://github.com/justkyriecai/cesium/blob/main/python/cesium/engine.py)
- [cesium `docs/DESIGN.md`](https://github.com/justkyriecai/cesium/blob/main/docs/DESIGN.md)
- [Scheduling Algorithms for Multiprogramming in a Hard-Real-Time Environment (Liu & Layland, 1973)](https://dl.acm.org/doi/10.1145/321738.321743)
- [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)
- [Mini-SGLang: Efficient Inference Engine in a Nutshell (LMSYS blog, 2025)](https://lmsys.org/blog/2025-12-17-minisgl/)
