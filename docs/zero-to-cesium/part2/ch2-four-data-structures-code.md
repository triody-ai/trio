# Chapter 2 Four Data Structures (code walkthrough)

The previous chapter explained what streams, steppers, pages and pipelines are. This chapter reads their source. The three Rust files for streams, pages and pipelines come to about 1,300 lines with their tests, and the stepper interface is a Python file of 179 lines. They are independent of one another: `stream.rs` knows nothing of steppers, `page.rs` knows nothing of streams, and `pipeline.rs` has only names and numbers. After reading them, we run a pipeline of two steppers that do no math on the real engine, and then look at how mini-cesium writes the same four structures in a few dozen lines of Python.

The code in this chapter follows cesium's `main` branch. Excerpts leave out comments and tests where noted, and are marked "excerpt".

## 1 Learning objectives

After this chapter you will be able to:

1. Find the clock, the bounded buffer, dropping, closing and truncation in `core/src/stream.rs`.
2. Read `Manifest`'s construction checks, how the core reads a manifest by name, and how it turns one into an `Advance`.
3. Name the four states of a chunk in `page.rs`, and trace an `alloc` and an `evict_one`.
4. Build a pipeline with `Pipeline.add` and run it on a CPU.
5. Say what mini-cesium simplifies in these four structures.

## 2 Finding the source

| File | Lines | Contents |
|---|---:|---|
| `core/src/stream.rs` | 458 | `Clock`, `Payload`, `Element`, `Stream` |
| `core/src/page.rs` | 584 | `Arena`: chunks, pools, page classes, reference counts, the content index |
| `core/src/pipeline.rs` | 240 | `Node`, `Stream` (a name and a buffer in a pipeline), `Pipeline` |
| `core/src/sched/mod.rs` | 1027 | `Advance`, `Manifest`, `StepKind` and the other types the scheduler shares |
| `core/src/sched/node.rs` | 370 | `NodeState`: a node of a session, whichever way it advances |
| `core/src/py.rs` | 895 | The pyo3 boundary, where a Python manifest is read into the scheduler's `Manifest` |
| `python/cesium/stepper.py` | 179 | Python's `Manifest`, `Binding`, `Stepper` |
| `python/cesium/pipeline.py` | 271 | Python's `Pipeline` and every builder |
| `python/cesium/arena.py` | 144 | Turns the arena's page classes into views of a torch tensor |

The line counts of `stream.rs`, `page.rs` and `pipeline.rs` include the unit tests at the end of each file (from lines 275, 392 and 183); the scheduler's tests live in files of their own (`sched/tests.rs`, `fed_tests.rs`, `stretch_tests.rs` and others). The doc comment of `core/src/lib.rs` says what these modules are in one line each:

```rust
// core/src/lib.rs (excerpt)
//! Four things and nothing else:
//! - `page`:   memory is pages in one arena per device
//! - `stream`: data flow is bounded, position-stamped channels
//! - `pipeline`:   a session is a graph of steppers joined by streams
//! - `sched`:  per-device scheduling of steps under deadlines and a cost model
//!
//! No device code lives here.  Execution happens in Python on top of these.
//!
//! Beside them, what the scheduler learns (`cost`: what a step takes) and what it tells (`count`: what it
//! has seen, for whoever watches from outside).
```

The "no device code" line matters: not one line on the Rust side touches a device. Rust decides what runs, and Python runs it. Beside the four, `cost.rs` is the cost model (Chapter 4) and `count.rs` counts what was handed over and what came late.

## 3 Streams: `stream.rs`

### 3.1 Clocks and payloads

```rust
// core/src/stream.rs (excerpt)
pub struct Clock {
    /// Wall clock of position 0, nanoseconds.
    pub start_ns: u64,
    /// Positions per second consumed by the sink.
    pub rate: f64,
    /// How long before its time a position should be ready: the scheduler's margin.
    pub lead_ns: u64,
}

impl Clock {
    /// Wall clock at which position `pos` is due.
    pub fn time_ns(&self, pos: u64) -> u64 {
        self.start_ns + (pos as f64 / self.rate * 1e9) as u64
    }
}

pub enum Payload {
    Tokens(Vec<i32>),
    Pages { class: ClassId, pages: Vec<PageId> },
    Bytes(Vec<u8>),
}

pub struct Element {
    pub pos: u64,
    pub len: u64,
    pub payload: Payload,
}
```

The clock is the formula of the previous chapter, in nanoseconds. A clock that has not started (the `Clock(None, ...)` of a call's microphone) is held by the scheduler until the client first gives, and only then becomes one of these. `Payload::Pages` carries a page class and page numbers. It is the only link between streams and the arena: a stream stores only numbers, and whether a page lives is still decided by the arena's reference counts.

### 3.2 The bounded buffer

```rust
// core/src/stream.rs (excerpt)
pub struct Stream {
    buf: VecDeque<Element>,
    /// Next position the producer writes.
    head: u64,
    buffer: u64,
    /// Per consumer: next position it needs.
    cursors: Vec<u64>,
    /// Per consumer: how far behind its cursor elements stay buffered (its lookback).
    keeps: Vec<u64>,
    /// Per consumer: done reading; it no longer holds anything back.
    released: Vec<bool>,
    /// Where the stream closed, each time it did, in order: the stretches it came in end there.  It is
    /// closed now when the last is its head.
    ends: Vec<u64>,
    /// It has ended: it is closed, and nothing opens it again.
    over: bool,
    pub clock: Option<Clock>,
}

impl Stream {
    /// The slowest reader's position, among those still reading.
    pub fn tail(&self) -> u64 {
        self.cursors.iter().zip(&self.released)
            .filter(|(_, r)| !**r).map(|(c, _)| *c)
            .min().unwrap_or(self.head)
    }

    /// Positions the producer may still push.
    pub fn credit(&self) -> u64 {
        self.buffer - (self.head - self.tail())
    }

    pub fn push(&mut self, payload: Payload, len: u64) -> Result<u64, Full> {
        if self.over || len > self.credit() {
            return Err(Full);
        }
        let pos = self.head;
        self.buf.push_back(Element { pos, len, payload });
        self.head += len;
        Ok(pos)
    }
}
```

Each reader has three things: a cursor (`cursors`), the lookback it keeps (`keeps`), and whether it is done reading (`released`). `tail` is the slowest of the readers still reading; a reader that is done no longer holds the writer back. `credit` and `push` are exactly the formula of the previous chapter: without enough room, `push` returns `Full` and changes nothing. `push` refuses only a stream that has ended (`over`); a stream that is merely closed accepts the push, which opens it again (Section 3.4).

The scheduler does not wait for a `push` to fail to find out a stream is full. When it picks the nodes that can run, it checks that every stream the node writes has room, and a node without room is not picked at all this round (`runnable`, Chapter 4).

### 3.3 Dropping: only what no reader looks at again

```rust
// core/src/stream.rs (excerpt)
    pub fn advance(&mut self, consumer: usize, to: u64, keep: u64) -> Vec<Element> {
        assert!(to <= self.head && to >= self.cursors[consumer]);
        self.cursors[consumer] = to;
        self.keeps[consumer] = keep;
        self.drop_behind()
    }

    /// Drop what no reader will look at again: every reader's lookback holds, not just the one that moved.
    fn drop_behind(&mut self) -> Vec<Element> {
        let limit = self.cursors.iter().zip(&self.keeps).zip(&self.released)
            .filter(|(_, r)| !**r)
            .map(|((c, k), _)| c.saturating_sub(*k))
            .min()
            .unwrap_or(self.head);
        let mut dropped = Vec::new();
        while let Some(e) = self.buf.front() {
            if e.end() > limit { break; }
            dropped.push(self.buf.pop_front().unwrap());
        }
        dropped
    }
```

When a reader moves forward, it says how many positions it still looks back over (a window node's `lookback`). The line below which elements are dropped is the smallest "cursor minus lookback" of all readers. The dropped elements are returned to the caller: if their payload is pages, the scheduler gives those pages back to the arena. The stream does not know the arena, but it says exactly when the pages can go back.

### 3.4 Closing, stretches and ending

```rust
// core/src/stream.rs (excerpt)
    /// Nothing more comes, until something does: the stretch ends at the stream's head.
    pub fn close(&mut self) {
        if self.closed().is_none() {
            self.ends.push(self.head);
        }
    }

    /// Nothing more comes, ever: the stream has ended at its head.
    pub fn end(&mut self) {
        self.close();
        self.over = true;
    }

    /// Where the stream closed, while it is closed: its head.
    pub fn closed(&self) -> Option<u64> {
        self.ends.last().copied().filter(|&e| e == self.head)
    }
```

A stream does not store a "closed" flag. It stores the list of positions where it closed (`ends`), and it is closed exactly when the last of them is its head. A push moves the head past that position, so the stream is open again without anything being reset, and the old end stays in the list: a reader still behind the writer ends its stretch there. `end` is a close that nothing reopens. A node remembers which stretch it is reading by its index: `stretch_end(i)` says where the i-th stretch ended, if it has, and `stretches_by(pos)` how many stretches a reader at `pos` has read through, which is how a window that is rolled back finds where its current stretch began.

### 3.5 Truncation

```rust
// core/src/stream.rs (excerpt)
    /// Drop everything from `pos` on.  An element straddling `pos` is dropped
    /// whole and the stream rewinds to its start.  Returns the dropped
    /// elements.
    pub fn truncate(&mut self, pos: u64) -> Vec<Element> {
        let mut dropped = Vec::new();
        while let Some(e) = self.buf.back() {
            if e.end() <= pos { break; }
            dropped.push(self.buf.pop_back().unwrap());
        }
        self.head = dropped.last().map_or(self.head.min(pos), |e| e.pos.min(pos));
        // What closed at or after the cut closed something that is no longer there.
        let head = self.head;
        self.ends.retain(|&e| e < head);
        self.over = false;
        for c in &mut self.cursors {
            *c = (*c).min(self.head);
        }
        dropped.reverse();
        dropped
    }
```

It pops from the back until the element at the back lies wholly before `pos`. An element straddling `pos` is dropped whole, and `head` goes back to its start; the ends at or after the new head are forgotten, so the stream is open; readers that had read past it go back to the new `head`. The dropped elements are returned, again so their pages can be given back. Truncating a stream changes only that stream: rolling back its writer and the downstream is done by the scheduler along the pipeline (`rewind.rs`, Chapter 6), which first checks that every node it would roll back can be rolled back.

## 4 Steppers: `stepper.py`, `py.rs` and `sched/mod.rs`

### 4.1 Python's Manifest

```python
# python/cesium/stepper.py (excerpt)
@dataclass(frozen=True)
class Manifest:
    name: str
    autoregressive: bool = False
    stride: int = 0
    lookback: int = 0
    first: int = 0
    num_inference_steps: int = 0
    max_num_batched_tokens: int = 4096
    max_batch_size: int = 256
    kv_page_bytes: int | None = None
    tokens_per_page: int = 16
    state_pages: tuple[int, int] | None = None
    period: float | None = None
    budget: float | None = None
    emit: int = 0
    own_worker: bool = False
    slots: int = 0
    # ... and state_bytes_per_token, emit_extra, emit_beside, decode_steps, per_element, sliding_window,
    # keep_prompt, chunk_rows, chunk_tokens, position_rows, parallel

    def __post_init__(self) -> None:
        if [self.autoregressive, self.stride > 0, self.num_inference_steps > 0].count(True) != 1:
            raise ValueError(f"{self.name} must advance one way: autoregressive, a stride or steps")
        if (self.lookback or self.first) and not self.stride:
            raise ValueError(f"{self.name} has a lookback or a first step but no stride")
        if self.first > self.stride:
            raise ValueError(f"{self.name}'s first step ({self.first}) is longer than its stride ({self.stride})")
```

`__post_init__` writes "exactly one way to advance" as a one-line check: of three booleans, exactly one is true. The two extra window parameters make sense only for a window, and `first` cannot be longer than `stride`. In the file each field carries a comment saying what it means; `stepper.py` is where a manifest's fields are documented.

The manifests of real models are short. Qwen3-Omni's code2wav:

```python
# python/cesium/models/qwen3_omni.py (excerpt)
class Code2Wav(Stepper):
    def __init__(self, model: str, chunk: int = 25, context: int = 25, first: int = 1):
        ...
        self.manifest = Manifest(
            name="code2wav",
            stride=chunk,
            lookback=context,
            first=first,
            max_num_batched_tokens=1 << 20,
            max_batch_size=16,
            own_worker=True,
        )
```

A window: each step takes at most 25 new frames of codes plus 25 frames of left context, and the first step takes 1. It runs on a worker of its own, because a 25-frame window is much longer than a decode step and should not hold up the talker on the same device. PersonaPlex's Mimi encoder is `stride=1`, `emit=CODEBOOKS * 4` and `slots=slots`: one frame a step, each frame's codes written into a page for moshi, and a fixed number of sessions, because it keeps each call's streaming state in a slot of its own.

### 4.2 The core reads a manifest by name

When the engine registers a stepper, `PyScheduler.register` in `core/src/py.rs` reads the Python manifest field by field, by name:

```rust
// core/src/py.rs (excerpt)
    /// Register a stepper by its manifest: any object that says what `cesium.stepper.Manifest` says, by the
    /// same names.  What a manifest says in bytes the engine has made page classes of (`kv_class`,
    /// `state_class`, `emit_class`), and `worker` is what runs it.  A field is read here by its name and
    /// nowhere else on the way from the stepper: a new one is a field of the manifest, a field of the
    /// scheduler's `Manifest`, and a name in the list below.
    fn register(&mut self, manifest: &Bound<'_, PyAny>, kv_class: Option<usize>, ...) -> PyResult<usize> {
        macro_rules! says {
            ($($field:ident: $kind:ty),* $(,)?) => {
                $(let $field: $kind = manifest.getattr(stringify!($field))?.extract()?;)*
            };
        }
        says!(
            name: String,
            autoregressive: bool,
            stride: u64,
            lookback: u64,
            first: u64,
            num_inference_steps: u32,
            // ... max_num_batched_tokens, max_batch_size, tokens_per_page, state_bytes_per_token,
            // state_pages, period, budget, emit_extra, emit_beside, decode_steps, per_element,
            // sliding_window, keep_prompt, chunk_rows, chunk_tokens, position_rows
            slots: u32,
        );
        let advance = match (autoregressive, stride, num_inference_steps) {
            (true, 0, 0) => Advance::Autoregressive,
            (false, 1.., 0) => Advance::Window { stride, lookback, first },
            (false, 0, 1..) => Advance::Denoise { num_inference_steps },
            _ => return Err(PyValueError::new_err(format!(
                "stepper {name} must advance one way: autoregressive, a stride or steps"
            ))),
        };
        // ...
    }
```

The `says!` macro turns each `name: type` into a `getattr` of the field of that name and a conversion to that type. There is no translation table between the two languages: a name in Python is the same name in Rust, and a new field is added in three places (the Python manifest, the Rust `Manifest`, this list). The fields given in bytes (`kv_page_bytes`, `state_pages`' page size, `emit`) are not read here: the engine has already made page classes of them and passes the class ids. The `match` checks the one-way rule again on the Rust side, so an object that is not a `cesium.stepper.Manifest` but has the same fields is held to it too.

### 4.3 The Rust side: `Advance`

The way to advance becomes an enum:

```rust
// core/src/sched/mod.rs (excerpt)
pub enum Advance {
    /// One position a step, each sampled token the next one's input.  A node
    /// that reads a stream takes pages from it: one for every -1 of its
    /// prompt, then one a step.
    Autoregressive,
    /// Every step takes up to `stride` new positions of the node's input with
    /// `lookback` before them.  With `first`, the steps start at `first` and
    /// grow with what came before (first, first, 2 first, ...) up to `stride`:
    /// a short first step for a reader that wants its first output soon.
    Window { stride: u64, lookback: u64, first: u64 },
    /// `steps` steps over resident state, then one output.  A node that reads
    /// a stream runs once it has closed, and every step sees all of it.
    Denoise { num_inference_steps: u32 },
}

/// Positions a window takes in its next step, having consumed `consumed` (see `Advance::Window`).
pub fn window_step(stride: u64, first: u64, consumed: u64) -> u64 {
    if first == 0 { stride } else { consumed.max(first).min(stride) }
}
```

`window_step` writes a window's growth in one line: the next step takes as many positions as have been taken so far, but no fewer than `first` and no more than `stride`. With `first=1, stride=25` that is 1, 1, 2, 4, 8, 16, 25, 25, ...: every step doubles the total until the cap.

Each node of a session has a state according to how it advances. That state lives in `sched/node.rs`:

```rust
// core/src/sched/node.rs (excerpt)
/// A node of a session.
pub(super) struct NodeState(Way);

/// The ways a node advances: each is a type, with what it keeps.
enum Way {
    Autoregressive(Autoregressive),
    Window(Window),
    Denoise(Denoise),
}
```

```rust
// core/src/sched/mod.rs (excerpt)
struct Autoregressive {
    tokens: Vec<i32>,
    num_computed_tokens: usize,
    pages: Vec<PageId>,
    base: usize,
    state: Vec<PageId>,
    indexed: usize,
    hashes: Vec<u64>,
    seed: u64,
    generated: u32,
    sampling: SamplingParams,
    reading: Option<Reading>,
    cut: bool,
    cond: Option<Payload>,
    done: bool,
}

struct Window { consumed: u64, stretch: u32, start: u64, cond: Option<Payload>, done: bool }

struct Denoise { denoise_step: u32, pages: Vec<PageId>, cond: Option<Payload>, done: bool }
```

An autoregressive node's state looks much like vLLM's `Request`: all its tokens, how many have been computed (`num_computed_tokens`), its page table and where it starts (`base`, which moves up under a sliding window), and each page's content hash and the `seed` the chain starts from. A window node records how far it has read, and which stretch it is in and where that stretch began. A denoising node records its step and the pages of its state. `Way` is private to `node.rs`: the parts of the scheduler (ordering, packing batches, completion, rollback) hold a `NodeState` and call its methods (`runnable`, `rewindable`, `free`, ...), and a part that tried to branch on the way to advance would not compile. What each way does is written in its own file: `autoregressive.rs`, `window.rs`, `denoise.rs`.

### 4.4 The three methods of a stepper

```python
# python/cesium/stepper.py (excerpt)
@dataclass
class Binding:
    """What the engine hands a stepper at bind time."""

    device: torch.device
    arena: object
    kv_class: int | None
    kv_page_bytes: int | None
    state_class: int | None
    state_page_bytes: int | None
    emit_class: int | None = None
    emit_page_bytes: int | None = None
    #: The devices the stepper runs on, as this one sees them; one device is a group of one.
    group: Group = field(default_factory=Group)


class Stepper:
    manifest: Manifest

    def bind(self, binding: Binding) -> None:
        """Take weights and page views from the arena."""

    def step(self, steps: list) -> list:
        """Advance every session in the batch by one step.

        Returns one output per step: an int (sampled token) for autoregressive
        steps that sample, None for steps that produce nothing this step, or a
        list of (payload, length) for produced elements.  An autoregressive
        step with a second output answers (token, elements), or (token,
        elements, True) when the elements are the last of their stretch ...
        """

    def end(self, session: int) -> None:
        """The session is over (finished, failed or aborted): drop anything kept for it."""
```

`Binding` is everything the engine hands a stepper in `bind`: the device, the arena, the page classes the engine registered for it from its manifest, and the group of devices it runs on (one device is a group of one). A language model does two things in `bind`: `arena.reserve(...)` pins a contiguous run of chunks for its weights, and `arena.pages(kv_class, shape, dtype)` gives it a view of its KV pages. After that it never asks PyTorch for memory again.

## 5 Pages: `page.rs`

### 5.1 The four states of a chunk

```rust
// core/src/page.rs (excerpt)
enum Chunk {
    Free,
    /// First chunk of a pinned run of `len` chunks.
    Run { len: u32 },
    RunTail,
    /// Slab of one class; `used` counts live pages in it.
    Slab { class: ClassId, used: u32 },
}

pub struct Class {
    pub name: String,
    pub page_bytes: usize,
    pub pages_per_chunk: u32,
    pub pool: PoolId,
    free: Vec<PageId>,
    /// Reference count per page over the pool; 0 means not allocated.
    refs: Vec<u32>,
}

pub struct Arena {
    chunk_bytes: usize,
    chunks: Vec<Chunk>,
    pools: Vec<Pool>,
    classes: Vec<Class>,
    /// Content hash -> pages.  The index holds one reference on each page.
    index: HashMap<u64, Entry>,
    /// (last_use, hash), oldest first.
    lru: BTreeSet<(u64, u64)>,
    tick: u64,
}
```

A chunk is either free, the first or a later chunk of a run of weights, or a slab of some page class. The whole arena is one such array, plus each page class's list of free pages and its reference counts, plus the content index and its LRU order. There are no pointers and no linked lists: everything is a number.

### 5.2 Allocating and freeing

```rust
// core/src/page.rs (excerpt)
    /// Allocate `n` pages with refcount 1.  Fails without side effects.
    pub fn alloc(&mut self, class: ClassId, n: usize) -> Result<Vec<PageId>, OutOfMemory> {
        if self.available(class) < n {
            self.reclaim();
            if self.available(class) < n {
                return Err(OutOfMemory);
            }
        }
        let pool = self.classes[class].pool;
        let base = self.pools[pool].base;
        while self.classes[class].free.len() < n {
            let chunk = self.pools[pool].free.pop().expect("available() lied");
            self.chunks[chunk as usize] = Chunk::Slab { class, used: 0 };
            let c = &mut self.classes[class];
            let first = (chunk - base) * c.pages_per_chunk;
            c.free.extend((first..first + c.pages_per_chunk).rev());
        }
        // ... take n pages from the end of free, set their reference counts to 1, and add one to `used` of each slab
    }

    /// Drop one reference; the page returns to the free list at zero.
    pub fn free(&mut self, class: ClassId, page: PageId) {
        // ... subtract one from the reference count; at zero the page goes back to the class's free list,
        // and `used` of its slab goes down by one
    }
```

`alloc` first checks whether there is enough: the class's free pages, plus the pages the pool's free chunks could be cut into. If not, it calls `reclaim` once, which returns slabs whose `used` is zero to the pool (they may belong to other classes); if there is still not enough, it fails, and a failure changes nothing. If there is enough, it takes as many chunks from the pool as it is short of and cuts them into pages.

"A failure changes nothing" is what lets the scheduler try safely: while packing a batch it asks for pages step by step, and when it cannot get them it stops or preempts, without rolling back the arena's state. Beside it, `fits` answers whether several classes could each take so many pages at once without evicting anything; the door (Chapter 6) uses it to decide whether a session's memory is there before letting it in.

### 5.3 The content index and eviction

```rust
// core/src/page.rs (excerpt)
    /// Remember `pages` under `hash`.  The index takes its own reference.
    pub fn insert(&mut self, hash: u64, class: ClassId, pages: &[PageId]) {
        if self.index.contains_key(&hash) { return; }
        for &p in pages { self.share(class, p); }
        self.tick += 1;
        self.lru.insert((self.tick, hash));
        self.index.insert(hash, Entry { class, pages: pages.to_vec(), last_use: self.tick });
    }

    /// Drop the least recently used entry whose pages nobody else holds.
    pub fn evict_one(&mut self) -> bool {
        let victim = self.lru.iter().copied().find(|&(_, h)| {
            let e = &self.index[&h];
            e.pages.iter().all(|&p| self.classes[e.class].refs[p as usize] == 1)
        });
        let Some(key) = victim else { return false };
        self.lru.remove(&key);
        let e = self.index.remove(&key.1).unwrap();
        self.free_all(e.class, &e.pages);
        true
    }
```

When the index registers a page it takes a reference of its own, so after a session ends and gives back its references, the page stays alive for the next session with the same prefix. `evict_one` walks the entries in order of last use and takes the first one that "only the index still references", removes it, and its pages' reference counts reach zero and they go back to the free lists. Pages in use by a session have a reference count above 1 and are never chosen.

When the scheduler needs pages it uses `alloc_or_evict`: it tries `alloc`, and on failure evicts one entry with `evict_one` and tries again, until it succeeds or nothing is left to evict. So prefix caching needs no capacity parameter of its own: it is the part of the arena nobody wants right now.

## 6 Pipelines: `pipeline.py`

```python
# python/cesium/pipeline.py (excerpt)
    def add(self, stepper, *inputs, outputs, name=None, buffer=BUFFER):
        """A node `name` (the stepper's, unless said) that reads `inputs` and writes a stream per name in `outputs`,
        at most `buffer` positions ahead of its readers.  Returns the stream it writes, or a tuple of them."""
        if isinstance(outputs, str):
            raise TypeError(f"outputs is a tuple of names: outputs=({outputs!r},)")
        name = name or stepper
        made = tuple(Stream(f"{name}.{o}", buffer) for o in outputs)
        self.streams += made
        self.nodes.append(Node(name, stepper, tuple(s for s in inputs if s is not None), made))
        return made[0] if len(made) == 1 else made


def qwen3_omni(thinker="thinker", talker="talker", wav="code2wav") -> Pipeline:
    p = Pipeline()
    text, hidden = p.add(thinker, outputs=("text", "hidden"))
    p.output(text, p.add(wav, p.add(talker, hidden, outputs=("codes",)), outputs=("audio",)))
    return p


def personaplex(encoder="mimi_enc", lm="moshi", decoder="mimi_dec", buffer=64) -> Pipeline:
    p = Pipeline()
    heard = p.add(encoder, p.input("mic", buffer), outputs=("codes",), buffer=buffer)
    text, said = p.add(lm, heard, outputs=("text", "codes"))
    p.output(text, p.add(decoder, said, outputs=("pcm",), buffer=buffer))
    return p
```

`add` returns the streams it created, and the next `add` takes one of them as its input, so a pipeline is written one line after another. PersonaPlex's `mic` is a `p.input`: no node writes it, and the client keeps appending to it during the call. Its buffer is 64 frames: the client may run at most 64 frames ahead of the encoder, about 5 seconds. The model's own outputs keep the default buffer, because its first step is its system prompt, hundreds of positions, and a step must have room for all of them on every output.

When a session opens, the Python pipeline is handed to Rust as a dictionary (`to_dict`), and Rust's `Pipeline::validate` checks it again: the pipeline has a node; no stream has a zero buffer or shares another's name or has more than one writer; no node references a missing stream, reads one stream twice, writes nothing or writes one stream twice; every output exists; and there is no cycle (`topological`).

## 7 Running it: two steppers that do no math

Now put the four structures together. [`code/two_nodes.py`](../code/two_nodes.py) defines two steppers, the same pair as `Counter` and `Tenfold` in cesium's own tests (`tests/engine/test_engine.py`):

- `count`: autoregressive; the next token is the last one plus one. A KV page holds 4 positions.
- `tenfold`: a window with `stride=2`; it multiplies the tokens it reads by ten.

```python
# docs/zero-to-cesium/code/two_nodes.py (excerpt)
class Counter(Stepper):
    manifest = Manifest(
        name="count",
        autoregressive=True,
        max_num_batched_tokens=8,
        max_batch_size=4,
        kv_page_bytes=1024,
        tokens_per_page=4,
    )

    def bind(self, binding: Binding) -> None:
        self.kv = binding.arena.pages(binding.kv_class, (4, 256), torch.uint8)

    def step(self, steps):
        return [r.tokens[-1] + 1 if r.sample else None for r in steps]


class Tenfold(Stepper):
    manifest = Manifest(name="tenfold", stride=2, max_num_batched_tokens=64, max_batch_size=4)

    def step(self, steps):
        outs = []
        for r in steps:
            got = [t for pos, n, (kind, v) in r.elements for t in v if pos >= r.from_pos]
            outs.append([(("tokens", [10 * t for t in got]), r.to_pos - r.from_pos)])
        return outs


engine = Engine("cpu", memory=8 * MB)
engine.add(Counter())
engine.add(Tenfold())
p = pipeline.speech("count", "tenfold", buffer=2)  # count.text runs at most two positions ahead of tenfold
engine.open(p, {"count": ("tokens", [1, 2, 3])}, {"count": {"max_new": 5, "eos": []}}, on_event=events.append)
while engine.step():
    ...
```

With cesium installed (Part 0.2), it runs on a CPU:

```bash
python docs/zero-to-cesium/code/two_nodes.py
```

```text
count    autoregressive                       -> count.text
tenfold  stride 2, lookback 0  <- count.text  -> tenfold.audio
outputs  tenfold.audio

tick 1  count    tokens=[1, 2, 3] start=0 pages=[0]
tick 2  count    tokens=[4] start=3 pages=[0]
tick 3  tenfold  [0, 2) reads [4, 5] last=False
tick 4  count    tokens=[5] start=4 pages=[0, 1]
tick 5  count    tokens=[6] start=5 pages=[0, 1]
tick 6  tenfold  [2, 4) reads [6, 7] last=False
tick 7  count    tokens=[7] start=6 pages=[0, 1]
tick 8  tenfold  [4, 5) reads [8] last=True

Output(kind='output', session=1, stream='tenfold.audio', pos=0, len=2, payload=('tokens', [40, 50]))
Output(kind='output', session=1, stream='tenfold.audio', pos=2, len=2, payload=('tokens', [60, 70]))
Output(kind='output', session=1, stream='tenfold.audio', pos=4, len=1, payload=('tokens', [80]))
Finished(kind='finished', session=1)
```

Read line by line, all four structures are in it:

- **Pages**: tick 1 is the prompt; its 3 tokens go into page 0. Tick 2's token is at position 3, still in page 0. Tick 4 reaches position 4, page 0 is full, and the page table becomes `[0, 1]`. The page numbers are allocated by the scheduler; the stepper just writes where it is told.
- **The bounded buffer**: after tick 2, `count.text` holds two positions (tokens 4 and 5), and `tenfold` has read none of them, so there is no credit left. That is why in tick 3 `count` is not scheduled and only `tenfold` runs, reading those two positions. After tick 5 the buffer is full again, and tick 6 is again `tenfold` alone.
- **The window**: `tenfold` takes 2 new positions at a time. Between ticks 4 and 5, `count.text` has only 1 new position, less than a window, so `tenfold` waits.
- **Closing**: in tick 7 `count` generates its 5th token (`max_new=5`), the node finishes, and `count.text` closes. In tick 8 `tenfold` reads the closed stream and processes the 1 remaining position as its last step (`last=True`).

Change `buffer=2` to `buffer=4` and run it again: `count` is no longer held back, and `tenfold` runs in the same tick as `count`. A batch belongs to one stepper, so in that tick each of the two steppers gets a batch of its own.

## 8 mini-cesium: the same four structures

The first four sections of mini-cesium ([`code/mini_cesium.py`](../code/mini_cesium.py)) are these four structures, under 250 lines in all. Compared with the real code:

| Structure | mini-cesium | What it simplifies |
|---|---|---|
| Clock | `Clock(start, rate, lead)`, `time`, `deadline` | Seconds instead of nanoseconds; every clock has a start |
| Stream | `Stream`: `head`, `cursors`, `credit`, `push`, `close`, `truncate` | One position per element; nothing read is dropped, so there is no `keeps` or `drop_behind`; a closed flag instead of stretches |
| Pages | `Arena`: `alloc`, `share`, `free`, `insert`, `lookup`, `evict_one` | One page class, no chunks or slabs; eviction in insertion order instead of LRU |
| Content hash | `block_keys`: each page chained to the one before | The chain starts from the stepper's name only, without conditions |
| Stepper | `Manifest`, `Step`, `Stepper.step` | Only the autoregressive and window ways to advance; an extra `seconds`, for virtual time |
| Pipeline | `Pipeline`: `input`, `add`, `output`, `writer`, `readers`, `explain` | Streams are names (strings) |

The two worth comparing most are `credit` and `truncate`:

```python
# docs/zero-to-cesium/code/mini_cesium.py (excerpt)
class Stream:
    def credit(self) -> int:
        """How many positions the writer may still write: it may not be more than buffer ahead of the slowest reader."""
        return self.buffer - (self.head - min(self.cursors))

    def truncate(self, pos: int) -> None:
        """Drop everything from pos on: the writer writes again from pos, and readers past it go back to pos."""
        del self.items[pos:]
        self.closed = False
        self.cursors = [min(c, pos) for c in self.cursors]
```

They are the same formula and the same semantics as the Rust version, without elements that span positions and without giving pages back. `Stepper.seconds` is mini-cesium's own: a real GPU takes its own time, and mini-cesium has no GPU, so its engine uses this function to move a virtual clock. The scheduler cannot see the function; just as in the real cesium, it can only learn from the batches it has run (the cost model, Chapter 4).

## 9 Comparison: the corresponding code in vLLM and SGLang

| | vLLM | SGLang | cesium |
|---|---|---|---|
| A request's state | `Request` in `vllm/v1/request.py` | `Req` in `python/sglang/srt/managers/schedule_batch.py` | `NodeState` in `sched/node.rs`, one per node of a session |
| KV blocks | `BlockPool` in `vllm/v1/core/block_pool.py` | The token pool in `mem_cache/memory_pool.py` | One of the page classes of `page.rs` |
| Prefix caching | `hash_block_tokens` in `kv_cache_utils.py`, a chain of block hashes | The radix tree in `mem_cache/radix_cache.py` | The content index of `page.rs`, a chain of block hashes |
| Model interface | `nn.Module` plus a model runner | `nn.Module` plus a model runner | The three methods of `Stepper` |
| Between stages | vLLM-Omni's `OmniConnectorBase.put` / `get` | SGLang-Omni's `relay/` and `comm/router.py` | Elements of a stream |

vLLM's chain of block hashes and cesium's content index are the same idea: a block's hash includes the previous block's hash, so an equal hash means an equal prefix. SGLang does the same with a radix tree, at a granularity as fine as one token. cesium chooses block hashes because its pages are fixed-size anyway, and because the same index also has to manage pages that are not KV.

## 10 Summary and quiz

### 10.1 Summary

`stream.rs` implements the bounded buffer with three pieces of per-reader state, cursor, lookback and done: `credit` is the buffer minus how far the writer leads the slowest reader, elements are dropped below the smallest "cursor minus lookback" of all readers, and truncation pops elements from the back and moves readers back. A stream keeps the positions where it closed rather than a flag, so a push opens it again as a new stretch, and `end` closes it for good. `Manifest` guarantees exactly one way to advance with a one-line check; the core reads a manifest field by field by name in `py.rs`, checks the rule again and turns it into the `Advance` enum, and each node has a state by its way to advance, a `NodeState` whose way only `node.rs` knows. The arena of `page.rs` is an array of chunks, each free, part of the weights or a slab of a page class; `alloc` changes nothing when it fails, and `evict_one` evicts only pages that the index alone holds. `Pipeline.add` creates a node and the streams it writes in one line. Two steppers that do no math, on the real engine, showed the page table growing, back-pressure, a window waiting and a stream closing.

### 10.2 Quiz

1. Why does `Stream::tail` skip readers that are `released`? What would happen if it did not?
2. A stream has two readers: one with cursor 20 and lookback 0, the other with cursor 12 and lookback 4. Elements before which position does `drop_behind` drop?
3. When does `Arena::alloc` call `reclaim`? Why can `reclaim` let one class get a chunk another class has just given back?
4. In `two_nodes.py`, change `tokens_per_page` to 2. What do the page tables of tick 2 and tick 4 become?
5. Change `two_nodes.py`'s `stride` to 3 and `buffer` to 2. What happens? Can `Pipeline` find the problem in advance?
6. vLLM's `Request` and cesium's `Autoregressive` node state both have `num_computed_tokens`. Why can one cesium session have several such states?
7. A stream closes at position 8, and the writer then pushes 2 more positions. What do `closed()` and `stretch_end(0)` return, and why does a reader still at position 5 need the second?

## References

- [cesium `core/src/stream.rs`](https://github.com/justkyriecai/cesium/blob/main/core/src/stream.rs)
- [cesium `core/src/page.rs`](https://github.com/justkyriecai/cesium/blob/main/core/src/page.rs)
- [cesium `core/src/sched/node.rs`](https://github.com/justkyriecai/cesium/blob/main/core/src/sched/node.rs)
- [cesium `python/cesium/stepper.py`](https://github.com/justkyriecai/cesium/blob/main/python/cesium/stepper.py)
- [cesium `python/cesium/pipeline.py`](https://github.com/justkyriecai/cesium/blob/main/python/cesium/pipeline.py)
- [vLLM `vllm/v1/core/block_pool.py` and `kv_cache_utils.py`](https://github.com/vllm-project/vllm/tree/main/vllm/v1/core)
- [SGLang `python/sglang/srt/mem_cache/radix_cache.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py)
