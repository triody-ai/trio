# Chapter 5 Pages and memory (code walkthrough)

This chapter reads memory from the bottom up. First the arena's accounts (`page.rs`), then how the accounts become tensors (`arena.py`) and how the engine builds them (`engine.py`), then how an autoregressive node takes, publishes and gives back pages (`autoregressive.rs`), and last, preemption when memory runs out and the door's sum (`rewind.rs`, `door.rs`).

After the reading, we run the real engine on an arena of only 8 pages and watch the prefix cache and a preemption happen.

## 1 Learning objectives

After this chapter you will be able to:

1. Read the four states of a `Chunk`, and why `alloc` "fails without side effects".
2. Read the index's `insert`, `lookup` and `evict_one`, and say how cesium's cache differs from vLLM's as a data structure.
3. Read the view `Arena.pages` returns, and find the bytes of a page by its number.
4. Read an autoregressive node's `open`, `resume`, `step`, `publish`, `release` and `forget`.
5. Read how `step_for`, `preempt` and `evict_for` work together, how `owed` does the door's sum, and how `Manifest.slots` bounds the sessions a door lets in.
6. Watch a prefix hit and a preemption on the real engine, and explain the output line by line.

## 2 Where the code is

| File | Lines | What it holds |
|---|---:|---|
| `core/src/page.rs` | 584 | chunks, page classes, pools; allocation, reference counts, reclaiming; the content index and LRU |
| `python/cesium/arena.py` | 144 | the device memory itself: views of page classes, runs for weights, `arena_bytes` |
| `python/cesium/engine.py` | 594 | `chunk_for`; `Engine.add`, which registers page classes |
| `python/cesium/stepper.py` | 179 | `Manifest` (what a stepper asks for, `slots` among it) and `Binding` (what it is handed) |
| `core/src/sched/autoregressive.rs` | 829 | a node's pages: `open`, `resume`, `step`, `publish`, `release`, `forget`, `rewind` |
| `core/src/sched/node.rs` | 370 | `NodeState`, which the other parts ask: `restartable`, `running`, `forget`, `holds` |
| `core/src/sched/rewind.rs` | 110 | `preempt`, `evict_for`, and truncation (Chapter 6) |
| `core/src/sched/door.rs` | 530 | `room`, `admit`, `owed` |
| `core/src/sched/mod.rs` | 1027 | `block_hashes`, `give_back`, `kept`, `kv_bound` |
| `core/src/sched/tick.rs` | 393 | `step_for` |

## 3 The accounts: `page.rs`

### 3.1 Chunks and page classes

The comment at the top of the file states the whole design:

```rust
// core/src/page.rs (excerpt)
//! Page allocator: one pool of fixed-size chunks per device.
//!
//! Every byte a model touches comes from here: weights are pinned runs of
//! chunks, KV cache and other per-session state are pages of a slab class
//! carved from chunks.  Memory therefore flows between models on the same
//! device instead of being partitioned up front.  A class or a run lives in
//! one pool; chunks never move between pools.
//!
//! This is bookkeeping only.  The engine owns the actual buffer; the arena
//! decides which byte ranges belong to whom and never touches the bytes.
```

Each chunk is in one of four states:

```rust
enum Chunk {
    Free,
    /// First chunk of a pinned run of `len` chunks.
    Run {
        len: u32,
    },
    RunTail,
    /// Slab of one class; `used` counts live pages in it.
    Slab {
        class: ClassId,
        used: u32,
    },
}
```

`Run` and `RunTail` are weights: a contiguous run of chunks, the first recording the length and the rest marked as its tail. A `Slab` belongs to one page class, and `used` counts how many of its pages are in use; at zero, the chunk can go back to the pool.

A page class records how large its pages are, how many fit in a chunk, its list of free pages, and **a reference count for every page**:

```rust
pub struct Class {
    pub name: String,
    pub page_bytes: usize,
    pub pages_per_chunk: u32,
    pub pool: PoolId,
    free: Vec<PageId>,
    /// Reference count per page over the pool; 0 means not allocated.
    refs: Vec<u32>,
}
```

A page number counts within a pool: page p is in the pool's chunk `p / pages_per_chunk`, slot `p % pages_per_chunk`. `refs` is as long as the number of pages of this class the whole pool could hold, so a page number has its count whichever chunk it falls in.

### 3.2 Allocation: all of it, or no change at all

```rust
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
        // ... take n pages from the end of `free`, set their counts to 1, add one to their chunks' `used`
```

Three things are worth noticing:

1. **It checks first, then acts.** `available` is the class's free pages plus the pages the pool's free chunks could be cut into. If that is not enough, it returns an error and has changed nothing. So the scheduler can safely "try to take pages for a step": if it gets none, the step stays out of the batch, and there is nothing to undo.
2. **Reclaiming is lazy.** `reclaim` runs only when pages run short: it returns slabs whose `used` is 0 to the pool, and removes that chunk's pages from its class's free list. Otherwise an empty chunk stays with its class, which uses it directly the next time it needs pages.
3. **A class takes chunks as it needs them.** When its free pages run short, it takes a chunk from the pool, marks it as a slab of the class and cuts it into pages. That is the whole implementation of "memory flows between models".

### 3.3 Reference counts

```rust
    /// Take one more reference on a page (sharing between sessions).
    pub fn share(&mut self, class: ClassId, page: PageId) {
        let r = &mut self.classes[class].refs[page as usize];
        assert!(*r > 0, "share of unallocated page {page}");
        *r += 1;
    }

    /// Drop one reference; the page returns to the free list at zero.
    pub fn free(&mut self, class: ClassId, page: PageId) {
        let chunk = self.chunk_of(class, page);
        let c = &mut self.classes[class];
        let r = &mut c.refs[page as usize];
        assert!(*r > 0, "free of unallocated page {page}");
        *r -= 1;
        if *r == 0 {
            c.free.push(page);
            let Chunk::Slab { used, .. } = &mut self.chunks[chunk] else {
                unreachable!()
            };
            *used -= 1;
        }
    }
```

Every place in the scheduler that gives a page back ends in this `free`. It does not care who holds the page: a session, the index, an element of a stream; each holder has one reference and gives back its own.

### 3.4 The content index

```rust
    /// Remember `pages` under `hash`.  The index takes its own reference.
    pub fn insert(&mut self, hash: u64, class: ClassId, pages: &[PageId]) {
        if self.index.contains_key(&hash) {
            return;
        }
        for &p in pages {
            self.share(class, p);
        }
        self.tick += 1;
        self.lru.insert((self.tick, hash));
        self.index.insert(
            hash,
            Entry {
                class,
                pages: pages.to_vec(),
                last_use: self.tick,
            },
        );
    }

    /// Look up `hash`, marking it recently used.  The caller must `share`
    /// the pages it keeps.
    pub fn lookup(&mut self, hash: u64) -> Option<(ClassId, &[PageId])> { /* refreshes last_use */ }

    /// Drop the least recently used entry whose pages nobody else holds.
    pub fn evict_one(&mut self) -> bool {
        let victim = self.lru.iter().copied().find(|&(_, h)| {
            let e = &self.index[&h];
            e.pages
                .iter()
                .all(|&p| self.classes[e.class].refs[p as usize] == 1)
        });
        let Some(key) = victim else { return false };
        self.lru.remove(&key);
        let e = self.index.remove(&key.1).unwrap();
        self.free_all(e.class, &e.pages);
        true
    }
```

The index is a **holder**: when it records a page it takes a reference on it, and when it evicts the entry it drops that reference. `lru` is a set ordered by `(last_use, hash)`, and `evict_one` searches it from the oldest for the first entry whose every page has a count of 1, that is, one only the index still holds.

`alloc_or_evict` joins allocation and eviction:

```rust
    pub fn alloc_or_evict(&mut self, class: ClassId, n: usize) -> Result<Vec<PageId>, OutOfMemory> {
        loop {
            match self.alloc(class, n) {
                Ok(pages) => return Ok(pages),
                Err(OutOfMemory) if self.evict_one() => continue,
                Err(e) => return Err(e),
            }
        }
    }
```

Every time the scheduler takes pages for a node, it uses this function.

### 3.5 Asking whether there is enough

The door asks a different question: whether several classes **together** can give this many more pages.

```rust
    pub fn fits(&self, pages: &[(ClassId, usize)]) -> bool {
        let mut want = vec![0; self.classes.len()];
        for &(class, n) in pages {
            want[class] += n;
        }
        let mut chunks = vec![0; self.pools.len()];
        for (c, n) in self.classes.iter().zip(want) {
            chunks[c.pool] += n
                .saturating_sub(c.free.len())
                .div_ceil(c.pages_per_chunk as usize);
        }
        chunks
            .iter()
            .zip(&self.pools)
            .all(|(n, p)| *n <= p.free.len())
    }
```

Each class first uses its own free pages; what they do not cover is converted to chunks, the chunks of one pool are added up and compared with the pool's free chunks. It neither evicts nor reclaims, so it may say "no" where the answer is "yes", but never the other way round.

## 4 The bytes: `arena.py`

Rust keeps the accounts; Python holds the memory. An `Arena` is a one-dimensional `torch.uint8` tensor whose length is a whole number of chunks:

```python
# python/cesium/arena.py (excerpt)
        self.buf = torch.empty(nbytes - nbytes % chunk_bytes, dtype=torch.uint8, device=device)
```

At `bind`, a stepper asks it for a view of a page class:

```python
    def pages(self, cls: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        """Every page of a class as one view: [chunks, pages_per_chunk, *shape], on the class' device.

        Page `p` of the class is `view[p // pages_per_chunk, p % pages_per_chunk]`.
        """
        arena, page_bytes = self.classes[cls]
        ...
        ppc = self.chunk_bytes // page_bytes
        size = (arena.chunks, ppc, *shape)
        ...
        strides = (self.chunk_bytes // item, page_bytes // item, *reversed(inner))
        return torch.as_strided(arena.buf.view(dtype), size, strides)
```

The view covers the whole arena: the first dimension steps over a chunk, the second over a page, and the rest is a page's own shape. It copies nothing; it is another way of looking at the same bytes. Which chunks belong to the class right now is not the view's business but the accounts'; a stepper only indexes the view with the page numbers the scheduler gives it, so it only ever touches its own bytes. The first `...` hides one check: with worker processes (`Engine(processes=True)`), a class on a device another process holds has no arena here, and `pages` refuses it, since a page is read in the process of its device.

Weights take another path:

```python
    def reserve(self, nbytes: int) -> Run:
        """Pin a contiguous run large enough for `nbytes`."""
        chunks = math.ceil(nbytes / self.chunk_bytes)
        try:
            start = self.core.reserve(chunks, self.pool)
        except ValueError:
            gib = 1 << 30
            raise MemoryError(
                f"{nbytes / gib:.1f} GiB of weights do not fit what is left of {self.device}'s arena "
                f"({self.nbytes / gib:.1f} GiB in all). Give the arena more of the device "
                "(--gpu-memory-utilization), or the model a second device (--device cuda:0,cuda:1)"
            ) from None
        return Run(self, start, chunks)
```

`Run.tensor(shape, dtype)` carves tensors out of these contiguous bytes one after another, each starting at a 256-byte boundary. A stepper first works out with `weight_bytes` how many bytes all its weights take, calls `reserve` once, then calls `tensor` for each.

How large an arena is, is worked out here too:

```python
def arena_bytes(device: torch.device, memory: int | float) -> int:
    """What a device gives its arena: `memory` bytes, or that fraction of the device, less what is taken already."""
    if isinstance(memory, int):
        return memory
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        return int(total * memory) - (total - free)
    return int((8 << 30) * memory)
```

`total - free` is the memory already taken at this moment, and it comes off the fraction. A CPU has no "whole device", so a fraction is taken of 8 GiB; tests usually give bytes directly.

## 5 How the engine builds the arenas: `engine.py`

```python
# python/cesium/engine.py (excerpt)
def chunk_for(steppers: list[Stepper], minimum: int = 2 << 20) -> int:
    """The smallest chunk of whole pages of the steppers' largest that is at least `minimum`.  A chunk is cut into
    whole pages of one class and what is left of it is nobody's: rounded up to a power of two, the chunk of an
    8B decoder (a page of 2.25 MiB) was 4 MiB, and nearly half the arena lay empty behind its KV."""
    sizes = [
        size
        for s in steppers
        for size in (s.manifest.kv_page_bytes, s.manifest.state_pages and s.manifest.state_pages[0])
        if size
    ]
    largest = max(sizes, default=minimum)
    return largest * -(-minimum // largest)
```

`-(-minimum // largest)` is `ceil(minimum / largest)`. A largest page of 2.25 MiB gives a chunk of 2.25 MiB; a largest page of 512 KiB gives 4 of them, 2 MiB. A server computes the chunk once from all its steppers and gives it to the engine: `Engine(device, memory, chunk_for(steppers), sessions=sessions)`. The engine then makes one arena per device from `arena_bytes`, the first with a new allocator and the rest beside it (`Arena.beside`), all under one allocator.

When `Engine.add` registers a stepper, it makes page classes from its manifest and hands their numbers to the stepper's `bind`:

```python
        kv_class = kv_bytes = None
        if m.kv_page_bytes is not None:
            kv_bytes = m.kv_page_bytes
            kv_class = self._page_class(f"{m.name}.kv", kv_bytes, device)
        state_class = state_bytes = None
        if m.state_pages is not None:
            state_bytes, _ = m.state_pages
            state_class = self._page_class(f"{m.name}.state", state_bytes, device)
        emit_class = (
            self._page_class(f"{m.name}.emit", m.emit, device if emit_device is None else emit_device)
            if m.emit
            else None
        )
```

The manifest then goes to the scheduler as it is, read there by its fields' names, with the bytes it names replaced by the classes just made (`self.core.register(m, kv_class=..., state_class=..., emit_class=..., worker=...)`). The stepper gets the same classes in its `Binding`: `stepper.bind(Binding(arena.device, arena, *spec))`, where `spec` is `(kv_class, kv_bytes, state_class, state_bytes, emit_class, m.emit or None)`.

The emit class can be made on another device (`emit_device`). Where each stepper goes is said by the pipeline's assembly (`Served.place` in `assembly.py`), and the server passes it on:

```python
# python/cesium/assembly.py (excerpt), Served.place
        return [(d, where[1] if i == 0 and len(where) > 1 else None) for i, d in enumerate(where)]
```

```python
# python/cesium/server.py (excerpt)
        for s, (where, emit) in zip(steppers, self.served.place(len(self.engine.devices), placement)):
            self.engine.add(s, device=where, emit_device=emit)
```

The first stepper (the thinker) has its emitted pages placed where the second (the talker) runs, so the thinker writes them there once, rather than the talker gathering them across devices at every step.

One more check is worth a look: a stepper with a worker of its own (`own_worker`) cannot hold arena pages. Steppers on one device run in turn on one worker, so a page cannot be taken by another step while a step that uses it is still running; a separate worker breaks that order.

```python
            if m.own_worker:
                if m.kv_page_bytes or m.state_pages or m.emit:
                    raise ValueError(f"{m.name} holds arena pages in its steps and cannot run on a worker of its own")
```

## 6 A node's pages: `autoregressive.rs`

### 6.1 Opening: the hash chain is worked out first

```rust
// core/src/sched/autoregressive.rs (excerpt), Autoregressive::open
        let mut seed = DefaultHasher::new();
        stepper.hash(&mut seed);
        match &cond {
            Some(Payload::Tokens(t)) => t.hash(&mut seed),
            Some(Payload::Bytes(b)) => b.hash(&mut seed),
            Some(Payload::Pages { pages, .. }) => (pages, now_ns).hash(&mut seed),
            None => {}
        }
        let seed = seed.finish();
        let plain = tokens.iter().position(|&t| t < 0).unwrap_or(tokens.len());
        let hashes = block_hashes(&tokens[..plain], tpp as usize, 0, &[], seed);
```

The chain starts from `seed`, made of the stepper's number and the node's cond; when the cond is pages, the moment it arrived goes in too, so nobody can collide with it. `plain` is the position of the first placeholder `-1`, and the hashes go only that far. `block_hashes` makes one hash per full page, each hashed from its parent:

```rust
// core/src/sched/mod.rs (excerpt), block_hashes
        let mut h = DefaultHasher::new();
        parent.hash(&mut h);
        tokens[b * tpp..(b + 1) * tpp].hash(&mut h);
        parent = h.finish();
        out.push(parent);
```

It can carry on from the middle (`from_token` and `prev`): each time a node that reads no stream says a token, `say` uses it to extend the chain.

### 6.2 Before the first step: the cache is looked up

```rust
    fn resume(&mut self, spec: &Manifest, arena: &mut Arena) {
        if self.num_computed_tokens > 0
            || !self.pages.is_empty()
            || spec.state_pages.is_some()
            || spec.emit.is_some()
        {
            return;
        }
        let (class, tpp) = spec.kv();
        let mut cached = 0;
        for (i, h) in self.hashes.iter().enumerate() {
            let Some((_, ps)) = arena.lookup(*h) else {
                break;
            };
            let p = ps[0];
            arena.share(class, p);
            self.pages.push(p);
            cached = (i + 1) * tpp as usize;
        }
        self.num_computed_tokens = cached.min(self.tokens.len().saturating_sub(1));
    }
```

`resume` is called at the start of `step`, so it only does anything while the node has no pages and has computed nothing: the first time the session is packed into a batch, or when it starts over after a preemption. The `min` on the last line is "the last token is always computed again".

### 6.3 How many pages a step takes

```rust
// Autoregressive::step (excerpt)
        let need = (end + steps as usize - 1).div_ceil(tpp as usize) - *base / tpp as usize;
        if pages.len() < need {
            let want = need - pages.len();
            match arena.alloc_or_evict(class, want) {
                Ok(mut p) => pages.append(&mut p),
                Err(OutOfMemory) => return None,
            }
        }
        let emit = match (outputs.len() > 1, spec.emit) {
            (true, Some(class)) => match arena
                .alloc_or_evict(class, n_tok + steps as usize - 1 + spec.emit_extra as usize)
            {
                Ok(p) => p,
                Err(OutOfMemory) => return None,
            },
            _ => Vec::new(),
        };
```

`end` is the position this step computes up to, `steps` is how many decode steps a batch runs on the device in a row (`decode_steps`), and `base` is the number of positions the sliding window has already dropped. So `need` is the number of pages from the window's start to the last position of this step. If they cannot be had, the function returns `None` and the step stays out of the batch. A stepper with resident state takes its state pages the same way, just above this, at the node's first step.

Emitted pages are given for the positions the step will produce, plus `emit_extra`. Qwen3-Omni's thinker sets `emit_extra=9`: at the start of a turn it emits nine vectors more around its first token (the assistant's opening and the markers). A window that emits pages takes one per new position plus the manifest's `emit_beside` (`window.rs`); MiniCPM-o's microphone encoder uses that for the camera frame that came during the second it reads.

### 6.4 After a step: publish and release

```rust
    fn publish(&mut self, spec: &Manifest, arena: &mut Arena) {
        let (class, tpp) = spec.kv();
        let full = self.num_computed_tokens / tpp as usize;
        while self.indexed < full.min(self.hashes.len())
            && spec.state_pages.is_none()
            && spec.emit.is_none()
            && self.base == 0
        {
            let block = self.indexed;
            arena.insert(self.hashes[block], class, &self.pages[block..block + 1]);
            self.indexed += 1;
        }
    }
```

`indexed` records how many pages have been published, so each call publishes only newly full pages. The first condition says only pages with a hash are published (a node that reads a stream has hashes only for its prompt); the other three are the three cases of "nothing is published" from section 4.1 of the concept chapter: resident state, emitted pages, a window that has moved.

```rust
    fn release(&mut self, spec: &Manifest, arena: &mut Arena) {
        let (class, tpp) = spec.kv();
        let tpp = tpp as usize;
        if self.done {
            self.free(spec, arena);
        } else if spec.sliding_window > 0 {
            // ...
            let first =
                (self.num_computed_tokens + 1).saturating_sub(spec.sliding_window as usize) / tpp;
            let pinned = match spec.keep_prompt {
                true => prompt_of(&self.tokens, self.generated, &self.reading).div_ceil(tpp),
                false => 0,
            };
            // Until the window has left the prompt's pages nothing has gone, and `base` is 0.
            let gone = first.saturating_sub(self.base / tpp + pinned);
            for p in self.pages.drain(pinned..pinned + gone) {
                arena.free(class, p);
            }
            self.base += gone * tpp;
        }
    }
```

A node that is done gives everything back. One that is not done but keeps a sliding window gives back the pages its next step can no longer see, and `base` moves forward with them. `first` is the first page the window still covers. With `keep_prompt` (MiniCPM-o's backbone), the `pinned` pages of the prompt stay at the front of the table and only the pages between them and the window go; without it, `pinned` is 0 and the pages go from the front.

Emitted pages are dealt with in `apply`: the pages a step actually used are pushed as elements onto its second output stream; the ones it did not use, or all of them if the step's output is refused (because the output stream is full, for example), go back through `give_back`:

```rust
// core/src/sched/mod.rs (excerpt)
/// Of the pages a step was given for what it emits, those it did not put in what it made go back to the arena:
/// all of them, if what it made is refused.
fn give_back(arena: &mut Arena, class: ClassId, given: &[PageId], made: Option<&[(Payload, u64)]>) {
```

### 6.5 Preempted: forget

```rust
    /// Whether the node can start over from its prompt: one that reads pages cannot, the pages are gone.
    pub(super) fn restartable(&self) -> bool {
        self.reading.is_none()
    }

    /// Preempted: its pages go back to the arena, and it starts over from its prompt when it next runs.
    pub(super) fn forget(&mut self, spec: &Manifest, arena: &mut Arena) {
        self.free(spec, arena);
        self.num_computed_tokens = 0;
        self.base = 0;
        self.indexed = 0;
    }
```

`forget` leaves `tokens` and `hashes` alone: what the node said is still there, only its KV is gone. The next `step` calls `resume`, which walks the whole hash chain in the index and finds the pages it published.

`restartable` is one line: a node that reads a stream (`reading` is not empty) cannot start over. This line decides which sessions can be preempted.

The rest of the scheduler does not see `Autoregressive` directly. It holds a `NodeState` for each node and asks it (`node.rs`), and a node of another kind answers for itself:

```rust
// core/src/sched/node.rs (excerpt)
    pub(super) fn restartable(&self) -> bool {
        self.autoregressive()
            .is_none_or(Autoregressive::restartable)
    }

    /// The node has computed something that pages taken back would undo.
    pub(super) fn running(&self) -> bool {
        self.autoregressive().is_some_and(Autoregressive::running)
    }
```

`Autoregressive::running` is `num_computed_tokens > 0`. A window or denoising node is always restartable and never running: it is never preempted for, and it only ever waits.

## 7 When there is not enough: `step_for`, `preempt`, `evict_for`

```rust
// core/src/sched/tick.rs (excerpt)
    fn step_for(
        &mut self,
        id: SessionId,
        n: usize,
        spec: &Manifest,
        room: u32,
    ) -> Option<(StepKind, Resource)> {
        let running = self.sessions[&id].nodes[n].running();
        match self.make_step(id, n, spec, room) {
            None if running && (self.preempt(id) || self.evict_for(id)) => {
                self.make_step(id, n, spec, room)
            }
            step => step,
        }
    }
```

`pack` calls `step_for` for each candidate. When the pages cannot be had:

- The node is not running (`running` is false): it returns `None`, and waits.
- The node is running: it first tries `preempt`, and if that preempts someone, it makes the step again; if not, it calls `evict_for`.

```rust
// core/src/sched/rewind.rs (excerpt)
    pub fn preempt(&mut self, keep: SessionId) -> bool {
        let victim = self
            .sessions
            .iter()
            .filter(|(&id, r)| {
                id != keep
                    && r.nodes.iter().all(NodeState::restartable)
                    && r.nodes.iter().any(NodeState::running)
            })
            .max_by_key(|(_, r)| r.seq)
            .map(|(&id, _)| id);
        let Some(id) = victim else { return false };
        self.counts.preemptions += 1;
        let session = self.sessions.get_mut(&id).unwrap();
        for (n, state) in session.nodes.iter_mut().enumerate() {
            state.forget(&self.steppers[session.steppers[n]].spec, &mut self.arena);
        }
        true
    }
```

A victim must meet three conditions: it is not the session itself; every node of it can start over; one of its nodes has computed something to give back. Among those, the one with the largest `seq`, the latest through the door, is chosen.

`evict_for` picks a victim by the same conditions, and if it finds none it fails `keep` itself:

```rust
    pub(super) fn evict_for(&mut self, keep: SessionId) -> bool {
        let victim = /* the same filter as preempt, the largest seq */;
        let id = victim.unwrap_or(keep);
        self.fail(id, "out of memory".into());
        id != keep
    }
```

In `step_for`, `evict_for` is only called after `preempt` returned false, when there is no eligible victim, so the session that fails is always `keep` itself. The test `out_of_memory_with_nothing_to_preempt_fails_instead_of_spinning` (`fed_tests.rs`) is this case: two sessions, each with a node that reads pages, squeezed into four KV pages; neither can be preempted, and in the end one fails with `out of memory`, every session ends, and none spins in place.

## 8 The door's sums

### 8.1 Pages: `owed`

```rust
// core/src/sched/door.rs (excerpt)
    /// Pages `session` may still take, by class, wherever a manifest bounds what a node holds: a window of KV,
    /// resident state, a stream of pages no longer than its buffer.  A node that keeps every position it
    /// computes has no bound, and is owed nothing.
    fn owed(&self, session: &Session) -> Vec<(ClassId, usize)> {
        let mut owed = Vec::new();
        for (n, node) in session.nodes.iter().enumerate() {
            let spec = &self.steppers[session.steppers[n]].spec;
            let outputs = &session.pipeline.nodes[n].outputs;
            let (kv, state, emits) = node.holds(spec, outputs);
            owed.extend(kv);
            if let Some((class, most)) = spec.state_pages {
                owed.push((class, (most as usize).saturating_sub(state)));
            }
            // What is in the stream already is counted again: a buffer's worth is little, and this errs to no.
            if let (Some(class), Some(&s)) = (spec.emit, emits) {
                owed.push((class, session.pipeline.streams[s].buffer as usize));
            }
        }
        owed
    }
```

The door asks each node what it holds (`holds`): an autoregressive node answers with the KV it may still take (`kv_bound` less the pages it has), the pages of state it has, and its second output; a denoising node with its state pages; a window with the stream it emits on. The bound on KV comes from `kv_bound`:

```rust
// core/src/sched/mod.rs (excerpt)
fn kept(spec: &Manifest, prompt: usize, max_new: usize) -> Option<usize> {
    let window = spec.sliding_window as usize;
    // A prompt that is kept is kept beside the window, to the page it ends in.
    let beside = match spec.keep_prompt {
        true => prompt.next_multiple_of(spec.tokens_per_page.max(1) as usize),
        false => 0,
    };
    (window > 0).then(|| (window + beside).min(prompt.saturating_add(max_new)))
}

fn kv_bound(spec: &Manifest, prompt: usize, max_new: usize) -> Option<usize> {
    let kept = kept(spec, prompt, max_new)?;
    let chunk = if prompt > spec.sliding_window as usize {
        prompt.min(spec.max_num_batched_tokens as usize)
    } else {
        0
    };
    Some((kept + chunk).div_ceil(spec.tokens_per_page as usize) + 1)
}
```

Without a sliding window, `kept` returns `None`, the `?` makes `kv_bound` return `None` too, and the node is not counted. With a window, the bound is the window (with the prompt beside it, to a whole page, where the manifest says `keep_prompt`), or all the positions the node will ever have if that is less; plus a chunk of prompt when the prompt is longer than the window (a step of the prompt writes that many positions beyond the window); plus the page the newest position is in.

`admit` puts together the `owed` of every open session and the new one, and asks `fits` once:

```rust
        if fed(session) {
            let open = || self.sessions.values().chain([session]);
            let owed: Vec<(ClassId, usize)> = open().flat_map(|s| self.owed(s)).collect();
            if !self.arena.fits(&owed) {
                return Err(Refusal::Memory);
            }
```

`fed` means "this session still has an open stream the client gives". Only such a session goes through this sum. (The lines after it are the door's other sum, of time: `Refusal::Late`, Chapter 6.)

### 8.2 State outside pages: `Manifest.slots`

Some steppers keep a session's state outside the arena. PersonaPlex's Mimi encoder and decoder run kyutai's streaming Mimi, with a slot per call inside its own object; PersonaPlex's language model keeps a table of delays a row a call; MiniCPM-o's microphone encoder and its vocoder keep per-call state the same way. None of that is in pages, so `owed` cannot count it. Instead such a stepper says how many sessions it has room for:

```python
# python/cesium/stepper.py (excerpt), Manifest
    #: Sessions it has room for at once, where it keeps a session's state in a slot of its own and not in pages
    #: (a codec's streaming state, a table a row a call): the door holds no more than the fewest of an engine's
    #: steppers have, so a session is refused there and not failed at the step that finds no slot.  0: it keeps
    #: no slots, and takes as many as come.
    slots: int = 0
```

```python
# python/cesium/models/moshi.py (excerpt), MimiEncoder
        self.manifest = Manifest(
            name="mimi_enc",
            stride=1,
            max_num_batched_tokens=1 << 20,
            max_batch_size=slots,
            emit=CODEBOOKS * 4,
            slots=slots,
        )
```

The door reads the slots itself, as the first thing it checks after whether it has shut:

```rust
// core/src/sched/door.rs (excerpt)
    pub fn room(&self) -> Option<usize> {
        let slots = self.steppers.iter().map(|s| s.spec.slots as usize);
        let most = slots.filter(|&n| n > 0).chain(self.max_sessions).min();
        match (self.shut, most) {
            (true, _) => Some(0),
            (false, most) => most.map(|most| most.saturating_sub(self.sessions.len())),
        }
    }
```

The bound is the fewest slots of any stepper that has slots, and the engine's `sessions` if it was given one. When `room()` is `Some(0)`, `admit` refuses with `Refusal::Sessions`. A server sets the slots aside when it starts: `cesium serve --sessions`, or the catalog row's `sessions` (64 for PersonaPlex and MiniCPM-o), goes to the pipeline's assembly, which makes its steppers with that many slots (`moshi.MimiEncoder(model, slots=sessions)` in `assembly.py`).

## 9 Running it: a prefix hit and a preemption

`docs/zero-to-cesium/code/pages.py` uses `count` from Chapter 2 (the next token is the last one plus one, 4 positions a page) and runs two experiments on an arena of 2 chunks of 4 pages each, 8 pages in all:

```bash
python docs/zero-to-cesium/code/pages.py
```

Output:

```text
== prefix cache: the second session's first 8 tokens are the first's ==
  session 1  computes  9 positions from  0, pages [2, 1, 0]
  the first session is over, free pages 6 / 8: two stay in the index
  session 2  computes  1 position  from  8, pages [2, 1, 0]

== preemption: session 1 needs a 5th page, and all 8 are in use ==
  session 1  computes 12 positions from  0, pages [2, 1, 0]
  session 2  computes  4 positions from  0, pages [3]
  session 1  computes  1 position  from 12, pages [2, 1, 0, 4]
  session 2  computes  8 positions from  4, pages [3, 6, 5]
  session 1  computes  1 position  from 13, pages [2, 1, 0, 4]
  session 2  computes  1 position  from 12, pages [3, 6, 5, 7]
  session 1  computes  1 position  from 14, pages [2, 1, 0, 4]
  session 2  computes  1 position  from 13, pages [3, 6, 5, 7]
  session 1  computes  1 position  from 15, pages [2, 1, 0, 4]
  session 2  computes  1 position  from 14, pages [3, 6, 5, 7]
  session 1  computes  1 position  from 16, pages [2, 1, 0, 4, 7]
  session 2  computes  4 positions from 12, pages [3, 6, 5, 7]
  session 2  computes  1 position  from 16, pages [3, 6, 5, 7, 2]
  preemptions 1; free pages 1 / 8
```

**The prefix cache.** Session 1's prompt is 9 tokens, computed in one step on 3 pages (page numbers come from the end of the free list; their order does not matter). It says one token and is done: it has computed 9 positions and filled 2 pages, and those 2 pages (2 and 1) are published to the index. When it ends, each of its 3 pages loses a reference: pages 2 and 1 keep the index's reference, and page 0 goes back to the free list. So there are 6 free pages. Session 2's first 8 tokens are the same; `resume` finds those 2 pages along the hash chain, so it starts at position 8 and computes 1 position, taking 1 new page (which happens to be page 0 again).

**Chunking is the scheduler's choice.** In the first batch of the preemption experiment, both prompts are 12 tokens, but `max_num_batched_tokens` is 16: session 1 takes 12, leaving 4 for session 2, so session 2's prompt is cut into chunks of 4 and 8. No setting says how large a chunk is; the token budget cuts it as the batch is packed.

**The preemption.** In the 6th batch, session 1 is to write position 16 and needs a 5th page, and all 8 pages are in use: session 1's 4 pages are all full and published, and of session 2's 4 pages, 3 are published and page 7 is not yet full. Every page in the index is still held by a session as well, with a count of 2, so none can be evicted. Session 1 is running, so `step_for` calls `preempt`: session 2 is the only candidate, and the latest through the door. Each of its 4 pages loses a reference: the published 3, 6 and 5 stay in the index, the unfilled page 7 goes back to the free list, and session 1 takes it at once. Session 2 is not in this batch: the first step of its restart needs a new page, and there is none left.

**The recovery.** Session 1 ends after its 6th token and gives back its pages (the published ones stay in the index). Session 2 starts over: `resume` finds 3 pages, that is 12 positions. Of the 4 tokens it had said, the KV of the first 3 was on the page that was not full, which is gone, so they are computed again, and the 4th was the one to compute next anyway. So it "computes 4 positions from 12", on page 7, which has just come free. Its next step needs a 5th page, and there is no free page, so `alloc_or_evict` evicts the least recently used entry in the index, session 1's first page (page 2), and session 2 takes it.

At the end there is 1 free page: when session 2 ends, page 2, which it had not filled, goes back to the free list. The other 7 pages are the full pages both sessions left in the index, and whoever needs pages gets them in order of least recent use.

## 10 mini-cesium: the same accounts in fewer lines

The `Arena` of `mini_cesium.py` has a single page class and no chunks or pools, but its reference counts and index mean the same as the real arena's:

```python
# docs/zero-to-cesium/code/mini_cesium.py (excerpt)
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

    def insert(self, key: int, page: int) -> None:
        if key not in self.index:
            self.share(page)
            self.index[key] = page

    def evict_one(self) -> bool:
        """Evict an entry only the index holds. A dict keeps insertion order: the oldest goes (real cesium: LRU)."""
        for key, page in self.index.items():
            if self.refs[page] == 1:
                del self.index[key]
                self.free([page])
                return True
        return False
```

The scheduler's `_resume` and `_publish` correspond to `resume` and `publish` in `autoregressive.rs`:

```python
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


def _publish(self, st: Autoregressive, m: Manifest) -> None:
    """Publish the prompt's newly full pages to the index, so later sessions find them by content."""
    while st.indexed < min(st.computed // m.tokens_per_page, len(st.keys)):
        self.arena.insert(st.keys[st.indexed], st.pages[st.indexed])
        st.indexed += 1
```

mini-cesium leaves out three things: chunks and page classes (there is one kind of page), preemption (a step that cannot get pages waits), and hashes of the tokens a node says (only prompts are cached). An exercise in Chapter 7 asks you to put preemption back: pick a victim by `preempt`'s three conditions, call `forget`, and watch it find itself again in the index.

## 11 Compared: vLLM's `BlockPool`

vLLM V1's prefix cache means almost the same as cesium's, but one difference in the data structure is interesting: **who holds the blocks in the cache**.

```python
# vllm/v1/core/block_pool.py (excerpt), BlockPool.touch
        for block in blocks:
            if block.is_null:
                continue
            # ref_cnt=0 means this block is in the free list (i.e. eviction
            # candidate), so remove it.
            if block.ref_cnt == 0:
                self.free_block_queue.remove(block)
            block.ref_cnt += 1
```

In vLLM, when a request is done with a block, its count drops to 0 and it goes back to the free queue, but its hash stays, and it can still be found: **the cache is the blocks in the free queue that still remember their content**. A hit takes the block out of the free queue; allocating a new block takes one from the head of the queue, and if it still carries a hash, removes it from the hash table on the way, which is the eviction. The order of the free queue is the LRU order. nano-vllm's `BlockManager` is a minimal version of the same idea.

In cesium, the index is a holder with a reference of its own: **pages in the cache are not on the free list**. The free list has only pages nobody wants, eviction is an explicit act (`evict_one`), and only entries nobody but the index holds are evicted.

The two designs have the same effect: the cache stands in nobody's way. cesium's costs one explicit eviction, and buys one rule for everything: each holder has one reference, whether it is a session, the index or an element of a stream. The elements of Chapter 2's streams that carry pages use the same `share` and `free`.

SGLang's `RadixCache` goes another way: it builds a radix tree over tokens, each node recording the KV of its run of tokens and a lock count, and evicts from unlocked leaves. Its strength is that a common prefix of any length hits, not limited by page boundaries, and it can order requests by longest prefix match.

| | vLLM `BlockPool` | SGLang `RadixCache` | cesium `Arena` |
|---|---|---|---|
| Unit cached | a full block | a run of tokens on the tree | a full page |
| How it is found | hash chain → block | longest prefix match down the tree | hash chain → page |
| Who holds the cache | nobody: free blocks with count 0 that still carry a hash | the tree itself, with lock counts | the index, with a reference |
| Eviction | allocation takes a block with a hash from the head of the free queue | from unlocked leaves | `evict_one`: the least recently used entry only the index holds |
| Order considers hits | no | can (longest prefix match and other policies) | no, deadlines |

## 12 Summary and exercises

### 12.1 Summary

`page.rs` is a set of accounts: a chunk is free, a run, a run's tail or a slab; a page class takes chunks as it needs them; `alloc` checks before it acts and changes nothing when it fails; reclaiming happens only when pages run short. Every page has a reference count, and a session, the index and an element of a stream each hold one. The index takes a reference when it records a page, `evict_one` evicts only the least recently used entry nobody but the index holds, and `alloc_or_evict` joins allocation and eviction; `fits` answers whether several classes together can give so many more pages, and would rather say no. `arena.py` holds the memory itself, uses `as_strided` to see the whole arena as a `[chunks, pages, *shape]` view of a page class, carves weights out of a pinned run in order, and works out an arena's size (`arena_bytes`). `chunk_for` makes a chunk the smallest whole number of the largest page that is at least 2 MiB, and `Engine.add` makes the KV, state and emit classes from the manifest. An autoregressive node works out its hash chain at `open`, looks up the cache with `resume` before its first step, tops up its pages in `step` from the window's start to the step's last position, then after `apply` `publish`es newly full pages and `release`s the pages of a finished node or those that left its window (but the prompt's, with `keep_prompt`), and `forget`s when preempted. When pages cannot be had, a node that is not running waits, a running one preempts the latest session through the door that can start over, and failing that fails itself. The door uses `owed`, `holds` and `kv_bound` to work out the bounded part of every session's memory and asks `fits` once for a session the world feeds; state kept outside pages is bounded by `Manifest.slots`, which the door reads in `room`.

### 12.2 Exercises

1. Why does `alloc` check `available` before doing anything? If it were changed to "take pages as it goes, and give back what it took if there are not enough", what would that mean for the scheduler?
2. A page class has 1 MiB pages and chunks are 4 MiB. The arena has 10 chunks, 3 of them weights; the class already has 2 slabs with 5 pages in use, and there are no other classes. What does `available` return?
3. The view `Arena.pages` returns covers the whole arena, including the chunks the weights take. Why is that not dangerous?
4. In the prefix-cache experiment of `pages.py`, if session 2's prompt were `[1, 2, 3, 4, 5, 6, 7, 8]`, exactly the first 8 tokens of session 1's, from which position would its first step start, and how many positions would it compute? Why?
5. Why is `resume` called at the start of `step` and not at `open`?
6. Suppose a language model's `sliding_window` is 3,000 with 16 positions a page, a call's prompt is 200 tokens and `max_new` is very large. What is `kv_bound`? What if the prompt is 4,000 tokens and `max_num_batched_tokens` is 2,048? And with `keep_prompt` and the 200-token prompt?
7. vLLM's cached blocks are in its free queue; cesium's cached pages are not on its free list. Which design makes "how much free memory does this device have" easier to answer? Why does the door's `fits` choose not to count the cache as available?
8. Why is a codec that keeps its streaming state in its own object bounded by `slots` at the door, and not by `owed`? What would happen to the sixty-fifth call on a server whose `mimi_enc` has 64 slots?

## References

- [cesium `core/src/page.rs`](https://github.com/justkyriecai/cesium/blob/main/core/src/page.rs)
- [cesium `python/cesium/arena.py`](https://github.com/justkyriecai/cesium/blob/main/python/cesium/arena.py)
- [cesium `core/src/sched/autoregressive.rs`, `node.rs`, `rewind.rs`, `door.rs`](https://github.com/justkyriecai/cesium/tree/main/core/src/sched)
- [vLLM `vllm/v1/core/block_pool.py`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/block_pool.py)
- [vLLM design docs: Automatic Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching.html)
- [SGLang `python/sglang/srt/mem_cache/radix_cache.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py)
- [nano-vllm `nanovllm/engine/block_manager.py`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/block_manager.py)
