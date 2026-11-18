# 第 5 章 页与显存（代码走读）

这一章从下往上读显存：先读 arena 的账本（`page.rs`），再读账本怎样变成张量（`arena.py`）和引擎怎样建起它（`engine.py`），然后读一个自回归节点怎样拿页、发布页、还页（`autoregressive.rs`），最后读显存不够时的抢占和门的账（`rewind.rs`、`door.rs`）。

读完以后，我们在一个只有 8 页的 arena 上跑真实的引擎，亲眼看前缀缓存和抢占。

## 1 本章学习目标

完成本章学习后，你将能够：

1. 读懂 `Chunk` 的四种状态，以及 `alloc` 为什么「失败时没有副作用」。
2. 读懂索引的 `insert`、`lookup`、`evict_one`，说出 cesium 的缓存和 vLLM 的缓存在数据结构上的不同。
3. 读懂 `Arena.pages` 返回的视图，按页号找到一页的字节。
4. 读懂一个自回归节点的 `open`、`resume`、`step`、`publish`、`release`、`forget`。
5. 读懂 `step_for`、`preempt`、`evict_for` 的配合，以及 `owed` 怎样给门算账。
6. 在真实的引擎上观察一次前缀命中和一次抢占，逐行解释输出。

## 2 定位源码

| 文件 | 行数 | 内容 |
|---|---:|---|
| `core/src/page.rs` | 587 | 块、页类、池；分配、引用计数、回收；内容索引与 LRU |
| `python/cesium/arena.py` | 134 | 显存本身：页类的视图，权重的 run |
| `python/cesium/engine.py` | 559 | `_arena_bytes`、`chunk_for`、`Engine.add` 注册页类 |
| `core/src/sched/autoregressive.rs` | 579 | 节点的页：`open`、`resume`、`step`、`publish`、`release`、`forget`、`rewind` |
| `core/src/sched/rewind.rs` | 134 | `preempt`、`evict_for`，以及截断（第 6 章） |
| `core/src/sched/door.rs` | 381 | `admit`、`owed` |
| `core/src/sched/mod.rs` | 1050 | `block_hashes`、`give_back`、`kv_bound` |
| `core/src/sched/tick.rs` | 434 | `step_for` |

## 3 账本：`page.rs`

### 3.1 块与页类

文件开头的注释把整个设计说完了：

```rust
// core/src/page.rs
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

每一块处于四种状态之一：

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

`Run` 和 `RunTail` 是权重：一段连续的块，第一块记长度，其余标成尾巴。`Slab` 属于一个页类，`used` 数着里面有几页正在用，到零时这块可以还回池里。

页类记着自己的页多大、一块装几页、空闲页的列表，和**每一页的引用计数**：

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

页号是一个池里的编号：第 p 页在这个池的第 `p / pages_per_chunk` 块、第 `p % pages_per_chunk` 格。`refs` 的长度是整个池能放下的这个类的页数，所以一个页号不管落在哪一块，都有它的计数。

### 3.2 分配：要么全给，要么什么都不变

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
        // ……从 free 的末尾取 n 页，计数设为 1，所在块的 used 加一
```

三件事值得注意：

1. **先算够不够，再动手。** `available` 是这个类的空闲页，加上池里的空闲块能切出的页。不够就返回错误，什么都没改。调度器因此可以放心地「试着给一步拿页」：拿不到，这一步就不进 batch，没有什么要撤销。
2. **回收是懒的。** 只有在不够时才 `reclaim`：把 `used` 为 0 的 slab 还回池里，同时从它的类的空闲列表里删掉这一块的页。平时一块空了也留在类里，下次这个类要页时直接用。
3. **类按需拿块。** 空闲页不够，就从池里拿一块，标成这个类的 slab，切成页。这就是「显存在模型之间流动」的全部实现。

### 3.3 引用计数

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

调度器里所有「还页」的地方最后都落到这个 `free`。它不区分谁持有这一页：会话、索引、流里的一个元素，每个持有者一个引用，各还各的。

### 3.4 内容索引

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
    pub fn lookup(&mut self, hash: u64) -> Option<(ClassId, &[PageId])> { /* 刷新 last_use */ }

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

索引是一个**持有者**：登记时它对每一页加一个引用，淘汰时还掉这个引用。`lru` 是一个按 `(last_use, hash)` 排序的集合，`evict_one` 从最旧的开始找第一个「每一页计数都是 1」的条目，也就是只有索引自己还拿着的。

`alloc_or_evict` 把分配和淘汰接起来：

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

调度器给节点拿页，用的都是这个函数。

### 3.5 「够不够」的问法

门要回答的是另一个问题：几个类**一起**再要这么多页，给不给得出。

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

每个类先用自己的空闲页，不够的部分换算成块，同一个池的块加在一起，和池里的空闲块比。它不淘汰、不回收，所以它可能把「给得出」说成「给不出」，但不会反过来。

## 4 字节：`arena.py`

Rust 记账，Python 持有显存。一个 `Arena` 就是一个 `torch.uint8` 的一维张量，长度是块大小的整数倍：

```python
# python/cesium/arena.py
        self.buf = torch.empty(nbytes - nbytes % chunk_bytes, dtype=torch.uint8, device=device)
```

stepper 在 `bind` 时向它要一个页类的视图：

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

这个视图覆盖整个 arena：第一维跨一块，第二维跨一页，后面是一页自己的形状。它不复制任何东西，只是同一段字节的另一种看法。哪些块此刻真的属于这个类，视图不管，那是账本的事；stepper 只用调度器给它的页号去索引，所以永远只碰属于自己的字节。

权重走另一条路：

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

`Run.tensor(shape, dtype)` 在这段连续的字节上依次切出张量，每个从 256 字节对齐处开始。一个 stepper 先用 `weight_bytes` 算出所有权重要多少字节，`reserve` 一次，再逐个 `tensor`。

## 5 引擎怎样建起 arena：`engine.py`

```python
# python/cesium/engine.py
def _arena_bytes(device: torch.device, memory: int | float) -> int:
    if isinstance(memory, int):
        return memory
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        return int(total * memory) - (total - free)
    return int((8 << 30) * memory)


def chunk_for(steppers: list[Stepper], minimum: int = 2 << 20) -> int:
    """The smallest power-of-two chunk that holds every stepper's largest page."""
    largest = minimum
    for s in steppers:
        for size in (s.manifest.kv_page_bytes, s.manifest.state_pages and s.manifest.state_pages[0]):
            if size:
                largest = max(largest, size)
    return 1 << (largest - 1).bit_length()
```

`total - free` 是此刻已经被占用的显存，从比例里扣掉。CPU 上没有「整张卡」，比例按 8 GiB 算，测试里通常直接给字节数。

`Engine.add` 注册一个 stepper 时，按它的 manifest 建页类，再把页类的编号交给 stepper 的 `bind`：

```python
if m.kv_page_bytes is not None:
    kv_bytes = m.kv_page_bytes
    kv_class = self._page_class(f"{m.name}.kv", kv_bytes, device)
state = state_class = state_bytes = None
if m.state_pages is not None:
    state_bytes, n = m.state_pages
    state_class = self._page_class(f"{m.name}.state", state_bytes, device)
    state = (state_class, n)
emit_class = (
    self._page_class(f"{m.name}.emit", m.emit, device if emit_device is None else emit_device) if m.emit else None
)
```

交出的页类可以建在另一张卡上（`emit_device`）。服务器用它把 thinker 交出的页放在 talker 那张卡上：

```python
# python/cesium/server.py
            self.engine.add(s, device=where[i], emit_device=where[1] if i == 0 and len(steppers) > 1 else None)
```

还有一条检查值得看：一个有自己 worker 的 stepper（`own_worker`）不能持有 arena 的页。同一张卡上的 stepper 在同一个 worker 上按顺序跑，所以一页在一步还没跑完时不会被别人重新拿去用；一个单独的 worker 打破了这个顺序。

```python
            if m.own_worker:
                if m.kv_page_bytes or m.state_pages or m.emit:
                    raise ValueError(f"{m.name} holds arena pages in its steps and cannot run on a worker of its own")
```

## 6 节点的页：`autoregressive.rs`

### 6.1 打开：先算好哈希链

```rust
// core/src/sched/autoregressive.rs，Autoregressive::open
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

链的起点 `seed` 是 stepper 的编号和节点的条件；条件是页时，加上它到达的时刻，没人能撞上。`plain` 是第一个占位符 `-1` 的位置，哈希只算到这里。`block_hashes` 每满一页算一个哈希，父哈希接着子哈希：

```rust
// core/src/sched/mod.rs
        let mut h = DefaultHasher::new();
        parent.hash(&mut h);
        tokens[b * tpp..(b + 1) * tpp].hash(&mut h);
        parent = h.finish();
        out.push(parent);
```

它可以从中间接着算（`from_token` 和 `prev`），节点每说出一个 token，`say` 就用它把链往后接。

### 6.2 第一步之前：查缓存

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

`resume` 在 `step` 的开头被调用，所以它只在节点还没有任何页、还没算过任何位置时起作用：会话第一次被装进 batch 时，或者被抢占之后重新开始时。最后一行的 `min` 就是「最后一个 token 总要重算」。

### 6.3 一步要几页

```rust
// Autoregressive::step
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

`end` 是这一步算到的位置，`steps` 是一个 batch 里在卡上连跑几步 decode（`decode_steps`），`base` 是滑动窗口已经丢掉的位置数。所以 `need` 是从窗口起点到这一步最后一个位置要的页数。拿不到就返回 `None`，这一步不进 batch。

交出的页按这一步会产出的位置数给，加上 `emit_extra`。Qwen3-Omni 的 thinker 设 `emit_extra=9`：一个回答开头，它要多交九个向量（助手轮的开头和几个标记）。

### 6.4 一步之后：发布与释放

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

`indexed` 记着已经发布到第几页，每次只发布新满的页。第一个条件说只有算过哈希的页才发布（读流的节点只有 prompt 的哈希）；后三个就是概念篇 4.1 节的三种「不发布」：有常驻状态、交出页、窗口移动过。

```rust
    fn release(&mut self, spec: &Manifest, arena: &mut Arena) {
        let (class, tpp) = spec.kv();
        let tpp = tpp as usize;
        if self.done {
            self.free(spec, arena);
        } else if spec.sliding_window > 0 {
            let first =
                (self.num_computed_tokens + 1).saturating_sub(spec.sliding_window as usize) / tpp;
            let have = self.base / tpp;
            for p in self.pages.drain(..first.saturating_sub(have)) {
                arena.free(class, p);
            }
            self.base = first.max(have) * tpp;
        }
    }
```

说完了就全部还掉；没说完但有滑动窗口，就把下一步看不到的那些页还掉，`base` 跟着往后挪。

交出的页在 `apply` 里处理：这一步实际用了哪几页，就把那几页作为元素推上第二条输出流；没用上的，或者这一步的产出被拒绝（比如输出流满了），通过 `give_back` 还回去：

```rust
// core/src/sched/mod.rs
/// Of the pages a step was given for what it emits, those it did not put in what it made go back to the arena:
/// all of them, if what it made is refused.
fn give_back(arena: &mut Arena, class: ClassId, given: &[PageId], made: Option<&[(Payload, u64)]>) {
```

### 6.5 被抢占：忘掉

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

`forget` 不动 `tokens` 和 `hashes`：节点说过的话还在，只是 KV 没了。下一次 `step` 调 `resume`，沿着完整的哈希链查索引，把发布过的页找回来。

`restartable` 只有一行：读流的节点（`reading` 不为空）不能重来。这一行决定了哪些会话可以被抢占。

## 7 不够的时候：`step_for`、`preempt`、`evict_for`

```rust
// core/src/sched/tick.rs
    fn step_for(
        &mut self,
        id: SessionId,
        n: usize,
        spec: &Manifest,
        room: u32,
    ) -> Option<(StepKind, Resource)> {
        let running = self.sessions[&id].nodes[n]
            .autoregressive()
            .is_some_and(|node| node.num_computed_tokens > 0);
        match self.make_step(id, n, spec, room) {
            None if running && (self.preempt(id) || self.evict_for(id)) => {
                self.make_step(id, n, spec, room)
            }
            step => step,
        }
    }
```

`pack` 给每个候选调 `step_for`。拿不到页时：

- 节点不在跑（`running` 为假）：返回 `None`，等。
- 节点在跑：先 `preempt`，抢到了就再做一次这一步；抢不到就 `evict_for`。

```rust
// core/src/sched/rewind.rs
    pub fn preempt(&mut self, keep: SessionId) -> bool {
        let victim = self
            .sessions
            .iter()
            .filter(|(&id, r)| {
                id != keep
                    && r.nodes
                        .iter()
                        .all(|s| !matches!(s, NodeState::Autoregressive(Autoregressive { reading: Some(_), .. })))
                    && r.nodes
                        .iter()
                        .any(|s| matches!(s, NodeState::Autoregressive(Autoregressive { num_computed_tokens, .. }) if *num_computed_tokens > 0))
            })
            .max_by_key(|(_, r)| r.seq)
            .map(|(&id, _)| id);
        let Some(id) = victim else { return false };
        self.counts.preemptions += 1;
        // ……对受害者的每个自回归节点调 forget
        true
    }
```

受害者的三个条件：不是自己；没有读页的节点；有东西可还。三个条件里取 `seq` 最大的，也就是最晚进门的。

`evict_for` 用同样的条件挑受害者，挑不到就让 `keep` 自己失败：

```rust
    pub(super) fn evict_for(&mut self, keep: SessionId) -> bool {
        let victim = /* 和 preempt 相同的筛选，取 seq 最大的 */;
        let id = victim.unwrap_or(keep);
        self.fail(id, "out of memory".into());
        id != keep
    }
```

在 `step_for` 里，`evict_for` 只在 `preempt` 返回假之后才调用，这时没有符合条件的受害者，所以失败的总是 `keep` 自己。测试 `out_of_memory_with_nothing_to_preempt_fails_instead_of_spinning`（`fed_tests.rs`）就是这个场景：两个会话各有一个读页的节点，挤在四页 KV 里，谁也不能被抢占，最后有一个以 `out of memory` 失败，所有会话都结束，没有一个原地打转。

## 8 门的账：`owed`

```rust
// core/src/sched/door.rs
    /// Pages `session` may still take, by class, wherever a manifest bounds what a node holds: a window of KV,
    /// resident state, a stream of pages no longer than its buffer.  A node that keeps every position it
    /// computes has no bound, and is owed nothing.
    fn owed(&self, session: &Session) -> Vec<(ClassId, usize)> {
        let mut owed = Vec::new();
        for (n, node) in session.nodes.iter().enumerate() {
            // ……对自回归节点：kv_bound 给出 KV 的上界，减去已有的页
            //     对去噪节点：已有的状态页；对窗口：它交出的那条流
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

KV 的上界来自 `kv_bound`：

```rust
// core/src/sched/mod.rs
fn kept(spec: &Manifest, prompt: usize, max_new: usize) -> Option<usize> {
    let window = spec.sliding_window as usize;
    (window > 0).then(|| window.min(prompt.saturating_add(max_new)))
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

没有滑动窗口时 `kept` 返回 `None`，`?` 让 `kv_bound` 也返回 `None`，这个节点不计入。有窗口时，上界是窗口（或者这个节点一辈子能有的位置数，取小的），prompt 比窗口长时加一个 prompt 块（一步 prompt 要在窗口之外再写这么多位置），再加新位置所在的一页。

`admit` 把所有已打开的会话和新会话的 `owed` 拼在一起，问一次 `fits`：

```rust
        if fed(session) {
            let open = || self.sessions.values().chain([session]);
            let owed: Vec<(ClassId, usize)> = open().flat_map(|s| self.owed(s)).collect();
            if !self.arena.fits(&owed) {
                return Err(Refusal::Memory);
            }
```

`fed` 是「这个会话还有客户端给的流没关」。只有这样的会话才走这笔账。

## 9 跑一跑：前缀命中和一次抢占

`docs/zero-to-cesium/code/pages.py` 用第 2 章的 `count`（下一个 token 是上一个加一，一页 4 个位置），在一个 2 块、每块 4 页、一共 8 页的 arena 上跑两个实验：

```bash
python docs/zero-to-cesium/code/pages.py
```

输出：

```text
== 前缀缓存：第二个会话前 8 个 token 和第一个一样 ==
  会话 1  算  9 个位置，从  0 开始，页 [2, 1, 0]
  第一个会话结束，空闲页 6 / 8：两页留在索引里
  会话 2  算  1 个位置，从  8 开始，页 [2, 1, 0]

== 抢占：会话 1 要第 5 页，8 页全在用 ==
  会话 1  算 12 个位置，从  0 开始，页 [2, 1, 0]
  会话 2  算  4 个位置，从  0 开始，页 [3]
  会话 1  算  1 个位置，从 12 开始，页 [2, 1, 0, 4]
  会话 2  算  8 个位置，从  4 开始，页 [3, 6, 5]
  会话 1  算  1 个位置，从 13 开始，页 [2, 1, 0, 4]
  会话 2  算  1 个位置，从 12 开始，页 [3, 6, 5, 7]
  会话 1  算  1 个位置，从 14 开始，页 [2, 1, 0, 4]
  会话 2  算  1 个位置，从 13 开始，页 [3, 6, 5, 7]
  会话 1  算  1 个位置，从 15 开始，页 [2, 1, 0, 4]
  会话 2  算  1 个位置，从 14 开始，页 [3, 6, 5, 7]
  会话 1  算  1 个位置，从 16 开始，页 [2, 1, 0, 4, 7]
  会话 2  算  4 个位置，从 12 开始，页 [3, 6, 5, 7]
  会话 2  算  1 个位置，从 16 开始，页 [3, 6, 5, 7, 2]
  抢占了 1 次；空闲页 1 / 8
```

**前缀缓存。** 会话 1 的 prompt 是 9 个 token，一步算完，用 3 页（页号从空闲列表末尾取，顺序无关紧要）。它说出一个 token 就结束了：算过 9 个位置，满了 2 页，这 2 页（2 和 1）发布到索引里；结束时 3 页都还一个引用，第 2、1 页还剩索引的引用，第 0 页回到空闲列表。所以空闲页是 6。会话 2 的前 8 个 token 相同，`resume` 沿哈希链查到这 2 页，从位置 8 开始只算 1 个位置，再拿 1 页新的（恰好又是第 0 页）。

**chunk 是调度器的选择。** 抢占实验的第一批里，两个会话的 prompt 都是 12 个 token，但 `max_num_batched_tokens` 是 16：会话 1 拿了 12，会话 2 只剩 4，于是会话 2 的 prompt 被切成 4 和 8 两块。没有哪个参数说「chunk 多大」，这是装 batch 时 token 预算自然切出来的。

**抢占。** 到第 6 批，会话 1 要写第 16 个位置，需要第 5 页，而 8 页全在用：会话 1 的 4 页都满了、都已发布，会话 2 的 4 页里 3 页已发布，第 7 页还没满。索引里的每一页都还有会话持有，计数是 2，淘汰不了。会话 1 在跑，`step_for` 调 `preempt`：会话 2 是唯一的候选，也是最晚进门的。它的 4 页各还一个引用：已发布的 3、6、5 留在索引里，没满的第 7 页回到空闲列表，会话 1 立刻拿走了它。这一批里没有会话 2：它重新开始的第一步要一页新的，此刻已经没有了。

**恢复。** 会话 1 说完第 6 个 token 后结束，还掉自己的页（发布过的留在索引）。会话 2 重新开始：`resume` 找回 3 页，也就是 12 个位置；它说过的 4 个 token 里，前 3 个的 KV 在那张没满的页上，已经没了，要重算，第 4 个本来就是下一步要算的。所以它「从 12 开始算 4 个位置」，用的是刚刚空出来的第 7 页。下一步它要第 5 页，这时没有空闲页，`alloc_or_evict` 淘汰索引里最久没用的条目，也就是会话 1 的第一页（第 2 页），会话 2 拿走它。

最后空闲页是 1：会话 2 结束时那张没满的第 2 页回到空闲列表；其余 7 页都是两个会话留在索引里的满页，谁要页，它们就按最久没用的顺序让出来。

## 10 mini-cesium：同样的账，更少的行

`mini_cesium.py` 的 `Arena` 只有一个页类，没有块和池，但引用计数和索引的语义与真实的 arena 相同：

```python
# docs/zero-to-cesium/code/mini_cesium.py
class Arena:
    def __init__(self, pages: int):
        self.free_pages = list(range(pages - 1, -1, -1))
        self.refs = [0] * pages
        self.index: dict[int, int] = {}  # 内容哈希 -> 页；索引自己也持有每页一个引用

    def alloc(self, n: int) -> list[int] | None:
        """n 页，引用计数为 1；不够就先从索引里淘汰没人用的页，还不够就返回 None，什么也不改。"""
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
        """淘汰一条只有索引还在引用的记录。dict 按插入顺序遍历，最早的先走（真实的 cesium 用 LRU）。"""
        for key, page in self.index.items():
            if self.refs[page] == 1:
                del self.index[key]
                self.free([page])
                return True
        return False
```

调度器里的 `_resume` 和 `_publish` 对应 `autoregressive.rs` 的 `resume` 和 `publish`：

```python
def _resume(self, st: Autoregressive, m: Manifest) -> None:
    """第一步之前：提示词前面那几页，别的会话算过的，直接引用。最后一个 token 总要重算，为了它的 logits。"""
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
    """提示词里刚算满的页发布到索引，后来的会话按内容找得到它。"""
    while st.indexed < min(st.computed // m.tokens_per_page, len(st.keys)):
        self.arena.insert(st.keys[st.indexed], st.pages[st.indexed])
        st.indexed += 1
```

mini-cesium 省掉了三样东西：块和页类（只有一种页）、抢占（拿不到页的一步就等着）、说出的 token 的哈希（只缓存 prompt）。第 7 章的测试题会请你把抢占加回去：照着 `preempt` 的三个条件挑受害者，调 `forget`，再看它怎样从索引里找回自己。

## 11 对照：vLLM 的 `BlockPool`

vLLM V1 的前缀缓存和 cesium 的语义几乎相同，数据结构上有一处有意思的不同：**谁持有缓存里的块**。

```python
# vllm/v1/core/block_pool.py，BlockPool.touch
        for block in blocks:
            if block.is_null:
                continue
            # ref_cnt=0 means this block is in the free list (i.e. eviction
            # candidate), so remove it.
            if block.ref_cnt == 0:
                self.free_block_queue.remove(block)
            block.ref_cnt += 1
```

在 vLLM 里，一个请求用完的块计数降到 0，回到空闲队列，但它的哈希还在，仍然能被查到：**缓存就是空闲队列里还记得自己内容的块**。命中时把它从空闲队列里摘出来；分配新块时从队头取，取到一个还带着哈希的块，就顺手把它从哈希表里删掉，这就是淘汰。空闲队列的顺序就是 LRU 的顺序。nano-vllm 的 `BlockManager` 是同一个思路的极简版。

在 cesium 里，索引是一个持有者，自己拿着一个引用：**缓存里的页不在空闲列表里**。空闲列表只有真正没人要的页，淘汰是一个显式的动作（`evict_one`），而且只淘汰除了索引没人持有的条目。

两种做法的效果一样：缓存不挡任何人的路。cesium 的做法多了一次显式的淘汰，换来的是一个统一的规则：每个持有者一个引用，不管它是会话、索引还是流里的一个元素。第 2 章的流里装着页的元素，也是用同一套 `share` 和 `free`。

SGLang 的 `RadixCache` 走的是另一条路：按 token 建一棵基数树，节点记着自己那段 token 的 KV 和一个锁计数，淘汰时从没被锁的叶子开始。它的优势是任意长度的公共前缀都能命中，不受页的边界限制，还能配合按最长前缀匹配给请求排序。

| | vLLM `BlockPool` | SGLang `RadixCache` | cesium `Arena` |
|---|---|---|---|
| 缓存的单位 | 满块 | 树上的一段 token | 满页 |
| 怎么找 | 哈希链 → 块 | 沿树匹配最长前缀 | 哈希链 → 页 |
| 谁持有缓存 | 没人：计数为 0、还带着哈希的空闲块 | 树本身，加锁计数 | 索引，持有一个引用 |
| 淘汰 | 分配时从空闲队列头取到带哈希的块 | 从没被锁的叶子开始 | `evict_one`：最久没用、只有索引持有的条目 |
| 排序是否看命中 | 否 | 可以（最长前缀匹配等策略） | 否，按截止时间 |

## 12 总结与测试题

### 12.1 课程总结

`page.rs` 是一本账：块有空闲、run、run 尾、slab 四种状态，页类按需拿块，`alloc` 先算够不够再动手，失败时什么都不变，回收在不够时才做。每一页有引用计数，会话、索引、流里的元素各持一个。索引登记时加引用，`evict_one` 只淘汰最久没用且只有索引持有的条目，`alloc_or_evict` 把分配和淘汰接起来；`fits` 回答几个类一起再要多少页给不给得出，宁可说不。`arena.py` 持有显存本身，用 `as_strided` 把整个 arena 看成一个页类的 `[块, 页, *形状]` 视图，权重在钉住的 run 上依次切出。`Engine.add` 按 manifest 建 KV、状态、交出三种页类。一个自回归节点在 `open` 时算好哈希链，在第一步前 `resume` 查缓存，在 `step` 里按窗口起点到这一步的位置补页，在 `apply` 后 `publish` 新满的页、`release` 说完或滑出窗口的页，被抢占时 `forget`。拿不到页时，不在跑的节点等，在跑的节点抢占最晚进门的可重来会话，抢不到就让自己失败。门用 `owed` 和 `kv_bound` 算出所有会话有上界的那部分显存，替外界喂着的会话先问一次 `fits`。

### 12.2 测试题

1. `alloc` 为什么要在动手之前先判断 `available`？如果改成「边拿边判断，不够就把拿到的还回去」，对调度器有什么影响？
2. 一个页类的页是 1 MiB，块是 4 MiB。arena 有 10 块，其中 3 块是权重，这个类已经有 2 块 slab，里面用了 5 页。`available` 返回多少？
3. `Arena.pages` 返回的视图覆盖整个 arena，包括权重占的块。为什么这不危险？
4. 在 `pages.py` 的前缀缓存实验里，如果会话 2 的 prompt 是 `[1, 2, 3, 4, 5, 6, 7, 8]`，和会话 1 的前 8 个 token 完全相同，它的第一步从哪个位置开始、算几个位置？为什么？
5. `resume` 为什么不在 `open` 时调用，而是在 `step` 的开头？
6. 假设一个语言模型的 `sliding_window` 是 3,000，每页 16 个位置，一通电话的 prompt 是 200 个 token，`max_new` 很大。`kv_bound` 是多少？如果 prompt 是 4,000 个 token、`max_num_batched_tokens` 是 2,048 呢？
7. vLLM 的缓存块在空闲队列里，cesium 的缓存页不在空闲列表里。哪一种做法让「这张卡还有多少空闲显存」这个问题更好回答？门的 `fits` 为什么选择不把缓存算作可用？

## 参考资料

- [cesium `core/src/page.rs`](https://github.com/justkyriecai/cesium/blob/main/core/src/page.rs)
- [cesium `python/cesium/arena.py`](https://github.com/justkyriecai/cesium/blob/main/python/cesium/arena.py)
- [cesium `core/src/sched/autoregressive.rs`、`rewind.rs`、`door.rs`](https://github.com/justkyriecai/cesium/tree/main/core/src/sched)
- [vLLM `vllm/v1/core/block_pool.py`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/block_pool.py)
- [vLLM 设计文档：Automatic Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching.html)
- [SGLang `python/sglang/srt/mem_cache/radix_cache.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py)
- [nano-vllm `nanovllm/engine/block_manager.py`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/block_manager.py)
