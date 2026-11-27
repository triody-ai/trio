# 第 2 章 四个数据结构（代码走读）

上一章讲了流、stepper、页和流水线是什么。这一章读它们的源码。流、页、流水线三个 Rust 文件连同测试一共约 1,200 行，stepper 的接口是一个 161 行的 Python 文件；它们彼此独立：`stream.rs` 不认识 stepper，`page.rs` 不认识流，`pipeline.rs` 只有名字和编号。读完以后，我们用两个不做数学的 stepper 在真实的引擎上跑一条流水线，再看 mini-cesium 怎样用几十行 Python 写出同样的四个结构。

本章的代码以 cesium `main` 分支为准。摘录会省略注释和测试，标为「节选」。

## 1 本章学习目标

完成本章学习后，你将能够：

1. 在 `core/src/stream.rs` 里找到时钟、有界缓冲、丢弃和截断的实现。
2. 读懂 `Manifest` 的构造检查，以及调度器怎样把它翻译成 `Advance`。
3. 说出 `page.rs` 里块的四种状态，追踪一次 `alloc` 和一次 `evict_one`。
4. 用 `Pipeline.add` 构造一条流水线，并在 CPU 上跑通它。
5. 说出 mini-cesium 对这四个结构做了哪些简化。

## 2 定位源码

| 文件 | 行数 | 内容 |
|---|---:|---|
| `core/src/stream.rs` | 371 | `Clock`、`Payload`、`Element`、`Stream` |
| `core/src/page.rs` | 587 | `Arena`：块、池、页类、引用计数、内容索引 |
| `core/src/pipeline.rs` | 241 | `Node`、`Stream`（流水线里的名字和缓冲）、`Pipeline` |
| `core/src/sched/mod.rs` | 1050 | `Advance`、`Manifest`、`StepKind` 等调度器共用的类型 |
| `python/cesium/stepper.py` | 161 | Python 的 `Manifest`、`Binding`、`Stepper` |
| `python/cesium/pipeline.py` | 243 | Python 的 `Pipeline` 和所有构造器 |
| `python/cesium/arena.py` | 134 | 把 arena 的页类变成 torch 张量上的视图 |

`stream.rs`、`page.rs`、`pipeline.rs` 的行数包括文件末尾的单元测试，调度器的测试则单独放在 `sched/tests.rs`。`core/src/lib.rs` 的文档注释把这几个模块一句话说完了：

```rust
// core/src/lib.rs（节选）
//! Four things and nothing else:
//! - `page`:   memory is pages in one arena per device
//! - `stream`: data flow is bounded, position-stamped channels
//! - `pipeline`:   a session is a graph of steppers joined by streams
//! - `sched`:  per-device scheduling of steps under deadlines and a cost model
//!
//! No device code lives here.  Execution happens in Python on top of these.
```

最后一句很重要：Rust 这边没有一行碰设备的代码。它决定跑什么，Python 去跑。

## 3 流：`stream.rs`

### 3.1 时钟和载荷

```rust
// core/src/stream.rs（节选）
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

时钟就是上一章的公式，时间用纳秒。`Payload::Pages` 带着页类和页号，这是流和 arena 之间唯一的联系：流只存编号，页的生死仍由 arena 的引用计数决定。

### 3.2 有界缓冲

```rust
// core/src/stream.rs（节选）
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
    /// Where the stream closed: nothing more is appended.
    closed: Option<u64>,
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
        if self.closed.is_some() || len > self.credit() {
            return Err(Full);
        }
        let pos = self.head;
        self.buf.push_back(Element { pos, len, payload });
        self.head += len;
        Ok(pos)
    }
}
```

每个读者三样东西：游标（`cursors`）、要保留的回看长度（`keeps`）、是否读完（`released`）。`tail` 是还在读的读者里最慢的那个；读完的读者不再拖住写者。`credit` 和 `push` 正是上一章的公式：余量不够，`push` 返回 `Full`，什么都不改。

调度器不会等到 `push` 失败才发现流满了。它在挑选能跑的节点时就检查这个节点要写的每条流还有没有余量，没有余量的节点这一轮根本不会被选上（第 4 章的 `runnable`）。

### 3.3 丢弃：所有读者都不再看的才丢

```rust
// core/src/stream.rs（节选）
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

读者前进时说明自己还要回看多少个位置（窗口节点的 `lookback`）。丢弃的界线是每个读者的「游标减回看」里最小的那个。被丢的元素作为返回值交给调用者：如果载荷是页，调度器就把这些页还给 arena。流不认识 arena，但它把「什么时候可以还」这件事说清楚了。

### 3.4 截断

```rust
// core/src/stream.rs（节选）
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
        self.closed = None;
        for c in &mut self.cursors {
            *c = (*c).min(self.head);
        }
        dropped.reverse();
        dropped
    }
```

从尾部往前弹，直到元素完全落在 `pos` 之前。跨过 `pos` 的元素整个丢掉，`head` 退回到它的起点；流重新打开；读过头的读者退回到新的 `head`。返回被丢的元素，同样是为了还页。截断一条流只改这条流，写者和下游的回滚是调度器沿着流水线做的（第 6 章的 `rewind.rs`）。

## 4 Stepper：`stepper.py` 与 `sched/mod.rs`

### 4.1 Python 的 Manifest

```python
# python/cesium/stepper.py（节选）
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
    # ……还有 decode_steps、per_element、sliding_window、chunk_rows、chunk_tokens、position_rows、parallel

    def __post_init__(self) -> None:
        if [self.autoregressive, self.stride > 0, self.num_inference_steps > 0].count(True) != 1:
            raise ValueError(f"{self.name} must advance one way: autoregressive, a stride or steps")
        if (self.lookback or self.first) and not self.stride:
            raise ValueError(f"{self.name} has a lookback or a first step but no stride")
        if self.first > self.stride:
            raise ValueError(f"{self.name}'s first step ({self.first}) is longer than its stride ({self.stride})")
```

`__post_init__` 用一行把「恰好一种前进方式」写成了检查：三个布尔值里恰好一个为真。窗口的两个附加参数只对窗口有意义，`first` 不能比 `stride` 长。

真实模型的 manifest 都很短。Qwen3-Omni 的 code2wav：

```python
# python/cesium/models/qwen3_omni.py（节选）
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

一个窗口，每步最多 25 帧新编码加 25 帧左侧上下文，第一步 1 帧；它在自己的 worker 上跑，因为一个 25 帧的窗口比一步 decode 长得多，不应该挡住同一张卡上的 talker。PersonaPlex 的 Mimi 编码器则是 `stride=1`、`emit=CODEBOOKS * 4`：每步一帧，每帧的编码写进一页，交给 moshi。

### 4.2 Rust 这边：`Advance`

引擎注册 stepper 时，把 Python 的 manifest 翻译成 Rust 的 `Manifest`，前进方式变成一个枚举：

```rust
// core/src/sched/mod.rs（节选）
pub enum Advance {
    /// One position a step, each sampled token the next one's input.  A node
    /// that reads a stream takes pages from it: one for every -1 of its
    /// prompt, then one a step.
    Autoregressive,
    /// Every step takes up to `stride` new positions of the node's input with
    /// `lookback` before them.  With `first`, the steps start at `first` and
    /// grow with what came before (first, first, 2 first, ...) up to `stride`.
    Window { stride: u64, lookback: u64, first: u64 },
    /// `steps` steps over resident state, then one output.  A node that reads
    /// a stream runs once it has closed, and every step sees all of it.
    Denoise { num_inference_steps: u32 },
}

/// Positions a window takes in its next step, having consumed `consumed`.
pub fn window_step(stride: u64, first: u64, consumed: u64) -> u64 {
    if first == 0 { stride } else { consumed.max(first).min(stride) }
}
```

`window_step` 一行写完了窗口的增长：下一步取的位置数等于已经取过的总数，但不少于 `first`、不多于 `stride`。`first=1, stride=25` 时，依次是 1、1、2、4、8、16、25、25……每一步都让总数翻倍，直到封顶。

一个会话的每个节点，按它的前进方式有一个状态：

```rust
// core/src/sched/mod.rs（节选）
enum NodeState {
    Autoregressive(Autoregressive),
    Window(Window),
    Denoise(Denoise),
}

struct Autoregressive {
    tokens: Vec<i32>,
    num_computed_tokens: usize,
    pages: Vec<PageId>,
    hashes: Vec<u64>,
    generated: u32,
    reading: Option<Reading>,
    // ……
}

struct Window { consumed: u64, cond: Option<Payload>, done: bool }

struct Denoise { denoise_step: u32, pages: Vec<PageId>, cond: Option<Payload>, done: bool }
```

自回归节点的状态和 vLLM 的 `Request` 很像：所有 token、已经算了多少（`num_computed_tokens`）、页表、每页的内容哈希。窗口节点只记读到了哪里。去噪节点记第几步和状态所在的页。调度器的各个部分（排序、装 batch、完成、回滚）对节点一视同仁，需要区分时就问这个枚举，而每种前进方式的具体做法写在它自己的文件里：`autoregressive.rs`、`window.rs`、`denoise.rs`。

### 4.3 Stepper 的三个方法

```python
# python/cesium/stepper.py（节选）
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


class Stepper:
    manifest: Manifest

    def bind(self, binding: Binding) -> None:
        """Take weights and page views from the arena."""

    def step(self, steps: list) -> list:
        """Advance every session in the batch by one step.

        Returns one output per step: an int (sampled token) for autoregressive
        steps that sample, None for steps that produce nothing this step, or a
        list of (payload, length) for produced elements.
        """

    def end(self, session: int) -> None:
        """The session is over (finished, failed or aborted): drop anything kept for it."""
```

`Binding` 是引擎在 `bind` 时交给 stepper 的全部东西：设备、arena，以及引擎按 manifest 为它注册好的页类。一个语言模型在 `bind` 里做两件事：`arena.reserve(...)` 为权重钉一段连续的块，`arena.pages(kv_class, shape, dtype)` 拿到 KV 页的视图。此后它再也不向 PyTorch 要显存。

## 5 页：`page.rs`

### 5.1 块的四种状态

```rust
// core/src/page.rs（节选）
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

一块要么空着，要么是一段权重的开头或后续，要么是某个页类的 slab。整个 arena 就是这样一个数组，加上每个页类的空闲页列表和引用计数，再加上内容索引和它的 LRU 顺序。没有指针，没有链表，所有东西都是编号。

### 5.2 分配与归还

```rust
// core/src/page.rs（节选）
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
        // ……从 free 尾部取 n 页，引用计数置 1，所在 slab 的 used 加一
    }

    /// Drop one reference; the page returns to the free list at zero.
    pub fn free(&mut self, class: ClassId, page: PageId) {
        // ……引用计数减一；到零时页回到类的空闲列表，所在 slab 的 used 减一
    }
```

`alloc` 先看够不够：这个类的空闲页，加上池里的空闲块能切出的页。不够就 `reclaim` 一次，把 `used` 为零的 slab 还给池（它们可能属于别的类）；还不够就失败，而且失败时什么都没改。够的话，缺多少页就从池里取多少块切成页。

「失败时什么都没改」是调度器能放心试探的前提：它在装 batch 时一步一步地要页，要不到就停下或者抢占，不用回滚 arena 的状态。

### 5.3 内容索引与淘汰

```rust
// core/src/page.rs（节选）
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

索引登记一页时自己拿一个引用，所以会话结束、归还自己的引用以后，这一页仍然活着，留给下一个前缀相同的会话。`evict_one` 按最近使用的顺序找第一条「只有索引还在引用」的记录，把它删掉，页的引用计数归零，回到空闲列表。正在被会话使用的页引用计数大于 1，不会被选中。

调度器要页时用 `alloc_or_evict`：先 `alloc`，失败就 `evict_one` 一条再试，直到成功或者没有可淘汰的。前缀缓存因此不需要自己的容量参数：它就是 arena 里暂时没人要的那部分。

## 6 流水线：`pipeline.py`

```python
# python/cesium/pipeline.py（节选）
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

`add` 返回它新建的流，下一句 `add` 把这条流当输入，流水线就这样一句接一句写出来。PersonaPlex 的 `mic` 是 `p.input`：没有节点写它，客户端在通话中不断往里追加。它的缓冲是 64 帧：客户端最多领先编码器 64 帧，约 5 秒。

Python 的流水线在打开会话时变成一个字典交给 Rust（`to_dict`），Rust 的 `Pipeline::validate` 再检查一遍：每条流至多一个写者，没有重名，节点不重复读一条流，每个节点至少写一条流。

## 7 跑一跑：两个不做数学的 stepper

现在把四个结构放到一起。[`code/two_nodes.py`](../code/two_nodes.py) 定义了两个 stepper，它们和 cesium 自己测试里用的 `Counter`、`Tenfold` 是同一对：

- `count`：自回归，下一个 token 是上一个加一。KV 一页 4 个位置。
- `tenfold`：窗口，`stride=2`，把读到的 token 乘十。

```python
# docs/zero-to-cesium/code/two_nodes.py（节选）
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
p = pipeline.speech("count", "tenfold", buffer=2)  # count.text 最多领先 tenfold 两个位置
engine.open(p, {"count": ("tokens", [1, 2, 3])}, {"count": {"max_new": 5, "eos": []}}, on_event=events.append)
while engine.step():
    ...
```

装好 cesium（Part 0.2）以后，CPU 上就能跑：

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

逐行看，四个结构都在里面：

- **页**：第 1 轮是 prompt，3 个 token 放进第 0 页。第 2 轮的 token 在位置 3，仍在第 0 页。第 4 轮到了位置 4，第 0 页满了，页表变成 `[0, 1]`。页号是调度器分配的，stepper 只是照着写。
- **有界缓冲**：第 2 轮以后，`count.text` 里有两个位置（token 4 和 5），而 `tenfold` 一个都没读，余量为零。所以第 3 轮 `count` 没有被调度，只有 `tenfold` 读走了这两个位置。第 5 轮以后又满了，第 6 轮同样只有 `tenfold`。
- **窗口**：`tenfold` 每次取 2 个新位置。第 4、5 轮之间 `count.text` 只有 1 个新位置，不够一个窗口，`tenfold` 就等着。
- **关闭**：第 7 轮 `count` 生成了第 5 个 token（`max_new=5`），节点结束，`count.text` 关闭。第 8 轮 `tenfold` 读到关闭的流，把剩下的 1 个位置作为最后一步（`last=True`）处理掉。

把 `buffer=2` 改成 `buffer=4` 再跑一次，`count` 就不会被挡住了，`tenfold` 会和 `count` 在同一轮里跑。这一轮的一个 batch 只属于一个 stepper，两个 stepper 的 batch 在同一轮里各自发出。

## 8 mini-cesium：同样的四个结构

mini-cesium（[`code/mini_cesium.py`](../code/mini_cesium.py)）的前四节就是这四个结构，总共不到 250 行。和真实代码对照：

| 结构 | mini-cesium | 简化了什么 |
|---|---|---|
| 时钟 | `Clock(start, rate, lead)`，`time`、`deadline` | 秒而不是纳秒 |
| 流 | `Stream`：`head`、`cursors`、`credit`、`push`、`close`、`truncate` | 一个元素一个位置；读过的不丢，所以没有 `keeps` 和 `drop_behind` |
| 页 | `Arena`：`alloc`、`share`、`free`、`insert`、`lookup`、`evict_one` | 只有一个页类，没有块和 slab；淘汰按插入顺序而不是 LRU |
| 内容哈希 | `block_keys`：一页链着前一页 | 起点只有 stepper 的名字，不含条件 |
| stepper | `Manifest`、`Step`、`Stepper.step` | 只有自回归和窗口两种前进方式；多了一个 `seconds`，给虚拟时间用 |
| 流水线 | `Pipeline`：`input`、`add`、`output`、`writer`、`readers`、`explain` | 流用名字（字符串）表示 |

最值得对照的是 `credit` 和 `truncate`：

```python
# docs/zero-to-cesium/code/mini_cesium.py（节选）
class Stream:
    def credit(self) -> int:
        """写者还能写几个位置：领先最慢的读者不能超过 buffer。"""
        return self.buffer - (self.head - min(self.cursors))

    def truncate(self, pos: int) -> None:
        """从 pos 起全部丢掉：写者从 pos 重新写，读过头的读者退回 pos。"""
        del self.items[pos:]
        self.closed = False
        self.cursors = [min(c, pos) for c in self.cursors]
```

和 Rust 版本是同一个公式、同一套语义，少了元素跨位置和页的归还。`Stepper.seconds` 是 mini-cesium 特有的：真实的 GPU 自己会花时间，mini-cesium 没有 GPU，引擎用它推进虚拟时钟。调度器看不见这个函数，只能像真实的 cesium 一样，从跑完的 batch 里学（第 4 章的代价模型）。

## 9 对照：vLLM 和 SGLang 的对应代码

| | vLLM | SGLang | cesium |
|---|---|---|---|
| 请求的状态 | `vllm/v1/request.py` 的 `Request` | `python/sglang/srt/managers/schedule_batch.py` 的 `Req` | `sched/mod.rs` 的 `NodeState`，一个会话每个节点一个 |
| KV 的块 | `vllm/v1/core/block_pool.py` 的 `BlockPool` | `mem_cache/memory_pool.py` 的 token 池 | `page.rs` 的页类之一 |
| 前缀缓存 | `kv_cache_utils.py` 的 `hash_block_tokens`，块哈希链 | `mem_cache/radix_cache.py` 的 radix tree | `page.rs` 的内容索引，块哈希链 |
| 模型接口 | `nn.Module` 加 model runner | `nn.Module` 加 model runner | `Stepper` 的三个方法 |
| 阶段之间 | vLLM-Omni 的 `OmniConnectorBase.put` / `get` | SGLang-Omni 的 `relay/` 与 `comm/router.py` | 流的元素 |

vLLM 的块哈希链和 cesium 的内容索引是同一个思路：一块的哈希包含前一块的哈希，相同的哈希就是相同的前缀。SGLang 用 radix tree 做同一件事，粒度可以细到一个 token。cesium 选块哈希，是因为它的页本来就是固定大小的，而且同一个索引也要管非 KV 的页。

## 10 总结与测试题

### 10.1 课程总结

`stream.rs` 用游标、回看和读完三组状态实现了有界缓冲：`credit` 是缓冲减去写者领先最慢读者的距离，丢弃的界线是每个读者的游标减回看中最小的那个，截断从尾部弹出元素并让读者退回。`Manifest` 用一行检查保证恰好一种前进方式，Rust 把它变成 `Advance` 枚举，每个节点按前进方式有一个状态。`page.rs` 的 arena 是一个块数组，块是空闲、权重或某个页类的 slab；`alloc` 失败时不改任何状态，`evict_one` 只淘汰只有索引持有的页。`Pipeline.add` 一句建一个节点和它写的流。两个不做数学的 stepper 在真实引擎上跑出了页表的增长、背压、窗口的等待和流的关闭。

### 10.2 测试题

1. `Stream::tail` 为什么要跳过 `released` 的读者？如果不跳过会怎样？
2. 一条流有两个读者，一个游标 20、回看 0，另一个游标 12、回看 4。`drop_behind` 会丢掉哪些位置之前的元素？
3. `Arena::alloc` 在什么情况下会调用 `reclaim`？`reclaim` 为什么可能让一个类分到另一个类刚还回来的块？
4. 在 `two_nodes.py` 里把 `tokens_per_page` 改成 2，第 2 轮和第 4 轮的页表会变成什么？
5. 把 `two_nodes.py` 的 `stride` 改成 3、`buffer` 改成 2，会发生什么？`Pipeline` 能不能事先发现这个问题？
6. vLLM 的 `Request` 和 cesium 的 `Autoregressive` 节点状态都有 `num_computed_tokens`。cesium 的一个会话为什么会有多个这样的状态？

## 参考资料

- [cesium `core/src/stream.rs`](https://github.com/justkyriecai/cesium/blob/main/core/src/stream.rs)
- [cesium `core/src/page.rs`](https://github.com/justkyriecai/cesium/blob/main/core/src/page.rs)
- [cesium `python/cesium/stepper.py`](https://github.com/justkyriecai/cesium/blob/main/python/cesium/stepper.py)
- [cesium `python/cesium/pipeline.py`](https://github.com/justkyriecai/cesium/blob/main/python/cesium/pipeline.py)
- [vLLM `vllm/v1/core/block_pool.py` 与 `kv_cache_utils.py`](https://github.com/vllm-project/vllm/tree/main/vllm/v1/core)
- [SGLang `python/sglang/srt/mem_cache/radix_cache.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py)
