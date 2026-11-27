# 第 7 章 动手：从零手搓 mini-cesium

前六章分别讲了四个数据结构、一个会话的旅程、调度、显存、门和打断，每一章末尾都读过 mini-cesium 的一小段。这一章把它们从头拼起来：一个只用 Python 标准库、不到 1,000 行的文件，有 cesium 的四个数据结构、一个调度器和一个引擎循环，在笔记本上 3 秒跑完。

写完它，你就能回答这门课开头的问题：上一代推理引擎缺了什么，cesium 补上了什么，补上以后效果从哪里来。

完整的文件在 [`code/mini_cesium.py`](../code/mini_cesium.py)。建议你新建一个空文件，跟着这一章一节一节地写，每写完一节跑一下那一节的检查；卡住了再对照完整的文件。

这和 [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)、[Mini-SGLang](https://lmsys.org/blog/2025-12-17-minisgl/) 用一个小而完整的实现讲清一个大语言模型引擎是同一个思路。不同的是，mini-cesium 的模型是假的，省下的篇幅全部留给调度：它要讲清的不是一步怎么算得快，而是下一步该算谁。

## 1 本章学习目标

完成本章学习后，你将能够：

1. 不看源码，写出 `Clock`、`Stream`、`Arena`、`Manifest`、`Stepper`、`Pipeline` 六个类。
2. 写出一个按截止时间排序、会攒批、有门的调度器，以及一个离散事件的引擎循环。
3. 用三个不做数学的模型拼出一个会说话的回答和一通全双工电话。
4. 跑出 EDF 对照 FCFS、攒批对照不攒、门的三个实验，并解释每一个数字。
5. 说出 mini-cesium 和真实的 cesium 每一处简化在哪里，以及把它补全要做什么。

## 2 游戏规则

mini-cesium 有两个约定，让它小到一个文件、快到几秒钟：

- **模型是假的。** 一个 stepper 的 `step` 不做矩阵乘法，只按规则产出 token（「上一个加一」「乘二」）；它另有一个 `seconds(rows, tokens)`，说这个 batch 在 GPU 上要多久。
- **时间是虚拟的。** 引擎不真的等，而是按 `seconds` 把时钟往前拨。所以每次运行结果都一样，三个实验加起来 3 秒。

`seconds` 只有引擎能看到。调度器看不到它，只能像真实的 cesium 那样，从跑完的 batch 里学代价。这一点是整个实验成立的前提：调度器面对的处境和在真实的 GPU 上一样。

它在八处做了简化：

| | 真实的 cesium | mini-cesium |
|---|---|---|
| 语言 | 调度器 Rust，模型 Python | 全部 Python |
| 前进方式 | 自回归、窗口、去噪 | 自回归、窗口 |
| 流的元素 | 一个元素可以占多个位置；读完的元素丢掉，页还回去 | 一个元素一个位置；读过的不丢 |
| arena | 块、页类、池；LRU 索引 | 一个页类；按插入顺序淘汰 |
| 前缀缓存 | prompt 和说出的 token 都进哈希链，种子是 stepper 和条件 | 只有 prompt；种子只有 stepper 的名字 |
| 显存不够 | 抢占、失败、门的显存账 | 这一步等着 |
| 截断 | 先检查能不能截 | 直接截 |
| 代价模型 | 五个特征，带方向遗忘的递推最小二乘 | 三个特征，普通最小二乘 |

第 12.2 节的测试题会请你把其中几处补回去。

文件分八节，和下面的八步一一对应：

| 节 | 内容 | 行数 | 对应 |
|---|---|---:|---|
| 1 | 流与时钟 | 70 | `core/src/stream.rs` |
| 2 | 页 | 65 | `core/src/page.rs` |
| 3 | Stepper | 50 | `python/cesium/stepper.py` |
| 4 | Pipeline | 50 | `core/src/pipeline.rs`、`python/cesium/pipeline.py` |
| 5 | 调度器 | 410 | `core/src/sched/`、`core/src/cost.rs` |
| 6 | 引擎 | 50 | `python/cesium/engine.py` |
| 7 | 假模型 | 95 | `python/cesium/models/` |
| 8 | 实验 | 170 | `python/cesium/bench/` |

调度器占了四成，和真实的 cesium 一样：它是这个系统的心脏。

## 3 第一步：流与时钟

时钟是三个数。位置 p 在 `start + p / rate` 时被消费，`lead` 是给自己留的余量：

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

流是一个列表加每个读者一个游标。有界缓冲是唯一的流控：写者领先最慢的读者不能超过 `buffer` 个位置。

```python
class Stream:
    def __init__(self, name: str, buffer: int, readers: int, clock: Clock | None = None):
        self.name, self.buffer, self.clock = name, buffer, clock
        self.items: list = []
        self.cursors = [0] * max(readers, 1)  # 每个读者下一个要读的位置
        self.closed = False

    @property
    def head(self) -> int:
        """写者下一个要写的位置。"""
        return len(self.items)

    def credit(self) -> int:
        """写者还能写几个位置：领先最慢的读者不能超过 buffer。"""
        return self.buffer - (self.head - min(self.cursors))

    def push(self, x) -> int:
        if self.closed or self.credit() < 1:
            raise Full(self.name)
        self.items.append(x)
        return self.head - 1

    def truncate(self, pos: int) -> None:
        """从 pos 起全部丢掉：写者从 pos 重新写，读过头的读者退回 pos。"""
        del self.items[pos:]
        self.closed = False
        self.cursors = [min(c, pos) for c in self.cursors]
```

再加上 `pending(reader)`（这个读者还有几个没读）、`close()`，和一个取两个可选截止时间里较早者的 `earliest(a, b)`。

**检查。**

```python
s = Stream("lm.text", buffer=2, readers=1)
s.push("a")
s.push("b")
assert s.credit() == 0  # 领先读者两个位置，满了
s.cursors[0] = 1  # 读者读了一个
assert s.credit() == 1
s.truncate(1)
assert s.items == ["a"] and s.cursors == [1]
assert abs(Clock(start=0.3, rate=12.5, lead=0.01).deadline(5) - 0.69) < 1e-9
```

## 4 第二步：页

arena 只记账：哪一页空着，哪一页被几个人引用，以及一个从内容哈希到页的索引。

```python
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
```

`available` 是空闲列表的长度（只被索引持有的页不算空闲），`share` 加一个引用，`free` 减一个、到零回到空闲列表，`insert` 登记一页并替索引加一个引用，`lookup` 查，`evict_one` 淘汰一条只有索引还持有的记录。它们都只有三五行，照着第 5 章的 `page.rs` 写就行。

哈希一页链着前一页，同一个键意味着同一个 stepper、从开头到这一页的 token 全都相同。链的起点是 stepper 的名字：两个模型读同一段提示词，算出的 KV 不是同一份，不能共用。

```python
def block_keys(tokens: list[int], per_page: int, seed=0) -> list[int]:
    keys, parent = [], seed
    for b in range(len(tokens) // per_page):
        parent = hash((parent, *tokens[b * per_page : (b + 1) * per_page]))
        keys.append(parent)
    return keys
```

**检查。**

```python
a = Arena(4)
p = a.alloc(2)
keys = block_keys([1, 2, 3, 4, 5, 6, 7, 8, 9], 4)  # 9 个 token，满 2 页
a.insert(keys[0], p[0])  # 第一页登记进索引
a.free(p)  # 会话结束
assert a.available() == 3 and a.lookup(keys[0]) == p[0]  # 那一页还在缓存里
assert a.alloc(4) is not None and a.lookup(keys[0]) is None  # 要页时，缓存第一个让出来
```

## 5 第三步：Stepper

`Manifest` 是 stepper 对调度器说的全部的话：

```python
@dataclass(frozen=True)
class Manifest:
    name: str
    autoregressive: bool = False
    stride: int = 0  # 窗口：每步吃 stride 个新位置
    tokens_per_page: int = 4  # 自回归：一页 KV 放几个位置
    max_num_batched_tokens: int = 64  # 一个 batch 最多算几个位置
    max_batch_size: int = 8  # 一个 batch 最多几行
    period: float = 0.0  # 一步的预估时长：截止时间沿着它往上游继承
    own_worker: bool = False  # 在自己的 worker 上跑，不和同一张卡上的别的 stepper 排队
```

`Step` 是一个 batch 里属于一个会话的那一份：要算的 token、它们的起始位置、页表、要不要采样、读到的输入元素。`Stepper` 只有两个方法：

```python
class Stepper:
    """模型唯一要实现的接口。它从不决定跑哪些步、什么时候跑，也不自己分配显存。"""

    manifest: Manifest

    def step(self, steps: list[Step]) -> list:
        raise NotImplementedError

    def seconds(self, rows: int, tokens: int) -> float:
        """这个 batch 在「GPU」上要多久。只有引擎用它推进虚拟时间；调度器看不见它，只能自己学。"""
        raise NotImplementedError
```

真实的 stepper 还有 `bind`（拿页类的视图和权重）和 `end`（会话结束时清理），mini-cesium 没有显存，用不上。

## 6 第四步：Pipeline

流水线是纯数据：节点列表、每条流的缓冲、客户端读哪些流。`add` 返回节点的输出流的名字，`节点.输出`：

```python
    def add(self, stepper: str, input: str | None = None, outputs=("out",), buffer: int = 1 << 20, name=None):
        name = name or stepper
        made = tuple(f"{name}.{o}" for o in outputs)
        for s in made:
            self.buffers[s] = buffer
        self.nodes.append(Node(name, stepper, input, made))
        return made[0] if len(made) == 1 else made
```

再加上 `input`（客户端给的流）、`output`、`writer(stream)`、`readers(stream)` 和一个打印用的 `explain`。

**检查。** 第七步会写出 `spoken()`，一个缩小的 Qwen3-Omni。到那时打印它：

```text
thinker   autoregressive                     -> thinker.text
talker    autoregressive  <- thinker.text    -> talker.codes
vocoder   stride 4        <- talker.codes    -> vocoder.audio
outputs   thinker.text, vocoder.audio
```

## 7 第五步：调度器

这是最长的一步。按一个会话在调度器里的顺序写：进门、算截止时间、排队装 batch、做一步、完成、截断。

### 7.1 节点的状态

```python
@dataclass
class Autoregressive:
    tokens: list[int]  # 提示词，加上已经采出来的
    max_new: int | None  # 最多说几个；None 不限：读流的节点说到输入读完为止（_settle）
    eos: tuple[int, ...] = ()
    computed: int = 0  # KV 已经在页里的位置数
    generated: int = 0
    pages: list[int] = field(default_factory=list)
    keys: list[int] = field(default_factory=list)  # 提示词各满页的内容哈希
    indexed: int = 0  # 已经发布到索引的页数
    consumed: int = 0  # 读流的节点：读过几个输入位置
    done: bool = False


@dataclass
class Window:
    consumed: int = 0
    done: bool = False
```

`Session` 是 id、流水线、它自己的流、每个节点的状态和到达时刻。`Batch` 是一个 stepper 的一批步，带着最早的截止时间 `due`。

### 7.2 门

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
        if self._fed(session) and clocks:  # 没有时钟就没有节拍，也就没有什么会迟到
            # 外界还在喂的会话（一通电话）不能等：预测加上它以后，一轮里每个 stepper 各跑一步，还赶不赶得上一拍。
            beat = min(1 / c.rate - c.lead for c in clocks.values())
            if (round_ := self._round(session)) is not None and round_ + GUARD > beat:
                raise Refused("late")
        self.sessions[sid] = session
```

门有两道。第一道只数会话。第二道只问外界还在喂的会话（`_fed`：有一条客户端给的流还没关）：`_round` 把每个 stepper 现有的行数加上新会话，用代价模型预测各跑一步要多久，加起来；这一轮加上余量 `GUARD` 跑不进一拍，就以 `late` 拒绝。代价模型还没有样本时预测不了，门只能放行，这和第 6 章说的一样。

再注意第 6 行：客户端读的流，客户端也算一个读者。它的游标在事件交出时跟上（7.6 节的 `_say`），这条流的缓冲因此也管着「领先客户端多少」。

### 7.3 截止时间

两个方向，取较早的：

```python
def deadline(self, s: Session, n: int, pos: int) -> float | None:
    return earliest(self._down(s, n, pos), self._up(s, n, pos))


def _down(self, s: Session, n: int, pos: int) -> float | None:
    """往下游找：读者用到 pos 的那一步的截止时间，再提前读者一步的时长。"""
    out = s.pipeline.nodes[n].outputs[0]
    clock = s.streams[out].clock
    d = clock.deadline(pos) if clock else None
    for m in s.pipeline.readers(out):
        spec = self.manifests[s.pipeline.nodes[m].stepper]
        q = pos // spec.stride * spec.stride if spec.stride else pos  # 读者那一步产出的第一个位置
        dm = self._down(s, m, q)
        if dm is not None:
            d = earliest(d, dm - spec.period)
    return d
```

`_up` 对称：看这一步要读的输入位置有没有时钟，有就取它的截止时间，再沿输入流的写者往上找。这里假设每个节点的输入和输出位置一一对应，真实的 cesium 用 `in_of` 和 `out_of` 做换算。

每往上游走一层，就减去读者一步的时长 `spec.period`。mini-cesium 的每个假模型都在 manifest 里承诺了它；真实的 cesium 没有承诺时，用代价模型对「所有会话各一行」那一步的预测（第 4 章代码篇的 `period`）。这个数决定上游要提前多少，也就决定了攒批能等多久，所以第 9 节把每个假模型的数都写了出来。

**检查。** 用第七步的三个假模型，一个回答，播放时钟从 0.3 秒开始，每秒 12.5 帧：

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

vocoder 的第 0 帧在 0.3 秒播放；talker 要提前 vocoder 一步（8 毫秒），thinker 再提前 talker 一步（12 毫秒）。

### 7.4 一轮

每一轮，对每个不忙的 stepper，排队、装 batch：

```python
    def _candidates(self, name: str) -> list[tuple]:
        cands = []
        for s in self.sessions.values():
            for n, node in enumerate(s.pipeline.nodes):
                if node.stepper == name and self.runnable(s, n):
                    d = self.deadline(s, n, s.streams[node.outputs[0]].head)
                    cands.append((INF if d is None else d, s.arrival, s.id, n))
        if self.policy == "edf":
            cands.sort()  # 截止时间最早的先；没有截止时间的排最后；同样早的先来先服务
        else:
            cands.sort(key=lambda c: (c[1], c[2], c[3]))  # 先来先服务，看不见时钟
        return cands
```

EDF 和 FCFS 只差排序键。这一行就是第一个实验的全部变量。

```python
    def _pack(self, name: str, m: Manifest, now: float) -> Batch | None:
        cands = self._candidates(name)
        if not cands:
            return None
        chosen = cands[: m.max_batch_size]
        due = min(c[0] for c in chosen)
        if self.hold and due < INF and all(c[0] < INF for c in cands) and self._coming(name):
            # 比时钟更快没有价值：最早的截止时间还宽裕，就等外界的下一批输入一起上车。
            predicted = self.cost[name].predict(len(chosen), len(chosen))
            if predicted is None:
                predicted = m.period or None  # 没有预测，就用承诺的周期；两样都没有，不知道要等多久，就不等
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

中间那段是攒批，第二个实验的变量：所有候选都有截止时间、还有输入要从外界来（`_coming`）、最早的截止时间还宽裕，就不发，记下最晚该发的时刻 `wake`，交给引擎去等。等多久要知道这个 batch 跑多久：先问代价模型，它还没有样本时用 manifest 承诺的 `period`，两样都没有就不等，这和真实的 `starts_by` 一样。

`runnable` 判断一个节点现在能不能走一步：没结束、输出流有空间（自回归一步写一个位置，要一个的余量；窗口一步最多写 `stride` 个，要 `stride` 个的余量），并且有东西可算（还有提示词没算，或者输入流里有没读的位置；窗口要够一个 `stride`，或者输入已经关了）。

### 7.5 做一步

```python
    def _make_step(self, s: Session, n: int, m: Manifest, room: int) -> Step | None:
        node, st = s.pipeline.nodes[n], s.nodes[n]
        if not m.autoregressive:
            src = s.streams[node.input]
            take = min(m.stride, src.head - st.consumed)
            return Step(s.id, n, elements=src.items[st.consumed : st.consumed + take])
        if node.input is not None:
            # 读流的自回归节点：读一个输入位置，算一个位置，采一个 token。
            src = s.streams[node.input]
            tokens, sample, elements = [-1], True, [src.items[st.consumed]]
        else:
            self._resume(st, m)
            k = min(len(st.tokens) - st.computed, room)  # prefill 只是一步 n 个 token；n 多大是调度器的事
            tokens, elements = st.tokens[st.computed : st.computed + k], []
            sample = st.computed + k == len(st.tokens)
        need = -(-(st.computed + len(tokens)) // m.tokens_per_page) - len(st.pages)
        if need > 0:
            pages = self.arena.alloc(need)
            if pages is None:
                return None  # 没有页：这一步等着（真实的 cesium 会抢占最晚进来的会话）
            st.pages += pages
        return Step(s.id, n, tokens, st.computed, list(st.pages), sample, elements)
```

三种步：窗口读 `stride` 个输入；读流的自回归节点读一个输入位置、算一个位置；不读流的自回归节点先查缓存（`_resume`），再算尽可能多的提示词，算完提示词才采样。prefill 和 decode 没有区别，都是「算 k 个 token」，k 由剩下的 token 预算决定。最后按要写的位置补页，拿不到就不做这一步。

### 7.6 完成

```python
    def complete(self, batch: Batch, outputs: list, seconds: float, now: float) -> None:
        self.busy[batch.stepper] = False
        tokens = sum(max(len(st.tokens), 1) for st in batch.steps)
        self.cost[batch.stepper].update(len(batch.steps), tokens, seconds)
        for step, out in zip(batch.steps, outputs):
            s = self.sessions.get(step.session)
            if s is None:
                continue  # 跑的时候被取消了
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

第三行是代价模型学习的地方：每个跑完的 batch 都是一个样本。`_publish` 把提示词里刚算满的页登记进索引，后来的会话按内容就找得到它。`_say` 把产出推上输出流；如果客户端读这条流，就记一个事件（会话、流、位置、值、时刻），客户端的游标跟上。`_finish` 关掉节点的输出流、还掉它的页，所有节点都结束了，会话就结束。一个节点在三种情况下结束：说够了 `max_new` 个、说出了 `eos`，或者它读的流关了、也读完了。最后一种由每一轮开头的 `_settle` 检查：talker 不给 `max_new`，thinker 说完、`thinker.text` 关上，talker 读完最后一个词就结束，vocoder 跟着做完最后一步。

### 7.7 截断

```python
    def _rewind(self, s: Session, n: int, pos: int) -> None:
        node, st = s.pipeline.nodes[n], s.nodes[n]
        m = self.manifests[node.stepper]
        if m.stride:
            pos = pos // m.stride * m.stride  # 窗口从它某一步的起点重来
        for o in node.outputs:
            s.streams[o].truncate(pos)
        if isinstance(st, Autoregressive):
            del st.tokens[len(st.tokens) - st.generated + pos :]
            st.generated = min(st.generated, pos)
            ...  # 退回已计算位置，还掉多余的页
        if node.input is not None:
            st.consumed = min(st.consumed, pos)
            s.streams[node.input].cursors[s.pipeline.readers(node.input).index(n)] = st.consumed
        st.done = False
        for m_ in s.pipeline.readers(node.outputs[0]):
            self._rewind(s, m_, pos)
```

和第 6 章的 `rewind.rs` 同一个结构：截断自己的输出，自己退，把输入游标拨回去，递归到每个读者。

### 7.8 代价模型

```python
class CostModel:
    def __init__(self):
        self.xx = [[1e-6 if i == j else 0.0 for j in range(3)] for i in range(3)]  # 一点点岭，防止奇异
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

累积 `XᵀX` 和 `Xᵀy`，预测时解一个 3×3 的方程组（`_solve`，高斯消元）。少于 6 个样本不预测：门和攒批在那之前都不起作用。

## 8 第六步：引擎

引擎是一个离散事件循环：一个按时刻排序的堆，里面是「到时刻 t 做某件事」（开一个会话、给一帧麦克风、报告一个 batch 跑完了）。

```python
def run(self, until: float = 600.0) -> None:
    while True:
        while self._timeline and self._timeline[0][0] <= self.now:
            heapq.heappop(self._timeline)[2](self)
        for b in sorted(self.sched.schedule(self.now), key=lambda b: b.due):
            self._launch(b)
        nxt = min(self._timeline[0][0] if self._timeline else INF, self.sched.wake or INF)
        if nxt == INF or nxt > until:
            return  # 没有要来的输入，没有在跑的 batch，也没有攒着的 batch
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

每一圈做三件事：处理到期的事件，问调度器要 batch 并发出去，把时钟拨到下一个事件或者攒着的 batch 该发的时刻。一张「GPU」是一个 worker，同一时刻只跑一个 batch；`own_worker` 的 stepper 另有一个 worker，和别的并排跑。真实的 cesium 里每张卡一个 worker 线程，worker 跑完一步自己去问调度器；这里用一个循环和虚拟时钟模拟同一件事。

## 9 第七步：假模型

一个会说话的回答，三个模型：

```python
class Thinker(Stepper):
    """自回归：下一个 token 是上一个加一。一个 batch 的代价：固定开销，加每行，加每个 token。"""

    manifest = Manifest("thinker", autoregressive=True, max_batch_size=8, period=0.024)

    def step(self, steps):
        return [st.tokens[-1] + 1 if st.sample else None for st in steps]

    def seconds(self, rows, tokens):
        return 0.012 + 0.001 * rows + 0.0001 * tokens


class Talker(Stepper):
    """读 thinker 的文字，每读一个 token 说一帧码。"""

    manifest = Manifest("talker", autoregressive=True, max_batch_size=8, period=0.012)

    def step(self, steps):
        return [2 * st.elements[0] for st in steps]

    def seconds(self, rows, tokens):
        return 0.006 + 0.0005 * rows


class Vocoder(Stepper):
    """窗口：四帧码一步，每帧码变成一帧音频。"""

    manifest = Manifest("vocoder", stride=4, max_batch_size=8, period=0.008, own_worker=True)

    def step(self, steps):
        return [[f"pcm{c}" for c in st.elements] for st in steps]

    def seconds(self, rows, tokens):
        return 0.004 + 0.0005 * rows
```

代价函数的形状照着 Part I 第 2 章的 roofline 定：一个固定开销（读一遍权重、发一次 kernel），加上每行、每个 token 一点点。thinker 一个 batch 最多 8 行，这是第一个实验里「容量」的来源。

一通全双工电话也是三个模型，流水线是 `mic -> mimi_enc -> moshi -> mimi_dec -> pcm`（`personaplex()`，`mic`、`mimi_enc.codes`、`mimi_dec.pcm` 的缓冲都是 64）：

| stepper | 前进方式 | 承诺的 `period` | 一个 batch 最多 | 一个 batch 的代价 |
|---|---|---:|---:|---|
| `mimi_enc`（`Encoder`） | 窗口，`stride=1` | 4 ms | 256 行 | 2 ms + 每行 0.05 ms |
| `moshi`（`Duplex`） | 读一帧说一帧的自回归 | 30 ms | 256 行 | 18 ms + 每行 0.2 ms |
| `mimi_dec`（`Decoder`） | 窗口，`stride=1`，自己的 worker | 4 ms | 256 行 | 2 ms + 每行 0.05 ms |

承诺的周期大致是满载时的一步（`moshi` 64 行时一步 30.8 毫秒）。它决定上游要提前多少，也就决定了攒批能等多久。

**检查。** 跑一个会说话的回答：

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

## 10 第八步：实验

`python mini_cesium.py` 跑 `demo()`，七段输出。前四段在前面的章节里都出现过：流水线、截止时间的继承、前缀缓存、截断。这里看后三段：两个对照实验和门。

### 10.1 截止时间优先对照先来先服务

`answers(n, policy)`：n 个会说话的回答同时到达，提示词都是 `[1, 2, 3, 4, 5, 6, 7]`（第一页四个 token 大家一样），每个说 40 个词，`vocoder.audio` 的时钟是 `Clock(start=到达 + 0.3, rate=12.5)`，`lead` 为 0。量两样：**首音**（到达到第一帧音频交出，p50 取排序后第 n/2 个），和**迟到的帧**（交出的时刻晚于它的播放时刻 `time(p)`）。

```text
   回答数    策略    首音 p50      首音最慢         迟到的帧
     8  fcfs     0.16s     0.16s     0 / 320
     8   edf     0.16s     0.16s     0 / 320
    16  fcfs     1.39s     1.39s   176 / 640
    16   edf     0.28s     0.28s     0 / 640
    24  fcfs     1.39s     2.62s   496 / 960
    24   edf     0.28s     0.41s   632 / 960
    32  fcfs     2.62s     3.86s   816 / 1280
    32   edf     0.41s     0.53s  1144 / 1280
```

**8 个回答，两者相同。** thinker 一个 batch 装得下 8 行，没有谁需要排队，排序无关紧要。

**16 个回答，差别出现了。** FCFS 总是先服务先到的 8 个，直到它们说完 40 个词，后 8 个才开始：它们的首音要等 1.39 秒，远远过了 0.3 秒的播放时刻，于是 176 帧迟到。EDF 的做法可以从 thinker 的 batch 里直接看到：

```text
 发出时刻   会话     截止时间
   0.0 ms   0–7      0.28 s
  25.6 ms   0–7      0.28 s
  46.4 ms   0–7      0.28 s
  77.2 ms   0–7      0.28 s
 108.0 ms   8–15     0.28 s
   ...
 202.0 ms   8–15     0.28 s
 232.8 ms   0–7      0.60 s
```

前 8 个说出 4 个词，够声码器做出第一段音频（它的窗口是 4），下一个词要到第 4 帧才播放，截止时间从 0.28 秒推到 0.60 秒；后 8 个一个字都还没说，截止时间还是 0.28 秒，于是 thinker 转去服务它们。两组轮流，每组每次只说到下一段音频够用为止，首音最慢的也只要 0.28 秒，没有一帧迟到。**同样的算力，同样的 batch 大小，只是换了排序键。**

（后 8 个的第一步只算了 3 个 token，不是 7 个：提示词的第一页在前缀缓存里，是前 8 个算好的。）

**24 和 32 个回答，EDF 也迟到了，而且迟到的帧比 FCFS 还多。** 机器的容量不够了：每秒要说的词比 thinker 每秒能说的多。EDF 不能凭空造出算力，它做的是把迟到摊开。把每个会话、每一帧的迟到都数一遍：

| 回答数 | 策略 | 有帧迟到的会话 | 迟到的帧 | 最晚的一帧迟到 | 每帧迟到的时间加起来 |
|---:|---|---:|---:|---:|---:|
| 24 | FCFS | 16 | 496 | 2.32 s | 515 s |
| 24 | EDF | 24 | 632 | 0.53 s | 124 s |
| 32 | FCFS | 24 | 816 | 3.56 s | 1331 s |
| 32 | EDF | 32 | 1144 | 1.77 s | 919 s |

FCFS 让先到的 8 个准时说完，把迟到全推给后来的人，他们干等两秒多才听到第一个字。EDF 让每个会话都去追自己的截止时间，过载时谁也追不上，于是人人都有几帧晚一点：晚的帧更多，每帧晚得少。最晚的一帧从 2.32 秒降到 0.53 秒，所有帧迟到的时间加起来只有 FCFS 的四分之一（24 个回答）和七成（32 个），首音快了 5 到 7 倍。

这是 EDF 在过载时的老毛病。第 4 章引的 Liu 和 Layland 的最优性，前提是存在一个能让所有截止时间都满足的调度；不存在的时候，EDF 会让一个又一个任务接连错过，实时调度的文献管这叫多米诺效应。所以看 EDF 的好处要看对读数：首音、最坏的一帧、迟到加起来的时间，它好得多；数「有几帧准时」，过载时 FCFS 反而多。两种都是晚：容量不够时该做的是第 6 章的事，在门口拒绝。

这个实验对应真实的基准：Qwen3-Omni-30B-A3B 在两张 H100 上、16 个同时的回答，cesium 的首音 0.14 秒，vLLM-Omni 1.19 秒（第 8 章）。

### 10.2 攒批对照见活就发

`calls(n, hold)`：n 通电话，第 i 通在 `i × 80 / n` 毫秒开始，开始的时刻在一帧（80 毫秒）里均匀错开。每通电话没有提示词；麦克风从开始那一刻起每 80 毫秒给一帧，给满 50 帧（4 秒）就关上；`mic` 和 `mimi_dec.pcm` 共用一个时钟 `Clock(start=开始 + 80 ms, rate=12.5, lead=10 ms)`，所以第 k 帧在到达后一帧之内要说出回音。开门之前先跑 `warm`：给每个 stepper 的代价模型喂 1 到 8 行各一个样本，这是真实的 cesium 在启动时跑的 warmup 步。样本要覆盖不同的行数：只见过 1 行的 batch，代价模型分不清固定开销和每行的代价，对 100 行的预测就是瞎猜。量迟到的帧，和每帧时间（三个 stepper 跑的 batch 总数 ÷ 50 帧）的 batch 数。

```text
   通话数  hold           迟到的帧      每帧时间的 batch 数
     8 False     40 / 400            11.9
     8  True      0 / 400             8.0
    32 False    634 / 1600           11.0
    32  True      0 / 1600            8.8
    64 False   2539 / 3200            9.8
    64  True      0 / 3200            9.6
```

要读懂这张表，先算一笔账。`mimi_enc` 和 `moshi` 在同一个 worker 上，一个 batch 的固定开销加起来是 20 毫秒（2 + 18），不管装了几行；每行另加 0.25 毫秒。一帧是 80 毫秒，这个 worker 每帧时间里能付的固定开销就有上限。

**8 通电话。** 不攒的时候，哪通电话的帧先到，调度器就带着当时在场的几通发一个 batch：每个 stepper 每帧时间跑 4.0 个 batch，每个只有 2 行。光固定开销就是 4 × 20 = 80 毫秒，一帧的时间全花在发 batch 上，帧一帧比一帧晚。攒的时候，batch 等到「最早的截止时间减去预测时长，再减 8 毫秒」才发，这之前到的电话都搭上同一班车：每帧时间 2.7 个 batch，每个 3 行，worker 每帧只忙 56 毫秒，剩下的 24 毫秒是余量。

**64 通电话。** 两者每帧都跑 3.2 到 3.3 个 batch，每个 20 行左右，worker 几乎每一毫秒都在忙。不攒的那一版每帧多出 0.1 个 batch，也就是多 2 毫秒，就够让队伍越排越长：3,200 帧里 2,539 帧迟到。攒的那一版刚好放得下。贴着容量跑的时候，多发一个 batch 的代价最大。

这是第 4 章说的「比时钟更快没有价值」：早发一个 batch 不会让谁更准时，只会让后到的人多等一个 batch，让机器多付一次固定开销。SGLang-Omni 用一个手调的等待（`gather_window_ms`）做同一件事，cesium 的等待从截止时间和代价推出来。真实的基准里，64 通相位错开的 PersonaPlex 电话，一帧时间 1.9 个 batch，从第 4 帧起没有一帧迟到（`bench/results/personaplex`）。

### 10.3 门

```text
开了 133 通，第 134 通被拒绝，原因：late
```

门用的预测来自同一个 `warm`。一轮是三个 stepper 各跑一步：22 毫秒的固定开销（2 + 18 + 2），加每通 0.3 毫秒（0.05 + 0.2 + 0.05）。节拍是一帧减去时钟的余量，80 − 10 = 70 毫秒，再留 8 毫秒给预测误差，一轮最多 62 毫秒。133 通是 61.9 毫秒，放得下；第 134 通会让它变成 62.2 毫秒，门在它进来之前就说了不，而不是让它进来，让 134 通一起迟到。

`_round` 假设每个 stepper 一拍只跑一个 batch，装下所有电话。这个实验里所有电话共用一个时钟，假设成立。10.2 节里电话错开在一帧之内，一拍要跑三个多 batch，按这个假设算就偏乐观了。真实的服务器把所有电话的帧对齐到同一拍再交给引擎（第 6 章的 `Server.beat`），让这个假设在服务的时候也成立。

## 11 对照：mini-cesium 和真实的 cesium

| mini-cesium | 真实的 cesium | 真实的多了什么 |
|---|---|---|
| `Clock`、`Stream` | `core/src/stream.rs` | 元素占多个位置；`keeps`（回看）；读完的元素丢掉、还页；`released` 读者 |
| `Arena`、`block_keys` | `core/src/page.rs`、`autoregressive.rs` 的 `open` | 块、页类、池；LRU；`fits`；哈希链的种子 |
| `Manifest`、`Stepper` | `python/cesium/stepper.py`、`sched/mod.rs` 的 `Manifest` | 去噪；`emit`、`state_pages`、`sliding_window`、`chunk_rows`、`position_rows` 等 |
| `Pipeline` | `core/src/pipeline.rs`、`python/cesium/pipeline.py` | `validate`；去噪节点读多条流；cond |
| `Scheduler.open`、`_round` | `sched/door.rs` | 关门、显存的账、`beat` 按读者的 stride 算 |
| `deadline`、`_down`、`_up` | `sched/deadline.rs` | `in_of`、`out_of` 的位置换算；没有 `period` 时用代价模型；`after_batch` |
| `_candidates`、`_pack`、`_coming` | `sched/tick.rs` | `left_out`；chunk 程序的排序和 `ahead`；`starts_by` |
| `_make_step`、`_resume` | `sched/autoregressive.rs`、`window.rs` | 多步 decode；交页；滑动窗口；读页的 prompt 块 |
| `complete`、`_say`、`_publish` | `sched/complete.rs` | 事件带 `due` 和 `opened`；计数；放弃的步还页 |
| `truncate`、`_rewind` | `sched/rewind.rs` | `rewindable`；窗口的 `window_in`、`window_out` |
| `CostModel` | `core/src/cost.rs`、`sched/mod.rs` 的 `as_run` | 五个特征；方向遗忘；按 CUDA Graph 实际跑的大小算代价 |
| `Engine` | `python/cesium/engine.py` | 真实的线程和 CUDA stream；worker 跑完一步自己调调度器 |

一个读法：mini-cesium 的每一行都在真实的 cesium 里有对应，真实的 cesium 多出来的部分，几乎都是为了应付真实的硬件（多步 decode、CUDA Graph 的台阶、跨卡的页）和真实的模型（交页、递归状态、滑动窗口、去噪）。调度的骨架是同一个。

## 12 总结与测试题

### 12.1 课程总结

mini-cesium 用不到 1,000 行，把这门课的论点跑了出来：

- **一句话推出四个数据结构。** 流和时钟、页、stepper、流水线，每一个都是「真实世界是带时钟的流」的直接后果。
- **截止时间是从时钟推出来的，不是请求自带的。** 播放器的时钟沿着流水线向上游继承，麦克风的时钟向下游继承，`deadline` 取两者中较早的一个。
- **排序键换成截止时间，同样的算力，首音快了 4 倍，迟到消失。** 超出容量时，EDF 把迟到摊开，而不是让后来的人干等。
- **攒批的等待是推出来的，不是调出来的。** 等到最晚开始时刻，让先后到达的输入搭同一班车，少付固定开销，迟到的帧变成零。
- **门让「准时」成为一个承诺。** 一轮跑不进一个节拍，就在门口拒绝，已经在里面的人不受影响。

这五条都不依赖任何一个具体的模型。下一章拿它们和 vLLM-Omni、SGLang-Omni 逐条对照，看上一代引擎在哪里缺了这些，cesium 又还缺什么。

### 12.2 测试题

按难度排列。每一个都可以在 mini-cesium 上独立完成，并在真实的 cesium 里找到参考答案。

1. **说出的 token 进哈希链。** 让 `complete` 在**不读流的**自回归节点采样后，把新 token 接到 `st.keys` 上（参考 `autoregressive.rs` 的 `say`；链的种子是 stepper 的名字）。截断时 `_rewind` 也要把 `st.keys` 剪到 `len(st.tokens) // tokens_per_page`，否则索引会把新内容记在旧内容的键下（参考同一个文件里截断时的 `hashes.truncate`）。写一个两轮对话的实验：第二轮的 prompt 是第一轮的 prompt 加上第一轮的回答，验证它命中了第一轮说的话。
2. **LRU。** 把 `Arena` 的淘汰改成淘汰最久没用的记录：`lookup` 时刷新它的时刻（参考 `page.rs` 的 `lookup` 和 `evict_one`）。构造一个例子，让按插入顺序淘汰和 LRU 淘汰选出不同的页。
3. **截断的检查。** 给 `truncate` 加上 `rewindable`：写多条流的节点和读流的自回归节点不能截断，下游有一个不行就什么都不改（参考 `rewind.rs` 的 `rewindable`，和 `autoregressive.rs` 的 `restartable`）。截断一个 `spoken()` 回答的 `thinker.text`，它应该被拒绝。7.7 节在 mini-cesium 里明明把 talker 退回去了，为什么真实的 cesium 不行？（提示：第 2 节表里「读完的元素丢掉，页还回去」，和第 5 章读页的节点为什么不能重来。）加上检查以后，`demo()` 里的截断也会被拒绝，把它换成一条 thinker → vocoder 的流水线。
4. **抢占。** 先用一个只有 8 页的 arena 搭出第 5 章 `pages.py` 那样的场景：两个会话一起说，页不够用。原样的 mini-cesium 在这里会卡住：8 页全被占着，谁也走不下去。然后在 `_make_step` 拿不到页时，如果这个节点已经在跑（在 `_resume` 之前看 `computed > 0`；否则一个刚从缓存里找回提示词的会话也算在跑），挑一个最晚进门、没有读流的节点、已经算过东西、这一轮还没有步装进 batch 的会话，把它的页全部还掉、`computed` 归零（参考 `rewind.rs` 的 `preempt` 和 `autoregressive.rs` 的 `forget`），再试一次。验证最晚进门的那个让了出来，等页空出来再从头算。最后一个条件漏掉了会怎样？
5. **显存的门。** 给 `Manifest` 加一个 `emit`：这个 stepper 交出的是页（比如 PersonaPlex 的 `mimi_enc` 交给语言模型的编码）。给 `open` 加上第三本账：外界喂着的会话进门时，把所有会话里 `emit` 的窗口节点欠的页（它输出流的缓冲那么多）加起来，比 `arena.available()` 多，就以 `memory` 拒绝（参考 `door.rs` 的 `admit` 和 `owed`，以及 `page.rs` 的 `fits`）。为什么只算 `emit` 的窗口？
6. **去噪。** 加第三种前进方式：`Manifest(num_inference_steps=20)`，一个节点要跑 20 步才在输出流上交出一个位置。真实的 cesium 交出一个位置就结束；这里让它交完一帧接着做下一帧。它第 k 步的截止时间要比这一帧的截止时间提前多少？（提示：第 4 章的 `after_batch`。）像 10.2 节那样开两路、每一帧的条件从外界来、`hold=True`，给输出一个出片的时钟，验证每一帧都在时钟之前交出；再把 `after_batch` 去掉跑一次，看哪几帧迟到。
7. **方向遗忘。** 先把 `CostModel` 改成 `cost.rs` 那样的递推最小二乘（存权重 `w` 和信息矩阵 `seen`，每个样本更新一次），再加两种遗忘：普通的指数遗忘，和只忘掉被新样本覆盖的方向（参考 `cost.rs` 的 `update` 和它的测试 `an_hour_of_one_batch_forgets_nothing_of_the_others`）。先用 `warm` 让它见过 1 到 8 行，再让服务器跑一小时 8 行的 batch，然后问它 1 行要多久。指数遗忘在 mini-cesium 里撑不过几分钟：解码 batch 的行数总等于 token 数，只有一个方向一直有样本，别的方向被忘光，`seen` 变成奇异矩阵。方向遗忘为什么不会？
8. **换上真的模型。** 把 `Thinker` 换成一个用 PyTorch 写的两层小 transformer：KV 存在一个 `[层数, 2, 页数, 每页位置数, 维度]` 的张量里，页数和 `Arena` 的一样（mini-cesium 没有 `bind`，自己传给 stepper），按 `Step.pages` 和 `Step.start` 读写。拿不带缓存、整段前向的同一个模型作参考，验证分块的 prompt、几行一起的 batch、前缀命中之后，说出的 token 都一模一样。不改调度器的任何一行。这就是 cesium 的 stepper 接口。

## 参考资料

- [cesium 源码：`core/src/sched/`（door、deadline、tick、complete、rewind 和三种前进方式）](https://github.com/justkyriecai/cesium/tree/main/core/src/sched)
- [cesium 源码：`core/src/cost.rs`（带方向遗忘的代价模型）](https://github.com/justkyriecai/cesium/blob/main/core/src/cost.rs)
- [cesium 源码：`python/cesium/engine.py`（引擎循环与 worker）](https://github.com/justkyriecai/cesium/blob/main/python/cesium/engine.py)
- [cesium `docs/DESIGN.md`](https://github.com/justkyriecai/cesium/blob/main/docs/DESIGN.md)
- [Scheduling Algorithms for Multiprogramming in a Hard-Real-Time Environment（Liu & Layland, 1973）](https://dl.acm.org/doi/10.1145/321738.321743)
- [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)
- [Mini-SGLang: Efficient Inference Engine in a Nutshell（LMSYS 博客，2025）](https://lmsys.org/blog/2025-12-17-minisgl/)
