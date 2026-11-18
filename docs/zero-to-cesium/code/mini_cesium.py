"""mini-cesium：一个文件里的实时推理引擎。

zero-to-cesium 的 Part II 一章一章搭起来的就是这个文件。它只用 Python 标准库，在笔记本上就能跑：

    python mini_cesium.py

里面是 cesium 的四个数据结构（Clock 与 Stream、Arena、Stepper、Pipeline）、一个调度器和一个引擎循环。
模型是假的，不做矩阵乘法；时间是虚拟的，每个 batch 花多少秒由假模型的代价函数给出，所以每次运行结果都一样。
真实的 cesium 把调度器写在 Rust 里（core/src/sched/），把模型写在 Python 里；这里全用 Python，
名字尽量和真实代码一致，方便对照。
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

INF = float("inf")

# ---------------------------------------------------------------------------
# 1. 流与时钟（core/src/stream.rs）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Clock:
    """一条流的时钟：位置 p 在 start + p / rate 时被消费（播放、显示、执行）。lead 是留给自己的余量。"""

    start: float
    rate: float
    lead: float = 0.0

    def time(self, pos: int) -> float:
        return self.start + pos / self.rate

    def deadline(self, pos: int) -> float:
        return self.time(pos) - self.lead


class Full(Exception):
    """写者比最慢的读者多写了 buffer 个位置，或者流已经关了。"""


class Stream:
    """按位置排好的数据：一个写者，任意多个读者。buffer 是唯一的流控。

    简化：一个元素占一个位置，读过的元素不丢（真实的 cesium 会丢掉所有读者都读过、也不再回看的元素，并归还它们的页）。
    """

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

    def pending(self, reader: int) -> int:
        return self.head - self.cursors[reader]

    def close(self) -> None:
        self.closed = True

    def truncate(self, pos: int) -> None:
        """从 pos 起全部丢掉：写者从 pos 重新写，读过头的读者退回 pos。"""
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
# 2. 页（core/src/page.rs）
# ---------------------------------------------------------------------------


class Arena:
    """一块显存切成等大的页。arena 只记账，不碰字节：哪一页空着，哪一页被几个人引用。

    content index 把「这一段 token 算出来的 KV」按内容哈希记下，下一个前缀相同的会话直接引用同一页，这就是前缀缓存。
    """

    def __init__(self, pages: int):
        self.free_pages = list(range(pages - 1, -1, -1))
        self.refs = [0] * pages
        self.index: dict[int, int] = {}  # 内容哈希 -> 页；索引自己也持有每页一个引用

    def available(self) -> int:
        return len(self.free_pages)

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
        """淘汰一条只有索引还在引用的记录。dict 按插入顺序遍历，最早的先走（真实的 cesium 用 LRU）。"""
        for key, page in self.index.items():
            if self.refs[page] == 1:
                del self.index[key]
                self.free([page])
                return True
        return False


def block_keys(tokens: list[int], per_page: int, seed=0) -> list[int]:
    """每个满页的内容哈希，一页链着前一页：同一个 key 意味着同一个 seed（stepper）、从开头到这一页的 token 全都相同。"""
    keys, parent = [], seed
    for b in range(len(tokens) // per_page):
        parent = hash((parent, *tokens[b * per_page : (b + 1) * per_page]))
        keys.append(parent)
    return keys


# ---------------------------------------------------------------------------
# 3. Stepper（python/cesium/stepper.py）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Manifest:
    """stepper 对调度器说的全部的话：它怎么前进，它要什么。

    真实的 cesium 有三种前进方式：自回归、窗口、去噪。这里实现前两种。
    """

    name: str
    autoregressive: bool = False
    stride: int = 0  # 窗口：每步吃 stride 个新位置
    tokens_per_page: int = 4  # 自回归：一页 KV 放几个位置
    max_num_batched_tokens: int = 64  # 一个 batch 最多算几个位置
    max_batch_size: int = 8  # 一个 batch 最多几行
    period: float = 0.0  # 一步的预估时长：截止时间沿着它往上游继承
    own_worker: bool = False  # 在自己的 worker 上跑，不和同一张卡上的别的 stepper 排队


@dataclass
class Step:
    """一个 batch 里属于一个会话的那一份。"""

    session: int
    node: int
    tokens: list[int] = field(default_factory=list)  # 自回归：这一步要算的 token
    start: int = 0  # 它们中第一个的位置
    pages: list[int] = field(default_factory=list)  # 页表：位置 p 的 KV 在 pages[p // tokens_per_page]
    sample: bool = False  # 这一步算完要不要采样
    elements: list = field(default_factory=list)  # 这一步读到的输入


class Stepper:
    """模型唯一要实现的接口。它从不决定跑哪些步、什么时候跑，也不自己分配显存。"""

    manifest: Manifest

    def step(self, steps: list[Step]) -> list:
        """把 batch 里的每一步往前推一步。自回归返回采样的 token（不采样的返回 None），窗口返回产出的列表。"""
        raise NotImplementedError

    def seconds(self, rows: int, tokens: int) -> float:
        """这个 batch 在「GPU」上要多久。只有引擎用它推进虚拟时间；调度器看不见它，只能自己学。"""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 4. Pipeline（core/src/pipeline.rs, python/cesium/pipeline.py）
# ---------------------------------------------------------------------------


@dataclass
class Node:
    name: str
    stepper: str
    input: str | None  # 最多读一条流
    outputs: tuple[str, ...]


@dataclass
class Pipeline:
    """节点和流，纯数据。流的名字是 "节点.输出"；没有节点写的流，是客户端给的。"""

    nodes: list[Node] = field(default_factory=list)
    buffers: dict[str, int] = field(default_factory=dict)  # 流名 -> buffer
    outputs: list[str] = field(default_factory=list)  # 客户端读的流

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

    def explain(self, managers: dict[str, Manifest]) -> str:
        lines = []
        for n in self.nodes:
            m = managers[n.stepper]
            how = "autoregressive" if m.autoregressive else f"stride {m.stride}"
            reads = f"<- {n.input}" if n.input else ""
            lines.append(f"{n.name:9} {how:15} {reads:18} -> {', '.join(n.outputs)}")
        lines.append(f"{'outputs':9} {', '.join(self.outputs)}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 5. 调度器（core/src/sched/）
# ---------------------------------------------------------------------------


@dataclass
class Autoregressive:
    """自回归节点的状态。不读流的节点：先跑提示词，再一个一个采样。读流的节点：每读一个输入位置，采一个 token。"""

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
    due: float  # 最早的截止时间：引擎按它排先后


class Refused(Exception):
    """门没让这个会话进来；参数是原因。"""


class CostModel:
    """一步的代价对 batch 的内容是可加的：时间 ≈ w0 + w1·行数 + w2·token 数。每跑完一个 batch 就多一个样本，在线拟合。

    真实的 cesium（core/src/cost.rs）用五个特征和带方向遗忘的递推最小二乘；这里用普通最小二乘，道理一样。
    """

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


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """3×3 的高斯消元。"""
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        for r in range(3):
            if r != c:
                f = m[r][c] / m[c][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [m[i][3] / m[i][i] for i in range(3)]


GUARD = 0.008  # 攒 batch 时给预测误差留的余量（真实的 cesium：HOLD_GUARD_NS，8 ms）


class Scheduler:
    """只做一件事：让每条流的时钟准时。每一轮，对每个 stepper，把能跑的节点按截止时间排好，装进一个 batch。

    policy="edf" 是 cesium 的做法：最早截止时间优先，截止时间从时钟继承而来。
    policy="fcfs" 是对照：先来先服务，看不见时钟。
    hold=True：所有候选都有截止时间、还有输入要从外界来时，batch 等到不能再等才发，让同一拍的输入搭同一班车。
    """

    def __init__(self, arena: Arena, policy: str = "edf", hold: bool = False, max_sessions: int | None = None):
        self.arena, self.policy, self.hold, self.max_sessions = arena, policy, hold, max_sessions
        self.manifests: dict[str, Manifest] = {}
        self.cost: dict[str, CostModel] = {}
        self.busy: dict[str, bool] = {}
        self.sessions: dict[int, Session] = {}
        self.events: list[tuple] = []  # (会话, 流, 位置, 值, 时间)
        self.wake: float | None = None  # 被攒着的 batch 最晚什么时候发
        self.ids = itertools.count()

    def register(self, m: Manifest) -> None:
        self.manifests[m.name] = m
        self.cost[m.name] = CostModel()
        self.busy[m.name] = False

    # ----- 门：会话从这里进来（core/src/sched/door.rs） -----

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
            keys = block_keys(tokens, m.tokens_per_page, seed=node.stepper)  # 两个模型的同一段提示词，KV 不是同一份
            nodes.append(Autoregressive(tokens, s.get("max_new"), tuple(s.get("eos", ())), keys=keys))
        session = Session(sid, pipeline, streams, nodes, now)
        if self._fed(session) and clocks:  # 没有时钟就没有节拍，也就没有什么会迟到
            # 外界还在喂的会话（一通电话）不能等：预测加上它以后，一轮里每个 stepper 各跑一步，还赶不赶得上一拍。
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
                return None  # 没见过样本就预测不了：只能放进来
            total += t
        return total

    def append(self, sid: int, stream: str, x) -> None:
        self.sessions[sid].streams[stream].push(x)

    def close(self, sid: int, stream: str) -> None:
        self.sessions[sid].streams[stream].close()

    # ----- 截止时间（core/src/sched/deadline.rs） -----

    def deadline(self, s: Session, n: int, pos: int) -> float | None:
        """节点 n 产出位置 pos 的截止时间：依赖它的、和它依赖的里面，最早到期的那个。"""
        return earliest(self._down(s, n, pos), self._up(s, n, pos))

    def _down(self, s: Session, n: int, pos: int) -> float | None:
        """往下游找：读者用到 pos 的那一步的截止时间，再提前读者一步的时长。听众的时钟就这样一层层传到上游。"""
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

    def _up(self, s: Session, n: int, pos: int) -> float | None:
        """往上游找：这一步要读的输入位置何时到期。麦克风的时钟就这样一层层传到下游。这里每个节点的输入输出一一对应。"""
        src = s.pipeline.nodes[n].input
        if src is None:
            return None
        clock = s.streams[src].clock
        d = clock.deadline(pos) if clock else None
        w = s.pipeline.writer(src)
        if w is not None:
            d = earliest(d, self._up(s, w, pos))
        return d

    # ----- 一轮调度（core/src/sched/tick.rs） -----

    def runnable(self, s: Session, n: int) -> bool:
        node, st = s.pipeline.nodes[n], s.nodes[n]
        m = self.manifests[node.stepper]
        if st.done or s.streams[node.outputs[0]].credit() < (m.stride or 1):  # 一步最多写几个位置，就要有几个的余量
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
        """输入关了、也读完了的节点，没有东西可读，也没有话可说：结束它。"""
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
            cands.sort()  # 截止时间最早的先；没有截止时间的排最后；同样早的先来先服务
        else:
            cands.sort(key=lambda c: (c[1], c[2], c[3]))  # 先来先服务，看不见时钟
        return cands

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

    def _coming(self, name: str) -> bool:
        """还有这个 stepper 的步要从外界来吗：节点没完、现在不能跑，但它上游有一条客户端没关、带时钟的流。"""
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

    # ----- 完成：把一个 batch 的产出写回流里（core/src/sched/complete.rs） -----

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

    def _read(self, s: Session, n: int, k: int) -> None:
        node, st = s.pipeline.nodes[n], s.nodes[n]
        st.consumed += k
        s.streams[node.input].cursors[s.pipeline.readers(node.input).index(n)] = st.consumed

    def _publish(self, st: Autoregressive, m: Manifest) -> None:
        """提示词里刚算满的页发布到索引，后来的会话按内容找得到它。"""
        while st.indexed < min(st.computed // m.tokens_per_page, len(st.keys)):
            self.arena.insert(st.keys[st.indexed], st.pages[st.indexed])
            st.indexed += 1

    def _say(self, s: Session, stream: str, x, now: float) -> None:
        out = s.streams[stream]
        pos = out.push(x)
        if stream in s.pipeline.outputs:  # 客户端是这条流的最后一个读者：交给它，它的游标跟上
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

    # ----- 截断：打断与回滚（core/src/sched/rewind.rs） -----

    def truncate(self, sid: int, stream: str, pos: int) -> None:
        """从 pos 起丢掉一条流：它的写者，和下游每一个节点，跟着退回去。"""
        s = self.sessions[sid]
        self._rewind(s, s.pipeline.writer(stream), pos)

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
            if not st.pages:
                st.computed = 0  # 节点结束时页已经还了：从头算，提示词的页还能从索引里找回来
            elif node.input is None:
                st.computed = min(st.computed, len(st.tokens) - 1)  # 留下的最后一个 token 重算，拿回它的 logits
            else:
                st.computed = min(st.computed, pos)  # 读流的节点：一个输入位置一步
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
# 6. 引擎（python/cesium/engine.py）：问调度器跑什么，跑，报告结果
# ---------------------------------------------------------------------------


class Engine:
    """虚拟时间上的引擎循环：问调度器跑什么，交给 worker 跑，跑完把结果报回去，再问。

    一张「GPU」上有一个 worker，同一时刻跑一个 batch；manifest 说 own_worker 的 stepper 另有一个 worker，
    和别的 stepper 并排跑（真实的 cesium：一个线程加一组 CUDA stream）。
    """

    def __init__(self, scheduler: Scheduler):
        self.sched = scheduler
        self.steppers: dict[str, Stepper] = {}
        self.free: dict[str, float] = {}  # worker -> 它什么时候空出来
        self.now = 0.0
        self.batches = 0
        self._timeline: list = []
        self._order = itertools.count()

    def add(self, stepper: Stepper) -> None:
        self.steppers[stepper.manifest.name] = stepper
        self.sched.register(stepper.manifest)

    def at(self, t: float, fn) -> None:
        """在虚拟时刻 t 做 fn(engine)：开一个会话、给一帧麦克风、报告一个 batch 跑完了……"""
        heapq.heappush(self._timeline, (t, next(self._order), fn))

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


# ---------------------------------------------------------------------------
# 7. 几个不做数学的模型
# ---------------------------------------------------------------------------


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


def spoken() -> Pipeline:
    """thinker -> talker -> vocoder：会出声地回答，一个缩小的 Qwen3-Omni。"""
    p = Pipeline()
    text = p.add("thinker", outputs=("text",))
    codes = p.add("talker", text, outputs=("codes",))
    p.output(text, p.add("vocoder", codes, outputs=("audio",)))
    return p


FRAME = 0.08  # 一帧 80 ms，Mimi 的 12.5 Hz
PLAYBACK_S = 0.3  # 回答开始播放的时刻：打开会话后 0.3 s（python/cesium/server.py 的 PLAYBACK_S）


class Encoder(Stepper):
    manifest = Manifest("mimi_enc", stride=1, max_num_batched_tokens=256, max_batch_size=256, period=0.004)

    def step(self, steps):
        return [list(st.elements) for st in steps]

    def seconds(self, rows, tokens):
        return 0.002 + 0.00005 * rows


class Duplex(Stepper):
    """全双工的主干：每一步读用户的一帧，说自己的一帧。不管用户在不在说话，每 80 ms 都要走一步。"""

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
    """mic -> mimi_enc -> moshi -> mimi_dec -> pcm：一通电话。"""
    p = Pipeline()
    heard = p.add("mimi_enc", p.input("mic", buffer=64), outputs=("codes",), buffer=64)
    said = p.add("moshi", heard, outputs=("codes",))
    p.output(p.add("mimi_dec", said, outputs=("pcm",), buffer=64))
    return p


# ---------------------------------------------------------------------------
# 8. 实验
# ---------------------------------------------------------------------------


def answers(n: int, policy: str, every: float = 0.0, words: int = 40) -> dict:
    """n 个会出声的回答，每隔 every 秒来一个（默认同时到）。量首音（打开到第一帧音频）和迟到的帧（晚于它的播放时刻）。"""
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
    """开门之前先空跑几个大小不同的 batch，让代价模型见过样本（真实的 cesium 在启动时跑 warmup 步）。"""
    for name, stepper in engine.steppers.items():
        for rows in range(1, 9):
            engine.sched.cost[name].update(rows, rows, stepper.seconds(rows, rows))


def calls(n: int, hold: bool, seconds: float = 4.0) -> dict:
    """n 通电话，各自在一帧里的不同时刻开始说话。量迟到的帧和每帧时间里跑了几个 batch。"""
    sched = Scheduler(Arena(1 << 16), policy="edf", hold=hold)
    engine = Engine(sched)
    for s in (Encoder(), Duplex(), Decoder()):
        engine.add(s)
    warm(engine)
    clocks, frames = {}, int(seconds / FRAME)

    def caller(i, phase):
        def open_(e):
            # 第 f 帧在 start + (f-1) 帧时给出，它的回音最晚在 start + f 帧时听到（python/cesium/server.py 的 beat）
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
    print("== 一条 pipeline ==")
    print(spoken().explain({m.manifest.name: m.manifest for m in (Thinker(), Talker(), Vocoder())}))

    print("\n== 截止时间从播放时钟往上游继承 ==")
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
        print(f"{node.name:8} 第 0 个位置的截止时间 {sched.deadline(s, n, 0):.3f} s")

    print("\n== 前缀缓存：同一个提示词，第二个会话直接引用第一个算好的页 ==")
    sched = Scheduler(Arena(64))
    sched.register(Thinker.manifest)
    one = Pipeline()
    one.output(one.add("thinker", outputs=("text",)))
    prompt = list(range(10))
    for sid in (0, 1):
        sched.open(sid, one, {"thinker": prompt}, {"thinker": {"max_new": 1}}, {}, 0.0)
        (batch,) = sched.schedule(0.0)
        print(f"会话 {sid}：这一步算了 {len(batch.steps[0].tokens)} 个 token，从位置 {batch.steps[0].start} 开始")
        sched.complete(batch, Thinker().step(batch.steps), 0.01, 0.01)

    print("\n== 截断：thinker 的文字退回到第 2 个位置，talker 和 vocoder 跟着退 ==")
    sched = Scheduler(Arena(64))
    engine = Engine(sched)
    for st in (Thinker(), Talker(), Vocoder()):
        engine.add(st)
    sched.open(0, spoken(), {"thinker": [1, 2, 3]}, {"thinker": {"max_new": 10}}, {}, 0.0)
    streams = sched.sessions[0].streams

    def show(when):
        print(f"{when}：", "  ".join(f"{k} {v.items}" for k, v in streams.items()))

    for _ in range(6):
        for b in sched.schedule(engine.now):
            sched.complete(b, engine.steppers[b.stepper].step(b.steps), 0.01, engine.now)
    show("之前")
    sched.truncate(0, "thinker.text", 2)
    show("之后")

    print("\n== 会出声的回答：截止时间优先（edf）对照先来先服务（fcfs） ==")
    print(f"{'回答数':>6} {'策略':>5} {'首音 p50':>9} {'首音最慢':>9} {'迟到的帧':>12}")
    for n in (8, 16, 24, 32):
        for policy in ("fcfs", "edf"):
            r = answers(n, policy)
            print(f"{n:>6} {policy:>5} {r['first_p50']:>8.2f}s {r['first_max']:>8.2f}s {r['late']:>5} / {r['frames']}")

    print("\n== 全双工：攒 batch（hold）对照见活就发 ==")
    print(f"{'通话数':>6} {'hold':>5} {'迟到的帧':>14} {'每帧时间的 batch 数':>18}")
    for n in (8, 32, 64):
        for hold in (False, True):
            r = calls(n, hold)
            print(f"{n:>6} {hold!s:>5} {r['late']:>6} / {r['frames']:<6} {r['batches_per_frame']:>12.1f}")

    print("\n== 门：一通会让大家都迟到的电话，不让进 ==")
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
        print(f"开了 {opened} 通，第 {opened + 1} 通被拒绝，原因：{why}")


if __name__ == "__main__":
    demo()
