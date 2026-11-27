# 第 6 章 门、打断与全双工（代码走读）

这一章按一通电话的顺序读代码：它先过门（`door.rs`），被拒绝时客户端收到什么（`front.py`、`calls.py`）；过了门要响铃（`server.py`）；接通以后，每个节拍取一帧（`Server.beat`、`Mic`）。然后读截断（`rewind.rs`）：电话用不上它，但它是 cesium 回滚一条流的全部机制。

读完以后，我们在真实的引擎上让门拒绝三次，再截断一个说到一半的会话。

## 1 本章学习目标

完成本章学习后，你将能够：

1. 读懂 `admit`、`beat`、`round`，手算一个会话的节拍。
2. 说出一个拒绝从 Rust 的 `Refusal` 走到客户端的每一站。
3. 读懂 `Line.begin` 里过门和响铃的两次拒绝。
4. 读懂 `Server.beat` 怎样给所有电话一个共同的节拍，怎样给每通电话定时钟、挪时钟。
5. 读懂 `truncate`、`rewindable`、`rewind`，以及自回归节点和窗口节点各自怎样退。
6. 在真实的引擎上观察三种拒绝和一次截断，并在 mini-cesium 里找到门的对应。

## 2 定位源码

| 文件 | 行数 | 内容 |
|---|---:|---|
| `core/src/sched/door.rs` | 381 | `room`、`admit`、`beat`、`round`、`owed`，以及 `open` 本身 |
| `core/src/sched/mod.rs` | 1050 | `Refusal`、`HOLD_GUARD_NS`、`window_in`、`window_out` |
| `python/cesium/front.py` | 330 | 拒绝的样子、`/health`、`/ready`、`Leaving` |
| `python/cesium/server.py` | 499 | `RING_S`、`picked_up`、`beat` |
| `python/cesium/calls.py` | 372 | `/v1/realtime` 的处理器、`Line`、`Mic` |
| `core/src/sched/rewind.rs` | 134 | `truncate`、`rewindable`、`rewind`（以及第 5 章的 `preempt`） |
| `core/src/sched/autoregressive.rs`、`window.rs` | 579、153 | 两种节点各自的 `rewind` |
| `core/src/count.rs` | 180 | 交出的位置、晚了的位置、拒绝的理由 |

## 3 门：`door.rs`

### 3.1 `admit`

```rust
// core/src/sched/door.rs
    fn admit(&self, session: &Session) -> Result<(), Refusal> {
        if self.shut {
            return Err(Refusal::Closing);
        }
        if self.room() == Some(0) {
            return Err(Refusal::Sessions);
        }
        if fed(session) {
            let open = || self.sessions.values().chain([session]);
            let owed: Vec<(ClassId, usize)> = open().flat_map(|s| self.owed(s)).collect();
            if !self.arena.fits(&owed) {
                return Err(Refusal::Memory);
            }
            let beat = open().filter_map(|s| self.beat(s)).min();
            if let (Some(beat), Some(round)) = (beat, self.round(session)) {
                if (round * 1e9) as u64 + HOLD_GUARD_NS > beat {
                    return Err(Refusal::Late);
                }
            }
        }
        Ok(())
    }
```

整个函数就是概念篇那张表。三个细节：

- `open` 是一个闭包：已经打开的会话，加上这个新会话。显存的账和节拍都在「它进来以后」的世界里算。
- `fed` 是「还有客户端给的流没关」（第 5 章）。一个输入是全的会话，后两个检查都跳过。
- `beat` 和 `round` 任何一个是 `None`（没有带时钟的输入，或者代价模型还预测不了），时间的账就不算。门宁可放进来，也不凭空拒绝。

`room` 是会话数的那一半：

```rust
    pub fn room(&self) -> Option<usize> {
        match (self.shut, self.max_sessions) {
            (true, _) => Some(0),
            (false, most) => most.map(|most| most.saturating_sub(self.sessions.len())),
        }
    }
```

`None` 表示不设上限。服务器的 `/ready` 也读它：剩 0，就是 503。

### 3.2 节拍

```rust
    fn beat(&self, session: &Session) -> Option<u64> {
        given(session)
            .filter_map(|s| {
                let clock = session.streams[s].clock?;
                let positions = session
                    .pipeline
                    .readers(s)
                    .filter_map(|n| match self.steppers[session.steppers[n]].spec.advance {
                        Advance::Window { stride, .. } => Some(stride),
                        Advance::Autoregressive => Some(1),
                        Advance::Denoise { .. } => None, // it reads a stream once it has closed
                    })
                    .min()?;
                Some(((positions as f64 * 1e9 / clock.rate) as u64).saturating_sub(clock.lead_ns))
            })
            .min()
    }
```

对每条客户端还在给的流：它有时钟，就看它的读者一步要几个位置（窗口是 `stride`，自回归是 1），换算成纳秒，减去提前量。去噪节点不算：它要等整条输入关了才读。PersonaPlex 的 `mic` 由 `mimi_enc` 读，`stride` 是 1，`rate` 是 12.5，`lead` 是 10 毫秒，节拍是 70 毫秒。

### 3.3 一轮

```rust
    fn round(&self, session: &Session) -> Option<f64> {
        let mut rows = vec![Resource::default(); self.steppers.len()];
        for s in self.sessions.values().chain([session]) {
            for (n, node) in s.nodes.iter().enumerate().filter(|(_, node)| !node.done()) {
                rows[s.steppers[n]] += steady(&self.steppers[s.steppers[n]].spec, node);
            }
        }
        let mut through = session.steppers.clone();
        through.sort_unstable();
        through.dedup();
        through
            .into_iter()
            .map(|stepper| self.steppers[stepper].predict(rows[stepper]))
            .sum()
    }
```

先把所有没结束的节点按 stepper 加起来：每个节点贡献它「平常的一步」（`steady`：窗口的一个 stride，对话里带着上下文的一个位置，去噪的一步）。然后只对新会话流经的 stepper 求预测之和。`predict` 返回 `Option<f64>`，对一串 `Option` 求和，有一个 `None` 结果就是 `None`：任何一个 stepper 还预测不了，这本账就不算。

### 3.4 拒绝怎样走到客户端

Rust 的 `Refusal` 有四个值，`as_str` 把它们变成 `closing`、`sessions`、`memory`、`late`。`py.rs` 把它变成 Python 的 `Refused` 异常，`Engine.open` 原样抛出。HTTP 的路由把它交给 `front.py`：

```python
# python/cesium/front.py
REFUSALS = {
    "closing": "the server is shutting down and opens no more sessions",
    "broken": "the server's engine has stopped",
    "sessions": "the server holds as many sessions as it was told to, and all are taken (cesium serve --sessions)",
    "memory": "the server has no memory for another session beside the ones that are open",
    "late": "with another session the ones that are open would be late",
}


def refusal(why: str) -> dict:
    """One of the door's reasons, as OpenAI's error object: `code` is the reason in a word, for a program;
    `message` the same for a person."""
    return {"message": REFUSALS[why], "type": "server_error", "code": why}


async def _refused(_: Request, refused: Refused) -> JSONResponse:
    # 503, as vLLM and SGLang answer a full queue: the client, or the balancer before it, tries another server.
    return JSONResponse({"error": refusal(refused.args[0])}, status_code=503)
```

拒绝也被数进 `count.rs`，`/metrics` 里是 `cesium:sessions_refused_total{reason="late"}` 这样的一行。

## 4 一通电话怎样开始：`calls.py`

### 4.1 过门，然后响铃

```python
# python/cesium/calls.py，Line.begin
        if server.max_session_seconds:
            # A call that may last only so long says only so many frames, and the door owes it only
            # their memory, not a whole window's: a server of short calls holds more of them.
            sampling["max_new"] = math.ceil(server.max_session_seconds / period)
        try:
            call = Session(
                server,
                server.duplex_pipeline,
                {lm: ("tokens", prompt)},
                {lm: sampling},
                conds={lm: cond},
                lag=round(LAG_S / period) * len(server.duplex_pipeline.outputs),
            )
        except Refused as refused:
            # One call more than the server keeps on time is refused here, alone: the calls that
            # are open do not hear of it.  1013, try again later: here, or at another server.
            await _say(self.ws, _error(refused.args[0]), close=1013)
            return False
        self.call = call
        call.line, self.since, self.mic = self.ws, call.began, self.microphone()
        if not await server.picked_up(call):
            # Let in, and no time found to read its prompt: it is refused after all, as late as
            # a line may ring, and the calls that are talking were not made late for it.
            call.close("late")
            self.call = None
            await _say(self.ws, _error("late"), close=1013)
            return False
```

两次拒绝，一个代码。第一次在门口：`Session(...)` 调 `Engine.open`，被拒就抛 `Refused`。第二次在响铃：`picked_up` 等语言模型读完 prompt，最多 `RING_S` 秒，等不到也算 `late`。

开头那几行把第 5 章的显存账接上了：服务器设了单通电话的最长时长，就把 `max_new` 设成那么多帧。`kept` 取窗口和「prompt 加 `max_new`」中较小的，所以短电话在门口欠下的页更少，同一张卡能放进更多通。

`picked_up` 自己不轮询每一通电话：所有在响铃的电话，由一个任务每 10 毫秒一起问引擎一次（`Engine.prompted`）。

### 4.2 一个节拍

```python
# python/cesium/server.py，Server.beat（节选）
        n = int((time.monotonic() - self.epoch) / period) + 1
        while self.mics:
            await asyncio.sleep(max(0.0, self.epoch + n * period - time.monotonic()))
            now, given = time.monotonic(), []
            for session, mic in list(self.mics.items()):
                pcm, moved = mic.take()
                if pcm is None:
                    continue
                if mic.heard == 1:
                    # The call's clock starts on its first beat: frame f is given at start + f periods and its
                    # answer is due a period later.  The lead is the wire's (8 ms to a client beside the engine,
                    # measured): the answer is to be heard by then, not made by then.
                    date(session, mic, Clock(now + period, 1 / period, lead=period / 8))
                elif (slipped := round((now + period - mic.clock.start) / period) - (mic.heard - 1)) > 0:
                    # A beat went without the call ...
                    date(session, mic, replace(mic.clock, start=mic.clock.start + slipped * period), slipped)
                ...
                given.append((session, source, [(("bytes", pcm), 1)]))
            if given:
                self.engine.append_all(given)
            n = max(n + 1, int((time.monotonic() - self.epoch) / period) + 1)
```

这一个循环就是概念篇 4.2 和 4.3 节：

- `epoch` 是服务器启动的时刻，节拍是从它起每 `period` 一次。所有电话共用它，不管谁什么时候接通。
- 每个节拍，从每通电话的 `Mic` 取一帧（`take`），取不到（不到半帧）就跳过这通电话。
- 第一帧定时钟；之后如果这通电话落后了几个节拍，`slipped` 就是落后的节拍数，时钟往后挪那么多。`date` 同时把时钟交给引擎的 `mic` 和 `mimi_dec.pcm`。
- 所有电话的帧放进一个列表，`append_all` 在一把锁、一次唤醒里交给引擎，调度器看到的是一百通电话的帧一起来，而不是一百次各来一帧。
- 最后一行：如果这一轮自己晚了（事件循环被别的事拖住），下一个节拍直接跳到当前时刻之后，不补跑错过的节拍。

### 4.3 麦克风缓冲

`Mic.take` 有一百多行，大部分在处理网络的各种不守时。它的骨架是：

```python
# python/cesium/calls.py，Mic.take（骨架）
        if not self.heard:
            # 第一个节拍：不够一帧的部分在前面补静音
            ...
            pcm = bytes(moved) + bytes(self.pcm[:n])
        else:
            over = len(self.pcm) - self.frame  # in hand beyond a frame
            if over < -(self.frame // 2):
                ...  # 不到半帧：这个节拍没有这通电话，记一次 miss
                return None, 0
            while over - self.margin >= self.frame:  # a whole frame it has no use for: a beat it missed
                del self.pcm[: self.frame]
                ...
            if over < 0:  # short: made up with silence, and what was late is the call's margin from here
                ...
            n = min(self.frame, len(self.pcm))
            pcm = bytes(self.pcm[:n]) + bytes(self.frame - n)
```

三种情况：第一帧补静音对齐；差一点补静音，晚到的部分留作余量（`margin`）；差太多跳过这个节拍。积压了整帧用不上的（客户端一次发来一大段，或者错过了一个节拍），丢掉，不让这通电话越拖越晚。`moved` 记着这一帧和客户端的音频之间错开了多少字节（补的静音减去丢的音频），服务器用它告诉客户端它的音频在时钟上从哪里开始（`audio_start_ms`）。

## 5 截断：`rewind.rs`

### 5.1 先检查，再动手

```rust
// core/src/sched/rewind.rs
    pub fn truncate(&mut self, id: SessionId, s: usize, pos: u64) -> Result<(), String> {
        let session = self.sessions.get(&id).ok_or("unknown session")?;
        let n = session
            .pipeline
            .writer(s)
            .ok_or("cannot truncate a stream the client gives")?;
        // Everything downstream is rewound too: refuse before touching anything.
        Self::rewindable(session, n)?;
        self.rewind(id, n, pos);
        Ok(())
    }

    fn rewindable(session: &Session, n: usize) -> Result<(), String> {
        if session.pipeline.nodes[n].outputs.len() > 1 {
            return Err("cannot truncate a node that writes more than one stream".into());
        }
        match &session.nodes[n] {
            NodeState::Autoregressive(node) if !node.restartable() => {
                return Err("cannot truncate a node that reads pages".into())
            }
            NodeState::Denoise(_) => return Err("cannot truncate a denoising node".into()),
            _ => {}
        }
        session
            .pipeline
            .downstream(n)
            .try_for_each(|m| Self::rewindable(session, m))
    }
```

客户端给的流不能截断：它没有写者可以退。`rewindable` 递归地检查写者和每个下游节点，全部通过才开始改。这让截断是原子的：要么整条流水线一起退，要么什么都不变。

### 5.2 一层一层地退

```rust
    fn rewind(&mut self, id: SessionId, n: usize, pos: u64) {
        // ……窗口节点：先问清楚保留的输出是用多少输入做出来的（window_in）
        let dropped = session.streams[main].truncate(pos);
        let head = session.streams[main].head();
        self.release_elements(dropped);
        match (&mut session.nodes[n], spec.advance) {
            (NodeState::Autoregressive(node), _) => node.rewind(head, &spec, &mut self.arena),
            (NodeState::Window(node), Advance::Window { stride, .. }) => {
                let (reader, input) = input_reader(&session.pipeline, n);
                node.rewind(made_of, stride, &mut session.streams[input], reader);
            }
            ...
        }
        // 每个下游节点：上游退到 head，它自己的输出退到哪里（window_out），递归
        for (m, out) in downstream {
            self.rewind(id, m, out);
        }
    }
```

三步：截断这个节点的输出流，把被截掉的元素里的页还回去（第 5 章）；让节点自己退；对每个下游节点，算出它的输出要退到哪里，递归。注意截断后用的是流的 `head` 而不是 `pos`：第 2 章讲过，跨过截断点的元素整个被丢掉，所以实际退到的位置可能比 `pos` 更早。

### 5.3 两种节点怎样退

自回归节点（`Autoregressive::rewind`）：

```rust
        // Output position p is generated token p.
        let prompt = tokens.len() - *generated as usize;
        let keep = prompt + head as usize;
        tokens.truncate(keep);
        hashes.truncate(keep / spec.tokens_per_page as usize);
        *generated = head as u32;
        // The kept last token is re-run to regenerate its logits.
        *num_computed_tokens = (*num_computed_tokens).min(keep - 1);
        if let Some((state_class, _)) = spec.state_pages {
            // Recurrent state cannot be rewound: recompute from the start.
            *num_computed_tokens = 0;
            ...
        }
```

输出流上的第 p 个位置就是第 p 个生成的 token，所以保留 prompt 加上 `head` 个 token；哈希链截到对应的页；已计算位置数退到保留的最后一个 token 之前，它会被重算一遍。有递归状态的从头算。KV 页只留到已计算位置需要的那么多，其余还回去。

窗口节点（`Window::rewind`）：

```rust
    pub(super) fn rewind(&mut self, made_of: u64, stride: u64, input: &mut Stream, reader: usize) {
        let held = if input.head() < self.consumed {
            input.head() / stride * stride
        } else {
            self.consumed
        };
        self.consumed = held.min(made_of);
        input.reread(reader, self.consumed);
        self.done = false;
    }
```

`made_of` 是「保留的输出是用多少输入做出来的」（`window_in`）。窗口退到那里，把自己在输入流上的游标拨回去（`reread`），下一步从那里重新读。如果上游也被截断了、输入流比它读到的还短，就退到上游 `head` 所在那一步的起点。

## 6 跑一跑：门和截断

`docs/zero-to-cesium/code/door_and_truncate.py` 用三个不做数学的 stepper：第 2 章的 `count` 和 `tenfold`，加一个像 `mimi_enc` 那样一步编码一帧、交出一页的 `enc`。

```bash
python docs/zero-to-cesium/code/door_and_truncate.py
```

输出：

```text
== 门：会话数 ==
  第 1 个回答： 打开
  第 2 个回答： 打开
  第 3 个回答： 拒绝：sessions

== 门：外界喂着的会话，先算显存 ==
  第 1 通电话： 打开
  第 2 通电话： 打开
  第 3 通电话： 拒绝：memory
  一个回答（输入是全的，不算账）： 打开
  关门以后： 拒绝：closing

== 截断：count 的话从第 2 个位置截掉，tenfold 跟着退 ==
  截断前 count.text    收到 (位置, 内容)：[(0, [4]), (1, [5]), (2, [6]), (3, [7]), (4, [8])]
  截断前 tenfold.audio 收到 (位置, 内容)：[(0, [40, 50]), (2, [60, 70])]
  截断后 count.text    收到 (位置, 内容)：[(2, [105]), (3, [205]), (4, [305]), (5, [405])]
  截断后 tenfold.audio 收到 (位置, 内容)：[(2, [1050, 2050]), (4, [3050, 4050])]

== 截断：写两条流的节点不能截 ==
  拒绝： cannot truncate a node that writes more than one stream
  被拒的截断什么也没改：会话照常说完 [4, 5, 6, 7]
```

**会话数。** `Engine(..., sessions=2)`，第三个以 `sessions` 被拒。三个都是回答，不是外界喂着的，后两本账根本没算。

**显存。** arena 是 4 块、每块 16 页，一共 64 页。一通电话的 `enc.codes` 缓冲是 24，`owed` 给它记 24 页：两通 48 页，放得下；三通 72 页，放不下，以 `memory` 被拒。一个回答在同一个 arena 上照样打开：它的输入是全的，`fed` 为假，显存的账跳过。三通电话此刻一页都还没用，门拒绝的是它们**最多可能要**的页。

**关门。** `Engine.shut()` 以后，任何会话都以 `closing` 被拒，无论它要什么。

**截断。** 客户端同时读 `count.text` 和 `tenfold.audio`。截断前，`count` 说到了第 4 个位置，`tenfold` 交出了 `[0, 2)` 和 `[2, 4)`。在第 2 个位置截断 `count.text`：`count` 保留 `[4, 5]`，把 5 重算一遍拿回 logits，接着说；我们在这时把步长改成 100，所以新说的是 105、205……`tenfold` 的 `[2, 4)` 是用 `count` 的第 2、3 个位置做的，跟着作废，它从 `count.text` 的第 2 个位置重新读。`[0, 2)` 只用到截断点之前的位置，保留。

客户端收到了第 2、3、4 个位置两次。截断前交出的那一份，由调用截断的一方负责丢掉：引擎不为截断发事件。

**被拒的截断。** 一个写 `text` 和 `hidden` 两条流的 `count`，截断被 `rewindable` 拒绝；会话照常说完了 4、5、6、7，什么都没被改动。

## 7 mini-cesium：门

mini-cesium 的门只有会话数和时间两本账（它没有交页的 stepper，显存的账就省了）：

```python
# docs/zero-to-cesium/code/mini_cesium.py，Scheduler.open（节选）
        if self.max_sessions is not None and len(self.sessions) >= self.max_sessions:
            raise Refused("sessions")
        ...
        if self._fed(session):
            # 外界还在喂的会话（一通电话）不能等：预测加上它以后，一轮里每个 stepper 各跑一步，还赶不赶得上一拍。
            beat = min(1 / c.rate - c.lead for c in clocks.values())
            if (round_ := self._round(session)) is not None and round_ + GUARD > beat:
                raise Refused("late")
        self.sessions[sid] = session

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
```

`demo()` 的最后一个实验先让代价模型见过样本（`warm`），然后一通接一通地开电话，直到门说不：

```text
== 门：一通会让大家都迟到的电话，不让进 ==
开了 133 通，第 134 通被拒绝，原因：late
```

mini-cesium 的三个假模型一步的时长随行数线性增长，三步加起来是 22 毫秒加每通 0.3 毫秒。节拍是 80 毫秒减去 10 毫秒提前量，即 70 毫秒；一轮加 8 毫秒余量不能超过它，所以一轮最多 62 毫秒。133 通时一轮约 61.9 毫秒，还放得进；第 134 通让它超过 62 毫秒，门说不。截断在 mini-cesium 里是 `Scheduler.truncate` 和 `_rewind`，第 2 章的 mini 对照已经读过；它没有 `rewindable` 的检查，这是第 7 章的一道测试题。

## 8 总结与测试题

### 8.1 课程总结

`admit` 按关门、会话数、显存、时间的顺序检查，后两个只对 `fed` 的会话，都在「新会话进来以后」的世界里算；`beat` 是客户端给的、有时钟的流上读者一步的位置数除以速率减提前量，取最小；`round` 是新会话流经的每个 stepper 带上所有没结束节点的一步的预测之和，任何一个预测不了就不算。拒绝从 `Refusal` 变成 `Refused`，HTTP 是 503 加 OpenAI 错误对象，电话是 `error` 加 1013，并被数进 `/metrics`。`Line.begin` 先过门再响铃，两次拒绝都可能是 `late`；单通电话的时长上限通过 `max_new` 缩小门的显存账。`Server.beat` 是所有电话共用的一个循环：每个节拍从每个 `Mic` 取一帧，第一帧定时钟，落后了就挪时钟并记 `slipped`，所有帧用 `append_all` 一次交给引擎。`truncate` 先用 `rewindable` 递归检查，再由 `rewind` 一层层地退：截断输出、还页、节点自己退、下游按换算后的位置递归。自回归节点保留 prompt 加 `head` 个 token 并重算最后一个，窗口节点把输入游标拨回产出保留位置的那一步。

### 8.2 测试题

1. `admit` 为什么先查 `closing` 和 `sessions`，再查显存和时间？如果顺序反过来，`/metrics` 里的拒绝理由会有什么不同？
2. 一个会话有两条客户端给的、有时钟的流：麦克风每秒 12.5 帧、由 `stride` 1 的窗口读，摄像头每秒 2 帧、由 `stride` 1 的窗口读，提前量都是 0。它的节拍是多少？
3. `round` 只对新会话流经的 stepper 求和。如果服务器上还有另一种流水线的会话，用着别的 stepper，它们会不会因为新会话变晚？门看得到吗？
4. `door_and_truncate.py` 的显存实验里，如果把 `enc.codes` 的缓冲从 24 改成 16，门会放进几通电话？
5. `Server.beat` 的最后一行为什么是 `max(n + 1, ...)`，而不是 `n + 1`？
6. 截断实验里，如果在第 3 个位置截断 `count.text`，`tenfold.audio` 会退到哪里？为什么？
7. `Autoregressive::rewind` 为什么要截断 `hashes`？如果不截，被抢占后重新开始的会话可能会怎样？

## 参考资料

- [cesium `core/src/sched/door.rs`、`rewind.rs`、`window.rs`](https://github.com/justkyriecai/cesium/tree/main/core/src/sched)
- [cesium `python/cesium/calls.py`](https://github.com/justkyriecai/cesium/blob/main/python/cesium/calls.py)
- [cesium `python/cesium/server.py`](https://github.com/justkyriecai/cesium/blob/main/python/cesium/server.py)
- [cesium `docs/serving/production.md`](https://github.com/justkyriecai/cesium/blob/main/docs/serving/production.md)
- [OpenAI Realtime API](https://platform.openai.com/docs/guides/realtime)
- [IANA WebSocket 关闭码注册表（1013 Try Again Later）](https://www.iana.org/assignments/websocket/websocket.xhtml)
