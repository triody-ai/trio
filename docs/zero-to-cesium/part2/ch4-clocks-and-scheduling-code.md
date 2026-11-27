# 第 4 章 时钟与调度（代码走读）

这一章读调度器的核心：截止时间怎样算（`deadline.rs`），一轮怎样排序、装 batch、攒批（`tick.rs`），代价怎样学（`cost.rs`）。这三个文件加起来不到 1,000 行，却是 cesium 和上一代引擎不同的地方。

读完以后，我们在真实的调度器上跑两个小实验：一个看截止时间优先，一个看攒批。最后看 mini-cesium 怎样用几十行写出同样的逻辑。

## 1 本章学习目标

完成本章学习后，你将能够：

1. 读懂 `period`、`deadline`、`due`、`after_batch` 四个函数，手算一个节点的截止时间。
2. 读懂 `candidates` 的排序键，以及 chunk 和单个位置分开的 stepper 的特殊排序。
3. 读懂 `pack`：三个上限、`left_out`、攒批的两个条件和 `starts_by`。
4. 读懂 `CostModel::update` 的方向遗忘，以及 `as_run` 怎样消掉台阶。
5. 在真实的调度器上观察截止时间优先和攒批，并在 mini-cesium 里找到它们的对应。

## 2 定位源码

| 文件 | 行数 | 内容 |
|---|---:|---|
| `core/src/sched/deadline.rs` | 144 | 周期、截止时间的双向继承、`after_batch` |
| `core/src/sched/tick.rs` | 434 | `schedule`、`candidates`、`left_out`、`starts_by`、`pack`、`ahead` |
| `core/src/cost.rs` | 357 | `Resource`、特征、带方向遗忘的递推最小二乘 |
| `core/src/sched/mod.rs` | 1050 | `HOLD_GUARD_NS`、`PROGRAM_ALLOWANCE`、`StepperState::as_run`、`program` |
| `core/src/sched/tests.rs` | | `deadlines_order_the_batch`、`deadline_propagates_upstream` 等 |

## 3 截止时间：`deadline.rs`

### 3.1 周期

```rust
// core/src/sched/deadline.rs
    /// Seconds a step of `stepper` takes, for the deadlines that inherit through it: its promised period, or
    /// what the cost model predicts for a step with every live session in it, as a live conversation's steps are.
    pub(super) fn period(&self, stepper: StepperId) -> f64 {
        let s = &self.steppers[stepper];
        s.spec
            .period
            .or_else(|| {
                let rows = self.sessions.len().max(1) as u64;
                s.predict(Resource { rows, tokens: rows, ..Default::default() })
            })
            .unwrap_or(0.0)
    }
```

承诺的 `period` 优先；没有时，假设这一步里每个活着的会话都有一行、每行一个 token，问代价模型；代价模型还不会预测时，是 0。用「所有会话各一行」而不是「这个 batch 实际有几行」，是为了打破循环：截止时间决定 batch 里有谁，batch 里有谁又决定一步多久；固定用满载的估计，截止时间就不依赖于还没装好的 batch。

### 3.2 双向继承

```rust
// core/src/sched/deadline.rs
    pub(super) fn deadline(&self, session: &Session, n: usize, pos: u64) -> Option<u64> {
        earliest(
            self.due(session, n, pos, Way::Down),
            self.due(session, n, pos, Way::Up),
        )
    }

    fn due(&self, session: &Session, n: usize, pos: u64, way: Way) -> Option<u64> {
        let mut d = deadline_of(&session.streams[session.pipeline.nodes[n].outputs[0]], pos);
        match way {
            Way::Down => {
                for m in session.pipeline.downstream(n) {
                    let period = (self.period(session.steppers[m]) * 1e9) as u64;
                    let out = self.out_of(session, m, pos);
                    let dm = self.due(session, m, out, way).map(|dm| dm.saturating_sub(period));
                    d = earliest(d, dm);
                }
            }
            Way::Up => {
                for &s in &session.pipeline.nodes[n].inputs {
                    let q = self.in_of(session, n, pos);
                    let mut ds = deadline_of(&session.streams[s], q);
                    if let Some(w) = session.pipeline.writer(s) {
                        ds = earliest(ds, self.due(session, w, q, way));
                    }
                    d = earliest(d, ds);
                }
            }
        }
        d
    }
```

两个方向都从节点自己的主输出流开始：这条流有时钟，`deadline_of` 就给出 `time(pos) - lead`，没有就是 `None`。

- **往下游**（`Down`）：对每个读者 m，`out_of` 算出位置 pos 会进入 m 的哪个输出位置，递归求 m 产出它的截止时间，再减去 m 的周期。
- **往上游**（`Up`）：对节点读的每条输入流，`in_of` 算出产出 pos 的那一步要读的输入位置 q。输入流有时钟（麦克风），它就有截止时间；输入流有写者，再递归往上找。

`earliest` 把 `None` 当作无穷远，所以没有时钟的分支不会影响结果。每个方向只沿一个方向走，递归在流水线的端点处停下，不会绕回来。

`out_of` 和 `in_of` 是前进方式知道、调度器其余部分不知道的东西：窗口读者把位置映射到包含它的那一步，一个位置一步的自回归读者（talker）一一对应，减去它 prompt 里占位符的偏移。举两个例子。Qwen3-Omni 的 talker 一个位置一个 token，提示词里有 w 个占位符（`warmup`），prompt 那一步读完前 w 个 thinker 位置、交出第 0 帧编码，之后每读一个位置交出一帧：thinker 的位置 pos 进入 talker 的输出位置 `pos − (w − 1)`，前 w 个都进第 0 帧。code2wav 是窗口，按它到目前为止的比例换算（`window_out`）：读过 c 帧编码、写了 h 个音频位置，就当作每 `stride` 帧编码写 `h / ⌈c / stride⌉` 个位置，编码帧 pos 进入音频位置 `⌊pos / stride⌋ × h / ⌈c / stride⌉`。第一步之前 h 为 0，每一帧编码都映射到音频的第 0 个位置：第一段声音出来之前，talker 的每一帧都和第一段声音一样急。

### 3.3 还要再跑几批

```rust
// core/src/sched/deadline.rs
    pub(super) fn after_batch(&self, session: &Session, n: usize) -> u64 {
        let spec = &self.steppers[session.steppers[n]].spec;
        let more = match (&session.nodes[n], spec.advance) {
            (NodeState::Denoise(Denoise { denoise_step, .. }), Advance::Denoise { num_inference_steps }) => {
                num_inference_steps.saturating_sub(denoise_step + 1) as u64
            }
            (NodeState::Autoregressive(Autoregressive { tokens, num_computed_tokens, .. }), _) => {
                (tokens.len().saturating_sub(*num_computed_tokens) as u64)
                    .div_ceil(spec.max_num_batched_tokens.max(1) as u64)
                    .saturating_sub(1)
            }
            _ => 0,
        };
        more * (self.period(session.steppers[n]) * 1e9) as u64
    }
```

去噪节点：总步数减去已走的步数再减一（这一步本身）。自回归节点：还没算的 token 能切成几段，减一。乘上周期，就是下一批要比产出的截止时间提前多少。一个 decode 中的自回归节点没算的 token 只有一个，`more` 是 0。

### 3.4 测试：一个窗口的截止时间传给它的写者

`sched/tests.rs` 里的 `deadline_propagates_upstream` 手工搭了一个两节点的会话：一个自回归节点写一条 `buffer=4` 的流，一个 `stride=2` 的窗口读它，窗口的输出流有一个 `start=0, rate=1` 的时钟（第 p 个位置在第 p 秒），窗口的周期是 10 毫秒，已经读过 2 个位置：

```rust
// core/src/sched/tests.rs（节选）
    // Token 2 goes to the window's step 1, whose output starts at position 2 -> 2 s.
    assert_eq!(s.deadline(&session, 0, 2), Some(2_000_000_000 - 10_000_000));
    assert_eq!(s.deadline(&session, 0, 3), Some(2_000_000_000 - 10_000_000));
    assert_eq!(s.deadline(&session, 0, 4), Some(4_000_000_000 - 10_000_000));
```

自回归节点的第 2、3 个 token 进入窗口的第 1 步，那一步产出位置 2，在第 2 秒播放；减去窗口的 10 毫秒，就是 1.99 秒。第 4 个 token 进入窗口的第 2 步，产出位置 4，3.99 秒。窗口把两个 token 打包成一步，所以它们共享一个截止时间。

## 4 一轮：`tick.rs`

### 4.1 排序

```rust
// core/src/sched/tick.rs
    fn candidates(&self, stepper: StepperId, spec: &Manifest) -> Vec<(u64, u64, SessionId, usize)> {
        let mut cands = Vec::new();
        for &id in &self.order {
            let session = &self.sessions[&id];
            if session.failed { continue; }
            for (n, node) in session.pipeline.nodes.iter().enumerate() {
                if session.steppers[n] != stepper || !self.runnable(session, n) { continue; }
                let pos = session.streams[node.outputs[0]].head();
                let d = self
                    .deadline(session, n, pos)
                    .map(|d| d.saturating_sub(self.after_batch(session, n)))
                    .unwrap_or(u64::MAX);
                cands.push((d, session.arrival, id, n));
            }
        }
        cands.sort_unstable();
        // On a stepper that runs chunks of prompts apart, a conversation under way goes before a prompt,
        // whatever their deadlines: a session whose prompt is unread is late of its own making, and the
        // batch is of the kind of its first step.
        if spec.chunks.is_some() {
            cands.sort_by_key(|&(_, _, id, n)| self.sessions[&id].nodes[n].in_prompt());
        }
        cands
    }
```

排序键是一个四元组：`(下一批的截止时间, 进门的时刻, 会话, 节点)`。没有截止时间的是 `u64::MAX`，自然排在最后；截止时间相同的按进门先后。`sort_unstable` 对元组按字典序排，一行就是 EDF。

最后的特殊情况针对把 prompt 的 chunk 和单个位置分开跑的 stepper（PersonaPlex 的 moshi）：正在通话的会话一律排在还在读 prompt 的会话前面。`sort_by_key` 是稳定排序，所以两组内部仍然按截止时间。理由写在注释里：一个 prompt 还没读完的会话，它的迟到是它自己造成的；而一个 batch 的种类由它的第一步决定，让通话排在前面，batch 就是一个通话的 batch。

### 4.2 不让准时的 batch 迟到

```rust
// core/src/sched/tick.rs
    fn left_out(&self, stepper: StepperId, total: Resource, res: Resource, due: u64, now_ns: u64) -> bool {
        let cost = &self.steppers[stepper];
        let (Some(t), Some(before)) = (cost.predict(total + res), cost.predict(total)) else {
            return false;
        };
        let slack = due.saturating_sub(now_ns) as f64 / 1e9;
        let late = t - slack;
        let wait = before + cost.predict(res).unwrap_or(0.0) - t;
        cost.spec.budget.is_some_and(|b| t > b)
            || (due != u64::MAX && late > 0.0 && before <= slack && wait <= late)
    }
```

几个量：`t` 是装进这一步后 batch 的预测时长，`before` 是不装的，`slack` 是离最早截止时间还有多久。`late = t - slack` 是装进来以后 batch 会迟到多少。`wait` 是不装进来、让它单独跑一个 batch 要多花的时间：两个 batch 的时长之和减去一个合并的 batch。

留下这一步的条件，逐项对应上一章的那句话：

- `late > 0.0`：装进来会迟到；
- `before <= slack`：不装的话本来准时；
- `wait <= late`：让它等的代价不超过 batch 迟到的程度。

`wait` 衡量的是固定开销。如果一步的代价全是按行算的，`wait` 是 0，只要会迟到就拆开；如果一步的代价几乎全是固定的（5 行和 128 行一样快），`wait` 接近一整个 batch，几乎不会拆开。代价模型没法预测时，什么都不留下。

### 4.3 什么时候开始

```rust
// core/src/sched/tick.rs
    fn starts_by(&self, stepper: StepperId, total: Resource, earliest: u64) -> Option<u64> {
        let cost = &self.steppers[stepper];
        let predicted = cost.predict(total).or(cost.spec.period)?;
        Some(earliest.saturating_sub((predicted * 1e9) as u64 + HOLD_GUARD_NS))
    }
```

```rust
// core/src/sched/mod.rs
/// What a held batch leaves itself over its prediction: the cost model's error, and the engine's.
const HOLD_GUARD_NS: u64 = 8_000_000;
```

最晚开始时刻 = 最早的截止时间 - 预测时长 - 8 毫秒。代价模型没有预测时用承诺的周期；两者都没有，返回 `None`，不攒。

### 4.4 `pack`

```rust
// core/src/sched/tick.rs（节选）
    fn pack(&mut self, stepper: StepperId, now_ns: u64) -> Option<Batch> {
        if self.steppers[stepper].busy {
            return None;
        }
        let spec = self.steppers[stepper].spec.clone();
        let cands = self.candidates(stepper, &spec);
        if cands.is_empty() {
            return None;
        }
        let all_dated = cands.iter().all(|&(deadline, ..)| deadline != u64::MAX);

        let mut steps: Vec<Step> = Vec::new();
        let mut total = Resource::default();
        let mut used_tokens: u32 = 0;
        let mut earliest: u64 = u64::MAX;
        for (deadline, _, id, n) in cands {
            if steps.len() as u32 >= spec.max_batch_size { break; }
            let room = spec.max_num_batched_tokens - used_tokens;
            if room == 0 { break; }
            let Some(step) = self.step_for(id, n, &spec, room) else { continue; };
            // ……chunk 和单个位置分开的 stepper：不混装；chunk 只装进能在 ahead 之前跑完的程序
            let (kind, res) = step;
            let due = earliest.min(deadline);
            if !steps.is_empty() && !chunk && self.left_out(stepper, total, res, due, now_ns) {
                self.unmake_step(id, n, &kind);
                break;
            }
            total += res;
            used_tokens += res.tokens as u32;
            earliest = due;
            steps.push(Step { session: id, node: n, kind });
        }
        if steps.is_empty() {
            return None;
        }
        // Sooner than the clock is worth nothing.  ……
        if all_dated && self.world_coming(stepper) {
            if let Some(go) = self.starts_by(stepper, total, earliest).filter(|&go| go > now_ns) {
                for step in &steps {
                    self.unmake_step(step.session, step.node, &step.kind);
                }
                self.held = Some(self.held.map_or(go, |h| h.min(go)));
                return None;
            }
        }
        let batch = Batch { id: self.next_batch, stepper, steps, resource: total };
        self.next_batch += 1;
        self.steppers[stepper].busy = true;
        self.batches.insert(batch.id, batch.clone());
        Some(batch)
    }
```

主循环按候选的顺序做三件事：检查两个上限；`step_for` 做出这一步并要页（要不到时抢占，见第 5 章），`room` 告诉它最多能放多少个 token，一个长 prompt 就这样被切成 chunk；`left_out` 决定要不要留下它，它只在第一步之后起作用：一个 batch 至少有一步。

循环结束后是攒批。注意这里的顺序：先把步**做出来**，再决定要不要攒。因为预测要用做出来的步的真实资源（一个 prompt chunk 的 token 数，而不是 1），所以先做，决定攒的话再 `unmake_step` 把页还回去。`held` 记下最早该醒来的时刻，引擎通过 `wake_ns()` 读到它，睡到那时。

`busy` 在这里置位，在 `complete` 里清掉。一个 stepper 同一时刻只有一个 batch 在跑，这让 `left_out` 和攒批的预测有意义：它们预测的是「这个 batch 一发出去就开始跑」。

### 4.5 什么叫「外界还会来」

```rust
// core/src/sched/tick.rs
    fn coming(&self, session: &Session, n: usize, stepper: StepperId) -> bool {
        !session.failed
            && session.steppers[n] == stepper
            && !session.nodes[n].done()
            && !self.runnable(session, n)
            && fed_by_world(session, n)
            && dated_by_world(session, n)
    }

    fn world_coming(&self, stepper: StepperId) -> bool {
        self.order.iter().any(|id| {
            let session = &self.sessions[id];
            (0..session.nodes.len()).any(|n| self.coming(session, n, stepper))
        })
    }
```

一个节点「将从外界来一步」，要满足：属于这个 stepper，没结束，现在不能跑，而且它的上游有一条客户端给的、还开着、带时钟的流（`fed_by_world` 和 `dated_by_world` 沿着流水线往上找）。一个纯文字的回答永远不满足这个条件，所以它的 batch 永远不攒；只有电话这样的会话才会让 batch 等。

## 5 代价：`cost.rs`

### 5.1 特征

```rust
// core/src/cost.rs
fn features(r: Resource) -> [f64; DIM] {
    // Scaled so typical values are O(1); keeps the covariance well conditioned.  But not rows: ……
    [
        1.0,
        r.rows as f64,
        r.tokens as f64 / 1e2,
        r.tokens_ctx as f64 / 1e5,
        r.state_bytes as f64 / 1e8,
    ]
}
```

五个特征：常数、行数、token 数、token 乘上下文、状态字节。除了行数，都缩放到 1 左右，让矩阵的条件数好一些。

### 5.2 方向遗忘

```rust
// core/src/cost.rs
    /// Record that a step with this total resource took `time` seconds.
    pub fn update(&mut self, r: Resource, time: f64) {
        let x = features(r);
        let err = time - self.predict_raw(&x);
        // seen = seen - (1 - forget) s s' / (x' s) + x x', with s = seen x
        let s: [f64; DIM] = self.seen.map(|row| dot(&row, &x));
        let fade = (1.0 - self.forget) / dot(&x, &s);
        for (i, row) in self.seen.iter_mut().enumerate() {
            for (j, seen) in row.iter_mut().enumerate() {
                *seen += x[i] * x[j] - fade * s[i] * s[j];
            }
        }
        // w += seen⁻¹ x err
        for (w, k) in self.w.iter_mut().zip(solve(&self.seen, &x)) {
            *w += k * err;
        }
        self.n += 1;
    }

    /// Predicted seconds for a step, once there is enough data to trust.
    pub fn predict(&self, r: Resource) -> Option<f64> {
        if self.n < 2 * DIM as u64 {
            return None;
        }
        Some(self.predict_raw(&features(r)).max(0.0))
    }
```

`seen` 是信息矩阵，也就是协方差的逆，记着样本在每个方向上说了多少。每来一个样本 `x`：

1. **遗忘**：减去 `(1 - forget) · s sᵀ / (xᵀ s)`，其中 `s = seen · x`。这一项只在 `x` 所在的方向上削弱已有的信息，和 `x` 正交的方向不动。
2. **加入**：加上 `x xᵀ`。
3. **更新权重**：沿 `seen⁻¹ x` 的方向，按预测误差 `err` 修正。`solve` 用 Cholesky 分解解这个 5×5 的线性方程。

`forget` 是 0.995（`CostModel::new(0.995)`，在 `sched/mod.rs` 里注册 stepper 时设定）。`predict` 在样本少于 10 个时返回 `None`，此后返回非负的预测。

教科书上的遗忘是 `seen = forget · seen + x xᵀ`，所有方向一起衰减。注释说明了为什么不用它：一个服务器跑了十分钟同样的 batch，其他方向的信息衰减到几乎为零，信息矩阵的逆（协方差）就无限增长，权重变成舍入误差。

### 5.3 台阶

```rust
// core/src/sched/mod.rs
    fn as_run(&self, r: Resource) -> Resource {
        let holds = |rows: &&u32| r.tokens == r.rows && **rows as u64 >= r.rows;
        match self.spec.position_rows.iter().find(holds) {
            Some(&rows) => Resource { rows: rows as u64, tokens: rows as u64, ..r },
            None => r,
        }
    }

    fn predict(&self, r: Resource) -> Option<f64> {
        self.cost.predict(self.as_run(r))
    }
```

一个 batch 如果全是单个位置（`tokens == rows`），而且 stepper 声明了 `position_rows`，就把它当作「能装下它的最小程序」来记和预测：65 行在 `[..., 64, 96, ...]` 里记作 96 行。`complete` 里 `ran.cost.update(ran.as_run(l.resource), elapsed_s)` 用的也是它。学和问用同一个映射，台阶就从拟合里消失了。

## 6 跑一跑：截止时间优先和攒批

[`code/edf_and_hold.py`](../code/edf_and_hold.py) 在真实的调度器上做两个小实验，CPU 即可：

```bash
python docs/zero-to-cesium/code/edf_and_hold.py
```

```text
== 截止时间优先 ==
会话 1 先来，没有时钟；会话 2 后来，有时钟
  count 跑会话 [2]
  count 跑会话 [2]
  count 跑会话 [1]
  count 跑会话 [1]

== 攒批 ==
   0.00 s  会话 1 的一帧到了
   1.01 s  一秒过去了，frame 还没跑：会话 1 的那一步被攒着
   1.01 s  会话 2 的一帧到了
   1.01 s  frame 跑会话 [1, 2]
```

**第一个实验**：`count` 的 batch 只装得下一行。会话 1 先进门，没有时钟；会话 2 后进门，`count.text` 上有一个一秒后到期的时钟。调度器先跑会话 2 的两步（prompt 和第一个 decode），再跑会话 1。进门顺序只在截止时间相同的时候才起作用，没有时钟的会话排在最后。这和 cesium 自己的测试 `deadlines_order_the_batch` 是同一件事。

**第二个实验**：两通「电话」，每通一条 `mic` 输入流，输入流和输出流上都挂着一个一小时后才到期的时钟。`frame` 是一个窗口，承诺一步 1 毫秒（`period=0.001`），所以代价模型还没有样本时，攒批也能算出最晚开始时刻。会话 1 的一帧到了：它的那一步所有候选都有截止时间，会话 2 的那一步还要从外界来，最晚开始时刻在一小时以后，于是这一步被攒着。一秒后会话 2 的一帧到了，引擎被唤醒，两步装进同一个 batch 一起跑。

第二个实验正是 `tests/engine/test_engine.py` 里的 `test_input_that_comes_while_a_batch_is_held_is_ticked_for_at_once`。它的文档字符串记着一个曾经的 bug：输入在 batch 被攒着时到来，引擎没有立刻醒来，而是睡完了整个攒批的时间。现在 `Engine.step` 被唤醒后立刻再调度一轮。

## 7 mini-cesium：同样的逻辑，更少的行

mini-cesium 的截止时间、排序和攒批（[`code/mini_cesium.py`](../code/mini_cesium.py) 的第 5 节）：

```python
# docs/zero-to-cesium/code/mini_cesium.py（节选）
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
        ...
```

和真实代码的差别：

| | 真实的 cesium | mini-cesium |
|---|---|---|
| 继承的方向 | 双向（`Down` 和 `Up`） | 双向（`_down` 和 `_up`），`_up` 假定输入输出一一对应 |
| 周期 | 承诺的 `period`，或代价模型对满载一步的预测 | 只用 manifest 的 `period`（每个假模型都承诺了一个） |
| `after_batch` | 去噪的剩余步数、prompt 的剩余 chunk | 没有（mini-cesium 没有去噪，prompt 一步算完） |
| 排序 | EDF；chunk 程序的 stepper 另有一层 | `policy="edf"` 或 `"fcfs"`，方便对照 |
| `left_out` | 有 | 没有：取前 `max_batch_size` 个候选 |
| 攒批 | 先做步再判断，`world_coming`、`ahead` | 先判断再做步，`_coming` |
| 代价模型 | 5 个特征，方向遗忘的 RLS，10 个样本后预测 | 3 个特征（1、行、token），普通最小二乘，6 个样本后预测 |

`policy="fcfs"` 是 mini-cesium 为了做对照实验加的：同样的引擎、同样的模型，只换排序，就能量出 EDF 带来的差别。概念篇里那几张表的数字就是这样得来的。

## 8 对照：vLLM 的 `schedule()`

vLLM V1 的 `Scheduler.schedule()`（`vllm/v1/core/sched/scheduler.py`）是一个单模型的 token 预算调度器：

1. `token_budget = max_num_scheduled_tokens`。
2. 先遍历正在运行的请求，给每个请求分配 `num_tokens - num_computed_tokens` 个 token（不超过预算）；KV 块不够时，抢占优先级最低或最后加入的请求（`self.running[-1]`）。
3. 再遍历等待的请求，按 FCFS 或优先级，查前缀缓存，分配块，加入运行队列。

对照 cesium 的 `pack`：

| | vLLM `schedule()` | cesium `pack()` |
|---|---|---|
| 一次调度的范围 | 一个模型的所有请求 | 一个 stepper 的所有节点，跨会话、跨流水线 |
| 顺序 | 运行中的先于等待的；等待的按 FCFS 或优先级 | 按截止时间；chunk 程序的 stepper 通话先于 prompt |
| 预算 | token 预算、最大序列数 | token、行数、秒数，以及截止时间（`left_out`） |
| 显存不够 | 抢占 `running[-1]`，重算 | 抢占最后进门的会话，重算（第 5 章） |
| 何时发 | 每个引擎步都发 | 有时钟、外界还会来时，等到最晚开始时刻 |
| 代价 | 不预测 | 每个 batch 都预测，每个 batch 都学 |

两者在 prefill 和 decode 的统一、抢占的选择上是一致的，cesium 有意保留了 vLLM V1 的这些做法。不同在于 cesium 多了两样输入：时钟和代价。

## 9 总结与测试题

### 9.1 课程总结

`period` 优先用承诺的周期，否则用代价模型对「所有会话各一行」的预测，以打破截止时间和 batch 内容之间的循环。`deadline` 同时向下游和上游递归，各自从节点主输出流的时钟开始，往下游每层减去读者的周期，往上游查输入位置的时钟，取最早的；`after_batch` 让还要跑好几批的节点提前。`candidates` 用 `(截止时间, 进门时刻, 会话, 节点)` 的字典序实现 EDF，没有时钟的排最后。`pack` 依次装入候选，受行数和 token 数限制，`left_out` 在「本来准时、装入会迟到、等待更划算」时留下一步；循环之后，所有候选都有时钟且外界还会来时，batch 等到 `starts_by` 给出的最晚开始时刻。`CostModel` 用五个特征和方向遗忘的递推最小二乘拟合代价，`as_run` 把单个位置的 batch 映射到它实际跑的程序大小。在真实的调度器上，有时钟的后来者先于没有时钟的先来者，被攒着的一步等到另一通电话的帧到来后一起跑。

### 9.2 测试题

1. `period` 为什么用「所有活着的会话各一行」去问代价模型，而不是用这个节点所在 batch 的实际行数？
2. 在 `deadline_propagates_upstream` 里，如果窗口的 `stride` 改成 4，自回归节点第 2 个 token 的截止时间是多少？
3. `candidates` 用的是 `sort_unstable`，chunk 程序的那一层用的是 `sort_by_key`。为什么第二个必须是稳定排序？
4. 在 `left_out` 里，假设 `before = 20 ms`，`t = 32 ms`，单独跑这一步要 15 ms，`slack = 25 ms`。这一步会被留下吗？
5. `pack` 为什么要先把步做出来、再决定要不要攒，而不是先判断再做？
6. `edf_and_hold.py` 的第二个实验里，如果把 `frame` 的 `period` 去掉，会发生什么？为什么？
7. 方向遗忘和普通的指数遗忘，在「服务器连续一小时只跑 64 行的 batch」这种情况下，对 1 行的 batch 的预测有什么不同？

## 参考资料

- [cesium `core/src/sched/deadline.rs`、`tick.rs`](https://github.com/justkyriecai/cesium/tree/main/core/src/sched)
- [cesium `core/src/cost.rs`](https://github.com/justkyriecai/cesium/blob/main/core/src/cost.rs)
- [vLLM `vllm/v1/core/sched/scheduler.py`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py)
- [Recursive least squares filter（维基百科）](https://en.wikipedia.org/wiki/Recursive_least_squares_filter)
- Directional Forgetting Algorithm Based on the Decomposition of the Information Matrix（Cao & Schwartz, Automatica, 2000）
