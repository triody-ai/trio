# Chapter 4 Clocks and Scheduling (Code Walkthrough)

This chapter reads the core of the scheduler: how deadlines are worked out (`deadline.rs`), how one round orders, packs and holds (`tick.rs`), and how cost is learned (`cost.rs`). The three files come to under 1,000 lines together, and they are where cesium differs from the engines before it.

After reading them we run two small experiments on the real scheduler: one on earliest deadline first, one on holding a batch. Last, we look at how mini-cesium writes the same logic in a few dozen lines.

## 1 Learning objectives

After this chapter you will be able to:

1. Read the four functions `period`, `deadline`, `due` and `after_batch`, and work out a node's deadline by hand.
2. Read the sort key of `candidates`, and the extra ordering of a stepper that runs chunks apart from single positions.
3. Read `pack`: the three limits, `left_out`, the two conditions for holding and `starts_by`.
4. Read the directional forgetting of `CostModel::update`, and how `as_run` removes staircases.
5. Watch earliest deadline first and holding on the real scheduler, and find their counterparts in mini-cesium.

## 2 Where the code is

| File | Lines | What is in it |
|---|---:|---|
| `core/src/sched/deadline.rs` | 84 | The period, deadlines inherited both ways, `after_batch` |
| `core/src/sched/tick.rs` | 393 | `schedule`, `candidates`, `left_out`, `starts_by`, `pack`, `ahead` |
| `core/src/sched/node.rs` | 370 | `NodeState`: what a node of each way to advance answers (`batches_after`, `out_of`, `in_of`, ...) |
| `core/src/cost.rs` | 356 | `Resource`, the features, recursive least squares with directional forgetting |
| `core/src/sched/mod.rs` | 1027 | `HOLD_GUARD_NS`, `PROGRAM_ALLOWANCE`, `StepperState::as_run`, `program` |
| `core/src/sched/tests.rs` | 1573 | `deadlines_order_the_batch`, `deadline_propagates_upstream` and others |

`deadline.rs` and `tick.rs` never look at how a node advances. They hold a `NodeState` and ask it; `node.rs` is the one file that knows which way a node advances, and passes each question to `autoregressive.rs`, `window.rs` or `denoise.rs`.

## 3 Deadlines: `deadline.rs`

### 3.1 The period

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
                s.predict(Resource {
                    rows,
                    tokens: rows,
                    ..Default::default()
                })
            })
            .unwrap_or(0.0)
    }
```

A promised `period` comes first. Without one, the cost model is asked about a step with one row for every live session and one token a row; while the cost model cannot predict yet, the period is 0. "One row for every session", rather than "the rows this batch actually has", breaks a loop: deadlines decide who is in the batch, and who is in the batch decides how long a step takes. With the full-load estimate fixed, deadlines do not depend on a batch that has not been packed yet.

### 3.2 Inheriting both ways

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
                    let dm = self
                        .due(session, m, out, way)
                        .map(|dm| dm.saturating_sub(period));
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

Both directions start at the node's own main output stream: if that stream has a clock, `deadline_of` gives `time(pos) - lead`; if not, `None`.

- **Downstream** (`Down`): for every reader m, `out_of` works out which of m's output positions pos goes into, the deadline for m to make it is found recursively, and m's period is taken off.
- **Upstream** (`Up`): for every input stream of the node, `in_of` works out the input position q that the step making pos reads. If the input stream has a clock (a microphone), q has a deadline of its own; if the stream has a writer, the walk carries on up from it.

`earliest` treats `None` as infinitely far away, so a branch with no clock does not change the result. Each walk goes in one direction only, so the recursion stops at the ends of the pipeline and never loops back.

`out_of` and `in_of` are what a way to advance knows and the rest of the scheduler does not. `deadline.rs` hands both to the node (`session.nodes[m].out_of(spec, main, pos)`), and `NodeState` in `node.rs` passes them on to the node's way:

- **A window** (`window.rs`) converts by the ratio it has kept so far. Having read c frames of codes and written h positions of audio, it counts `h / ⌈c / stride⌉` positions for every `stride` frames, and frame pos goes into audio position `⌊pos / stride⌋ × h / ⌈c / stride⌉`. Before the first step h is 0, so every frame maps to audio position 0: until the first chunk of audio is out, every talker frame is as urgent as that first chunk.
- **An autoregressive node that takes one position a step** (`per_element == 1`, `autoregressive.rs`), such as Qwen3-Omni's talker, has w placeholders in its prompt (`warmup`). The prompt step reads the first w thinker positions and gives frame 0 of codes, and every position read after that gives one frame. So thinker position pos goes into talker output position `pos − (w − 1)`, and the first w all go into frame 0.
- **An autoregressive node that takes a whole element and says its piece** (`per_element != 1`), such as MiniCPM-o's backbone, puts an element into the output it makes next: `main.head()`.
- **A denoiser** makes one output, position 0.

### 3.3 Batches still to run

```rust
// core/src/sched/deadline.rs
    pub(super) fn after_batch(&self, session: &Session, n: usize) -> u64 {
        let spec = &self.steppers[session.steppers[n]].spec;
        session.nodes[n].batches_after(spec) * (self.period(session.steppers[n]) * 1e9) as u64
    }
```

`after_batch` multiplies the batches the node still runs after this one by the period. How many batches that is, the node says for itself:

```rust
// core/src/sched/autoregressive.rs
    pub(super) fn batches_after(&self, spec: &Manifest) -> u64 {
        (self.tokens.len().saturating_sub(self.num_computed_tokens) as u64)
            .div_ceil(spec.max_num_batched_tokens.max(1) as u64)
            .saturating_sub(1)
    }
```

```rust
// core/src/sched/denoise.rs
    pub(super) fn batches_after(&self, spec: &Manifest) -> u64 {
        match spec.advance {
            Advance::Denoise {
                num_inference_steps,
            } => num_inference_steps.saturating_sub(self.denoise_step + 1) as u64,
            _ => 0,
        }
    }
```

A denoising node: the total steps less the steps taken less one (this step itself). An autoregressive node: the number of chunks its uncomputed tokens can be cut into, less one. A window: 0. Times the period, that is how much earlier than the output's deadline the next batch is due. An autoregressive node in decode has one uncomputed token, so its count is 0.

### 3.4 A test: a window's deadline passed to its writer

`deadline_propagates_upstream` in `sched/tests.rs` builds a two-node session by hand: an autoregressive node writes a stream with `buffer=4`, a window with `stride=2` reads it, and the window's output stream has a clock with `start=0, rate=1` (position p is due at second p). The window's period is 10 milliseconds, and it has read 2 positions:

```rust
// core/src/sched/tests.rs (excerpt)
    // Token 2 goes to the window's step 1, whose output starts at position 2 -> 2 s.
    assert_eq!(s.deadline(&session, 0, 2), Some(2_000_000_000 - 10_000_000));
    assert_eq!(s.deadline(&session, 0, 3), Some(2_000_000_000 - 10_000_000));
    assert_eq!(s.deadline(&session, 0, 4), Some(4_000_000_000 - 10_000_000));
```

Tokens 2 and 3 of the autoregressive node go into the window's step 1, which makes position 2, played at second 2; less the window's 10 milliseconds, the deadline is 1.99 seconds. Token 4 goes into the window's step 2, which makes position 4: 3.99 seconds. The window packs two tokens into one step, so they share a deadline.

## 4 One round: `tick.rs`

### 4.1 Ordering

```rust
// core/src/sched/tick.rs
    fn candidates(&self, stepper: StepperId, spec: &Manifest) -> Vec<(u64, u64, SessionId, usize)> {
        let mut cands = Vec::new();
        for &id in &self.order {
            let session = &self.sessions[&id];
            if session.failed {
                continue;
            }
            for (n, node) in session.pipeline.nodes.iter().enumerate() {
                if session.steppers[n] != stepper || !self.runnable(session, n) {
                    continue;
                }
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

The sort key is a four-tuple: `(deadline of the next batch, arrival, session, node)`. A candidate with no deadline gets `u64::MAX` and so goes last; candidates with the same deadline go by arrival. `sort_unstable` sorts tuples lexicographically, so one line is EDF.

The extra ordering at the end is for steppers that run prompt chunks apart from single positions (PersonaPlex's moshi): a session in a call always goes before a session still reading its prompt. `sort_by_key` is a stable sort, so inside each group the order is still by deadline. The comment gives the reason: a session whose prompt is still unread is late of its own making, and a batch is of the kind of its first step, so with calls first the batch is a batch of calls.

### 4.2 Not making an on-time batch late

```rust
// core/src/sched/tick.rs
    fn left_out(
        &self,
        stepper: StepperId,
        total: Resource,
        res: Resource,
        due: u64,
        now_ns: u64,
    ) -> bool {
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

The quantities: `t` is the predicted time of the batch with this step in it, `before` the time without it, and `slack` how long is left until the earliest deadline. `late = t - slack` is how late the batch would be with the step. `wait` is the extra time spent if the step is left out and runs in a batch of its own: the two batches' times added, less the time of one batch with both.

The conditions for leaving the step out match the sentence in the concepts chapter one to one:

- `late > 0.0`: with the step, the batch is late;
- `before <= slack`: without it, the batch is on time;
- `wait <= late`: waiting costs the step no more than the batch would be late.

`wait` measures the fixed cost. If a step's cost is all per row, `wait` is 0, and the batch is split whenever it would be late. If a step's cost is almost all fixed (5 rows as fast as 128), `wait` is close to a whole batch, and the batch is hardly ever split. A batch whose predicted time is past the stepper's `budget` is split whatever its deadlines. While the cost model cannot predict, nothing is left out.

### 4.3 When to start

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

Latest start = earliest deadline − predicted time − 8 milliseconds. With no prediction from the cost model, the promised period is used; with neither, it returns `None`, and the batch is not held.

### 4.4 `pack`

```rust
// core/src/sched/tick.rs (excerpt)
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
        let ahead = self.ahead(stepper, now_ns);
        for (deadline, _, id, n) in cands {
            if !self.sessions.contains_key(&id) {
                continue; // failed earlier in this loop
            }
            if steps.len() as u32 >= spec.max_batch_size {
                break;
            }
            let room = spec.max_num_batched_tokens - used_tokens;
            if room == 0 {
                break;
            }
            let Some(step) = self.step_for(id, n, &spec, room) else {
                continue;
            };
            // ...a stepper that runs chunks apart from single positions: the two kinds never share a batch,
            // and a chunk goes only in a program that will be over by `ahead`
            let (kind, res) = step;
            let due = earliest.min(deadline);
            if !steps.is_empty() && !chunk && self.left_out(stepper, total, res, due, now_ns) {
                self.unmake_step(id, n, &kind);
                break;
            }
            total += res;
            used_tokens += res.tokens as u32;
            earliest = due;
            steps.push(Step {
                session: id,
                node: n,
                life: self.sessions[&id].lives[n],
                kind,
            });
        }
        if steps.is_empty() {
            return None;
        }
        // Sooner than the clock is worth nothing.  ...
        if all_dated && self.world_coming(stepper) {
            if let Some(go) = self
                .starts_by(stepper, total, earliest)
                .filter(|&go| go > now_ns)
            {
                for step in &steps {
                    self.unmake_step(step.session, step.node, &step.kind);
                }
                self.held = Some(self.held.map_or(go, |h| h.min(go)));
                return None;
            }
        }
        let batch = Batch {
            id: self.next_batch,
            stepper,
            steps,
            resource: total,
        };
        self.next_batch += 1;
        self.steppers[stepper].busy = true;
        self.batches.insert(batch.id, batch.clone());
        Some(batch)
    }
```

The main loop takes the candidates in order and does three things. It checks the two limits. `step_for` makes the step and takes its pages (preempting when there are none, see Chapter 5); `room` tells it how many tokens it may take at most, and this is how a long prompt is cut into chunks. `left_out` decides whether the step stays out; it applies only after the first step, since a batch always has at least one. The candidate is skipped if its session was failed earlier in the same loop (`step_for` fails the newest session that cannot be preempted when memory runs out). Each `Step` records the node's `life`, so that a result coming back for a node that was rolled back or stopped in the meantime is dropped.

After the loop comes holding. Note the order: the steps are **made** first, and only then is holding decided. The prediction needs the real resources of the steps as made (a prompt chunk's tokens, not 1), so they are made first and, if the batch is held, `unmake_step` gives their pages back. `held` records the earliest moment to wake; the engine reads it through `wake_ns()` and sleeps until then.

`busy` is set here and cleared in `complete`. A stepper has one batch running at a time, which is what makes the predictions of `left_out` and holding meaningful: they predict a batch that starts running the moment it is sent.

### 4.5 What "still to come from the world" means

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

    /// Whether a batch of `stepper` has steps still to come from the world, which it may wait for.
    fn world_coming(&self, stepper: StepperId) -> bool {
        self.order.iter().any(|id| {
            let session = &self.sessions[id];
            (0..session.nodes.len()).any(|n| self.coming(session, n, stepper))
        })
    }
```

A node has a step still to come from the world when it belongs to this stepper, is not done, cannot run now, and has upstream of it a stream the client gives, still open and with a clock (`fed_by_world` and `dated_by_world` walk up the pipeline to find it). A text-only answer never meets this, so its batches are never held; only sessions like calls make a batch wait.

## 5 Cost: `cost.rs`

### 5.1 The features

```rust
// core/src/cost.rs
fn features(r: Resource) -> [f64; DIM] {
    // Scaled so typical values are O(1); keeps the covariance well conditioned.  But not rows: ...
    [
        1.0,
        r.rows as f64,
        r.tokens as f64 / 1e2,
        r.tokens_ctx as f64 / 1e5,
        r.state_bytes as f64 / 1e8,
    ]
}
```

Five features: a constant, rows, tokens, tokens times context, and state bytes. All but rows are scaled to around 1, which keeps the matrix well conditioned.

### 5.2 Directional forgetting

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
        for (w, k) in self.w.iter_mut().zip(solve(&self.seen, &x)) {
            *w += k * err;
        }
        self.n += 1;
    }

    fn predict_raw(&self, x: &[f64; DIM]) -> f64 {
        dot(&self.w, x)
    }

    /// Predicted seconds for a step, once there is enough data to trust.
    pub fn predict(&self, r: Resource) -> Option<f64> {
        if self.n < 2 * DIM as u64 {
            return None;
        }
        Some(self.predict_raw(&features(r)).max(0.0))
    }
```

`seen` is the information matrix, the inverse of the covariance: it records how much the samples have said in each direction. For every sample `x`:

1. **Forget**: subtract `(1 - forget) · s sᵀ / (xᵀ s)`, where `s = seen · x`. This term weakens what is known only along the direction of `x`; directions orthogonal to `x` are left alone.
2. **Add**: add `x xᵀ`.
3. **Update the weights**: correct them by the prediction error `err` along `seen⁻¹ x`. `solve` solves this 5×5 linear system by Cholesky decomposition.

`forget` is 0.995 (`CostModel::new(0.995)`, set when `Scheduler::register` registers a stepper in `sched/mod.rs`). `predict` returns `None` with fewer than 10 samples, and a non-negative prediction after that.

Textbook forgetting is `seen = forget · seen + x xᵀ`, fading every direction together. The comment on `seen` says why cesium does not use it: run the same batch for ten minutes, and the information in every other direction fades to almost nothing; the inverse of the information matrix (the covariance) then grows without bound, and the weights become rounding error.

### 5.3 Staircases

```rust
// core/src/sched/mod.rs
    fn as_run(&self, r: Resource) -> Resource {
        let holds = |rows: &&u32| r.tokens == r.rows && **rows as u64 >= r.rows;
        match self.spec.position_rows.iter().find(holds) {
            Some(&rows) => Resource {
                rows: rows as u64,
                tokens: rows as u64,
                ..r
            },
            None => r,
        }
    }

    /// Seconds a batch of `r` is predicted to take, once enough batches have been seen.
    fn predict(&self, r: Resource) -> Option<f64> {
        self.cost.predict(self.as_run(r))
    }
```

If a batch is all single positions (`tokens == rows`) and the stepper declares `position_rows`, the batch is recorded and predicted as the smallest program that holds it: 65 rows in `[..., 64, 96, ...]` are recorded as 96. `complete` learns through the same mapping:

```rust
// core/src/sched/complete.rs (excerpt)
            _ => {
                let ran_as = ran.as_run(l.resource);
                ran.cost.update(ran_as, elapsed_s)
            }
```

Learning and asking go through the same mapping, so the staircase disappears from the fit. The other arm of that `match` is a batch of prompt chunks on a stepper that runs them as programs (`Manifest::chunks`): it does not update the cost model at all, but records the time of the program it ran in `took`. A longer time is believed at once and a shorter one only a tenth at a time, since what is wanted is a bound, not a mean. `program` later multiplies it by `PROGRAM_ALLOWANCE` (1.25) to choose the largest program that will be over in time.

## 6 Running it: earliest deadline first and holding

[`code/edf_and_hold.py`](../code/edf_and_hold.py) runs two small experiments on the real scheduler, on a CPU:

```bash
python docs/zero-to-cesium/code/edf_and_hold.py
```

```text
== Earliest deadline first ==
session 1 comes first, with no clock; session 2 comes second, with a clock
  count runs session [2]
  count runs session [2]
  count runs session [1]
  count runs session [1]

== Holding a batch ==
   0.00 s  a frame of session 1 comes
   1.11 s  a second has passed and frame has not run: session 1's step is held
   1.11 s  a frame of session 2 comes
   1.11 s  frame runs sessions [1, 2]
```

The times in the second experiment are wall-clock times and differ a little from run to run.

**The first experiment.** A batch of `count` holds one row. Session 1 is admitted first and has no clock; session 2 is admitted second, and `count.text` has a clock due one second later. The scheduler runs session 2's two steps (the prompt and the first decode) first, then session 1's. Order of admission matters only when deadlines are equal, and a session with no clock goes last. This is the same thing cesium's own test `deadlines_order_the_batch` checks.

**The second experiment.** Two "calls", each with a `mic` input stream, and a clock due an hour later on both the input stream and the output stream. `frame` is a window that promises 1 millisecond a step (`period=0.001`), so a latest start can be worked out even before the cost model has samples. Session 1's frame comes: every candidate has a deadline, session 2's step is still to come from the world, and the latest start is an hour away, so the step is held. A second later session 2's frame comes, the engine wakes, and both steps go in one batch.

The second experiment is `test_input_that_comes_while_a_batch_is_held_is_ticked_for_at_once` in `tests/engine/test_engine.py`. Its docstring records a bug there once was: input that came while a batch was held did not wake the engine at once, and the engine slept out the whole hold. Now `Engine.step`, once woken, ticks again straight away.

## 7 mini-cesium: the same logic in fewer lines

mini-cesium's deadlines, ordering and holding (section 5 of [`code/mini_cesium.py`](../code/mini_cesium.py)):

```python
# docs/zero-to-cesium/code/mini_cesium.py (excerpt)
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
        ...
```

How it differs from the real code:

| | The real cesium | mini-cesium |
|---|---|---|
| Directions inherited | Both (`Down` and `Up`) | Both (`_down` and `_up`); `_up` assumes inputs and outputs match one to one |
| Period | The promised `period`, or the cost model's prediction of a full step | Only the manifest's `period` (every fake model promises one) |
| `after_batch` | Denoising steps left, prompt chunks left | None (mini-cesium has no denoising, and a prompt is computed in one step) |
| Ordering | EDF; one more level on steppers with chunk programs | `policy="edf"` or `"fcfs"`, for comparison |
| `left_out` | Yes | No: the first `max_batch_size` candidates are taken |
| Holding | Steps made first, then decided; `world_coming`, `ahead` | Decided first, then steps made; `_coming` |
| Cost model | 5 features, RLS with directional forgetting, predicts after 10 samples | 3 features (1, rows, tokens), ordinary least squares, predicts after 6 samples |

`policy="fcfs"` is there for the comparison experiments: the same engine and the same models with only the ordering changed measure what EDF brings. The numbers in the tables of the concepts chapter come from it.

## 8 Compared: vLLM's `schedule()`

vLLM V1's `Scheduler.schedule()` (`vllm/v1/core/sched/scheduler.py`) is a token-budget scheduler for a single model:

1. `token_budget = max_num_scheduled_tokens`.
2. It first walks the running requests and gives each `num_tokens - num_computed_tokens` tokens (within the budget); when KV blocks run out, it preempts the request with the lowest priority or the one added last (`self.running[-1]`).
3. It then walks the waiting requests, by FCFS or priority, looks up the prefix cache, allocates blocks and moves them to the running queue.

Against cesium's `pack`:

| | vLLM `schedule()` | cesium `pack()` |
|---|---|---|
| What one schedule covers | All requests of one model | All nodes of one stepper, across sessions and pipelines |
| Order | Running before waiting; waiting by FCFS or priority | By deadline; on a stepper with chunk programs, calls before prompts |
| Budgets | Token budget, most sequences | Tokens, rows, seconds, and deadlines (`left_out`) |
| Out of memory | Preempt `running[-1]` and recompute | Preempt the session admitted last and recompute (Chapter 5) |
| When to send | Every engine step | When clocks are on and the world has more to give, at the latest start |
| Cost | Not predicted | Every batch predicted, every batch learned from |

The two agree on unifying prefill and decode and on whom to preempt; cesium keeps these choices of vLLM V1 on purpose. What it adds are two more inputs: clocks and cost.

## 9 Summary and quiz

### 9.1 Summary

`period` uses the promised period first, and otherwise the cost model's prediction for "one row for every session", which breaks the loop between deadlines and what is in the batch. `deadline` recurses both downstream and upstream, each walk starting from the clock of the node's main output stream: downstream it takes off the reader's period at each level, upstream it looks up the clock of the input position, and the earliest is taken. How a position maps through a reader (`out_of`, `in_of`) and how many batches a node still runs (`batches_after`) are answered by the node through `node.rs`, and `after_batch` makes a node with several batches to run due sooner. `candidates` is EDF through the lexicographic order of `(deadline, arrival, session, node)`, with no clock last. `pack` puts in candidates one after another, within the limits on rows and tokens, and `left_out` leaves a step out when the batch is on time without it, late with it, and waiting is cheaper; after the loop, when every candidate has a clock and the world has more to give, the batch waits until the latest start `starts_by` gives. `CostModel` fits cost with five features and recursive least squares with directional forgetting, and `as_run` maps a batch of single positions to the size of the program that actually runs it. On the real scheduler, a later session with a clock runs before an earlier one without, and a held step waits for the other call's frame and runs with it.

### 9.2 Quiz

1. Why does `period` ask the cost model about "one row for every live session" rather than the rows of the batch the node is in?
2. In `deadline_propagates_upstream`, if the window's `stride` were 4, what would the deadline of the autoregressive node's token 2 be?
3. `candidates` uses `sort_unstable`, while the level for chunk programs uses `sort_by_key`. Why must the second be a stable sort?
4. In `left_out`, suppose `before = 20 ms`, `t = 32 ms`, the step alone takes 15 ms, and `slack = 25 ms`. Is the step left out?
5. Why does `pack` make the steps first and decide on holding afterwards, rather than deciding first?
6. In the second experiment of `edf_and_hold.py`, what happens if `frame`'s `period` is removed? Why?
7. For a server that runs only batches of 64 rows for an hour, how do directional forgetting and ordinary exponential forgetting differ in their predictions for a batch of 1 row?

## References

- [cesium `core/src/sched/` (`deadline.rs`, `tick.rs`, `node.rs`)](https://github.com/justkyriecai/cesium/tree/main/core/src/sched)
- [cesium `core/src/cost.rs`](https://github.com/justkyriecai/cesium/blob/main/core/src/cost.rs)
- [vLLM `vllm/v1/core/sched/scheduler.py`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py)
- [Recursive least squares filter (Wikipedia)](https://en.wikipedia.org/wiki/Recursive_least_squares_filter)
- Directional Forgetting Algorithm Based on the Decomposition of the Information Matrix (Cao & Schwartz, Automatica, 2000)
