//! The tick: which nodes can run, in what order, and the batches they are packed into.

use super::*;

impl Scheduler {
    pub fn schedule(&mut self, now_ns: u64) -> Vec<Batch> {
        let starved: Vec<(SessionId, String)> = self
            .sessions
            .iter()
            .filter(|(_, r)| !r.failed)
            .filter_map(|(&id, r)| Self::starved(r).map(|why| (id, why)))
            .collect();
        for (id, why) in starved {
            self.fail(id, why);
        }
        // A node whose input closed after it said its piece has nothing to read and nothing to say: of the
        // stretch, or for good.  What that closes may leave the node behind it the same, so until none is.
        loop {
            let settled: Vec<(SessionId, usize, Settled)> = self
                .sessions
                .iter()
                .filter(|(_, r)| !r.failed)
                .flat_map(|(&id, r)| {
                    (0..r.nodes.len()).filter_map(move |n| settled(r, n).map(|what| (id, n, what)))
                })
                .collect();
            if settled.is_empty() {
                break;
            }
            for (id, n, what) in settled {
                // A session an earlier one of these finished or failed is gone.
                if !self.sessions.contains_key(&id) {
                    continue;
                }
                match what {
                    Settled::Stretch => self.rest(id, n),
                    Settled::Node => self.finish(id, n),
                }
            }
        }
        self.feed();
        self.held = None;
        let mut batches = Vec::new();
        for stepper in 0..self.steppers.len() {
            if let Some(l) = self.pack(stepper, now_ns) {
                batches.push(l);
            }
        }
        batches
    }

    /// The nodes of `stepper` that have a step to take now, the most urgent first: (deadline, arrival, session,
    /// node), by the deadline of what each makes next, less what it still has to run after this batch to make
    /// it; then by arrival; the undated last.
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
        if self.policy.release == Release::Fifo {
            cands.sort_by_key(|&(_, arrival, id, n)| (arrival, id, n));
        }
        // On a stepper that runs chunks of prompts apart, a conversation under way goes before a prompt,
        // whatever their deadlines: a session whose prompt is unread is late of its own making, and the
        // batch is of the kind of its first step.
        if spec.chunks.is_some() {
            cands.sort_by_key(|&(_, _, id, n)| self.sessions[&id].nodes[n].in_prompt());
        }
        cands
    }

    /// Node `n`'s next step.  Where the arena has no pages for it and its session is already running, a newer
    /// session is preempted for it, or, failing that, the newest that cannot be preempted is failed, so that
    /// memory comes back and nothing spins for ever: a running session that cannot grow does not stall.  New
    /// work just waits.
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

    /// Whether a batch of `total` is past the stepper's budget: then it is split, whatever its deadlines.
    fn over_budget(&self, stepper: StepperId, total: Resource) -> bool {
        let cost = &self.steppers[stepper];
        let budget = cost.spec.budget;
        budget.is_some_and(|b| cost.predict(total).is_some_and(|t| t > b))
    }

    /// How many of the steps `made` (each one's resource and deadline, the earliest first) go in the batch;
    /// the rest wait for a batch of their own.  The step that would make an on-time batch late waits, and every
    /// step after it with it, where they can: run after this batch, they are on time still.  A batch late
    /// anyway is not cut.
    ///
    /// Where the rest would be late for the wait, it is a trade.  What is cut off pays again whatever a step
    /// costs however few its rows (a captured graph over every slot, the weights read once, the program of
    /// fixed rows that holds them).  Steps asked for once wait when that costs them less than it saves the
    /// batch.  Steps the world feeds a beat (`round`) never do: the rest is a batch of its own on every beat
    /// after, and the beat pays two steps' fixed costs for good.  A round of 191 rows was cut at 128 and its 63
    /// rows ran as a program of 64 of their own (a/nodoor/cesium-p40/n192), and with the trade weighed better
    /// (15bb8af) half the runs from 192 calls up fell behind and never came back (a/nodoor-cut).
    pub(super) fn cut(
        &self,
        stepper: StepperId,
        made: &[(Resource, u64)],
        round: bool,
        now_ns: u64,
    ) -> usize {
        let n = made.len();
        let due =
            |steps: &[(Resource, u64)]| steps.iter().map(|&(_, d)| d).min().unwrap_or(u64::MAX);
        if n < 2 || due(made) == u64::MAX || self.policy.release == Release::Fifo {
            return n;
        }
        let cost = &self.steppers[stepper];
        let sum =
            |steps: &[(Resource, u64)]| steps.iter().fold(Resource::default(), |a, &(b, _)| a + b);
        let slack = |d: u64| d.saturating_sub(now_ns) as f64 / 1e9;
        // The first step with which the batch is late, the steps before it on time.
        let on_time = slack(due(made));
        let late = |k: usize| cost.predict(sum(&made[..=k])).is_some_and(|t| t > on_time);
        let Some(k) = (1..n).find(|&k| late(k)) else {
            return n;
        };
        let (Some(t), Some(before), Some(rest)) = (
            cost.predict(sum(made)),
            cost.predict(sum(&made[..k])),
            cost.predict(sum(&made[k..])),
        ) else {
            return n;
        };
        let waits = before + rest <= slack(due(&made[k..]));
        let worth = !round && before + rest - t <= t - on_time;
        if before <= on_time && (waits || worth) {
            k
        } else {
            n
        }
    }

    /// When a batch of `total`, whose earliest deadline is `earliest`, has to start to be on time; None while
    /// the stepper has neither a prediction nor a period, and there is nothing to wait on.
    fn starts_by(&self, stepper: StepperId, total: Resource, earliest: u64) -> Option<u64> {
        let cost = &self.steppers[stepper];
        let predicted = cost.predict(total).or(cost.spec.period)?;
        Some(earliest.saturating_sub((predicted * 1e9) as u64 + self.policy.guard_ns))
    }

    /// When a batch of `total` held for the world goes, its earliest deadline `earliest` (`Release::Hold`).
    /// While it can be on time, when it has to start to be, and the steps still to come ride along.  Once it
    /// cannot, when every step due on its beat is in it (`straggling`), and not for a step of a later beat.
    ///
    /// The sessions of a rate share one beat (`keep_pace`), and the door lets them in on one round a beat
    /// (`round`).  A late batch that went with the steps it had would leave the rest of its beat a batch of
    /// their own, as late; on a stepper whose step costs much the same for a row as for all of them, the beat
    /// then pays for two rounds, is later for it, and the next is cut in two again: from 192 calls up, half
    /// the runs fell behind for good and never came back (a/nodoor-cut).  Waiting for its beat, a late round
    /// is one round still, and the beats after it catch up.
    fn release(
        &self,
        stepper: StepperId,
        total: Resource,
        earliest: u64,
        now_ns: u64,
    ) -> Option<u64> {
        let by = self.starts_by(stepper, total, earliest);
        by.filter(|&by| by > now_ns)
            .or_else(|| self.straggling(stepper, earliest))
    }

    /// Whether the world still owes `stepper` a step due on the beat of `due`, and if so, how long a batch
    /// due then waits for it: until a beat after `due`.  A frame that has not come by then is not coming on
    /// that beat (its clock moves with it, `keep_pace`).
    fn straggling(&self, stepper: StepperId, due: u64) -> Option<u64> {
        let mut until: Option<u64> = None;
        for id in &self.order {
            let session = &self.sessions[id];
            let Some(beat) = self.beat(session) else {
                continue;
            };
            for n in (0..session.nodes.len()).filter(|&n| self.coming(session, n, stepper)) {
                let pos = session.streams[session.pipeline.nodes[n].outputs[0]].head();
                let Some(d) = self.deadline(session, n, pos) else {
                    continue;
                };
                if d.saturating_sub(self.after_batch(session, n)) <= due + beat / 2 {
                    until = Some(until.map_or(due + beat, |u| u.min(due + beat)));
                }
            }
        }
        until
    }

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
        let mut made: Vec<(Resource, u64)> = Vec::new(); // each step's resource and deadline
        let mut total = Resource::default();
        let mut used_tokens: u32 = 0;
        let mut earliest: u64 = u64::MAX;
        let ahead = match self.policy.release {
            Release::Fifo => None,
            _ => self.ahead(stepper, now_ns),
        };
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
            // A stepper that runs chunks of prompts apart (`Manifest::chunks`) gets a batch of chunks or a batch
            // of positions, positions when there are any, and of chunks as many rows as a program takes.
            // A stepper runs a batch to its end, so a chunk goes only in a program that will be over by when
            // the step the world is about to give has to start: the batch is filled to that program's
            // tokens, and where none will be over the chunk waits.  Whatever deadline the chunk has: a call
            // that speaks before its prompt is read is late of its own making, and the calls that are
            // talking are not made late for it.
            let mut step = step;
            let chunk = spec.chunks.is_some() && step.0.chunk();
            if let Some(programs) = &spec.chunks {
                if steps
                    .first()
                    .is_some_and(|first| first.kind.chunk() != chunk)
                {
                    self.unmake_step(id, n, &step.0);
                    continue;
                }
                if chunk && steps.len() as u32 >= programs.rows {
                    self.unmake_step(id, n, &step.0);
                    break;
                }
            }
            if let (true, Some((due, go))) = (chunk, ahead) {
                let left = go.saturating_sub(now_ns) as f64 / 1e9;
                let room = self
                    .program(stepper, left)
                    .map(|tokens| tokens.saturating_sub(used_tokens));
                if room.is_none_or(|room| (step.1.tokens as u32) > room) {
                    self.unmake_step(id, n, &step.0);
                    step = match room
                        .filter(|&room| room > 0)
                        .and_then(|room| self.make_step(id, n, &spec, room))
                    {
                        Some(shorter) => shorter,
                        None => {
                            // What it gave way to may never come: the scheduler is woken when that can no
                            // longer be on time, and waits for it no more.
                            self.held = Some(self.held.map_or(due, |h| h.min(due)));
                            continue;
                        }
                    };
                }
            }
            let (kind, res) = step;
            if !steps.is_empty() && !chunk && self.over_budget(stepper, total + res) {
                self.unmake_step(id, n, &kind);
                break;
            }
            total += res;
            used_tokens += res.tokens as u32;
            earliest = earliest.min(deadline);
            made.push((res, deadline));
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
        // Where the batch is cut is known once all of it is: what is cut off is all of the rest, not a step.
        if !(spec.chunks.is_some() && steps[0].kind.chunk()) {
            let round = steps.iter().any(|step| {
                let session = &self.sessions[&step.session];
                fed_by_world(session, step.node) && dated_by_world(session, step.node)
            });
            let k = self.cut(stepper, &made, round, now_ns);
            for step in steps.drain(k..).rev() {
                self.unmake_step(step.session, step.node, &step.kind);
            }
            made.truncate(k);
            total = made
                .iter()
                .fold(Resource::default(), |a, &(res, _)| a + res);
            earliest = made
                .iter()
                .map(|&(_, deadline)| deadline)
                .min()
                .unwrap_or(u64::MAX);
        }
        // Sooner than the clock is worth nothing.  When every candidate has a deadline and the earliest leaves
        // more than the batch is predicted to take, the batch waits for what is still coming: the steps ride
        // along, and a step is paid for once (the weights read once) rather than once per arrival.  It waits
        // only for steps the world is still to feed (`world_coming`): a step behind another node the scheduler
        // can feed now, and does, so holding for it would idle the stepper for nothing.  One undated candidate
        // and the batch goes now, as it always did.  Predicted from the steps as made (a prompt's chunk is
        // its tokens, not one), so the steps are made first and unmade if they wait.
        let go = match self.policy.release {
            Release::Hold if all_dated && self.world_coming(stepper) => {
                self.release(stepper, total, earliest, now_ns)
            }
            Release::Window(w) => Some(*self.steppers[stepper].gathering.get_or_insert(now_ns) + w),
            _ => None,
        };
        if let Some(go) = go.filter(|&go| go > now_ns) {
            for step in &steps {
                self.unmake_step(step.session, step.node, &step.kind);
            }
            self.held = Some(self.held.map_or(go, |h| h.min(go)));
            return None;
        }
        self.steppers[stepper].gathering = None;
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

    /// A node whose input closed before its prompt was whole can never run.
    fn starved(session: &Session) -> Option<String> {
        for (n, node) in session.nodes.iter().enumerate() {
            let Some(warmup) = node.waits_for() else {
                continue;
            };
            let (_, input) = input_of(session, n);
            if input.closed().is_some() && input.head() < warmup {
                return Some(format!(
                    "node {} got {} of its {} prompt positions",
                    session.pipeline.nodes[n].name,
                    input.head(),
                    warmup
                ));
            }
        }
        None
    }

    /// A node that has said its piece on what it read takes the next element of its input: the
    /// element's positions become placeholders of the node's tokens, a page each, and run as a prompt
    /// chunk does.  A node that samples one token a position takes the page with the token instead,
    /// in `make_step`, once it has a token: its first element, after a prompt that sampled nothing,
    /// is a position of its own like any other's.
    fn feed(&mut self) {
        for session in self.sessions.values_mut().filter(|r| !r.failed) {
            for n in 0..session.nodes.len() {
                let per_element = self.steppers[session.steppers[n]].spec.per_element;
                let Some(&input) = session.pipeline.nodes[n].inputs.first() else {
                    continue;
                };
                session.nodes[n].feed(per_element, &session.streams[input]);
            }
        }
    }

    /// Whether node `n` of `session` is a step of `stepper` still to come from the world: not done and not
    /// runnable, behind a stream the client gives and has not closed.  Its next element comes on the world's
    /// clock.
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

    /// What runs between an element coming from the world and node `n`'s step on it: a step of each node the
    /// element goes through first.
    fn upstream(&self, session: &Session, n: usize) -> u64 {
        let through = session.pipeline.nodes[n].inputs.iter();
        through
            .filter_map(|&s| session.pipeline.writer(s))
            .map(|w| (self.period(session.steppers[w]) * 1e9) as u64 + self.upstream(session, w))
            .max()
            .unwrap_or(0)
    }

    /// When a batch of `stepper` has to be over, for the steps the world is about to give it (`coming`): the
    /// earliest of their deadlines, and when a batch of them has to start to meet it, which is that less what
    /// they are predicted to take together and the guard, and less what has to run first on what the world
    /// gives (a stepper that shares its worker with this one waits for this batch too).  A step whose deadline
    /// has passed is late whatever is done now, and is not waited for: one that never comes holds nothing up
    /// for longer than that.  None when nothing is coming that can still be on time, or when nothing is known
    /// of what a step takes.
    pub(super) fn ahead(&self, stepper: StepperId, now_ns: u64) -> Option<(u64, u64)> {
        let s = &self.steppers[stepper];
        let (mut due, mut start, mut rows) = (u64::MAX, u64::MAX, Resource::default());
        for id in &self.order {
            let session = &self.sessions[id];
            for n in (0..session.nodes.len()).filter(|&n| self.coming(session, n, stepper)) {
                let pos = session.streams[session.pipeline.nodes[n].outputs[0]].head();
                if let Some(d) = self.deadline(session, n, pos) {
                    let d = d.saturating_sub(self.after_batch(session, n));
                    if d <= now_ns {
                        continue;
                    }
                    due = due.min(d);
                    start = start.min(d.saturating_sub(self.upstream(session, n)));
                    // The step as it will be made: with the context the node has now, not all it may come to.
                    let context = session.nodes[n].context();
                    rows += a_step(&s.spec, context);
                }
            }
        }
        if due == u64::MAX {
            return None;
        }
        let predicted = s.predict(rows).or(s.spec.period)?;
        let go = start.saturating_sub((predicted * 1e9) as u64 + self.policy.guard_ns);
        Some((due, go))
    }

    /// Whether node `n` of `session` has a step to take now: each way to advance says for itself.
    fn runnable(&self, session: &Session, n: usize) -> bool {
        let spec = &self.steppers[session.steppers[n]].spec;
        session.nodes[n].runnable(spec, session, n)
    }

    /// Node `n`'s next step, of at most `room` positions, with its pages taken from the arena; None if the
    /// arena has none to give.  What a step is, is its way's.
    fn make_step(
        &mut self,
        id: SessionId,
        n: usize,
        spec: &Manifest,
        room: u32,
    ) -> Option<(StepKind, Resource)> {
        let session = self.sessions.get_mut(&id).unwrap();
        let (pipeline, streams, arena) = (&session.pipeline, &session.streams[..], &mut self.arena);
        session.nodes[n].step(spec, arena, pipeline, n, streams, room)
    }

    /// Undo page allocation of a step that did not make it into the batch.
    fn unmake_step(&mut self, id: SessionId, n: usize, kind: &StepKind) {
        let session = self.sessions.get_mut(&id).unwrap();
        let spec = &self.steppers[session.steppers[n]].spec;
        if let Some(class) = spec.emit {
            self.arena.free_all(class, emit_pages(kind));
        }
        session.nodes[n].unstep(spec, &mut self.arena);
    }
}
