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
        // Steppers of one worker take turns, in the order their batches are handed over: in the order of the
        // steppers, a video's next block was made before the frames of the block before it, which were due
        // first and came a block late (0.64 s to a fresh server's first frame, where 0.39 once a block was
        // held for its prompt).
        batches.sort_by_key(|b| b.due_ns);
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
        if self.steppers[stepper].knobs.release == Release::Fifo {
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
    /// the rest wait for a batch of their own.  A batch with a step the world feeds a beat in it (`round`) is
    /// never cut: what it left would come back every beat after with a new frame, a batch of its own for good,
    /// and the beat would pay two steps' fixed costs (a captured graph over every slot, the weights read once,
    /// the program of fixed rows that holds them) where a row more in the program costs next to nothing.  A
    /// round of 191 rows cut at 128 ran its 63 as a program of 64 of their own (a/nodoor/cesium-p40/n192); cut
    /// only where the rest could wait, one call in ten still went a beat later every beat and hold lost 10 to
    /// 34 calls of 192 that greedy kept (a/nodoor-one).
    ///
    /// Of steps asked for once, the step that would make an on-time batch late waits, and every step after it
    /// with it, where run after this batch they are on time still, or where the wait costs them less than it
    /// saves the batch.  A batch late anyway is not cut.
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
        if n < 2
            || round
            || due(made) == u64::MAX
            || self.steppers[stepper].knobs.release == Release::Fifo
        {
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
        let worth = before + rest - t <= t - on_time;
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
        Some(earliest.saturating_sub((predicted * 1e9) as u64 + self.guard_ns(stepper)))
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
        let mut prompts: Vec<bool> = Vec::new(); // whether each step's node was in its prompt
        let mut total = Resource::default();
        let mut used_tokens: u32 = 0;
        let mut earliest: u64 = u64::MAX;
        let ahead = match self.steppers[stepper].knobs.release {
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
            let prompt = self.sessions[&id].nodes[n].in_prompt();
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
            prompts.push(prompt);
            steps.push(Step {
                session: id,
                node: n,
                life: self.sessions[&id].lives[n],
                kind,
            });
        }
        if spec.chunks.is_none() {
            self.fit(
                stepper, &spec, &mut steps, &mut made, &prompts, ahead, now_ns,
            );
        }
        if steps.is_empty() {
            return None;
        }
        // Where the batch is cut is known once all of it is: what is cut off is all of the rest, not a step.
        if !(spec.chunks.is_some() && steps[0].kind.chunk()) {
            let round = steps.iter().any(|step| {
                let session = &self.sessions[&step.session];
                fed_by_world(session, step.node)
                    && dated_by_world(&self.steppers, session, step.node)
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
        // its tokens, not one), so the steps are made first and unmade if they wait.  Nor does it wait when
        // the world gives nothing before it has to go (`quiet`): a server that takes its calls' input on a
        // beat gave all of this beat's, and a call that gave none this beat (picked up and not yet talking,
        // done talking and not yet gone, a frame late) gives at the next beat at the soonest.  Held for it,
        // every call of the beat waited for the batch's deadline for nothing: 40 ms on one beat in thirteen,
        // for sixty-four PersonaPlex calls on an H200.  A batch of steps the world may still steer (`steered`)
        // waits the same way, for what the world may still give them: a video's next block made as soon as it
        // could be was made of the prompt there was then, and a prompt given after it was seen only once the
        // blocks made ahead of it had played, the more of them the longer the video (4.6 s of blocks ahead at
        // the median of 40, on an H200 that makes a block in 0.63 s of the 0.75 s it plays).
        let steered = || {
            steps
                .iter()
                .all(|s| self.steered(&self.sessions[&s.session], s.node))
        };
        let go = match self.steppers[stepper].knobs.release {
            Release::Hold if all_dated && (self.world_coming(stepper) || steered()) => self
                .starts_by(stepper, total, earliest)
                .filter(|&go| go > self.quiet_ns),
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
            made_ns: now_ns,
            due_ns: earliest,
        };
        self.next_batch += 1;
        self.steppers[stepper].busy = true;
        self.hold_state(&batch, true);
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
                let spec = &self.steppers[session.steppers[n]].spec;
                let Some(&input) = session.pipeline.nodes[n].inputs.first() else {
                    continue;
                };
                session.nodes[n].feed(spec, &session.streams[input]);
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
            && dated_by_world(&self.steppers, session, n)
    }

    /// Whether node `n` of `session` makes what the world may still steer: it is conditioned on the newest of its
    /// input (`Manifest::reads_newest`), the world still gives what that input is made of, and it has made a
    /// position already.  Its first is made of what the client has just given, and the client waits for it.
    /// Nor is a step held for it before its stepper's guard is known: held with none, the blocks of a server's
    /// first video came up to a quarter of a second late.
    fn steered(&self, session: &Session, n: usize) -> bool {
        let stepper = &self.steppers[session.steppers[n]];
        stepper.spec.reads_newest
            && stepper.guarded()
            && fed_by_world(session, n)
            && session.streams[session.pipeline.nodes[n].outputs[0]].head() > 0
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
        let go = start.saturating_sub((predicted * 1e9) as u64 + self.guard_ns(stepper));
        Some((due, go))
    }

    /// Whether node `n` of `session` has a step to take now: each way to advance says for itself.  A node
    /// conditioned on the newest of its input waits, besides, while the node that writes it has a newer one to
    /// make or is making it: a prompt given as a video plays steers the very next block, which would otherwise
    /// be made in the round the prompt is encoded in, on the page before it.  Not where the writer can make
    /// nothing (its output full): that waits for this node.
    fn runnable(&self, session: &Session, n: usize) -> bool {
        let spec = &self.steppers[session.steppers[n]].spec;
        if !session.nodes[n].runnable(spec, session, n) {
            return false;
        }
        if !spec.reads_newest {
            return true;
        }
        let (_, s) = input_reader(&session.pipeline, n);
        !session
            .pipeline
            .writer(s)
            .is_some_and(|w| self.runnable(session, w))
    }

    /// Of a stepper that runs prompts and positions as one batch: the chunk of a prompt in `steps` gets what
    /// time the batch's other steps leave it before the earliest of their deadlines, and the batch is over by
    /// when the steps the world is about to give have to start (`ahead`), as a chunk of a stepper that runs
    /// them apart is given the program that will be (`pack`).  It is cut to the most positions that fit, as
    /// the stepper's cost is predicted with them and with its guard, and the rest of the prompt goes in the
    /// time later batches leave; where not a position fits, it waits.  A session whose prompt is long (a
    /// question answered on what a call recalls) is late of its own making, and the calls that are talking
    /// are not made late for it.  Nothing is cut where nothing is known of what a batch takes.
    #[allow(clippy::too_many_arguments)]
    fn fit(
        &mut self,
        stepper: StepperId,
        spec: &Manifest,
        steps: &mut Vec<Step>,
        made: &mut Vec<(Resource, u64)>,
        prompts: &[bool],
        ahead: Option<(u64, u64)>,
        now_ns: u64,
    ) {
        let chunks: Vec<bool> = (0..steps.len())
            .map(|i| prompts[i] && steps[i].kind.chunk())
            .collect();
        let guard = self.guard_ns(stepper);
        let dated = (0..steps.len())
            .filter(|&i| !chunks[i] && made[i].1 != u64::MAX)
            .map(|i| made[i].1.saturating_sub(guard))
            .min();
        let Some(by) = dated.into_iter().chain(ahead.map(|(_, go)| go)).min() else {
            return;
        };
        let left = by.saturating_sub(now_ns) as f64 / 1e9;
        let fits = |s: &Self, r: Resource| s.steppers[stepper].predict(r).is_none_or(|t| t <= left);
        let mut kept = (0..steps.len())
            .filter(|&i| !chunks[i])
            .fold(Resource::default(), |a, i| a + made[i].0);
        let mut gone = Vec::new();
        for i in (0..steps.len()).filter(|&i| chunks[i]) {
            if fits(self, kept + made[i].0) {
                kept += made[i].0;
                continue;
            }
            let (id, n) = (steps[i].session, steps[i].node);
            self.unmake_step(id, n, &steps[i].kind);
            // The most positions of it that fit: what a step of so many takes is known once it is made.
            let (mut lo, mut hi) = (0, made[i].0.tokens.saturating_sub(1) as u32);
            while lo < hi {
                let mid = (lo + hi).div_ceil(2);
                let fit = self.make_step(id, n, spec, mid).map(|(kind, res)| {
                    self.unmake_step(id, n, &kind);
                    fits(self, kept + res)
                });
                match fit {
                    Some(true) => lo = mid,
                    _ => hi = mid - 1,
                }
            }
            match (lo > 0).then(|| self.make_step(id, n, spec, lo)).flatten() {
                Some((kind, res)) => {
                    steps[i].kind = kind;
                    made[i].0 = res;
                    kept += res;
                }
                None => gone.push(i),
            }
        }
        for &i in gone.iter().rev() {
            steps.remove(i);
            made.remove(i);
        }
        // What a prompt gave way to may never come: the scheduler is woken when that can no longer be on
        // time, and the prompt waits for it no more.
        if let (false, Some((due, _))) = (gone.is_empty(), ahead) {
            self.held = Some(self.held.map_or(due, |h| h.min(due)));
        }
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
