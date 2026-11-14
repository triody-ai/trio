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
        // A node whose input closed after it said its piece has nothing to read and nothing to say.
        let settled: Vec<(SessionId, usize)> = self
            .sessions
            .iter()
            .filter(|(_, r)| !r.failed)
            .flat_map(|(&id, r)| {
                (0..r.nodes.len())
                    .filter(move |&n| settled(r, n))
                    .map(move |n| (id, n))
            })
            .collect();
        for (id, n) in settled {
            self.finish(id, n);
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

    fn pack(&mut self, stepper: StepperId, now_ns: u64) -> Option<Batch> {
        if self.steppers[stepper].busy {
            return None;
        }
        let spec = self.steppers[stepper].spec.clone();
        // Candidates: (deadline, arrival, session, node)
        let mut cands: Vec<(u64, u64, SessionId, usize)> = Vec::new();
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
                // The output's deadline, less what the node still has to run after this batch to make it.
                let d = self
                    .deadline(session, n, pos)
                    .map(|d| d.saturating_sub(self.after_batch(session, n)))
                    .unwrap_or(u64::MAX);
                cands.push((d, session.arrival, id, n));
            }
        }
        if cands.is_empty() {
            return None;
        }
        cands.sort_unstable();
        let all_dated = cands.last().unwrap().0 != u64::MAX;
        // On a stepper that runs chunks of prompts apart, a conversation under way goes before a prompt,
        // whatever their deadlines: a session whose prompt is unread is late of its own making, and the
        // batch is of the kind of its first step.
        if spec.chunks.is_some() {
            cands.sort_by_key(|&(_, _, id, n)| self.sessions[&id].nodes[n].in_prompt());
        }

        let mut steps: Vec<Step> = Vec::new();
        let mut total = Resource::default();
        let mut used_tokens: u32 = 0;
        let mut earliest: u64 = u64::MAX;
        let budget = spec.budget;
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
            // A running session that cannot grow its KV preempts a newer one
            // rather than stalling; admission of new work just waits.
            let running = matches!(self.sessions[&id].nodes[n], NodeState::Autoregressive(Autoregressive { num_computed_tokens, .. }) if num_computed_tokens > 0);
            let step = match self.make_step(id, n, &spec, room) {
                Some(r) => r,
                None if running => {
                    // Preempt a newer session; failing that, fail the newest one that cannot be
                    // preempted, so memory comes back and nothing spins forever.
                    if !self.preempt(id) && !self.evict_for(id) {
                        continue;
                    }
                    match self.make_step(id, n, &spec, room) {
                        Some(r) => r,
                        None => continue,
                    }
                }
                None => continue,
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
            let next = total + res;
            if !steps.is_empty() && !chunk {
                let cost = &self.steppers[stepper];
                if let (Some(t), Some(before)) = (cost.predict(next), cost.predict(total)) {
                    let slack = earliest.min(deadline).saturating_sub(now_ns) as f64 / 1e9;
                    // A step that would make an on-time batch late waits; a batch that is late
                    // anyway takes it, since splitting it would only make the rest later still.
                    // And it waits only when waiting costs it less than taking it would cost the
                    // batch: left out, it finishes a step of its own after this one, and that
                    // step pays again whatever a step costs however few its rows (a captured
                    // graph, the weights read once).  Where cost is all per row the wait is free
                    // and the batch is split as before; where a step costs the same for 5 rows
                    // as for 128, steps due together stay together.
                    let dated = earliest.min(deadline) != u64::MAX;
                    let late = t - slack;
                    let wait = before + cost.predict(res).unwrap_or(0.0) - t;
                    if budget.is_some_and(|b| t > b)
                        || (dated && late > 0.0 && before <= slack && wait <= late)
                    {
                        self.unmake_step(id, n, &kind);
                        break;
                    }
                }
            }
            total = next;
            used_tokens += res.tokens as u32;
            earliest = earliest.min(deadline);
            steps.push(Step {
                session: id,
                node: n,
                kind,
            });
        }
        if steps.is_empty() {
            return None;
        }
        // Sooner than the clock is worth nothing.  When every candidate has a deadline and the earliest leaves
        // more than the batch is predicted to take, the batch waits for what is still coming: the steps ride
        // along, and a step is paid for once (the weights read once) rather than once per arrival.  It waits
        // only for steps the world is still to feed (`world_coming`): a step behind another node the scheduler
        // can feed now, and does, so holding for it would idle the stepper for nothing.  One undated candidate
        // and the batch goes now, as it always did.  Predicted from the steps as made (a prompt's chunk is
        // its tokens, not one), so the steps are made first and unmade if they wait.
        if all_dated && self.world_coming(stepper) {
            let cost = &self.steppers[stepper];
            // No prediction yet (no samples, no period): nothing to wait on, the batch goes.
            if let Some(predicted) = cost.predict(total).or(spec.period) {
                let go = earliest.saturating_sub((predicted * 1e9) as u64 + HOLD_GUARD_NS);
                if go > now_ns {
                    for step in &steps {
                        self.unmake_step(step.session, step.node, &step.kind);
                    }
                    self.held = Some(self.held.map_or(go, |h| h.min(go)));
                    return None;
                }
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

    /// A node whose input closed before its prompt was whole can never run.
    fn starved(session: &Session) -> Option<String> {
        for (n, node) in session.nodes.iter().enumerate() {
            if let NodeState::Autoregressive(Autoregressive {
                num_computed_tokens: 0,
                reading: Some(reading),
                ..
            }) = node
            {
                let (_, input) = input_of(session, n);
                if input.closed().is_some() && input.head() < reading.warmup {
                    return Some(format!(
                        "node {} got {} of its {} prompt positions",
                        session.pipeline.nodes[n].name,
                        input.head(),
                        reading.warmup
                    ));
                }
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
                let input = match &session.nodes[n] {
                    NodeState::Autoregressive(Autoregressive {
                        tokens,
                        num_computed_tokens,
                        reading: Some(_),
                        done: false,
                        ..
                    }) if per_element != 1 || *num_computed_tokens == tokens.len() => {
                        &session.streams[session.pipeline.nodes[n].inputs[0]]
                    }
                    _ => continue,
                };
                let NodeState::Autoregressive(Autoregressive {
                    tokens,
                    num_computed_tokens,
                    reading: Some(r),
                    sampling,
                    ..
                }) = &mut session.nodes[n]
                else {
                    unreachable!()
                };
                let pending = tokens[*num_computed_tokens..].iter().any(|&t| t < 0);
                if sampling.max_new == 0
                    || *num_computed_tokens < r.prompt
                    || pending
                    || !r.quiet(per_element)
                {
                    continue;
                }
                // The element at its cursor, or what is left of one its prompt began.
                if let Some(e) = input.range(r.consumed, r.consumed + 1).next() {
                    tokens.extend(std::iter::repeat_n(-1, (e.end() - r.consumed) as usize));
                }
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
                    let context = match &session.nodes[n] {
                        NodeState::Autoregressive(Autoregressive {
                            num_computed_tokens,
                            base,
                            ..
                        }) => num_computed_tokens - base,
                        _ => 0,
                    };
                    rows += a_step(&s.spec, context as u64);
                }
            }
        }
        if due == u64::MAX {
            return None;
        }
        let predicted = s.predict(rows).or(s.spec.period)?;
        let go = start.saturating_sub((predicted * 1e9) as u64 + HOLD_GUARD_NS);
        Some((due, go))
    }

    /// Whether node `n` of `session` has a step to take now: each way to advance says for itself.
    fn runnable(&self, session: &Session, n: usize) -> bool {
        let spec = &self.steppers[session.steppers[n]].spec;
        match &session.nodes[n] {
            NodeState::Autoregressive(node) => node.runnable(spec, session, n),
            NodeState::Window(node) => node.runnable(spec, session, n),
            NodeState::Denoise(node) => node.runnable(session, n),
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
        match &mut session.nodes[n] {
            NodeState::Autoregressive(node) => node.step(spec, arena, pipeline, n, streams, room),
            NodeState::Window(node) => node.step(spec, arena, pipeline, n, streams),
            NodeState::Denoise(node) => node.step(spec, arena, pipeline, n, streams),
        }
    }

    /// Undo page allocation of a step that did not make it into the batch.
    fn unmake_step(&mut self, id: SessionId, n: usize, kind: &StepKind) {
        let session = self.sessions.get_mut(&id).unwrap();
        let spec = &self.steppers[session.steppers[n]].spec;
        if let Some(class) = spec.emit {
            self.arena.free_all(class, emit_pages(kind));
        }
        if let NodeState::Autoregressive(node) = &mut session.nodes[n] {
            node.unstep(spec, &mut self.arena);
        }
    }
}
