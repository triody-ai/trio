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

    fn runnable(&self, session: &Session, n: usize) -> bool {
        let outputs = &session.pipeline.nodes[n].outputs;
        let main = &session.streams[outputs[0]];
        match &session.nodes[n] {
            NodeState::Autoregressive(Autoregressive {
                tokens,
                num_computed_tokens,
                sampling,
                reading,
                done,
                ..
            }) => {
                if *done || *num_computed_tokens >= tokens.len() {
                    return false;
                }
                // Further outputs must have room for everything one step can push: its
                // positions and two more.
                let spec = &self.steppers[session.steppers[n]].spec;
                let step = (tokens.len() - *num_computed_tokens)
                    .min(spec.max_num_batched_tokens as usize) as u64
                    + spec.emit_extra as u64;
                let room = outputs[1..]
                    .iter()
                    .all(|&s| session.streams[s].credit() >= step);
                if let Some(reading) = reading {
                    let (_, input) = input_of(session, n);
                    let ready = if let Some(scope) = holes(tokens, *num_computed_tokens, reading) {
                        // Placeholders run as far as their positions have come, a chunk at a time.
                        arrived(&tokens[..scope], *num_computed_tokens, input.head())
                            > *num_computed_tokens
                    } else if !reading.quiet(spec.per_element) {
                        // It has more to say of what it read.
                        true
                    } else {
                        // Its piece is said: the next position, or, the input over, it pads to a stop.
                        input.head() > reading.consumed
                            || (input.closed() == Some(reading.consumed)
                                && reading.consumed > 0
                                && !reading.stopped)
                    };
                    return ready && main.credit() >= 1 && room;
                }
                // Prefill, or decode of the last sampled token.
                let will_sample = sampling.max_new > 0;
                (!will_sample || main.credit() >= 1) && room
            }
            NodeState::Window(Window { done, .. }) => {
                if *done {
                    return false;
                }
                let (reader, input) = input_of(session, n);
                let Advance::Window { stride, first, .. } =
                    self.steppers[session.steppers[n]].spec.advance
                else {
                    unreachable!()
                };
                let NodeState::Window(Window { consumed, .. }) = &session.nodes[n] else {
                    unreachable!()
                };
                let pending = input.pending(reader);
                // A closed input always gets one last step, so the node can flush and complete.
                (pending >= window_step(stride, first, *consumed) || input.closed().is_some())
                    && main.credit() >= 1
            }
            NodeState::Denoise(Denoise { cond, done, .. }) => {
                // A node that reads streams sees all of them at every step: it waits for every one to close.
                let whole = session.pipeline.nodes[n]
                    .inputs
                    .iter()
                    .all(|&s| session.streams[s].closed().is_some());
                !*done && cond.is_some() && whole && main.credit() >= 1
            }
        }
    }

    fn make_step(
        &mut self,
        id: SessionId,
        n: usize,
        spec: &Manifest,
        room: u32,
    ) -> Option<(StepKind, Resource)> {
        if let Advance::Window {
            stride,
            lookback,
            first,
        } = spec.advance
        {
            let session = &self.sessions[&id];
            let NodeState::Window(Window { consumed, cond, .. }) = &session.nodes[n] else {
                unreachable!()
            };
            let (reader, input) = input_of(session, n);
            let n_pos = input
                .pending(reader)
                .min(window_step(stride, first, *consumed));
            let from = consumed.saturating_sub(lookback).max(input.oldest());
            let to = consumed + n_pos;
            let last = input.closed() == Some(to);
            let elements: Vec<Element> = input.range(from, to).cloned().collect();
            let cond = cond.clone();
            // A stepper that emits pages gets one per fresh position.
            let emit = match spec.emit {
                Some(class) if n_pos > 0 => {
                    match self.arena.alloc_or_evict(class, n_pos as usize) {
                        Ok(p) => p,
                        Err(OutOfMemory) => return None,
                    }
                }
                _ => Vec::new(),
            };
            let res = Resource {
                rows: 1,
                tokens: n_pos.max(1),
                ..Default::default()
            };
            return Some((
                StepKind::Window {
                    elements,
                    from,
                    to,
                    fresh: n_pos,
                    last,
                    emit,
                    cond,
                },
                res,
            ));
        }
        if let Advance::Denoise {
            num_inference_steps,
        } = spec.advance
        {
            let session = &self.sessions[&id];
            // Every stream it reads, whole, one after another.
            let elements: Vec<Element> = session.pipeline.nodes[n]
                .inputs
                .iter()
                .flat_map(|&s| {
                    let input = &session.streams[s];
                    input.range(input.oldest(), input.head()).cloned()
                })
                .collect();
            let session = self.sessions.get_mut(&id).unwrap();
            let NodeState::Denoise(Denoise {
                denoise_step,
                pages,
                cond,
                ..
            }) = &mut session.nodes[n]
            else {
                unreachable!()
            };
            if let Some((class, n_pages)) = spec.state_pages {
                if pages.is_empty() {
                    match self.arena.alloc_or_evict(class, n_pages as usize) {
                        Ok(p) => *pages = p,
                        Err(OutOfMemory) => return None,
                    }
                }
            }
            let kind = StepKind::Denoise {
                denoise_step: *denoise_step,
                num_inference_steps,
                pages: pages.clone(),
                elements,
                cond: cond.clone(),
            };
            let res = Resource {
                rows: 1,
                tokens: 1,
                ..Default::default()
            };
            return Some((kind, res));
        }
        // A node that reads pages takes its positions' from its input before anything is borrowed mutably.
        // With the pages, where a chunk of placeholders ends: as far as the input has come.
        let (read_pages, chunk_end): (Option<Vec<PageId>>, Option<usize>) = {
            let session = &self.sessions[&id];
            match &session.nodes[n] {
                NodeState::Autoregressive(Autoregressive {
                    tokens,
                    num_computed_tokens,
                    reading: Some(reading),
                    ..
                }) => {
                    let (_, input) = input_of(session, n);
                    if let Some(scope) = holes(tokens, *num_computed_tokens, reading) {
                        // The pages of the placeholders in this chunk, in order.
                        let end = (*num_computed_tokens + room as usize).min(arrived(
                            &tokens[..scope],
                            *num_computed_tokens,
                            input.head(),
                        ));
                        let count = |range: &[i32]| range.iter().filter(|&&t| t < 0).count() as u64;
                        let pages = pages_at(
                            input,
                            count(&tokens[..*num_computed_tokens]),
                            count(&tokens[*num_computed_tokens..end]),
                        );
                        (Some(pages), Some(end))
                    } else if spec.per_element == 1 && input.head() > reading.consumed {
                        // One token a position: the page rides with the token.
                        (Some(pages_at(input, reading.consumed, 1)), None)
                    } else {
                        (Some(Vec::new()), None)
                    }
                }
                _ => (None, None),
            }
        };
        let session = self.sessions.get_mut(&id).unwrap();
        let outputs = &session.pipeline.nodes[n].outputs;
        match &mut session.nodes[n] {
            NodeState::Autoregressive(Autoregressive {
                tokens,
                num_computed_tokens,
                pages,
                base,
                state,
                hashes,
                sampling,
                generated,
                reading,
                cond,
                ..
            }) => {
                let (class, tpp) = (spec.kv_class.unwrap(), spec.tokens_per_page);
                if let Some((state_class, n_pages)) = spec.state_pages {
                    if state.is_empty() {
                        match self.arena.alloc_or_evict(state_class, n_pages as usize) {
                            Ok(p) => *state = p,
                            Err(OutOfMemory) => return None,
                        }
                    }
                }
                let embeds = read_pages.unwrap_or_default();
                // Cached KV cannot rebuild recurrent state, nor the pages a step emits for its
                // positions, so such nodes skip the index.  A node that reads a stream does not: its
                // prompt is positions like any other's, and a call with the voice and the persona of one
                // before it finds that call's prompt computed.
                if *num_computed_tokens == 0
                    && pages.is_empty()
                    && spec.state_pages.is_none()
                    && spec.emit.is_none()
                {
                    // First step: reuse any cached prefix.
                    let mut cached = 0;
                    for (i, h) in hashes.iter().enumerate() {
                        let Some((_, ps)) = self.arena.lookup(*h) else {
                            break;
                        };
                        let p = ps[0];
                        self.arena.share(class, p);
                        pages.push(p);
                        cached = (i + 1) * tpp as usize;
                    }
                    // The last token must be recomputed to produce logits.
                    *num_computed_tokens = cached.min(tokens.len().saturating_sub(1));
                }
                // Placeholders run as far as their positions have come (the pages taken above are that far).
                let n_tok = match chunk_end {
                    Some(end) => end - *num_computed_tokens,
                    None => (tokens.len() - *num_computed_tokens).min(room as usize),
                };
                let end = *num_computed_tokens + n_tok;
                // A decode step may run several steps, each sampled token the next one's input.
                let decode =
                    n_tok == 1 && *generated > 0 && end == tokens.len() && reading.is_none();
                let steps = if decode && sampling.repetition_penalty == 1.0 {
                    let mut k = spec.decode_steps.min(sampling.max_new - *generated).max(1);
                    if let Some(&second) = outputs.get(1) {
                        let credit = session.streams[second]
                            .credit()
                            .saturating_sub(spec.emit_extra as u64);
                        k = k.min(credit.max(1) as u32);
                    }
                    k.min(session.streams[outputs[0]].credit().max(1) as u32)
                } else {
                    1
                };
                let need = (end + steps as usize - 1).div_ceil(tpp as usize) - *base / tpp as usize;
                if pages.len() < need {
                    let want = need - pages.len();
                    match self.arena.alloc_or_evict(class, want) {
                        Ok(mut p) => pages.append(&mut p),
                        Err(OutOfMemory) => return None,
                    }
                }
                let emit = match (outputs.len() > 1, spec.emit) {
                    (true, Some(class)) => match self.arena.alloc_or_evict(
                        class,
                        n_tok + steps as usize - 1 + spec.emit_extra as usize,
                    ) {
                        Ok(p) => p,
                        Err(OutOfMemory) => return None,
                    },
                    _ => Vec::new(),
                };
                // A node asked for no tokens (`max_new` 0) runs its prompt and samples nothing; one that
                // reads a stream samples once it has read something.
                let sample = end == tokens.len()
                    && sampling.max_new > 0
                    && reading
                        .as_ref()
                        .is_none_or(|r| r.consumed + embeds.len() as u64 > 0);
                let chunk = tokens[*num_computed_tokens..end].to_vec();
                let positions = n_tok + steps as usize - 1;
                let res = Resource {
                    rows: 1,
                    tokens: positions as u64,
                    tokens_ctx: (positions * (end - *base)) as u64,
                    // What the step reads: the positions it still has, from `base`, not every one it ever made.
                    state_bytes: spec.state_bytes_per_token * (*num_computed_tokens - *base) as u64,
                };
                // A chunk that lays positions out from what came before: the prompt, or an element's
                // placeholders, of a node that reads pages.
                let prompt_chunk = reading.as_ref().is_some_and(|r| {
                    *num_computed_tokens < r.prompt || chunk.iter().any(|&t| t < 0)
                });
                let context = if prompt_chunk {
                    tokens[..*num_computed_tokens].to_vec()
                } else if sample && sampling.repetition_penalty != 1.0 {
                    distinct(&tokens[..*num_computed_tokens])
                } else {
                    Vec::new()
                };
                let kind = StepKind::Autoregressive {
                    tokens: chunk,
                    start: *num_computed_tokens as u64,
                    pages: pages.clone(),
                    base: *base as u64,
                    state: state.clone(),
                    embeds,
                    sample,
                    sampling: sampling.clone(),
                    generated: *generated,
                    warmup: reading.as_ref().map_or(0, |f| f.warmup),
                    emit,
                    decode_steps: steps,
                    context,
                    cond: cond.clone(),
                };
                Some((kind, res))
            }
            NodeState::Window(Window { .. }) | NodeState::Denoise(Denoise { .. }) => {
                unreachable!("handled above")
            }
        }
    }

    /// Undo page allocation of a step that did not make it into the batch.
    fn unmake_step(&mut self, id: SessionId, n: usize, kind: &StepKind) {
        let session = self.sessions.get_mut(&id).unwrap();
        let spec = &self.steppers[session.steppers[n]].spec;
        if let Some(class) = spec.emit {
            self.arena.free_all(class, emit_pages(kind));
        }
        if let StepKind::Autoregressive { .. } = kind {
            let (class, tpp) = (spec.kv_class.unwrap(), spec.tokens_per_page);
            if let NodeState::Autoregressive(Autoregressive {
                num_computed_tokens,
                pages,
                base,
                ..
            }) = &mut session.nodes[n]
            {
                let need = num_computed_tokens.div_ceil(tpp as usize) - *base / tpp as usize;
                for p in pages.drain(need..) {
                    self.arena.free(class, p);
                }
            }
        }
    }
}
