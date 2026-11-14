//! Completion: what a batch made is applied to its sessions' streams, or its failure to them.

use super::*;

impl Scheduler {
    pub fn complete(
        &mut self,
        batch: u64,
        outputs: Vec<StepOutput>,
        elapsed_s: f64,
    ) -> Result<(), String> {
        let l = self.batches.remove(&batch).ok_or("unknown batch")?;
        self.steppers[l.stepper].busy = false;
        if outputs.len() != l.steps.len() {
            return Err(format!(
                "batch {batch}: {} steps, {} outputs",
                l.steps.len(),
                outputs.len()
            ));
        }
        let ran = &mut self.steppers[l.stepper];
        match &ran.spec.chunks {
            // A batch of chunks ran as a program, and took what that program takes: longer than before is
            // believed at once, shorter a little at a time, since it is a bound that is wanted and not a mean.
            Some(programs) if l.steps.first().is_some_and(|step| step.kind.chunk()) => {
                let program = programs
                    .tokens
                    .iter()
                    .position(|&t| t as u64 >= l.resource.tokens);
                if let Some(took) = program.map(|i| &mut ran.took[i]) {
                    *took = Some(took.map_or(elapsed_s, |was| {
                        (was + 0.1 * (elapsed_s - was)).max(elapsed_s)
                    }));
                }
            }
            _ => {
                let ran_as = ran.as_run(l.resource);
                ran.cost.update(ran_as, elapsed_s)
            }
        }
        let ran = &mut self.counts.steppers[l.stepper];
        ran.seconds.observe(elapsed_s);
        ran.rows.observe(l.steps.len() as f64);
        let emit_class = self.steppers[l.stepper].spec.emit;
        for (step, out) in l.steps.into_iter().zip(outputs) {
            if !self.sessions.contains_key(&step.session) {
                // Aborted while in flight: nothing of its output has a home.
                if let Some(class) = emit_class {
                    self.arena.free_all(class, emit_pages(&step.kind));
                }
                continue;
            }
            if let Err(e) = self.apply(&step, out) {
                self.fail(step.session, e);
            }
        }
        Ok(())
    }

    fn apply(&mut self, step: &Step, out: StepOutput) -> Result<(), String> {
        let id = step.session;
        let n = step.node;
        let spec = self.steppers[self.sessions[&id].steppers[n]].spec.clone();
        let session = self.sessions.get_mut(&id).unwrap();
        let main = session.pipeline.nodes[n].outputs[0];
        let second = session.pipeline.nodes[n].outputs.get(1).copied();
        let mut consumed_input: Option<u64> = None;
        let mut finished = false;
        match (&step.kind, &mut session.nodes[n]) {
            (
                StepKind::Autoregressive {
                    tokens: chunk,
                    embeds,
                    sample,
                    emit,
                    decode_steps: steps,
                    ..
                },
                NodeState::Autoregressive(Autoregressive {
                    tokens,
                    num_computed_tokens,
                    pages,
                    base,
                    state,
                    indexed,
                    hashes,
                    seed,
                    generated,
                    sampling,
                    reading,
                    done,
                    ..
                }),
            ) => {
                // What each sampled position carries: its token first, then what rides with it.
                let (sampled, extras): (Vec<Vec<i32>>, _) = match out {
                    StepOutput::Token(t) => (vec![vec![t]], Vec::new()),
                    StepOutput::Position(values) if !values.is_empty() => {
                        (vec![values], Vec::new())
                    }
                    StepOutput::Position(_) => return Err("an empty position".into()),
                    StepOutput::TokenAnd(t, extras) => (vec![vec![t]], extras),
                    StepOutput::Tokens(ts, extras) => {
                        (ts.into_iter().map(|t| vec![t]).collect(), extras)
                    }
                    StepOutput::Elements(extras) => (Vec::new(), extras),
                    StepOutput::Nothing => (Vec::new(), Vec::new()),
                };
                // The step num_computed_tokens the chunk and each sampled token but the last, as the next one's input.
                *num_computed_tokens += chunk.len() + sampled.len().saturating_sub(1);
                // Until the extras are pushed, the step's emit pages are ours to give back.
                let checked = (|| -> Result<(), &'static str> {
                    if *sample == sampled.is_empty() {
                        return Err(if *sample {
                            "expected a token"
                        } else {
                            "unexpected token"
                        });
                    }
                    if sampled.len() > *steps as usize {
                        return Err("more tokens than the step's steps");
                    }
                    if sampled.len() as u64 > session.streams[main].credit() {
                        return Err("output window full");
                    }
                    let total: u64 = extras.iter().map(|(_, len)| len).sum();
                    match second {
                        None if !extras.is_empty() => {
                            return Err("node has no second output for extra elements")
                        }
                        Some(s) if total > session.streams[s].credit() => {
                            return Err("second output window full")
                        }
                        _ => {}
                    }
                    Ok(())
                })();
                if let Some(class) = spec.emit {
                    let used: Vec<PageId> = extras
                        .iter()
                        .filter_map(|(p, _)| match p {
                            Payload::Pages { pages, .. } => Some(pages.clone()),
                            _ => None,
                        })
                        .flatten()
                        .collect();
                    let back: Vec<PageId> = emit
                        .iter()
                        .copied()
                        .filter(|p| checked.is_err() || !used.contains(p))
                        .collect();
                    self.arena.free_all(class, &back);
                }
                checked?;
                for (payload, len) in extras {
                    session.streams[second.unwrap()]
                        .push(payload, len)
                        .expect("credit was checked");
                }
                if let Some(f) = reading.as_mut() {
                    // Every page the step took is an input position consumed, and a new piece to say.
                    if !embeds.is_empty() {
                        f.consumed += embeds.len() as u64;
                        f.said = 0;
                        f.stopped = false;
                    }
                    consumed_input = Some(f.consumed);
                }
                // Over when it has nothing left to say and nothing left to read: a node that reads a
                // stream stops at a stop token until the stream brings more, and ends once it closed.
                let drained = match (&session.pipeline.nodes[n].inputs[..], reading.as_ref()) {
                    ([s, ..], Some(f)) => session.streams[*s].closed() == Some(f.consumed),
                    _ => true,
                };
                let mut over = false;
                for values in sampled {
                    let t = values[0];
                    tokens.push(t);
                    *generated += 1;
                    let tpp = spec.tokens_per_page;
                    if reading.is_none() {
                        let from = tokens.len() - 1;
                        let more = block_hashes(tokens, tpp as usize, from, hashes, *seed);
                        hashes.extend(more);
                    }
                    session.streams[main]
                        .push(Payload::Tokens(values), 1)
                        .map_err(|_| "output window full")?;
                    let stop = sampling.eos.contains(&t);
                    if let Some(f) = reading.as_mut() {
                        f.said += 1;
                        f.stopped |= stop;
                    }
                    if (stop && drained) || *generated >= sampling.max_new {
                        over = true;
                        break; // what a batch of several steps sampled past the end is not the answer's
                    }
                    if stop {
                        break; // its piece is said: a batch of several steps may not go on past it
                    }
                }
                // A node asked for no tokens is over once its whole prompt has run.
                over |= sampling.max_new == 0 && *num_computed_tokens == tokens.len();
                if over {
                    *done = true;
                    finished = true;
                    for &s in &session.pipeline.nodes[n].outputs {
                        session.streams[s].close();
                    }
                }
                // Publish newly completed blocks.
                let (class, tpp) = (spec.kv_class.unwrap(), spec.tokens_per_page);
                let full = *num_computed_tokens / tpp as usize;
                // Blocks that have a name (a node that reads a stream has them for its prompt only), and
                // while the node still holds its first page: once its window has moved, its pages are no
                // longer where their blocks say.
                while *indexed < full.min(hashes.len())
                    && spec.state_pages.is_none()
                    && spec.emit.is_none()
                    && *base == 0
                {
                    self.arena
                        .insert(hashes[*indexed], class, &pages[*indexed..*indexed + 1]);
                    *indexed += 1;
                }
                if *done {
                    for p in pages.drain(..) {
                        self.arena.free(class, p);
                    }
                    if let Some((state_class, _)) = spec.state_pages {
                        for p in state.drain(..) {
                            self.arena.free(state_class, p);
                        }
                    }
                } else if spec.sliding_window > 0 {
                    // The next step, at position `num_computed_tokens`, attends to the `context` positions ending
                    // with its own: the pages wholly before those go back.
                    let tpp = tpp as usize;
                    let first = (*num_computed_tokens + 1)
                        .saturating_sub(spec.sliding_window as usize)
                        / tpp;
                    let have = *base / tpp;
                    for p in pages.drain(..first.saturating_sub(have)) {
                        self.arena.free(class, p);
                    }
                    *base = first.max(have) * tpp;
                }
            }
            (
                StepKind::Window { to, last, emit, .. },
                NodeState::Window(Window { consumed, done, .. }),
            ) => {
                *consumed = *to;
                let elems = match out {
                    StepOutput::Elements(e) => Ok(e),
                    _ => Err("expected elements"),
                };
                let total: u64 = elems
                    .as_ref()
                    .map_or(0, |e| e.iter().map(|(_, len)| len).sum());
                let checked = elems.and_then(|e| {
                    if total > session.streams[main].credit() {
                        Err("output window full")
                    } else {
                        Ok(e)
                    }
                });
                if let Some(class) = spec.emit {
                    let used: Vec<PageId> = checked
                        .as_ref()
                        .map(|e| {
                            e.iter()
                                .filter_map(|(p, _)| match p {
                                    Payload::Pages { pages, .. } => Some(pages.clone()),
                                    _ => None,
                                })
                                .flatten()
                                .collect()
                        })
                        .unwrap_or_default();
                    let back: Vec<PageId> =
                        emit.iter().copied().filter(|p| !used.contains(p)).collect();
                    self.arena.free_all(class, &back);
                }
                for (payload, len) in checked? {
                    session.streams[main]
                        .push(payload, len)
                        .expect("credit was checked");
                }
                if *last {
                    *done = true;
                    finished = true;
                    session.streams[main].close();
                }
                consumed_input = Some(*to);
            }
            (
                StepKind::Denoise { .. },
                NodeState::Denoise(Denoise {
                    denoise_step,
                    pages,
                    cond,
                    done,
                }),
            ) => {
                *denoise_step += 1;
                let Advance::Denoise {
                    num_inference_steps,
                } = spec.advance
                else {
                    unreachable!()
                };
                let last = *denoise_step >= num_inference_steps;
                let elems = match out {
                    StepOutput::Elements(elems) => elems,
                    _ => Vec::new(),
                };
                // The state is the output: on its last step a denoiser hands its state pages to the stream
                // rather than copying them into new ones.  Before that they are still being denoised.
                let handed: Vec<PageId> = match spec.state_pages {
                    Some((class, _)) => elems
                        .iter()
                        .filter_map(|(p, _)| match p {
                            Payload::Pages {
                                class: c,
                                pages: ps,
                            } if *c == class => Some(ps),
                            _ => None,
                        })
                        .flatten()
                        .copied()
                        .collect(),
                    None => Vec::new(),
                };
                if handed.iter().any(|p| !pages.contains(p)) {
                    return Err("a denoiser can hand on only its own state".into());
                }
                if !handed.is_empty() && !last {
                    return Err("a denoiser hands its state on only at its last step".into());
                }
                if elems.iter().map(|(_, len)| len).sum::<u64>() > session.streams[main].credit() {
                    return Err("output window full".into());
                }
                // From here the stream owns what was handed: the node must not free it too.
                pages.retain(|p| !handed.contains(p));
                for (payload, len) in elems {
                    session.streams[main]
                        .push(payload, len)
                        .expect("credit was checked");
                }
                if last {
                    *done = true;
                    finished = true;
                    *cond = None;
                    session.streams[main].close();
                    if let Some((class, _)) = spec.state_pages {
                        for p in pages.drain(..) {
                            self.arena.free(class, p);
                        }
                    }
                }
            }
            _ => return Err("step kind does not match node state".into()),
        }
        let mut dropped = Vec::new();
        if let Some(to) = consumed_input {
            let lookback = match spec.advance {
                Advance::Window { lookback, .. } => lookback,
                _ => 0,
            };
            let (reader, input) = input_reader(session, n);
            dropped = session.streams[input].advance(reader, to, lookback);
        }
        if finished {
            // A done node reads no more: its cursors must not hold their writers back.
            for s in session.pipeline.nodes[n].inputs.clone() {
                let reader = session.pipeline.readers(s).position(|m| m == n).unwrap();
                dropped.extend(session.streams[s].release(reader));
            }
        }
        self.release_elements(dropped);
        self.emit(id);
        Ok(())
    }

    /// Hand client-visible output to the events queue and notice completion.
    fn emit(&mut self, id: SessionId) {
        let session = self.sessions.get_mut(&id).unwrap();
        let mut dropped = Vec::new();
        for &o in &session.pipeline.outputs {
            let client = session.pipeline.readers(o).count();
            let s = &mut session.streams[o];
            let elems: Vec<ElementOut> = s
                .read(client)
                .map(|e| ElementOut {
                    pos: e.pos,
                    len: e.len,
                    payload: e.payload.clone(),
                })
                .collect();
            if let Some(last) = elems.last() {
                let end = last.pos + last.len;
                dropped.extend(s.advance(client, end, 0));
            }
            for element in elems {
                self.events.push(Made {
                    due: s.clock.map(|c| c.time_ns(element.pos)),
                    opened: (element.pos == 0).then_some(session.arrival),
                    event: Event::Output {
                        session: id,
                        stream: session.pipeline.streams[o].name.clone(),
                        element,
                    },
                });
            }
        }
        let finished = session.nodes.iter().all(NodeState::done);
        self.release_elements(dropped);
        if finished {
            let mut session = self.sessions.remove(&id).unwrap();
            self.order.retain(|&r| r != id);
            self.release_all(&mut session);
            self.events.push(Event::Finished { session: id }.into());
            self.counts.closed("finished");
        }
    }

    /// A batch that could not be executed: every session in it fails.
    pub fn fail_batch(&mut self, batch: u64, reason: &str) -> Result<(), String> {
        let l = self.batches.remove(&batch).ok_or("unknown batch")?;
        self.steppers[l.stepper].busy = false;
        let mut seen = Vec::new();
        for step in &l.steps {
            if let Some(class) = self.steppers[l.stepper].spec.emit {
                self.arena.free_all(class, emit_pages(&step.kind));
            }
            if !seen.contains(&step.session) {
                seen.push(step.session);
                self.fail(step.session, reason.to_string());
            }
        }
        Ok(())
    }

    pub(super) fn fail(&mut self, id: SessionId, reason: String) {
        if let Some(mut session) = self.sessions.remove(&id) {
            self.order.retain(|&r| r != id);
            self.release_all(&mut session);
            self.events.push(
                Event::Failed {
                    session: id,
                    reason,
                }
                .into(),
            );
            self.counts.closed("failed");
        }
    }

    /// Node `n` of session `id` is over outside a step: its outputs close, its pages go back, and it
    /// holds nothing of its input back.
    pub(super) fn finish(&mut self, id: SessionId, n: usize) {
        let session = self.sessions.get_mut(&id).unwrap();
        let spec = &self.steppers[session.steppers[n]].spec;
        for &s in &session.pipeline.nodes[n].outputs {
            session.streams[s].close();
        }
        match &mut session.nodes[n] {
            NodeState::Autoregressive(Autoregressive {
                pages, state, done, ..
            }) => {
                *done = true;
                let class = spec.kv_class.unwrap();
                for p in pages.drain(..) {
                    self.arena.free(class, p);
                }
                if let Some((state_class, _)) = spec.state_pages {
                    for p in state.drain(..) {
                        self.arena.free(state_class, p);
                    }
                }
            }
            NodeState::Window(Window { done, .. }) | NodeState::Denoise(Denoise { done, .. }) => {
                *done = true
            }
        }
        let mut dropped = Vec::new();
        for s in session.pipeline.nodes[n].inputs.clone() {
            let reader = session.pipeline.readers(s).position(|m| m == n).unwrap();
            dropped.extend(session.streams[s].release(reader));
        }
        self.release_elements(dropped);
        self.emit(id);
    }

    pub(super) fn release_elements(&mut self, elems: Vec<Element>) {
        for e in elems {
            if let Payload::Pages { class, pages } = e.payload {
                self.arena.free_all(class, &pages);
            }
        }
    }

    pub(super) fn release_all(&mut self, session: &mut Session) {
        for (n, state) in session.nodes.iter_mut().enumerate() {
            let spec = &self.steppers[session.steppers[n]].spec;
            match state {
                NodeState::Autoregressive(Autoregressive { pages, state, .. }) => {
                    let class = spec.kv_class.unwrap();
                    for p in pages.drain(..) {
                        self.arena.free(class, p);
                    }
                    if let Some((state_class, _)) = spec.state_pages {
                        for p in state.drain(..) {
                            self.arena.free(state_class, p);
                        }
                    }
                }
                NodeState::Denoise(Denoise { pages, .. }) => {
                    if let Some((class, _)) = spec.state_pages {
                        for p in pages.drain(..) {
                            self.arena.free(class, p);
                        }
                    }
                }
                NodeState::Window(Window { .. }) => {}
            }
        }
        for s in &mut session.streams {
            let dropped = s.truncate(0);
            self.release_elements(dropped);
        }
    }
}
