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

    /// A step's output, applied to its session: what is the node's own way's is that way's (`apply` of
    /// `Autoregressive`, `Window`, `Denoise`); what follows for any node is here.
    fn apply(&mut self, step: &Step, out: StepOutput) -> Result<(), String> {
        let id = step.session;
        let n = step.node;
        let spec = self.steppers[self.sessions[&id].steppers[n]].spec.clone();
        let session = self.sessions.get_mut(&id).unwrap();
        let Applied {
            consumed_input,
            finished,
        } = {
            let (node, streams) = (&session.pipeline.nodes[n], &mut session.streams[..]);
            match &mut session.nodes[n] {
                NodeState::Autoregressive(state) => {
                    state.apply(&step.kind, out, &spec, &mut self.arena, node, streams)
                }
                NodeState::Window(state) => {
                    state.apply(&step.kind, out, &spec, &mut self.arena, node, streams)
                }
                NodeState::Denoise(state) => {
                    state.apply(&step.kind, out, &spec, &mut self.arena, node, streams)
                }
            }?
        };
        let mut dropped = Vec::new();
        if let Some(to) = consumed_input {
            let lookback = match spec.advance {
                Advance::Window { lookback, .. } => lookback,
                _ => 0,
            };
            let (reader, input) = input_reader(&session.pipeline, n);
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
