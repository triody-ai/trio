//! Completion: what a batch made is applied to its sessions' streams, or its failure to them.

use super::*;

impl Scheduler {
    /// Batch `batch` started to run at `started_ns`, on the clock it was made by: what it waited since it was
    /// made is the engine's, and goes into what a held batch leaves itself (`StepperState::guard`).  Told
    /// before it completes; a batch the scheduler does not know of is passed over.
    pub fn started(&mut self, batch: u64, started_ns: u64) {
        if let Some(b) = self.batches.get(&batch) {
            let (stepper, made) = (b.stepper, b.made_ns);
            self.steppers[stepper].started(made, started_ns);
        }
    }

    pub fn complete(
        &mut self,
        batch: u64,
        outputs: Vec<StepOutput>,
        elapsed_s: f64,
    ) -> Result<(), String> {
        let l = self.batches.remove(&batch).ok_or("unknown batch")?;
        self.steppers[l.stepper].busy = false;
        self.hold_state(&l, false);
        if outputs.len() != l.steps.len() {
            return Err(format!(
                "batch {batch}: {} steps, {} outputs",
                l.steps.len(),
                outputs.len()
            ));
        }
        let ran = &mut self.steppers[l.stepper];
        match &ran.spec.chunks {
            // A batch of chunks ran as a program, and took what that program takes (`bound`).
            Some(programs) if l.steps.first().is_some_and(|step| step.kind.chunk()) => {
                let program = programs
                    .tokens
                    .iter()
                    .position(|&t| t as u64 >= l.resource.tokens);
                if let Some(i) = program {
                    ran.took[i] = Some(ran.bound(ran.took[i], elapsed_s));
                }
            }
            // Any other is a sample of the cost model.
            _ => {
                let foreseen = ran.predict(l.resource);
                ran.ran(l.resource, elapsed_s, foreseen)
            }
        }
        let ran = &mut self.counts.steppers[l.stepper];
        ran.seconds.observe(elapsed_s);
        ran.rows.observe(l.steps.len() as f64);
        let emit_class = self.steppers[l.stepper].spec.emit;
        if let Some(out) = outputs.iter().find(|o| !o.elements.is_empty()) {
            self.steppers[l.stepper].made = out.elements.iter().map(|&(_, len)| len).sum();
        }
        for (step, out) in l.steps.into_iter().zip(outputs) {
            let lives = |s: &Session| s.lives[step.node] == step.life;
            if !self.sessions.get(&step.session).is_some_and(lives) {
                // Aborted while in flight, or its node taken back or stopped: nothing of its output has a home.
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
            read,
            said,
            consumed_beside,
            finished,
            cut,
        } = {
            let (node, streams) = (&session.pipeline.nodes[n], &mut session.streams[..]);
            session.nodes[n].apply(&step.kind, out, &spec, &mut self.arena, node, streams)?
        };
        let state = &mut self.steppers[session.steppers[n]];
        state.seen.read = state.seen.read.max(read.unwrap_or(0));
        if let Some(said) = said {
            keep(&mut state.seen.said, said, state.knobs.samples);
        }
        let mut dropped = Vec::new();
        if let Some(to) = consumed_input {
            let (reader, input) = input_reader(&session.pipeline, n);
            dropped = session.streams[input].advance(reader, to, spec.advance.lookback());
        }
        if let Some(to) = consumed_beside {
            let s = session.pipeline.nodes[n].inputs[1];
            let reader = session.pipeline.readers(s).position(|m| m == n).unwrap();
            dropped.extend(session.streams[s].advance(reader, to, 0));
        }
        if finished {
            // A done node reads no more: its cursors must not hold their writers back.
            for s in session.pipeline.nodes[n].inputs.clone() {
                let reader = session.pipeline.readers(s).position(|m| m == n).unwrap();
                dropped.extend(session.streams[s].release(reader));
            }
        }
        let main = session.pipeline.nodes[n].outputs[0];
        let told = cut
            .filter(|_| session.pipeline.outputs.contains(&main))
            .map(|pos| (session.pipeline.streams[main].name.clone(), pos));
        self.release_elements(dropped);
        if let Some((stream, pos)) = told {
            self.events.push(
                Event::Cut {
                    session: id,
                    stream,
                    pos,
                }
                .into(),
            );
        }
        self.emit(id);
        Ok(())
    }

    /// Hand client-visible output to the events queue and notice completion.
    pub(super) fn emit(&mut self, id: SessionId) {
        let session = self.sessions.get_mut(&id).unwrap();
        let mut dropped = Vec::new();
        for (i, &o) in session.pipeline.outputs.iter().enumerate() {
            // A stream that closed while its writer goes on closed a stretch, which the client is told once it
            // has all of it; one whose writer is done has ended, and the session's end says so.
            let goes_on = session
                .pipeline
                .writer(o)
                .is_some_and(|w| !session.nodes[w].done());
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
            while s
                .stretch_end(session.told[i])
                .is_some_and(|end| end <= s.cursor(client))
            {
                session.told[i] += 1;
                if goes_on {
                    let stream = session.pipeline.streams[o].name.clone();
                    self.events.push(
                        Event::Paused {
                            session: id,
                            stream,
                        }
                        .into(),
                    );
                }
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
        self.hold_state(&l, false);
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
            session.streams[s].end();
        }
        session.nodes[n].end(spec, &mut self.arena);
        let mut dropped = Vec::new();
        for s in session.pipeline.nodes[n].inputs.clone() {
            let reader = session.pipeline.readers(s).position(|m| m == n).unwrap();
            dropped.extend(session.streams[s].release(reader));
        }
        self.release_elements(dropped);
        self.emit(id);
    }

    /// The stretch node `n` of session `id` was reading is over outside a step: its outputs close, and it
    /// starts over from its prompt when its input opens again.
    pub(super) fn rest(&mut self, id: SessionId, n: usize) {
        let session = self.sessions.get_mut(&id).unwrap();
        let spec = &self.steppers[session.steppers[n]].spec;
        if let Err(why) = session.nodes[n].rest(spec, &mut self.arena) {
            return self.fail(id, why);
        }
        for &s in &session.pipeline.nodes[n].outputs {
            session.streams[s].close();
        }
        self.emit(id);
    }

    pub(super) fn release_elements(&mut self, elems: Vec<Element>) {
        for e in elems {
            if let Payload::Pages { class, pages } = e.payload {
                self.arena.free_all(class, &pages);
            }
        }
    }

    /// A batch in flight holds the resident state its steps write, as long as it is in flight: a session ended
    /// under it (an abort) gives its pages back, and on a worker of its own the step would write into what the
    /// arena had given someone else.
    pub(super) fn hold_state(&mut self, batch: &Batch, hold: bool) {
        let Some((class, _)) = self.steppers[batch.stepper].spec.state_pages else {
            return;
        };
        for step in &batch.steps {
            let (pages, source): (&[_], &[_]) = match &step.kind {
                StepKind::Window { state, .. } => (state, &[]),
                StepKind::Autoregressive { state, restore, .. } if !restore.is_empty() => {
                    (state, restore)
                }
                _ => continue,
            };
            for &p in pages.iter().chain(source) {
                match hold {
                    true => self.arena.share(class, p),
                    false => self.arena.free(class, p),
                }
            }
        }
    }

    pub(super) fn release_all(&mut self, session: &mut Session) {
        for (n, state) in session.nodes.iter_mut().enumerate() {
            let spec = &self.steppers[session.steppers[n]].spec;
            state.free(spec, &mut self.arena);
        }
        for s in &mut session.streams {
            let dropped = s.truncate(0);
            self.release_elements(dropped);
        }
    }
}
