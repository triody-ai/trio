//! Deadlines: what a position is due at, inherited upstream from the clocks.

use super::*;

impl Scheduler {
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

    /// Deadline for producing position `pos` of node `n`'s outputs (they advance together): the earliest
    /// of what depends on it and of what it depends on.  Downstream, a reader's deadline for what it makes
    /// of the position, a period of the reader early, as a listener's clock reaches up through the nodes
    /// before it; upstream, when the input positions the step consumes are due, as a microphone's clock
    /// reaches down through the nodes after it.  One walk, in each direction.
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

    /// Nanoseconds node `n` still runs after its next batch before its next output is made: a denoiser's
    /// steps after this one, a prompt's chunks after this one, a period each.  The output's deadline is
    /// the last batch's; the next batch is due that much sooner, and it is the next batch the scheduler
    /// orders, splits and holds.
    pub(super) fn after_batch(&self, session: &Session, n: usize) -> u64 {
        let spec = &self.steppers[session.steppers[n]].spec;
        let more = match (&session.nodes[n], spec.advance) {
            (
                NodeState::Denoise(Denoise { denoise_step, .. }),
                Advance::Denoise {
                    num_inference_steps,
                },
            ) => num_inference_steps.saturating_sub(denoise_step + 1) as u64,
            (
                NodeState::Autoregressive(Autoregressive {
                    tokens,
                    num_computed_tokens,
                    ..
                }),
                _,
            ) => (tokens.len().saturating_sub(*num_computed_tokens) as u64)
                .div_ceil(spec.max_num_batched_tokens.max(1) as u64)
                .saturating_sub(1),
            _ => 0,
        };
        more * (self.period(session.steppers[n]) * 1e9) as u64
    }

    /// Position of reader `m`'s outputs that position `pos` of its input goes into.
    fn out_of(&self, session: &Session, m: usize, pos: u64) -> u64 {
        let spec = &self.steppers[session.steppers[m]].spec;
        let main = &session.streams[session.pipeline.nodes[m].outputs[0]];
        match (&session.nodes[m], spec.advance) {
            (_, Advance::Window { stride, .. }) => window_out(&session.nodes[m], main, stride, pos),
            // One token a position: the prompt yields output 0, every later position one more.
            (
                NodeState::Autoregressive(Autoregressive {
                    reading: Some(r), ..
                }),
                _,
            ) if spec.per_element == 1 => pos.saturating_sub(u64::from(r.warmup).saturating_sub(1)),
            // What it says of an element comes after what it has said: from its next output on.
            (
                NodeState::Autoregressive(Autoregressive {
                    reading: Some(_), ..
                }),
                _,
            ) => main.head(),
            _ => 0,
        }
    }

    /// Position of node `n`'s input that its step producing output position `pos` consumes: the first it
    /// has not yet, for the next step, since the earliest due of what a step reads binds it.  A node that
    /// takes an element and says a piece of it reads nothing more while it speaks: what it is saying, and
    /// what it has said, is of the element it read last, and is due when that one is.  Dated by the next,
    /// the answer to a second would wait for the second after it.
    fn in_of(&self, session: &Session, n: usize, pos: u64) -> u64 {
        let spec = &self.steppers[session.steppers[n]].spec;
        let main = &session.streams[session.pipeline.nodes[n].outputs[0]];
        match (&session.nodes[n], spec.advance) {
            (_, Advance::Window { stride, .. }) => window_in(&session.nodes[n], main, stride, pos),
            (
                NodeState::Autoregressive(Autoregressive {
                    reading: Some(r), ..
                }),
                _,
            ) => {
                if spec.per_element == 1 {
                    if pos >= main.head() {
                        // One token a position reads one more position for every output further on.
                        r.consumed + (pos - main.head())
                    } else {
                        pos + u64::from(r.warmup).saturating_sub(1)
                    }
                } else if pos >= main.head() && r.quiet(spec.per_element) {
                    r.consumed
                } else {
                    r.consumed.saturating_sub(1)
                }
            }
            _ => 0,
        }
    }
}
