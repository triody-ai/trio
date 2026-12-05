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
        session.nodes[n].batches_after(spec) * (self.period(session.steppers[n]) * 1e9) as u64
    }

    /// Position of reader `m`'s outputs that position `pos` of its input goes into.
    fn out_of(&self, session: &Session, m: usize, pos: u64) -> u64 {
        let stepper = &self.steppers[session.steppers[m]];
        let main = &session.streams[session.pipeline.nodes[m].outputs[0]];
        session.nodes[m].out_of(&stepper.spec, main, pos, stepper.made)
    }

    /// Position of node `n`'s input that its step producing output position `pos` consumes.
    fn in_of(&self, session: &Session, n: usize, pos: u64) -> u64 {
        let spec = &self.steppers[session.steppers[n]].spec;
        let main = &session.streams[session.pipeline.nodes[n].outputs[0]];
        session.nodes[n].in_of(spec, main, pos)
    }
}
