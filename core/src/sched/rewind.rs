//! Preemption and truncation: both take back what was made, and rewind who made it.

use super::*;

impl Scheduler {
    /// Out of memory with nothing to preempt: fail the newest other session that
    /// holds pages (one that reads pages, which preemption cannot restart), or
    /// `keep` itself when it is alone.  Returns whether `keep` survived.
    pub(super) fn evict_for(&mut self, keep: SessionId) -> bool {
        let victim = self
            .sessions
            .iter()
            .filter(|(&id, r)| {
                let decoders = || r.nodes.iter().filter_map(NodeState::autoregressive);
                id != keep
                    && decoders().all(Autoregressive::restartable)
                    && decoders().any(|node| node.num_computed_tokens > 0)
            })
            .max_by_key(|(_, r)| r.seq)
            .map(|(&id, _)| id);
        let id = victim.unwrap_or(keep);
        self.fail(id, "out of memory".into());
        id != keep
    }

    /// Free the KV of the most recently admitted running session other than
    /// `keep`; it restarts from its prompt later.  Requests with a node that
    /// reads pages cannot restart (the pages have been consumed) and are never
    /// victims.  Returns whether anything was preempted.
    pub fn preempt(&mut self, keep: SessionId) -> bool {
        let victim = self
            .sessions
            .iter()
            .filter(|(&id, r)| {
                id != keep
                    && r.nodes
                        .iter()
                        .all(|s| !matches!(s, NodeState::Autoregressive(Autoregressive { reading: Some(_), .. })))
                    && r.nodes
                        .iter()
                        .any(|s| matches!(s, NodeState::Autoregressive(Autoregressive { num_computed_tokens, .. }) if *num_computed_tokens > 0))
            })
            .max_by_key(|(_, r)| r.seq)
            .map(|(&id, _)| id);
        let Some(id) = victim else { return false };
        self.counts.preemptions += 1;
        let session = self.sessions.get_mut(&id).unwrap();
        for (n, state) in session.nodes.iter_mut().enumerate() {
            if let NodeState::Autoregressive(node) = state {
                node.forget(&self.steppers[session.steppers[n]].spec, &mut self.arena);
            }
        }
        true
    }

    /// Drop stream `s` from `pos` on and roll back its writer and the nodes
    /// downstream of it.  Autoregressive nodes keep their tokens before `pos`
    /// and resume generating from there.
    pub fn truncate(&mut self, id: SessionId, s: usize, pos: u64) -> Result<(), String> {
        let session = self.sessions.get(&id).ok_or("unknown session")?;
        let n = session
            .pipeline
            .writer(s)
            .ok_or("cannot truncate a stream the client gives")?;
        // Everything downstream is rewound too: refuse before touching anything.
        Self::rewindable(session, n)?;
        self.rewind(id, n, pos);
        Ok(())
    }

    /// Whether node `n` and everything downstream of it can be rewound.
    fn rewindable(session: &Session, n: usize) -> Result<(), String> {
        if session.pipeline.nodes[n].outputs.len() > 1 {
            return Err("cannot truncate a node that writes more than one stream".into());
        }
        match &session.nodes[n] {
            NodeState::Autoregressive(node) if !node.restartable() => {
                return Err("cannot truncate a node that reads pages".into())
            }
            NodeState::Denoise(_) => return Err("cannot truncate a denoising node".into()),
            _ => {}
        }
        session
            .pipeline
            .downstream(n)
            .try_for_each(|m| Self::rewindable(session, m))
    }

    /// Rewind node `n` to output position `pos`, and the nodes downstream to what that leaves them.
    fn rewind(&mut self, id: SessionId, n: usize, pos: u64) {
        let session = self.sessions.get_mut(&id).unwrap();
        let spec = self.steppers[session.steppers[n]].spec.clone();
        let main = session.pipeline.nodes[n].outputs[0];
        // What a window read to make the positions it keeps, by what it has made so far: asked before they go.
        let made_of = match spec.advance {
            Advance::Window { stride, .. } => {
                window_in(&session.nodes[n], &session.streams[main], stride, pos)
            }
            _ => 0,
        };
        let dropped = session.streams[main].truncate(pos);
        let head = session.streams[main].head();
        session.lives[n] += 1;
        self.release_elements(dropped);
        let session = self.sessions.get_mut(&id).unwrap();
        match (&mut session.nodes[n], spec.advance) {
            (NodeState::Autoregressive(node), _) => node.rewind(head, &spec, &mut self.arena),
            (NodeState::Window(node), Advance::Window { stride, .. }) => {
                let (reader, input) = input_reader(&session.pipeline, n);
                node.rewind(made_of, stride, &mut session.streams[input], reader);
            }
            (NodeState::Window(_), _) => {
                unreachable!("a window node's stepper advances by a window")
            }
            (NodeState::Denoise(_), _) => unreachable!("refused by rewindable"),
        }
        let downstream: Vec<(usize, u64)> = session
            .pipeline
            .downstream(n)
            .map(|m| {
                let out = match self.steppers[session.steppers[m]].spec.advance {
                    Advance::Window { stride, .. } => {
                        let main = &session.streams[session.pipeline.nodes[m].outputs[0]];
                        window_out(&session.nodes[m], main, stride, head)
                    }
                    _ => 0,
                };
                (m, out)
            })
            .collect();
        for (m, out) in downstream {
            self.rewind(id, m, out);
        }
    }
}
