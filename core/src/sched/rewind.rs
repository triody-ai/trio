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
                id != keep
                    && r.nodes.iter().all(NodeState::restartable)
                    && r.nodes.iter().any(NodeState::running)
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
                    && r.nodes.iter().all(NodeState::restartable)
                    && r.nodes.iter().any(NodeState::running)
            })
            .max_by_key(|(_, r)| r.seq)
            .map(|(&id, _)| id);
        let Some(id) = victim else { return false };
        self.counts.preemptions += 1;
        let session = self.sessions.get_mut(&id).unwrap();
        for (n, state) in session.nodes.iter_mut().enumerate() {
            state.forget(&self.steppers[session.steppers[n]].spec, &mut self.arena);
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
        let spec = &self.steppers[session.steppers[n]].spec;
        session.nodes[n].keeps(spec, pos.min(session.streams[s].head()))?;
        self.rewind(id, n, pos);
        Ok(())
    }

    /// Whether node `n` and everything downstream of it can be rewound.  A node that writes more than one stream
    /// is, where its streams advance together, a position on each a step: they are cut at the same position.
    fn rewindable(session: &Session, n: usize) -> Result<(), String> {
        let outputs = &session.pipeline.nodes[n].outputs;
        let head = session.streams[outputs[0]].head();
        if outputs.iter().any(|&s| session.streams[s].head() != head) {
            return Err("cannot truncate a node whose streams do not advance together".into());
        }
        session.nodes[n].rewindable()?;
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
        let made_of = session.nodes[n].made_of(&spec, &session.streams[main], pos);
        let mut dropped = Vec::new();
        for &s in &session.pipeline.nodes[n].outputs {
            dropped.extend(session.streams[s].truncate(pos));
        }
        let head = session.streams[main].head();
        session.lives[n] += 1;
        self.release_elements(dropped);
        let session = self.sessions.get_mut(&id).unwrap();
        let (reader, input) = match session.pipeline.nodes[n].inputs.is_empty() {
            true => (0, None),
            false => {
                let (reader, input) = input_reader(&session.pipeline, n);
                (reader, Some(&mut session.streams[input]))
            }
        };
        session.nodes[n].rewind(head, made_of, &spec, &mut self.arena, input, reader);
        let downstream: Vec<(usize, u64)> = session
            .pipeline
            .downstream(n)
            .map(|m| {
                let spec = &self.steppers[session.steppers[m]].spec;
                let main = &session.streams[session.pipeline.nodes[m].outputs[0]];
                let out = session.nodes[m].made_from(spec, main, head);
                (m, out)
            })
            .collect();
        for (m, out) in downstream {
            self.rewind(id, m, out);
        }
    }
}
