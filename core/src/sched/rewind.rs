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
                    && r.nodes
                        .iter()
                        .any(|s| matches!(s, NodeState::Autoregressive { pages, .. } if !pages.is_empty()))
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
                        .all(|s| !matches!(s, NodeState::Autoregressive { reading: Some(_), .. }))
                    && r.nodes
                        .iter()
                        .any(|s| matches!(s, NodeState::Autoregressive { num_computed_tokens, .. } if *num_computed_tokens > 0))
            })
            .max_by_key(|(_, r)| r.seq)
            .map(|(&id, _)| id);
        let Some(id) = victim else { return false };
        self.counts.preemptions += 1;
        let session = self.sessions.get_mut(&id).unwrap();
        for (n, state) in session.nodes.iter_mut().enumerate() {
            if let NodeState::Autoregressive {
                num_computed_tokens,
                pages,
                base,
                state: resident,
                indexed,
                ..
            } = state
            {
                let spec = &self.steppers[session.steppers[n]].spec;
                let class = spec.kv_class.unwrap();
                for p in pages.drain(..) {
                    self.arena.free(class, p);
                }
                if let Some((state_class, _)) = spec.state_pages {
                    for p in resident.drain(..) {
                        self.arena.free(state_class, p);
                    }
                }
                *num_computed_tokens = 0;
                *base = 0;
                *indexed = 0;
            }
        }
        true
    }

    /// Drop stream `s` from `pos` on and roll back its writer and the nodes
    /// downstream of it.  Autoregressive nodes keep their tokens before `pos`
    /// and resume generating from there.
    /// Date stream `s` of session `id`: from now on its positions are due by `clock`.  `open` dates a stream
    /// whose time is known when the session comes in; a stream the world gives tells its time only when the
    /// world starts giving it (a call's microphone, at its first frame), and is dated then.
    pub fn clock(&mut self, id: SessionId, s: usize, clock: Clock) -> Result<(), String> {
        let session = self.sessions.get_mut(&id).ok_or("unknown session")?;
        let pipeline = &session.pipeline;
        if pipeline
            .writer(s)
            .is_some_and(|n| pipeline.nodes[n].outputs[0] != s)
        {
            return Err(format!(
                "a clock dates {}, which is neither given nor a node's first output",
                pipeline.streams[s].name
            ));
        }
        session.streams[s].clock = Some(clock);
        Ok(())
    }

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
            NodeState::Autoregressive {
                reading: Some(_), ..
            } => return Err("cannot truncate a node that reads pages".into()),
            NodeState::Denoise { .. } => return Err("cannot truncate a denoising node".into()),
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
        let main = session.pipeline.nodes[n].outputs[0];
        let dropped = session.streams[main].truncate(pos);
        let head = session.streams[main].head();
        self.release_elements(dropped);
        let session = self.sessions.get_mut(&id).unwrap();
        let spec = self.steppers[session.steppers[n]].spec.clone();
        match &mut session.nodes[n] {
            NodeState::Autoregressive {
                tokens,
                num_computed_tokens,
                pages,
                base,
                state,
                indexed,
                hashes,
                generated,
                done,
                ..
            } => {
                // Output position p is generated token p.
                let prompt = tokens.len() - *generated as usize;
                let keep = prompt + head as usize;
                tokens.truncate(keep);
                hashes.truncate(keep / spec.tokens_per_page as usize);
                *generated = head as u32;
                // The kept last token is re-run to regenerate its logits.
                *num_computed_tokens = (*num_computed_tokens).min(keep - 1);
                if let Some((state_class, _)) = spec.state_pages {
                    // Recurrent state cannot be rewound: recompute from the start.
                    *num_computed_tokens = 0;
                    for p in state.drain(..) {
                        self.arena.free(state_class, p);
                    }
                }
                let (class, tpp) = (spec.kv_class.unwrap(), spec.tokens_per_page);
                if *num_computed_tokens < *base {
                    // Before what a context bound kept: from the start again.
                    *num_computed_tokens = 0;
                    *base = 0;
                    for p in pages.drain(..) {
                        self.arena.free(class, p);
                    }
                }
                let need = num_computed_tokens.div_ceil(tpp as usize) - *base / tpp as usize;
                *indexed = (*indexed).min(need);
                for p in pages.drain(need..) {
                    self.arena.free(class, p);
                }
                *done = false;
            }
            NodeState::Window { consumed, done, .. } => {
                *consumed = (*consumed).min(head);
                *done = false;
            }
            NodeState::Denoise { .. } => unreachable!("refused by rewindable"),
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
