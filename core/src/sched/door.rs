//! The door: a session is opened or refused, and what it is given comes in through here.

use super::*;

impl Scheduler {
    /// Let at most `sessions` be open at once; None, as many as come.  The ones open stay.
    pub fn hold(&mut self, sessions: Option<usize>) {
        self.max_sessions = sessions;
    }

    /// Shut the door, for good: every `open` from here on is refused, and the sessions open run to their
    /// end.  A scheduler that is leaving empties itself this way.
    pub fn shut(&mut self) {
        self.shut = true;
    }

    /// Sessions the door would still let in by their number, where that is bounded: none once it has shut.
    pub fn room(&self) -> Option<usize> {
        match (self.shut, self.max_sessions) {
            (true, _) => Some(0),
            (false, most) => most.map(|most| most.saturating_sub(self.sessions.len())),
        }
    }

    /// The door: whether `session` may join the ones that are open, and if not, why.
    ///
    /// A session whose input is whole can wait for what it needs: it is let in, and takes its memory as its
    /// steps are packed.  One the world is still feeding cannot: a frame of microphone comes when it comes,
    /// and a session that could not grow then would fail then, or take a neighbour's pages.  So it is let in
    /// only if its pages are there with everything the sessions open may still take (`owed`), and from then on
    /// no session the door let in is short of memory for another's sake.
    ///
    /// Nor can it wait for time.  The world's clock has a beat, the time between two steps it asks for
    /// (`beat`), and in a beat every session's step has to run through every stepper once (`round`).  A
    /// session with which the round is predicted not to fit would fall behind a little more every beat, and
    /// take every other with it: it is not let in.  This is what the cost model can foresee, a machine with
    /// no time left; it does not foresee a step that stalls, and where it has no samples it foresees nothing.
    fn admit(&self, session: &Session) -> Result<(), Refusal> {
        if self.shut {
            return Err(Refusal::Closing);
        }
        if self.room() == Some(0) {
            return Err(Refusal::Sessions);
        }
        if fed(session) {
            let open = || self.sessions.values().chain([session]);
            let owed: Vec<(ClassId, usize)> = open().flat_map(|s| self.owed(s)).collect();
            if !self.arena.fits(&owed) {
                return Err(Refusal::Memory);
            }
            let beat = open().filter_map(|s| self.beat(s)).min();
            if let (Some(beat), Some(round)) = (beat, self.round(session)) {
                if (round * 1e9) as u64 + HOLD_GUARD_NS > beat {
                    return Err(Refusal::Late);
                }
            }
        }
        Ok(())
    }

    /// The time between two steps the world's clock asks of `session`, less the clock's lead: a stream the
    /// client gives, open and dated, brings a step's worth of positions to each of its readers that often.
    /// None when no such stream has a clock (yet: a call's is set at its first frame).
    fn beat(&self, session: &Session) -> Option<u64> {
        given(session)
            .filter_map(|s| {
                let clock = session.streams[s].clock?;
                let positions = session
                    .pipeline
                    .readers(s)
                    .filter_map(|n| match self.steppers[session.steppers[n]].spec.advance {
                        Advance::Window { stride, .. } => Some(stride),
                        Advance::Autoregressive => Some(1),
                        Advance::Denoise { .. } => None, // it reads a stream once it has closed
                    })
                    .min()?;
                Some(((positions as f64 * 1e9 / clock.rate) as u64).saturating_sub(clock.lead_ns))
            })
            .min()
    }

    /// Seconds a round is predicted to take with `session` in it: a step of each stepper the session runs
    /// through, with a row of every node that is open on it and of the session's own.  None where a stepper
    /// has no prediction yet.
    fn round(&self, session: &Session) -> Option<f64> {
        let mut rows = vec![Resource::default(); self.steppers.len()];
        for s in self.sessions.values().chain([session]) {
            for (n, node) in s.nodes.iter().enumerate().filter(|(_, node)| !node.done()) {
                rows[s.steppers[n]] += steady(&self.steppers[s.steppers[n]].spec, node);
            }
        }
        let mut through = session.steppers.clone();
        through.sort_unstable();
        through.dedup();
        through
            .into_iter()
            .map(|stepper| self.steppers[stepper].predict(rows[stepper]))
            .sum()
    }

    /// Pages `session` may still take, by class, wherever a manifest bounds what a node holds: a window of KV,
    /// resident state, a stream of pages no longer than its buffer.  A node that keeps every position it
    /// computes has no bound, and is owed nothing.
    fn owed(&self, session: &Session) -> Vec<(ClassId, usize)> {
        let mut owed = Vec::new();
        for (n, node) in session.nodes.iter().enumerate() {
            let spec = &self.steppers[session.steppers[n]].spec;
            let outputs = &session.pipeline.nodes[n].outputs;
            let (kv, state, emits) = match node {
                NodeState::Autoregressive(Autoregressive {
                    tokens,
                    pages,
                    state,
                    generated,
                    sampling,
                    reading,
                    ..
                }) => {
                    let prompt = prompt_of(tokens, *generated, reading);
                    (
                        kv_bound(spec, prompt, sampling.max_new as usize)
                            .map(|most| (spec.kv_class.unwrap(), most.saturating_sub(pages.len()))),
                        state.len(),
                        outputs.get(1),
                    )
                }
                NodeState::Denoise(Denoise { pages, .. }) => (None, pages.len(), None),
                NodeState::Window(Window { .. }) => (None, 0, outputs.first()),
            };
            owed.extend(kv);
            if let Some((class, most)) = spec.state_pages {
                owed.push((class, (most as usize).saturating_sub(state)));
            }
            // What is in the stream already is counted again: a buffer's worth is little, and this errs to no.
            if let (Some(class), Some(&s)) = (spec.emit, emits) {
                owed.push((class, session.pipeline.streams[s].buffer as usize));
            }
        }
        owed
    }

    #[allow(clippy::too_many_arguments)]
    /// Open a session, if it can run and the door lets it in.  `prompts[n]` is node `n`'s prompt (for a node that
    /// reads pages: tokens, with -1 where its input supplies the position);
    /// `conds[n]` is handed to every step of node `n` untouched.  `clocks[s]`
    /// dates stream `s`: the first output of its writer, or a stream the
    /// client gives, whose positions are then due when it says.  `inputs[s]`
    /// is what the client gives on stream `s`, which no node writes, and is
    /// whole; a stream given nothing stays open, and the client `append`s to
    /// it and `close`s it.
    pub fn open(
        &mut self,
        id: SessionId,
        pipeline: Pipeline,
        prompts: HashMap<usize, Payload>,
        sampling: HashMap<usize, SamplingParams>,
        clocks: HashMap<usize, Clock>,
        conds: HashMap<usize, Payload>,
        now_ns: u64,
        inputs: HashMap<usize, Vec<(Payload, u64)>>,
    ) -> Result<(), NotOpened> {
        if self.sessions.contains_key(&id) {
            return Err(format!("session {id} already exists").into());
        }
        let session = self.build(pipeline, prompts, sampling, clocks, conds, now_ns, inputs)?;
        if let Err(why) = self.admit(&session) {
            self.counts.refused[why as usize] += 1;
            return Err(NotOpened::Refused(why));
        }
        self.counts.opened += 1;
        self.sessions.insert(id, session);
        self.next_seq += 1;
        self.order.push_back(id);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    /// The session `open` was asked for, as it stands before its first step; or what is wrong with it.
    fn build(
        &self,
        pipeline: Pipeline,
        prompts: HashMap<usize, Payload>,
        sampling: HashMap<usize, SamplingParams>,
        clocks: HashMap<usize, Clock>,
        conds: HashMap<usize, Payload>,
        now_ns: u64,
        inputs: HashMap<usize, Vec<(Payload, u64)>>,
    ) -> Result<Session, String> {
        pipeline.validate()?;
        let mut steppers = Vec::with_capacity(pipeline.nodes.len());
        let mut nodes = Vec::with_capacity(pipeline.nodes.len());
        for (n, node) in pipeline.nodes.iter().enumerate() {
            let cond = conds.get(&n).cloned();
            let stepper = self
                .stepper(&node.stepper)
                .ok_or_else(|| format!("unknown stepper {}", node.stepper))?;
            let spec = &self.steppers[stepper].spec;
            let reads = !node.inputs.is_empty();
            if node.inputs.len() > 1 && !matches!(spec.advance, Advance::Denoise { .. }) {
                return Err(format!(
                    "node {} reads {} streams: only a denoising node reads more than one",
                    node.name,
                    node.inputs.len()
                ));
            }
            let state = match spec.advance {
                Advance::Autoregressive => {
                    if spec.kv_class.is_none() {
                        return Err(format!("stepper {} has no KV class", node.stepper));
                    }
                    let tpp = spec.tokens_per_page;
                    let (tokens, reading) = match (reads, prompts.get(&n)) {
                        (false, Some(Payload::Tokens(t))) if !t.is_empty() => (t.clone(), None),
                        // Tokens, with -1 where a page of the stream it reads goes, if any: a prompt
                        // may be whole before the first element is read.
                        (true, Some(Payload::Tokens(t))) if !t.is_empty() => (
                            t.clone(),
                            Some(Reading {
                                prompt: t.len(),
                                warmup: t.iter().filter(|&&x| x < 0).count() as u64,
                                consumed: 0,
                                said: 0,
                                stopped: false,
                            }),
                        ),
                        _ => return Err(format!("node {} needs a prompt of tokens", node.name)),
                    };
                    // What the prompt's pages are found by in the index: the stepper, what conditions the
                    // node (a voice, a persona), and the tokens so far.  A placeholder is filled from the
                    // stream the node reads, which the tokens do not say, so the prompt is indexed up to its
                    // first.  A cond of pages is content no one can name (its pages are another's the
                    // moment they are freed), so it is named by when it came, which is nobody else's.
                    let mut seed = DefaultHasher::new();
                    stepper.hash(&mut seed);
                    match &cond {
                        Some(Payload::Tokens(t)) => t.hash(&mut seed),
                        Some(Payload::Bytes(b)) => b.hash(&mut seed),
                        Some(Payload::Pages { pages, .. }) => (pages, now_ns).hash(&mut seed),
                        None => {}
                    }
                    let seed = seed.finish();
                    let plain = tokens.iter().position(|&t| t < 0).unwrap_or(tokens.len());
                    let hashes = block_hashes(&tokens[..plain], tpp as usize, 0, &[], seed);
                    NodeState::Autoregressive(Autoregressive {
                        tokens,
                        num_computed_tokens: 0,
                        pages: Vec::new(),
                        base: 0,
                        state: Vec::new(),
                        indexed: 0,
                        hashes,
                        seed,
                        generated: 0,
                        sampling: sampling.get(&n).cloned().unwrap_or_default(),
                        reading,
                        cond,
                        done: false,
                    })
                }
                Advance::Window { .. } if !reads => {
                    return Err(format!("node {} has no stream to step over", node.name))
                }
                Advance::Window { .. } => NodeState::Window(Window {
                    consumed: 0,
                    cond,
                    done: false,
                }),
                Advance::Denoise { .. } => NodeState::Denoise(Denoise {
                    denoise_step: 0,
                    pages: Vec::new(),
                    cond: cond.or_else(|| prompts.get(&n).cloned()),
                    done: false,
                }),
            };
            steppers.push(stepper);
            nodes.push(state);
        }
        // A step must have room on every further output for its positions and two more (`runnable`): a prompt
        // whose smallest chunk has none would wait forever.  Say so now.
        for (n, node) in pipeline.nodes.iter().enumerate() {
            let spec = &self.steppers[steppers[n]].spec;
            if let (Advance::Autoregressive, Some(Payload::Tokens(t))) =
                (spec.advance, prompts.get(&n))
            {
                let step = (t.len() as u64).min(spec.max_num_batched_tokens as u64)
                    + spec.emit_extra as u64;
                if let Some(&s) = node.outputs[1..]
                    .iter()
                    .find(|&&s| pipeline.streams[s].buffer < step)
                {
                    return Err(format!(
                        "node {} has a prompt of {} tokens, and a step of it would push {} positions on {}, whose buffer is {}",
                        node.name,
                        t.len(),
                        step,
                        pipeline.streams[s].name,
                        pipeline.streams[s].buffer
                    ));
                }
            }
        }
        if let Some(s) = clocks.keys().find(|&&s| {
            pipeline
                .writer(s)
                .is_some_and(|n| pipeline.nodes[n].outputs[0] != s)
        }) {
            return Err(format!(
                "a clock dates {}, which is neither given nor a node's first output",
                pipeline.streams[*s].name
            ));
        }
        if let Some(s) = inputs.keys().find(|&&s| pipeline.writer(s).is_some()) {
            return Err(format!(
                "the client cannot give {}, which a node writes",
                pipeline.streams[*s].name
            ));
        }
        let mut streams = Vec::with_capacity(pipeline.streams.len());
        for (s, spec) in pipeline.streams.iter().enumerate() {
            let readers = pipeline.readers(s).count() + pipeline.outputs.contains(&s) as usize;
            let clock = clocks.get(&s).copied();
            let stream = if pipeline.writer(s).is_some() {
                Stream::new(spec.buffer, readers.max(1), clock)
            } else if let Some(given) = inputs.get(&s).filter(|e| !e.is_empty()) {
                // Given whole: it is all there from the start, whatever its window says.
                let total: u64 = given.iter().map(|(_, len)| len).sum();
                let mut stream = Stream::new(spec.buffer.max(total), readers.max(1), clock);
                for (payload, len) in given {
                    stream.push(payload.clone(), *len).expect("sized for it");
                }
                stream.close();
                stream
            } else {
                // Given nothing yet: the client appends to it as the world comes in, and closes it.
                Stream::new(spec.buffer, readers.max(1), clock)
            };
            streams.push(stream);
        }
        Ok(Session {
            pipeline,
            steppers,
            nodes,
            streams,
            arrival: now_ns,
            seq: self.next_seq,
            failed: false,
        })
    }

    /// The pipeline session `id` runs on.
    pub fn pipeline(&self, id: SessionId) -> Option<&Pipeline> {
        self.sessions.get(&id).map(|r| &r.pipeline)
    }

    /// More of a stream the client gives: `elements`, each a payload and the positions it covers, behind
    /// what is there.  The stream's window bounds how far the client runs ahead of the slowest reader.
    pub fn append(
        &mut self,
        id: SessionId,
        s: usize,
        elements: &[(Payload, u64)],
    ) -> Result<(), String> {
        let (name, stream) = Self::given(self.sessions.get_mut(&id), s)?;
        if stream.closed().is_some() {
            return Err(format!("stream {name} is closed"));
        }
        let total: u64 = elements.iter().map(|(_, len)| len).sum();
        if total > stream.credit() {
            return Err(format!(
                "stream {name} has room for {} positions, not {total}",
                stream.credit()
            ));
        }
        for (payload, len) in elements {
            stream
                .push(payload.clone(), *len)
                .expect("credit was checked");
        }
        Ok(())
    }

    /// Nothing more comes on a stream the client gives: its readers finish what is there and end.
    pub fn close(&mut self, id: SessionId, s: usize) -> Result<(), String> {
        let (name, stream) = Self::given(self.sessions.get_mut(&id), s)?;
        if stream.closed().is_some() {
            return Err(format!("stream {name} is already closed"));
        }
        stream.close();
        Ok(())
    }

    /// Stream `s` of a session, which the client gives: its name and the stream.
    fn given(session: Option<&mut Session>, s: usize) -> Result<(&str, &mut Stream), String> {
        let session = session.ok_or("unknown session")?;
        let name = &session.pipeline.streams[s].name;
        if session.pipeline.writer(s).is_some() {
            return Err(format!(
                "the client cannot give {name}, which a node writes"
            ));
        }
        Ok((name, &mut session.streams[s]))
    }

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

    /// Whether session `id` has read its prompts: it is open, and no node of it is still in one.  What it is
    /// given from then on it answers; before, what it is given waits for the prompt.
    pub fn prompted(&self, id: SessionId) -> bool {
        let read = |s: &Session| !s.failed && !s.nodes.iter().any(NodeState::in_prompt);
        self.sessions.get(&id).is_some_and(read)
    }

    /// End session `id` where it stands.  `how` is the word it is counted over by: whoever ends a session
    /// knows why (its client went, it sat idle), and the scheduler only keeps the tally.
    pub fn abort(&mut self, id: SessionId, how: &str) {
        if let Some(mut session) = self.sessions.remove(&id) {
            self.order.retain(|&r| r != id);
            self.release_all(&mut session);
            self.counts.closed(how);
        }
    }

    pub fn len(&self) -> usize {
        self.sessions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sessions.is_empty()
    }

    /// The events since the last call, handed over at `now_ns`: an output that comes after its time is late
    /// from this moment, and is counted so.
    pub fn drain_events(&mut self, now_ns: u64) -> Vec<Event> {
        let made = std::mem::take(&mut self.events);
        made.into_iter()
            .map(|m| {
                if let Event::Output { stream, .. } = &m.event {
                    self.counts.stream(stream).handed(now_ns, m.due, m.opened);
                }
                m.event
            })
            .collect()
    }
}
