//! The door: a session is opened or refused, and what it is given comes in through here.

use super::*;

impl Scheduler {
    /// Shut the door, for good: every `open` from here on is refused, and the sessions open run to their
    /// end.  A scheduler that is leaving empties itself this way.
    pub fn shut(&mut self) {
        self.shut = true;
    }

    /// Sessions the door would still let in by their number, where that is bounded: the fewest of what each
    /// stepper has room for (`room_in`); none once it has shut.
    pub fn room(&self) -> Option<usize> {
        if self.shut {
            return Some(0);
        }
        (0..self.steppers.len())
            .filter_map(|s| self.room_in(s))
            .min()
    }

    /// Sessions through `stepper` the door would still let in, where that is bounded: by what its knobs hold
    /// it to (`Knobs::sessions`) and what it has slots for (`Manifest::slots`), the fewer, less the sessions
    /// open through it.  One session more would find no slot at its first step.  Each stepper's own: a
    /// session that does not run through a stepper takes none of its room.
    pub fn room_in(&self, stepper: StepperId) -> Option<usize> {
        let s = &self.steppers[stepper];
        let slots = Some(s.spec.slots as usize).filter(|&n| n > 0);
        let most = slots.into_iter().chain(s.knobs.sessions).min()?;
        let open = self
            .sessions
            .values()
            .filter(|o| o.steppers.contains(&stepper))
            .count();
        Some(most.saturating_sub(open))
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
    /// (`beat`), and in a beat every session's step has to run through every stepper once (`round`): the
    /// steppers of a worker one after another, the workers at once.  A session with which the round is
    /// predicted not to fit would fall behind a little more every beat, and take every other with it: it is
    /// not let in.  This is what the cost model can foresee, a machine with no time left; it does not
    /// foresee a step that stalls, and where it has no samples it foresees nothing.
    fn admit(&self, session: &Session) -> Result<(), Refusal> {
        if self.shut {
            return Err(Refusal::Closing);
        }
        let through = || session.steppers.iter().copied();
        if through().any(|s| self.room_in(s) == Some(0)) {
            return Err(Refusal::Sessions);
        }
        if fed(session) {
            let open = || self.sessions.values().chain([session]);
            let owed: Vec<(ClassId, usize)> = open().flat_map(|s| self.owed(s)).collect();
            if !self.arena.fits(&owed) {
                return Err(Refusal::Memory);
            }
            let beat = open().filter_map(|s| self.beat(s)).min();
            if through().all(|s| self.steppers[s].knobs.admit_late) {
                return Ok(());
            }
            if let (Some(beat), Some(round)) = (beat, self.round(session)) {
                if (round * 1e9) as u64 > beat {
                    return Err(Refusal::Late);
                }
            }
        }
        Ok(())
    }

    /// The time between two steps the world's clock asks of `session`, less the clock's lead: a stream the
    /// client gives, open and dated, brings a step's worth of positions to each of its readers that often; and
    /// a dated stream a node writes asks a step's worth of it that often (a conversation says a position a
    /// step, a decoder what it read: a video's blocks, played at their rate).  None when no such stream has a
    /// clock (yet: a call's is set at its first frame).
    fn beat(&self, session: &Session) -> Option<u64> {
        let heard = given(session).filter_map(|s| {
            let clock = session.streams[s].clock?;
            let positions = session
                .pipeline
                .readers(s)
                .filter_map(|n| self.steppers[session.steppers[n]].spec.advance.positions())
                .min()?;
            Some(((positions as f64 * 1e9 / clock.rate) as u64).saturating_sub(clock.lead_ns))
        });
        let said = session
            .pipeline
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(n, node)| {
                let positions = self.steppers[session.steppers[n]]
                    .spec
                    .advance
                    .positions()?;
                let clock = session.streams[node.outputs[0]].clock?;
                Some(((positions as f64 * 1e9 / clock.rate) as u64).saturating_sub(clock.lead_ns))
            });
        heard.chain(said).min()
    }

    /// Seconds a round is predicted to take with `session` in it: a beat of each stepper the session runs
    /// through (`foresee`), with a row of every node that is open on it and of the session's own, each at all
    /// the context it will ever keep: a call is let in for the whole of it, its time as its memory is.  The
    /// steppers of a worker take turns and their batches add up, and so does what each may take over its
    /// prediction (`jitter`), as variances do, one batch's being nothing to another's; workers run at once,
    /// and the round is the longest's.  None where a stepper has no prediction yet.
    fn round(&self, session: &Session) -> Option<f64> {
        let mut workers: HashMap<u32, (f64, f64)> = HashMap::new();
        for beat in self.foresee(session)? {
            let (sum, spread) = workers
                .entry(self.steppers[beat.stepper].spec.worker)
                .or_default();
            *sum += beat.seconds;
            *spread += beat.jitter.powi(2);
        }
        workers
            .into_values()
            .map(|(time, spread)| time + spread.sqrt())
            .reduce(f64::max)
    }

    /// Of each stepper `session` runs through, a beat with it (`round`).  A node's step that comes once a beat
    /// (a window's stride, a position of a conversation, a denoising step) is a row of one batch.  So is the
    /// step of a node that takes an element whole, an element a beat, which reads it and says the first
    /// position of its piece: as many positions as its stepper's nodes have read an element in.  The sessions
    /// are in step (a server puts them so), and the rest of their pieces are batches after it, `decode_steps`
    /// positions a batch, each with a row of every node still saying its piece: as many as the stepper's
    /// nodes were seen to say of an element (`said`).  None where a stepper has no prediction yet.
    fn foresee(&self, session: &Session) -> Option<Vec<Beat>> {
        let mut once = vec![Resource::default(); self.steppers.len()];
        let mut each = once.clone();
        // A session already open is in the round once.
        let others = self
            .sessions
            .values()
            .filter(|&s| !std::ptr::eq(s, session));
        for s in others.chain([session]) {
            for (n, node) in s.nodes.iter().enumerate().filter(|(_, node)| !node.done()) {
                let (stepper, state) = (s.steppers[n], &self.steppers[s.steppers[n]]);
                let context = node.kept_context(&state.spec);
                if node.says_pieces(&state.spec) {
                    let steps = u64::from(state.spec.decode_steps.max(1));
                    once[stepper] += positions(&state.spec, state.seen.read.max(1), context);
                    each[stepper] += positions(&state.spec, steps, context);
                } else {
                    once[stepper] += a_step(&state.spec, context);
                }
            }
        }
        let mut through = session.steppers.clone();
        through.sort_unstable();
        through.dedup();
        through
            .into_iter()
            .map(|stepper| {
                let state = &self.steppers[stepper];
                let rows = said(state, each[stepper].rows);
                let then = rows.len() as u64;
                let mut after = 0.0;
                for r in rows {
                    after += state.predict(each[stepper].scaled(r, each[stepper].rows))?;
                }
                Some(Beat {
                    stepper,
                    once: once[stepper],
                    each: each[stepper],
                    then,
                    seconds: state.predict(once[stepper])? + after,
                    jitter: state.jitter() * ((1 + then) as f64).sqrt(),
                })
            })
            .collect()
    }

    /// The round the door foresees now for open session `id`, with the sessions open and none more: the beat
    /// the tightest of them keeps and what its round is foreseen to take, as for a session refused (`late`).
    /// None where the session is not open, keeps no beat, or a stepper has no prediction yet.
    pub fn foreseen(&self, id: SessionId) -> Option<Foreseen> {
        let session = self.sessions.get(&id)?;
        let beat_ns = self.sessions.values().filter_map(|s| self.beat(s)).min()?;
        let steppers = self.foresee(session)?;
        Some(Foreseen { beat_ns, steppers })
    }

    /// Pages `session` may still take, by class, wherever a manifest bounds what a node holds: a window of KV,
    /// resident state, a stream of pages no longer than its buffer.  A node that keeps every position it
    /// computes has no bound, and is owed nothing.
    fn owed(&self, session: &Session) -> Vec<(ClassId, usize)> {
        let mut owed = Vec::new();
        for (n, node) in session.nodes.iter().enumerate() {
            let spec = &self.steppers[session.steppers[n]].spec;
            let outputs = &session.pipeline.nodes[n].outputs;
            let (kv, state, emits) = node.holds(spec, outputs);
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
        let mut admitted = self.admit(&session);
        if admitted == Err(Refusal::Memory) && self.arena.drop_prefix() {
            admitted = self.admit(&session);
        }
        if let Err(why) = admitted {
            self.counts.refused(why.as_str());
            if why == Refusal::Late {
                let beat = self
                    .sessions
                    .values()
                    .chain([&session])
                    .filter_map(|s| self.beat(s))
                    .min();
                self.late = beat
                    .zip(self.foresee(&session))
                    .map(|(beat_ns, steppers)| Foreseen { beat_ns, steppers });
            }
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
            let stepper = self
                .stepper(&node.stepper)
                .ok_or_else(|| format!("unknown stepper {}", node.stepper))?;
            let spec = &self.steppers[stepper].spec;
            if node.inputs.len() > spec.advance.reads() {
                return Err(format!(
                    "node {} reads {} streams: a node that advances by a token reads one, and by a window \
                     two (its window, and a stream beside it)",
                    node.name,
                    node.inputs.len()
                ));
            }
            let sampling = sampling.get(&n).cloned().unwrap_or_default();
            let cond = conds.get(&n).cloned();
            nodes.push(NodeState::open(
                node,
                stepper,
                spec,
                prompts.get(&n),
                sampling,
                cond,
                now_ns,
            )?);
            steppers.push(stepper);
        }
        for (n, node) in pipeline.nodes.iter().enumerate() {
            nodes[n].fits(node, &self.steppers[steppers[n]].spec, &pipeline)?;
        }
        for &s in clocks.keys() {
            dates(&pipeline, s)?;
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
        let mut session = Session {
            steppers,
            nodes,
            streams,
            arrival: now_ns,
            seq: self.next_seq,
            failed: false,
            told: vec![0; pipeline.outputs.len()],
            paced: Vec::new(),
            lives: vec![0; pipeline.nodes.len()],
            pipeline,
        };
        end_given(&mut session);
        Ok(session)
    }

    /// The pipeline session `id` runs on.
    pub fn pipeline(&self, id: SessionId) -> Option<&Pipeline> {
        self.sessions.get(&id).map(|r| &r.pipeline)
    }

    /// The first injection has been admitted but not scheduled. Only text
    /// before the marked boundary is public. Leave the final position for logits.
    pub fn cache_prefix(&mut self, id: SessionId, positions: usize) -> usize {
        let Some(session) = self.sessions.get_mut(&id) else {
            return 0;
        };
        let Ok((_, lm)) = NodeState::live_pair(&mut session.nodes) else {
            return 0;
        };
        let owner = session.steppers[1];
        let spec = &self.steppers[owner].spec;
        let Some(r) = lm.reading.as_mut() else {
            return 0;
        };
        if r.live.is_none()
            || !spec.restores_prefix
            || spec.tokens_per_page == 0
            || r.checkpoint.is_some()
            || !lm.pages.is_empty()
            || lm.cond.is_some()
            || lm.newest
            || spec.sliding_window != 0
            || spec.state_pages.is_none()
            || spec.emit.is_some()
            || lm.num_computed_tokens != 0
            || lm.generated != 0
        {
            return 0;
        }
        let n = positions.min(lm.tokens.len().saturating_sub(1));
        let end = n - n % spec.tokens_per_page as usize;
        if end == 0 || lm.tokens[..end].iter().any(|&t| t < 0) {
            return 0;
        }
        if let Some((kv, state)) = self.arena.read_prefix(owner, &lm.tokens[..end]) {
            lm.pages = kv;
            lm.num_computed_tokens = end;
            r.restore = state;
            end
        } else {
            r.checkpoint = Some((owner, end));
            0
        }
    }

    /// Append a live prompt fragment and its media atomically. Each media
    /// position fills one -1. The returned output position is the first that
    /// can see the fragment: an already launched sample keeps its old context.
    pub fn inject(
        &mut self,
        id: SessionId,
        s: usize,
        tokens: Vec<i32>,
        elements: &[(Payload, u64)],
        limit: usize,
        prefill_only: bool,
    ) -> Result<u32, String> {
        self.inject_conditioned(id, s, tokens, elements, limit, prefill_only, Vec::new())
    }

    /// A live fragment can add decoder-side metadata (for example, image grids).
    /// An already launched step owns its old condition. Reject the entire fragment
    /// before updating either the condition or the media queue on error.
    #[allow(clippy::too_many_arguments)]
    pub fn inject_conditioned(
        &mut self,
        id: SessionId,
        s: usize,
        tokens: Vec<i32>,
        elements: &[(Payload, u64)],
        limit: usize,
        prefill_only: bool,
        condition: Vec<i32>,
    ) -> Result<u32, String> {
        let session = self.sessions.get_mut(&id).ok_or("unknown session")?;
        let graph = &session.pipeline.nodes;
        if graph.len() != 2
            || graph[0].inputs != [s]
            || graph[0].outputs.len() != 1
            || graph[1].inputs != graph[0].outputs
            || graph[1].outputs.len() != 1
            || session.pipeline.writer(s).is_some()
            || session.failed
        {
            return Err("expected a single media input feeding a decoder".into());
        }
        let enc = &self.steppers[session.steppers[0]].spec;
        let spec = &self.steppers[session.steppers[1]].spec;
        let Advance::Window {
            stride,
            first: 0,
            lookback: 0,
        } = enc.advance
        else {
            return Err("expected a stateless media encoder".into());
        };
        if enc.emit.is_none()
            || spec.decode_steps != 1
            || spec.per_element != 1
            || spec.sliding_elements > 0
            || spec.keep_prompt
        {
            return Err("unsupported live pipeline".into());
        }
        if session.pipeline.streams[graph[0].outputs[0]].buffer < session.pipeline.streams[s].buffer
        {
            return Err("encoder output buffer too small".into());
        }
        let (encoder, lm) = NodeState::live_pair(&mut session.nodes)?;
        let r = lm
            .reading
            .as_mut()
            .ok_or("decoder does not read embeddings")?;
        let input = &mut session.streams[s];
        if input.ended() || (r.live.is_none() && (!lm.tokens.is_empty() || input.head() != 0)) {
            return Err("start with an empty prompt and open media stream".into());
        }
        let holes = tokens.iter().filter(|&&t| t == -1).count() as u64;
        // An empty prefill interrupts at the first not-yet-launched sample.
        // It holds the existing sequence without inventing an input token.
        let pause = tokens.is_empty() && prefill_only && r.live.is_some();
        if (tokens.is_empty() && !pause)
            || tokens.iter().any(|&t| t < -1)
            || elements
                .iter()
                .any(|(p, n)| !matches!(p, Payload::Bytes(_)) || *n == 0)
            || elements
                .iter()
                .try_fold(0u64, |n, (_, len)| n.checked_add(*len))
                != Some(holes)
            || holes > input.credit()
            || input.head().saturating_add(holes) > stride
        {
            return Err("invalid or oversized live media fragment".into());
        }
        let sampling = self.batches.values().any(|b| {
            b.steps.iter().any(|step| {
                step.session == id
                    && step.node == 1
                    && matches!(step.kind, StepKind::Autoregressive { sample: true, .. })
            })
        });
        let next = lm.generated + u32::from(sampling);
        if next >= lm.sampling.max_new
            || lm.tokens.len() - lm.generated as usize
                + r.live.as_ref().map_or(0, Vec::len)
                + tokens.len()
                + lm.sampling.max_new as usize
                > limit
        {
            return Err("live context exhausted".into());
        }
        if !condition.is_empty() {
            if condition.len() > tokens.len() {
                return Err("live condition exceeds fragment length".into());
            }
            match &mut lm.cond {
                None => lm.cond = Some(Payload::Tokens(condition)),
                Some(Payload::Tokens(values)) => values.extend(condition),
                _ => return Err("expected token conditions for live decoder".into()),
            }
        }
        for (payload, len) in elements {
            input.push(payload.clone(), *len).expect("credit checked");
        }
        encoder.live = true;
        r.serial_media = enc.worker == spec.worker;
        r.prefill_only = prefill_only;
        if pause {
            return Ok(next);
        }
        let pending = r.live.get_or_insert_with(Vec::new);
        if sampling {
            pending.extend(tokens);
        } else {
            lm.tokens.extend(tokens);
            r.prompt = lm.tokens.len();
            r.stopped = false;
        }
        Ok(next)
    }

    /// More of a stream the client gives: `elements`, each a payload and the positions it covers, behind
    /// what is there.  The stream's window bounds how far the client runs ahead of the slowest reader.
    ///
    /// On a stream that keeps the world's pace (`pace`), when it is given is what the session is dated by: its
    /// clock is set by the first positions given, and moved when the world falls a beat behind it.  The answer
    /// says so, if this did.  Elements given together are dated by the last of them, where the world is now:
    /// those before it were the world's sooner (silence a server put before a call's first frame).
    pub fn append(
        &mut self,
        id: SessionId,
        s: usize,
        elements: &[(Payload, u64)],
        now_ns: u64,
    ) -> Result<Option<Paced>, String> {
        // A stream the client closed opens again with what it gives next, until it has closed all it gives:
        // then they have ended, and the session ends on what it was given.
        let (name, stream) = Self::given(self.sessions.get_mut(&id), s)?;
        if stream.ended() {
            return Err(format!("stream {name} is closed"));
        }
        let total: u64 = elements.iter().map(|(_, len)| len).sum();
        if total > stream.credit() {
            return Err(format!(
                "stream {name} has room for {} positions, not {total}",
                stream.credit()
            ));
        }
        let at = stream.head() + total - elements.last().map_or(0, |(_, len)| *len);
        for (payload, len) in elements {
            stream
                .push(payload.clone(), *len)
                .expect("credit was checked");
        }
        let beat = self.beat_of(id, s);
        let session = self.sessions.get_mut(&id).expect("it was just given to");
        Ok(Self::keep_pace(session, s, at, now_ns, beat))
    }

    /// Where the beat stream `s` of session `id` keeps falls already, if `s` keeps the world's pace and another
    /// session open keeps it at the same rate: the start of that session's clock.  The door lets a session in
    /// on the premise that every session's step runs once a beat (`round`), which is so only while they are
    /// due together: the sessions of a rate share one beat, the first one's.
    fn beat_of(&self, id: SessionId, s: usize) -> Option<u64> {
        let &(_, rate, _) = self.sessions[&id].paced.iter().find(|&&(p, ..)| p == s)?;
        let others = self.order.iter().filter(|&&other| other != id);
        others
            .map(|other| &self.sessions[other])
            .find_map(|session| {
                let given = |&&(p, r, _): &&(usize, f64, u64)| {
                    r == rate && session.pipeline.writer(p).is_none()
                };
                let &(p, ..) = session.paced.iter().find(given)?;
                session.streams[p].clock.map(|clock| clock.start_ns)
            })
    }

    /// Position `at` of stream `s` was given now.  If `s` keeps the world's pace, that dates the session: what
    /// is made of a position is due a period after the position is given, and a clock that says so of this one
    /// starts every paced stream of the session, each at its own rate and lead.
    ///
    /// A clock, once started, says position p is given at its start and p - 1 periods.  A beat that goes
    /// without the session (its frame came late) breaks that for good: every position after is given a
    /// period later than the clock says, and would be due before it could be answered.  The session would
    /// be taken for late from then on and no batch held for it, and what the world was late by would be
    /// counted the scheduler's.  So the clock moves with the session, by the whole beats that went without it.
    ///
    /// `beat`: where the beat of this rate falls, if sessions open keep one (`beat_of`).  A clock that starts
    /// then starts on it, at the beat nearest to where it would have: half a period sooner or later at most,
    /// and next to nothing for a session given on the beat, as a server gives them.
    fn keep_pace(
        session: &mut Session,
        s: usize,
        at: u64,
        now_ns: u64,
        beat: Option<u64>,
    ) -> Option<Paced> {
        let &(_, rate, _) = session.paced.iter().find(|&&(p, ..)| p == s)?;
        let period = 1e9 / rate;
        let due = now_ns as f64 + period;
        let paced = match session.streams[s].clock {
            None => {
                let start = due - at as f64 * period;
                let off = beat.map_or(0.0, |beat| {
                    let off = (beat as f64 - start).rem_euclid(period);
                    off - if off >= period / 2.0 { period } else { 0.0 }
                });
                Paced {
                    start_ns: (start + off).max(0.0) as u64,
                    slipped: 0,
                }
            }
            Some(clock) => {
                let slipped = ((due - clock.time_ns(at) as f64) / period).round();
                if slipped < 1.0 {
                    return None;
                }
                Paced {
                    start_ns: clock.start_ns + (slipped * period) as u64,
                    slipped: slipped as u64,
                }
            }
        };
        for &(p, rate, lead_ns) in &session.paced {
            session.streams[p].clock = Some(Clock {
                start_ns: paced.start_ns,
                rate,
                lead_ns,
            });
        }
        Some(paced)
    }

    /// A stream closes for now, by whoever is at its end.  One the client gives: nothing more comes, and its
    /// readers finish what is there; they end once the client has closed every stream it gives, and until
    /// then what it appends opens the stream again.  One the client reads: nothing more is wanted of the
    /// stretch it is in, and nothing more of it is made (`stop`).
    pub fn close(&mut self, id: SessionId, s: usize) -> Result<(), String> {
        let session = self.sessions.get_mut(&id).ok_or("unknown session")?;
        let name = &session.pipeline.streams[s].name;
        if session.pipeline.writer(s).is_some() {
            if !session.pipeline.outputs.contains(&s) {
                return Err(format!(
                    "the client neither gives nor reads {name}: it is not its to close"
                ));
            }
            self.stop(id, s);
            if self.sessions.contains_key(&id) {
                self.emit(id);
            }
            return Ok(());
        }
        let stream = &mut session.streams[s];
        if stream.closed().is_some() {
            return Err(format!("stream {name} is already closed"));
        }
        stream.close();
        end_given(session);
        Ok(())
    }

    /// The stretch stream `s` is in is over, by the wish of whoever reads it.  Its writer makes no more of
    /// it: what it had not read of its own input it never will, and that input's stretch is over by the
    /// same wish, and so on up the pipeline, each stream closing where it is.  It goes as far as a node's
    /// second output, whose stretches are its writer's to begin and end: that one closes, its writer is told
    /// at its next step (`StepKind::Autoregressive::cut`) and reads on.  A node that reads nothing, or whose
    /// input has ended, has nothing to begin again with, and is over.  What the client gives is the
    /// client's to close.
    fn stop(&mut self, id: SessionId, s: usize) {
        let session = self.sessions.get_mut(&id).unwrap();
        let Some(n) = session.pipeline.writer(s) else {
            return;
        };
        if session.pipeline.nodes[n].outputs[0] != s {
            if session.streams[s].closed().is_none() {
                session.streams[s].close();
                session.nodes[n].cut();
            }
            return;
        }
        let input = session.pipeline.nodes[n].inputs.first().copied();
        if let Some(i) = input {
            self.stop(id, i);
        }
        let session = self.sessions.get_mut(&id).unwrap();
        if session.nodes[n].done() {
            return;
        }
        let Some(i) = input.filter(|&i| !session.streams[i].ended()) else {
            session.lives[n] += 1;
            return self.finish(id, n);
        };
        let (head, stretches) = (session.streams[i].head(), session.streams[i].stretches());
        let spec = &self.steppers[session.steppers[n]].spec;
        match session.nodes[n].skip(head, stretches, spec, &mut self.arena) {
            Err(why) => self.fail(id, why),
            Ok(false) => {}
            Ok(true) => {
                session.lives[n] += 1;
                let reader = session.pipeline.readers(i).position(|m| m == n).unwrap();
                let dropped = session.streams[i].advance(reader, head, 0);
                for &o in &session.pipeline.nodes[n].outputs {
                    session.streams[o].close();
                }
                self.release_elements(dropped);
            }
        }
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
    /// whose time is known when the session comes in.  A stream the world gives tells its time only when the
    /// world starts giving it (a call's microphone, at its first frame): that one keeps the world's pace
    /// (`pace`), and is dated by what it is given.
    pub fn clock(&mut self, id: SessionId, s: usize, clock: Clock) -> Result<(), String> {
        let session = self.sessions.get_mut(&id).ok_or("unknown session")?;
        dates(&session.pipeline, s)?;
        session.streams[s].clock = Some(clock);
        Ok(())
    }

    /// Stream `s` of session `id` keeps the world's pace: its clock has `rate` and `lead_ns`, and where it starts
    /// is the world's to say.  When the client first gives a position on a paced stream, every paced stream
    /// of the session starts (`append`): the stream the client gives, and what a node makes a position of for
    /// every position it is given (a frame of a call's voice for every frame of its microphone).  Until then
    /// the stream has no clock, and nobody waits on it.
    pub fn pace(&mut self, id: SessionId, s: usize, rate: f64, lead_ns: u64) -> Result<(), String> {
        let session = self.sessions.get_mut(&id).ok_or("unknown session")?;
        dates(&session.pipeline, s)?;
        if rate <= 0.0 {
            return Err(format!("a clock's rate is positions a second, not {rate}"));
        }
        session.paced.retain(|&(p, ..)| p != s);
        session.paced.push((s, rate, lead_ns));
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

/// Whether a clock may date stream `s`: one the client gives, or a node's first output.
fn dates(pipeline: &Pipeline, s: usize) -> Result<(), String> {
    match pipeline.writer(s) {
        Some(n) if pipeline.nodes[n].outputs[0] != s => Err(format!(
            "a clock dates {}, which is neither given nor a node's first output",
            pipeline.streams[s].name
        )),
        _ => Ok(()),
    }
}

/// Rows of each batch of positions after the one that reads an element, of `n` nodes of `state`'s that say a
/// piece of what they read.  A node that says `p` positions of an element is in the first `(p - 1) /
/// decode_steps` of them (`Seen::said`, the last pieces said).  Batch `j` has as many rows as the nodes still
/// saying theirs at it: of `n`, each still saying with the share of pieces seen that long, the most there are
/// in all but `1 - Knobs::quantile` of beats; and it is booked while that is a row or more.  Before
/// `Knobs::least` pieces are seen, every node in each batch the longest piece seen made.
pub(super) fn said(state: &StepperState, n: u64) -> Vec<u64> {
    let steps = u64::from(state.spec.decode_steps.max(1));
    let batches: Vec<u64> = state
        .seen
        .said
        .iter()
        .map(|&p| p.saturating_sub(1).div_ceil(steps))
        .collect();
    let longest = batches.iter().copied().max().unwrap_or(0);
    if n == 0 || batches.len() < state.knobs.least {
        return vec![n; longest as usize];
    }
    let q = state.knobs.quantile;
    (1..=longest)
        .map(|j| {
            let p = batches.iter().filter(|&&b| b >= j).count() as f64 / batches.len() as f64;
            at_most(n, p, q)
        })
        .take_while(|&rows| rows > 0)
        .collect()
}

/// The least `k` that `k` or fewer of `n`, each with chance `p`, are in a share `q` of draws or more: the
/// binomial's `q` quantile.
pub(super) fn at_most(n: u64, p: f64, q: f64) -> u64 {
    if p >= 1.0 {
        return n;
    }
    let mut term = (1.0 - p).powf(n as f64);
    let mut below = term;
    let mut k = 0;
    while below < q && k < n {
        term *= (n - k) as f64 / (k + 1) as f64 * p / (1.0 - p);
        k += 1;
        below += term;
    }
    k
}
