//! A node that advances a token at a time: a decoder, of a prompt and then of what it samples.

use super::*;

impl Autoregressive {
    /// What a step made, applied: the positions computed, what was sampled pushed on the node's first output and
    /// what rides with it on its second, the blocks now whole published, and the pages no longer needed freed.
    pub(super) fn apply(
        &mut self,
        kind: &StepKind,
        out: StepOutput,
        spec: &Manifest,
        arena: &mut Arena,
        node: &Node,
        streams: &mut [Stream],
    ) -> Result<Applied, String> {
        let StepKind::Autoregressive {
            tokens: chunk,
            embeds,
            sample,
            emit,
            decode_steps: steps,
            cut,
            ..
        } = kind
        else {
            return Err("step kind does not match node state".into());
        };
        // A cut that came while the step was out is the next step's to tell; what this one made for the
        // stretch that was cut has nowhere to go.
        let late = self.cut && !*cut;
        // Its stepper has been told what the step told it.
        self.cut &= !*cut;
        let (main, second) = (node.outputs[0], node.outputs.get(1).copied());
        let mut consumed_input: Option<u64> = None;
        let mut finished = false;
        let StepOutput {
            sampled,
            elements: extras,
            last,
        } = out;
        // A node that reads a stream may say less than it was asked for, or nothing: that is its stop, and no
        // position.
        let silent = *sample && sampled.len() < *steps as usize && self.reading.is_some();
        if sampled.iter().any(Vec::is_empty) {
            return Err("an empty position".into());
        }
        // The step computed the chunk and each sampled token but the last, as the next one's input; and the
        // last too where the node stopped after it, since it was the input of the step that said nothing.
        self.num_computed_tokens += chunk.len()
            + match silent {
                true => sampled.len(),
                false => sampled.len().saturating_sub(1),
            };
        // Until the extras are pushed, the step's emit pages are ours to give back.
        let checked = (|| -> Result<(), &'static str> {
            if *sample && sampled.is_empty() && !silent {
                return Err("expected a token");
            }
            if !*sample && !sampled.is_empty() {
                return Err("unexpected token");
            }
            if sampled.len() > *steps as usize {
                return Err("more tokens than the step's steps");
            }
            if sampled.len() as u64 > streams[main].credit() {
                return Err("output window full");
            }
            let total: u64 = extras.iter().map(|(_, len)| len).sum();
            match second {
                None if !extras.is_empty() || last => {
                    return Err("node has no second output for extra elements")
                }
                Some(s) if total > streams[s].credit() => return Err("second output window full"),
                _ => {}
            }
            Ok(())
        })();
        if let Some(class) = spec.emit {
            give_back(
                arena,
                class,
                emit,
                (checked.is_ok() && !late).then_some(&extras[..]),
            );
        }
        checked?;
        if !late {
            for (payload, len) in extras {
                let second = second.expect("extras without a second output were refused");
                streams[second]
                    .push(payload, len)
                    .expect("credit was checked");
            }
            if let (true, Some(second)) = (last, second) {
                streams[second].close();
            }
        }
        if self.newest {
            // What it read is done with once a newer one is there: the newest stays, for the steps to come.
            consumed_input = node
                .inputs
                .first()
                .and_then(|&s| streams[s].newest())
                .map(|e| e.pos);
        }
        let told = cut.then(|| streams[main].head());
        let mut piece = None;
        if let Some(f) = self.reading.as_mut() {
            // Every page the step took is an input position consumed, and a new piece to say.
            if !embeds.is_empty() {
                piece = Some(f.said).filter(|&said| said > 0);
                f.consumed += embeds.len() as u64;
                f.said = 0;
                f.stopped = false;
            }
            f.stopped |= silent;
            consumed_input = Some(f.consumed);
        }
        // A node that reads a stream stops at a stop token until the stream brings more.  Where the stream
        // closed at what the node has read, the stop ends the node's stretch with it: its outputs close, and
        // it is over if the stream has ended, and otherwise starts over from its prompt when the stream opens
        // again.  A node that reads none has nothing to wait for: its stop is its end.
        let (drained, ended) = match (&node.inputs[..], self.reading.as_ref()) {
            ([s, ..], Some(f)) => {
                let input = &streams[*s];
                (
                    input.stretch_end(f.stretch) == Some(f.consumed),
                    input.ended(),
                )
            }
            _ => (true, true),
        };
        let through = (self.say(sampled, spec, &mut streams[main])? || silent) && drained;
        if let Some(r) = &mut self.reading {
            if let Some(pending) = &mut r.live {
                if !pending.is_empty() {
                    self.tokens.append(pending);
                    r.prompt = self.tokens.len();
                    r.stopped = false;
                }
            }
        }
        // What it did with an element, if it takes one whole and says a piece of it: before a rest forgets it.
        let pieces = self.reading.as_ref().filter(|_| spec.per_element != 1);
        let read = pieces.and(match embeds.is_empty() {
            true => None,
            false => Some(chunk.len() as u64),
        });
        let said = pieces.and(piece).map(u64::from);
        // A node asked for no tokens is over once its whole prompt has run.
        let over = (through && ended)
            || (self.sampling.max_new > 0 && self.generated >= self.sampling.max_new)
            || (self.sampling.max_new == 0 && self.num_computed_tokens == self.tokens.len());
        if over {
            self.done = true;
            finished = true;
        } else if through {
            self.rest(spec, arena)?;
        }
        for &s in &node.outputs {
            match (over, through) {
                (true, _) => streams[s].end(),
                (false, true) => streams[s].close(),
                (false, false) => {}
            }
        }
        self.checkpoint(spec, arena);
        self.publish(spec, arena);
        self.release(spec, arena);
        Ok(Applied {
            consumed_input,
            read,
            said,
            consumed_beside: None,
            finished,
            cut: told,
        })
    }

    /// The positions a step sampled are said: each is the node's next token, pushed on its first output with what
    /// rides with it.  Whether the last of them said is a stop token.  What a batch of several steps sampled
    /// past a stop token, or past as many tokens as the node was asked for, is not said.
    fn say(
        &mut self,
        sampled: Vec<Vec<i32>>,
        spec: &Manifest,
        out: &mut Stream,
    ) -> Result<bool, String> {
        for values in sampled {
            let t = values[0];
            self.tokens.push(t);
            self.generated += 1;
            if self.reading.is_none() {
                let from = self.tokens.len() - 1;
                let more = block_hashes(
                    &self.tokens,
                    spec.tokens_per_page as usize,
                    from,
                    &self.hashes,
                    self.seed,
                );
                self.hashes.extend(more);
            }
            out.push(Payload::Tokens(values), 1)
                .map_err(|_| "output window full")?;
            let stop = self.sampling.eos.contains(&t);
            if let Some(f) = self.reading.as_mut() {
                f.said += 1;
                f.stopped |= stop;
            }
            if stop {
                return Ok(true);
            }
            if self.generated >= self.sampling.max_new {
                break;
            }
        }
        Ok(false)
    }

    /// The stretch of its input the node was reading is over, and the node with it until the input opens again:
    /// it goes back to its prompt, the pages of what it read and said since go back to the arena, and it waits
    /// as it did when it was opened.  A prompt whose pages a window of context has let go is computed again,
    /// which a prompt made of the input's pages cannot be: those are gone.
    pub(super) fn rest(&mut self, spec: &Manifest, arena: &mut Arena) -> Result<(), String> {
        let r = self
            .reading
            .as_mut()
            .expect("only a node that reads a stream rests");
        r.stretch += 1;
        r.said = 0;
        r.stopped = true;
        self.tokens.truncate(r.prompt);
        // A stretch forgotten took its prompt's last position: it is computed again, and what the node kept
        // after it, past the prompt's pages, goes.
        if r.forgot > 0 {
            self.tokens[r.prompt - 1] = r.waited;
            self.num_computed_tokens = self.num_computed_tokens.min(r.prompt - 1);
            self.base = 0;
        }
        r.kept.clear();
        (r.widened, r.beside, r.forgot) = (0, 0, 0);
        let (class, tpp) = spec.kv();
        if self.base > 0 || spec.state_pages.is_some() {
            if r.warmup > 0 {
                return Err("a prompt read from a stream cannot be computed again".into());
            }
            self.num_computed_tokens = 0;
            self.base = 0;
            if let Some((state_class, _)) = spec.state_pages {
                for p in self.state.drain(..) {
                    arena.free(state_class, p);
                }
            }
        }
        self.num_computed_tokens = self.num_computed_tokens.min(r.prompt);
        let need = self.num_computed_tokens.div_ceil(tpp as usize);
        for p in self.pages.drain(need.min(self.pages.len())..) {
            arena.free(class, p);
        }
        self.indexed = self.indexed.min(need);
        Ok(())
    }

    /// The stretch of its input the node is in was closed by whoever reads what it makes of it, at `head`:
    /// the node makes no more of it.  What it had not read it never will, and it rests as it does at an end
    /// it read its way to.  `stretches`: those of its input that have ended.  A node that had read them all
    /// to the end is resting already.
    pub(super) fn skip(
        &mut self,
        head: u64,
        stretches: u32,
        spec: &Manifest,
        arena: &mut Arena,
    ) -> Result<bool, String> {
        let r = self
            .reading
            .as_mut()
            .expect("only a node that reads a stream skips what it has not read");
        if r.stretch == stretches {
            return Ok(false);
        }
        r.consumed = head;
        r.stretch = stretches - 1;
        self.rest(spec, arena).map(|()| true)
    }

    /// Release the previous row's source, then freeze a completed prefix
    /// only if there is room for private continuation state.
    fn checkpoint(&mut self, spec: &Manifest, arena: &mut Arena) {
        let (Some(r), Some((class, count))) = (&mut self.reading, spec.state_pages) else {
            return;
        };
        arena.free_all(class, &r.restore);
        r.restore.clear();
        let Some((owner, end)) = r.checkpoint else {
            return;
        };
        if self.num_computed_tokens != end {
            return;
        }
        r.checkpoint = None;
        if !arena.fits(&[(class, count as usize), (spec.kv().0, 1)]) {
            return;
        }
        let Ok(next) = arena.alloc(class, count as usize) else {
            return;
        };
        arena.remember_prefix(
            owner,
            &self.tokens[..end],
            (spec.kv().0, &self.pages),
            (class, &self.state),
        );
        r.restore = std::mem::replace(&mut self.state, next);
    }

    /// The blocks the node has now computed whole are published to the content index, where a node with the same
    /// prompt finds them.  Only blocks that have a name (a node that reads a stream has them for its prompt
    /// only), and only while the node still holds its first page: once its window has moved, its pages are no
    /// longer where their blocks say.  Recurrent state and emitted pages cannot be rebuilt from cached KV, so
    /// a stepper with either publishes nothing.
    fn publish(&mut self, spec: &Manifest, arena: &mut Arena) {
        let (class, tpp) = spec.kv();
        let full = self.num_computed_tokens / tpp as usize;
        while self.indexed < full.min(self.hashes.len())
            && spec.state_pages.is_none()
            && spec.emit.is_none()
            && spec.sliding_elements == 0
            && self.base == 0
        {
            let block = self.indexed;
            arena.insert(self.hashes[block], class, &self.pages[block..block + 1]);
            self.indexed += 1;
        }
    }

    /// The pages the node no longer needs go back to the arena: all of them once it is done; before that, where
    /// it keeps a window of context, those wholly before the window.
    fn release(&mut self, spec: &Manifest, arena: &mut Arena) {
        let (class, tpp) = spec.kv();
        let tpp = tpp as usize;
        if self.done {
            self.free(spec, arena);
        } else if spec.sliding_elements > 0 {
            // The pages wholly of what it forgot go back; the prompt's stay at the front of the table, and
            // what it keeps after them is counted on from them.
            let (from, len) = self.forgot();
            let pinned = from.div_ceil(tpp);
            let gone = ((from + len) / tpp).saturating_sub(pinned + self.base / tpp);
            for p in self.pages.drain(pinned..pinned + gone) {
                arena.free(class, p);
            }
            self.base += gone * tpp;
        } else if spec.sliding_window > 0 {
            // The next step, at position `num_computed_tokens`, attends to the `sliding_window` positions ending
            // with its own: the pages wholly before those go back.  But for the prompt's, where they are
            // kept: those stay at the front of the table, the window's follow them, and they are the window's
            // own, so a call keeps no more than its window (a page of its newest at least).  A page's keys
            // are what they were made as, wherever in the table the page is.
            let pinned = match spec.keep_prompt {
                true => prompt_of(&self.tokens, self.generated, &self.reading).div_ceil(tpp),
                false => 0,
            };
            let window = (spec.sliding_window as usize)
                .saturating_sub(pinned * tpp)
                .max(tpp);
            let first = (self.num_computed_tokens + 1).saturating_sub(window) / tpp;
            // Until the window has left the prompt's pages nothing has gone, and `base` is 0.
            let gone = first.saturating_sub(self.base / tpp + pinned);
            for p in self.pages.drain(pinned..pinned + gone) {
                arena.free(class, p);
            }
            self.base += gone * tpp;
        }
    }

    /// Whether the node has a step to take now: positions of its prompt left, or what it last sampled to
    /// compute, with room on its outputs for what the step may push; a node that reads a stream, only as far
    /// as the stream has come.
    pub(super) fn runnable(&self, spec: &Manifest, session: &Session, n: usize) -> bool {
        let Autoregressive {
            tokens,
            num_computed_tokens,
            sampling,
            reading,
            done,
            ..
        } = self;
        let (outputs, streams) = (&session.pipeline.nodes[n].outputs, &session.streams);
        let main = &streams[outputs[0]];
        if *done || *num_computed_tokens >= tokens.len() {
            return false;
        }
        let step = (tokens.len() - *num_computed_tokens).min(spec.max_num_batched_tokens as usize)
            as u64
            + spec.emit_extra as u64;
        let room = outputs[1..].iter().all(|&s| streams[s].credit() >= step);
        if let Some(reading) = reading {
            let (_, input) = input_of(session, n);
            let ready = if let Some(scope) = holes(tokens, *num_computed_tokens, reading) {
                let start = *num_computed_tokens;
                let pending = input.head() - reading.consumed;
                let end = arrived(&tokens[..scope], start, pending);
                // An injection supplies the bytes and their placeholders together. On one worker,
                // a short leading run cannot overlap the encoder. Let the next step take both.
                // Keep independent work, full chunks and explicit cache boundaries runnable.
                let join = reading.serial_media
                    && pending == 0
                    && end < scope
                    && end - start < spec.max_num_batched_tokens as usize
                    && reading.checkpoint.is_none();
                end > start && !join
            } else if !reading.quiet(spec.per_element) {
                // It has more to say of what it read.
                true
            } else {
                // Its piece is said: the next position, or, the input over, it pads to a stop.
                input.head() > reading.consumed
                    || (input.stretch_end(reading.stretch) == Some(reading.consumed)
                        && reading.consumed > 0
                        && !reading.stopped)
            };
            return ready && main.credit() >= 1 && room;
        }
        let will_sample = sampling.max_new > 0;
        // A node conditioned on the newest of its input waits for the first, and for nothing after.
        let conditioned = !self.newest || input_of(session, n).1.newest().is_some();
        (!will_sample || main.credit() >= 1) && room && conditioned
    }

    /// At its first step, the pages of as much of the prompt as another node has computed are found in the
    /// content index and shared, and the node goes on from there; the last token is computed again in any case,
    /// for its logits.  Cached KV cannot rebuild recurrent state, nor the pages a step emits for its positions,
    /// so a stepper with either skips the index.  A node that reads a stream does not: its prompt is positions
    /// like any other's, and a call with the voice and the persona of one before it finds that call's prompt
    /// computed.
    fn resume(&mut self, spec: &Manifest, arena: &mut Arena) {
        if self.num_computed_tokens > 0
            || !self.pages.is_empty()
            || spec.state_pages.is_some()
            || spec.emit.is_some()
            || spec.sliding_elements > 0
        {
            return;
        }
        let (class, tpp) = spec.kv();
        let mut cached = 0;
        for (i, h) in self.hashes.iter().enumerate() {
            let Some((_, ps)) = arena.lookup(*h) else {
                break;
            };
            let p = ps[0];
            arena.share(class, p);
            self.pages.push(p);
            cached = (i + 1) * tpp as usize;
        }
        self.num_computed_tokens = cached.min(self.tokens.len().saturating_sub(1));
    }

    /// What a node that reads pages takes of its input for its next step: the pages, a position each, and, for
    /// a chunk of its prompt, where the chunk ends, which is as far as the input has come.  A chunk's pages are
    /// those of its placeholders, in order; past its prompt, where a page rides with each token, the one page of
    /// the next position.
    fn reads(&self, spec: &Manifest, input: &Stream, room: u32) -> (Vec<PageId>, Option<usize>) {
        let Some(reading) = &self.reading else {
            return (Vec::new(), None);
        };
        let (tokens, computed) = (&self.tokens, self.num_computed_tokens);
        if let Some(scope) = holes(tokens, computed, reading) {
            // The positions it has read are the placeholders it has computed: the next is its next page.
            let pending = input.head() - reading.consumed;
            let end = (computed + room as usize).min(arrived(&tokens[..scope], computed, pending));
            let holes = tokens[computed..end].iter().filter(|&&t| t < 0).count() as u64;
            let pages = pages_at(input, reading.consumed, holes);
            (pages, Some(end))
        } else if spec.per_element == 1 && input.head() > reading.consumed {
            (pages_at(input, reading.consumed, 1), None)
        } else {
            (Vec::new(), None)
        }
    }

    /// The node's next step, with the pages it needs taken from the arena, or None if the arena has none to
    /// give: a chunk of its prompt as far as `room` and its input allow, or the position after what it last
    /// sampled (several, where a decode step may run them on the device).
    pub(super) fn step(
        &mut self,
        spec: &Manifest,
        arena: &mut Arena,
        pipeline: &Pipeline,
        n: usize,
        streams: &[Stream],
        room: u32,
    ) -> Option<(StepKind, Resource)> {
        let outputs = &pipeline.nodes[n].outputs;
        let room = match self.reading.as_ref().and_then(|r| r.checkpoint) {
            Some((_, end)) => room.min((end - self.num_computed_tokens) as u32),
            None => room,
        };
        let (embeds, chunk_end) = match pipeline.nodes[n].inputs.first() {
            Some(&input) => self.reads(spec, &streams[input], room),
            None => (Vec::new(), None),
        };
        let (last, beside) = match (pipeline.nodes[n].inputs.first(), &self.reading) {
            (Some(&input), Some(r)) => (
                streams[input].stretch_end(r.stretch) == Some(r.consumed + embeds.len() as u64),
                !embeds.is_empty()
                    && streams[input]
                        .range(r.consumed, r.consumed + 1)
                        .next()
                        .is_some_and(|e| e.beside),
            ),
            _ => (false, false),
        };
        self.resume(spec, arena);
        let (from, forgot) = self.forgot();
        let Autoregressive {
            tokens,
            num_computed_tokens,
            pages,
            base,
            state,
            sampling,
            generated,
            reading,
            cut,
            cond,
            newest,
            ..
        } = self;
        let (class, tpp) = spec.kv();
        if let Some((state_class, n_pages)) = spec.state_pages {
            if state.is_empty() {
                match arena.alloc_or_evict(state_class, n_pages as usize) {
                    Ok(p) => *state = p,
                    Err(OutOfMemory) => return None,
                }
            }
        }
        // Placeholders run as far as their positions have come (the pages taken above are that far).
        let n_tok = match chunk_end {
            Some(end) => end - *num_computed_tokens,
            None => (tokens.len() - *num_computed_tokens).min(room as usize),
        };
        let end = *num_computed_tokens + n_tok;
        // Where its positions are: past what it forgot.
        let (start, at_end) = (*num_computed_tokens + forgot, end + forgot);
        // A decode step may run several steps, each sampled token the next one's input.  So may a node that
        // reads a stream while it says its piece of what it read: as many as are left of the piece, or as its
        // stepper runs if it says until it stops.
        let decode = n_tok == 1 && *generated > 0 && end == tokens.len() && embeds.is_empty();
        let piece = match reading {
            Some(r) if spec.per_element > 0 => spec.per_element.saturating_sub(r.said),
            _ => u32::MAX,
        };
        let steps = if decode && sampling.repetition_penalty == 1.0 {
            let mut k = spec
                .decode_steps
                .min(sampling.max_new - *generated)
                .min(piece)
                .max(1);
            if let Some(&second) = outputs.get(1) {
                let credit = streams[second]
                    .credit()
                    .saturating_sub(spec.emit_extra as u64);
                k = k.min(credit.max(1) as u32);
            }
            k.min(streams[outputs[0]].credit().max(1) as u32)
        } else {
            1
        };
        let need = (at_end + steps as usize - 1).div_ceil(tpp as usize) - *base / tpp as usize;
        if pages.len() < need {
            let want = need - pages.len();
            match arena.alloc_or_evict(class, want) {
                Ok(mut p) => pages.append(&mut p),
                Err(OutOfMemory) => return None,
            }
        }
        let emit = match (outputs.len() > 1, spec.emit) {
            (true, Some(class)) => match arena
                .alloc_or_evict(class, n_tok + steps as usize - 1 + spec.emit_extra as usize)
            {
                Ok(p) => p,
                Err(OutOfMemory) => return None,
            },
            _ => Vec::new(),
        };
        // A node asked for no tokens (`max_new` 0) runs its prompt and samples nothing; one that
        // reads a stream samples once it has read something, and not while it rests, its prompt computed
        // again where a window took it.
        let sample = end == tokens.len()
            && sampling.max_new > 0
            && reading.as_ref().is_none_or(|r| {
                !r.prefill_only
                    && (r.live.is_some()
                        || (r.consumed + embeds.len() as u64 > 0
                            && !(r.stopped && embeds.is_empty())))
            });
        let chunk = tokens[*num_computed_tokens..end].to_vec();
        let positions = n_tok + steps as usize - 1;
        let res = Resource {
            rows: 1,
            tokens: positions as u64,
            tokens_ctx: (positions * (at_end - *base)) as u64,
            // What the step reads: the positions it still has, from `base`, not every one it ever made.
            state_bytes: spec.state_bytes_per_token * (start - *base) as u64,
        };
        // A chunk that lays positions out from what came before: the prompt, or an element's
        // placeholders, of a node that reads pages.
        let prompt_chunk = reading
            .as_ref()
            .is_some_and(|r| *num_computed_tokens < r.prompt || chunk.iter().any(|&t| t < 0));
        let context = if prompt_chunk {
            tokens[..*num_computed_tokens].to_vec()
        } else if sample && sampling.repetition_penalty != 1.0 {
            distinct(&tokens[..*num_computed_tokens])
        } else {
            Vec::new()
        };
        let cond = match (*newest, pipeline.nodes[n].inputs.first()) {
            (true, Some(&input)) => streams[input].newest().map(|e| e.payload.clone()),
            _ => cond.clone(),
        };
        let kind = StepKind::Autoregressive {
            tokens: chunk,
            start: start as u64,
            pages: pages.clone(),
            base: *base as u64,
            state: state.clone(),
            restore: reading
                .as_ref()
                .map(|r| r.restore.clone())
                .unwrap_or_default(),
            embeds,
            sample,
            sampling: sampling.clone(),
            generated: *generated,
            warmup: reading.as_ref().map_or(0, |f| u64::from(f.warmup)),
            emit,
            decode_steps: steps,
            forgot: (from as u64, forgot as u64),
            beside,
            context,
            last,
            cut: *cut,
            cond,
        };
        Some((kind, res))
    }

    /// A step that did not make it into its batch, undone: the pages taken for positions it would have computed
    /// go back.
    pub(super) fn unstep(&mut self, spec: &Manifest, arena: &mut Arena) {
        let (class, tpp) = spec.kv();
        let need = self.held().div_ceil(tpp as usize) - self.base / tpp as usize;
        for p in self.pages.drain(need..) {
            arena.free(class, p);
        }
    }

    /// A node as it stands before its first step: its prompt, which it must have (with -1 where a page of the
    /// stream it reads goes; a node that reads a stream may say it has none), and what its pages will be found
    /// by in the index.
    pub(super) fn open(
        node: &Node,
        stepper: StepperId,
        spec: &Manifest,
        prompt: Option<&Payload>,
        sampling: SamplingParams,
        cond: Option<Payload>,
        now_ns: u64,
    ) -> Result<Self, String> {
        // A node conditioned on the newest of its input reads no positions of it: its own are its prompt's and
        // what it says, as a node's that reads nothing.
        let reads = !node.inputs.is_empty() && !spec.reads_newest;
        if spec.kv_class.is_none() {
            return Err(format!("stepper {} has no KV class", node.stepper));
        }
        if spec.reads_newest && node.inputs.is_empty() {
            return Err(format!(
                "node {} is conditioned on the newest of its input, and reads none",
                node.name
            ));
        }
        let tpp = spec.tokens_per_page;
        let (tokens, reading) = match (reads, prompt) {
            (false, Some(Payload::Tokens(t))) if !t.is_empty() => (t.clone(), None),
            // Tokens, with -1 where a page of the stream it reads goes, if any: a prompt
            // may be whole before the first element is read.  And it may be said to be empty: what
            // the node reads is then all it starts from.
            (true, Some(Payload::Tokens(t))) => (
                t.clone(),
                Some(Box::new(Reading {
                    live: None,
                    serial_media: false,
                    prefill_only: false,
                    checkpoint: None,
                    restore: Vec::new(),
                    prompt: t.len(),
                    warmup: t.iter().filter(|&&x| x < 0).count() as u32,
                    consumed: 0,
                    said: 0,
                    stopped: false,
                    stretch: 0,
                    kept: VecDeque::new(),
                    widened: 0,
                    beside: 0,
                    waited: t.last().copied().unwrap_or(-1),
                    forgot: 0,
                })),
            ),
            _ => return Err(format!("node {} needs a prompt of tokens", node.name)),
        };
        // A window of elements begins each stretch with the token the node waited on, the first with its
        // prompt's last: a token of its own, which it says after it reads an element.
        if spec.sliding_elements > 0
            && reading
                .as_ref()
                .is_none_or(|r| r.warmup > 0 || r.prompt == 0)
        {
            return Err(format!(
                "node {} keeps a window of elements: it reads a stream, and its prompt is tokens of its own",
                node.name
            ));
        }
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
        Ok(Autoregressive {
            tokens,
            num_computed_tokens: 0,
            pages: Vec::new(),
            base: 0,
            state: Vec::new(),
            indexed: 0,
            hashes,
            seed,
            generated: 0,
            sampling,
            reading,
            cut: false,
            cond,
            newest: spec.reads_newest,
            done: false,
        })
    }

    /// A step must have room on every further output for its positions and what its stepper adds to them
    /// (`runnable`): a prompt whose smallest chunk has none would wait for ever.  Said at open.
    pub(super) fn fits(
        &self,
        node: &Node,
        spec: &Manifest,
        pipeline: &Pipeline,
    ) -> Result<(), String> {
        let prompt = self.tokens.len();
        let step = (prompt as u64).min(spec.max_num_batched_tokens as u64) + spec.emit_extra as u64;
        match node.outputs[1..].iter().find(|&&s| pipeline.streams[s].buffer < step) {
            Some(&s) => Err(format!(
                "node {} has a prompt of {} tokens, and a step of it would push {} positions on {}, whose buffer is {}",
                node.name, prompt, step, pipeline.streams[s].name, pipeline.streams[s].buffer
            )),
            None => Ok(()),
        }
    }

    /// Every page the node holds goes back to the arena: its KV, and its resident state if its stepper keeps any.
    pub(super) fn free(&mut self, spec: &Manifest, arena: &mut Arena) {
        let (class, _) = spec.kv();
        for p in self.pages.drain(..) {
            arena.free(class, p);
        }
        if let Some((state_class, _)) = spec.state_pages {
            for p in self.state.drain(..) {
                arena.free(state_class, p);
            }
            if let Some(r) = &mut self.reading {
                arena.free_all(state_class, &r.restore);
                r.restore.clear();
            }
        }
    }

    /// Still in its prompt: nothing said yet, and positions of the prompt left to compute.
    pub(super) fn in_prompt(&self) -> bool {
        self.generated == 0
            && self.num_computed_tokens < prompt_of(&self.tokens, self.generated, &self.reading)
    }

    /// It has nothing left to read of the stretch of `input` it is in and nothing left to say of it: the
    /// input closed where it consumed, no placeholders pending, and it stopped (or read nothing, its prompt
    /// run).  The stretch is over then; and the node, if its input has ended.
    pub(super) fn settled(&self, input: &Stream) -> Option<Settled> {
        let r = self.reading.as_ref().filter(|_| !self.done)?;
        let quiet = !self.tokens[self.num_computed_tokens..]
            .iter()
            .any(|&t| t < 0)
            && (r.stopped || (r.consumed == 0 && self.num_computed_tokens >= r.prompt));
        // The stretch it is in, closed where it read to; or none it has not read through, and none to come.
        match input.stretch_end(r.stretch) {
            Some(end) if quiet && end == r.consumed => Some(match input.ended() {
                true => Settled::Node,
                false => Settled::Stretch,
            }),
            None if quiet && input.ended() => Some(Settled::Node),
            _ => None,
        }
    }

    /// Positions of context a step of it attends to once it is under way: all it will ever keep (`kept`),
    /// or every position it has, where its stepper keeps no window.
    pub(super) fn kept_context(&self, spec: &Manifest) -> u64 {
        let prompt = prompt_of(&self.tokens, self.generated, &self.reading);
        let (widened, beside) = self.widened();
        kept(
            spec,
            prompt,
            self.sampling.max_new as usize,
            widened,
            beside,
        )
        .unwrap_or(self.tokens.len()) as u64
    }

    /// What came beside that its window of elements keeps on top: elements, and their positions.
    fn widened(&self) -> (u64, u64) {
        self.reading
            .as_ref()
            .map_or((0, 0), |r| (r.widened, r.beside))
    }

    /// It has computed something: there is work of its that pages taken back would undo.
    pub(super) fn running(&self) -> bool {
        self.num_computed_tokens > 0
    }

    /// Positions of context a step of it attends to as it stands.
    pub(super) fn context(&self) -> u64 {
        (self.held() - self.base) as u64
    }

    /// The positions of its input its prompt takes, while it has computed nothing: if its input closes short
    /// of them, it can never run.
    pub(super) fn waits_for(&self) -> Option<u64> {
        let reading = self.reading.as_ref()?;
        (self.num_computed_tokens == 0).then_some(u64::from(reading.warmup))
    }

    /// What the door counts of it: the pages of KV it may still take, where its stepper bounds them (a
    /// class, and how many); the pages of resident state it holds; and the stream it emits pages on.
    pub(super) fn holds<'a>(
        &self,
        spec: &Manifest,
        outputs: &'a [usize],
    ) -> (Option<(ClassId, usize)>, usize, Option<&'a usize>) {
        let prompt = prompt_of(&self.tokens, self.generated, &self.reading);
        let (widened, beside) = self.widened();
        let kv = kv_bound(
            spec,
            prompt,
            self.sampling.max_new as usize,
            widened,
            beside,
        )
        .map(|most| (spec.kv().0, most.saturating_sub(self.pages.len())));
        (kv, self.state.len(), outputs.get(1))
    }

    /// Having said its piece on what it read, it takes the next element of `input`: the element's positions
    /// become placeholders of its tokens, a page each, and run as a prompt chunk does.  A node that samples
    /// one token a position takes the page with the token instead, in `step`, once it has a token: its first
    /// element, after a prompt that sampled nothing, is a position of its own like any other's.
    pub(super) fn feed(&mut self, spec: &Manifest, input: &Stream) {
        let per_element = spec.per_element;
        let Some(r) = &self.reading else {
            return;
        };
        if self.done || (per_element == 1 && self.num_computed_tokens != self.tokens.len()) {
            return;
        }
        let pending = self.tokens[self.num_computed_tokens..]
            .iter()
            .any(|&t| t < 0);
        if self.sampling.max_new == 0
            || self.num_computed_tokens < r.prompt
            || pending
            || !r.quiet(per_element)
        {
            return;
        }
        // The element at its cursor, or what is left of one its prompt began.
        if let Some(e) = input.range(r.consumed, r.consumed + 1).next() {
            let (len, beside) = (e.end() - r.consumed, e.beside);
            if spec.sliding_elements > 0 {
                self.keep(spec, len, beside);
            }
            self.tokens.extend(std::iter::repeat_n(-1, len as usize));
        }
    }

    /// With a window of elements, it is to read an element of `len` positions: what it read of the last is
    /// whole, and while it keeps more than its window, the oldest stretch is forgotten: its tokens go, and its
    /// positions are hidden from every step after (`StepKind::Autoregressive::forgot`).  The element's stretch
    /// begins with the token the node waited on for it, its last.
    fn keep(&mut self, spec: &Manifest, len: u64, beside: bool) {
        let r = self
            .reading
            .as_mut()
            .expect("a window of elements is of a stream read");
        let last = self.tokens.len() - 1;
        while r.kept.len() as u64 > spec.sliding_elements + r.widened {
            let from = r.kept.pop_front().expect("a window keeps one at least");
            let to = r.kept.front().copied().unwrap_or(last);
            let gone = to - from;
            self.tokens.drain(from..to);
            self.num_computed_tokens -= gone;
            for k in r.kept.iter_mut() {
                *k -= gone;
            }
            r.forgot += gone;
        }
        r.kept.push_back(self.tokens.len() - 1);
        if beside {
            r.widened += 1;
            r.beside += len;
        }
    }

    /// Where its positions end: those it has computed, past those it forgot.
    pub(super) fn held(&self) -> usize {
        self.num_computed_tokens + self.forgot().1
    }

    /// What it has forgotten since it last rested, (from, len): the positions its prompt's last began, as
    /// many as it forgot, or none.
    fn forgot(&self) -> (usize, usize) {
        match &self.reading {
            Some(r) if r.forgot > 0 => (r.prompt - 1, r.forgot),
            _ => (0, 0),
        }
    }

    /// Batches it still runs after its next before its next output is made: the chunks of a prompt after
    /// this one.
    pub(super) fn batches_after(&self, spec: &Manifest) -> u64 {
        (self.tokens.len().saturating_sub(self.num_computed_tokens) as u64)
            .div_ceil(spec.max_num_batched_tokens.max(1) as u64)
            .saturating_sub(1)
    }

    /// The position of its output that position `pos` of the stream it reads goes into.  One token a
    /// position: the prompt yields output 0, every later position one more.  Otherwise what it says of an
    /// element comes after what it has said: from its next output on.
    pub(super) fn out_of(&self, spec: &Manifest, main: &Stream, pos: u64) -> u64 {
        match &self.reading {
            Some(r) if spec.per_element == 1 => {
                pos.saturating_sub(u64::from(r.warmup).saturating_sub(1))
            }
            Some(_) => main.head(),
            // The newest element conditions the next step: it is due when that step is.
            None if self.newest => main.head(),
            None => 0,
        }
    }

    /// The position of the stream it reads that its step making output position `pos` consumes: the first
    /// it has not yet, for the next step, since the earliest due of what a step reads binds it.  A node that
    /// takes an element and says a piece of it reads nothing more while it speaks: what it is saying, and
    /// what it has said, is of the element it read last, and is due when that one is.  Dated by the next,
    /// the answer to a second would wait for the second after it.
    pub(super) fn in_of(&self, spec: &Manifest, main: &Stream, pos: u64) -> u64 {
        let Some(r) = &self.reading else {
            return 0;
        };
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

    /// Whether the node can start over from its prompt: one that reads pages cannot, the pages are gone; nor one
    /// conditioned on the newest of its input, whose conditions before the newest are gone.
    pub(super) fn restartable(&self) -> bool {
        self.reading.is_none() && !self.newest
    }

    /// Whether the node can be rolled back: it keeps what it read to make what it keeps, or it read nothing.  One
    /// conditioned on the newest of its input says again what it takes back, on what conditions it now.
    pub(super) fn rewindable(&self) -> bool {
        self.reading.is_none()
    }

    /// Whether the node, rolled back to `head` positions of output, still has what its next step attends to:
    /// one that cannot start over cannot go back past the pages a window of context has let go.
    pub(super) fn keeps(&self, spec: &Manifest, head: u64) -> bool {
        let prompt = self.tokens.len() - self.generated as usize;
        let next = self.num_computed_tokens.min(prompt + head as usize - 1);
        let into_kept = spec.keep_prompt && self.base > 0;
        self.restartable() || (attends_from(spec, next) >= self.base && !into_kept)
    }

    /// Preempted: its pages go back to the arena, and it starts over from its prompt when it next runs.
    pub(super) fn forget(&mut self, spec: &Manifest, arena: &mut Arena) {
        self.free(spec, arena);
        self.num_computed_tokens = 0;
        self.base = 0;
        self.indexed = 0;
    }

    /// Rolled back to `head` positions of output: what it said after them is unsaid, and the pages of it go
    /// back.  It resumes from there.
    pub(super) fn rewind(&mut self, head: u64, spec: &Manifest, arena: &mut Arena) {
        // What it forgot is gone from its tokens: what it keeps is computed again from the start, where it
        // would have been had nothing been forgotten.
        let forgot = match &mut self.reading {
            Some(r) => std::mem::take(&mut r.forgot),
            None => 0,
        };
        let Autoregressive {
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
        } = self;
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
                arena.free(state_class, p);
            }
        }
        let (class, tpp) = spec.kv();
        if attends_from(spec, *num_computed_tokens) < *base
            || (spec.keep_prompt && *base > 0)
            || forgot > 0
        {
            // Before what a context bound kept, or into a table that is no longer one run of positions: from
            // the start again.
            *num_computed_tokens = 0;
            *base = 0;
            for p in pages.drain(..) {
                arena.free(class, p);
            }
        }
        let need = num_computed_tokens.div_ceil(tpp as usize) - *base / tpp as usize;
        *indexed = (*indexed).min(need);
        for p in pages.drain(need..) {
            arena.free(class, p);
        }
        *done = false;
    }
}

/// The first position the step at `pos` attends to, from the first of its page: where it keeps a window of
/// context (and no prompt beside it), the window's, which ends with its own; otherwise the first.
fn attends_from(spec: &Manifest, pos: usize) -> usize {
    let tpp = spec.tokens_per_page as usize;
    match spec.sliding_window as usize {
        0 => 0,
        w => (pos + 1).saturating_sub(w.max(tpp)) / tpp * tpp,
    }
}
