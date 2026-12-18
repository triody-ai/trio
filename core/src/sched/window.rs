//! A node that advances over a window of its input: a codec, a vocoder.

use super::*;

impl Window {
    /// What a step made, applied: its input read as far as the step went, and its elements pushed.
    pub(super) fn apply(
        &mut self,
        kind: &StepKind,
        out: StepOutput,
        spec: &Manifest,
        arena: &mut Arena,
        node: &Node,
        streams: &mut [Stream],
    ) -> Result<Applied, String> {
        let StepKind::Window {
            to,
            last,
            emit,
            beside,
            ..
        } = kind
        else {
            return Err("step kind does not match node state".into());
        };
        let Window {
            consumed,
            stretch,
            start,
            done,
            ..
        } = self;
        let consumed_beside = beside.last().map(|e| e.end());
        if let Some(to) = consumed_beside {
            self.beside = to;
        }
        let main = node.outputs[0];
        let mut finished = false;
        *consumed = *to;
        let elems = if out.sampled.is_empty() {
            Ok(out.elements)
        } else {
            Err("expected elements")
        };
        let total: u64 = elems
            .as_ref()
            .map_or(0, |e| e.iter().map(|(_, len)| len).sum());
        let checked = elems.and_then(|e| {
            if total > streams[main].credit() {
                Err("output window full")
            } else {
                Ok(e)
            }
        });
        if let Some(class) = spec.emit {
            give_back(arena, class, emit, checked.as_deref().ok());
        }
        // What a step made of an element beside its window is the first it made: the element came first.
        for (i, (payload, len)) in checked?.into_iter().enumerate() {
            match i == 0 && consumed_beside.is_some() {
                true => streams[main].push_beside(payload, len),
                false => streams[main].push(payload, len),
            }
            .expect("credit was checked");
        }
        // The stretch of its input is read to the end: its output closes behind what it made of it.  That is
        // the node's end if the input has ended; if not, it begins again where the input opens again.
        if *last {
            *stretch += 1;
            *start = *to;
            let ended = node.inputs.first().is_some_and(|&s| streams[s].ended());
            *done = ended;
            finished = ended;
            match ended {
                true => streams[main].end(),
                false => streams[main].close(),
            }
        }
        Ok(Applied {
            read: None,
            said: None,
            consumed_input: Some(*to),
            consumed_beside,
            finished,
            cut: None,
        })
    }

    /// Whether the node has a step to take now: a stride of its input pending, or the stretch of its input
    /// it is in closed (which always gets one last step, so that the node can flush), or an element beside
    /// its window, and room for what it makes.  Nor does it wait for a stride of a writer that has stopped: a
    /// node that reads an element and says a piece of it says no more until the next element, and what it
    /// said is all there is to take.  A turn's first second of speech may be half a second of codes, and is
    /// heard when it is said.
    pub(super) fn runnable(&self, spec: &Manifest, session: &Session, n: usize) -> bool {
        if self.done {
            return false;
        }
        let Advance::Window { stride, first, .. } = spec.advance else {
            unreachable!("a window node's stepper advances by a window")
        };
        let main = &session.streams[session.pipeline.nodes[n].outputs[0]];
        let (_, input) = input_of(session, n);
        let end = input.stretch_end(self.stretch);
        let pending = end.unwrap_or(input.head()) - self.consumed;
        let step = window_step(stride, first, self.consumed - self.start);
        // A stepper that emits pages pushes one for every position it takes, and what it may make beside
        // them, and waits for room for them all: a reader that has fallen behind holds it back, and what it
        // would push past the buffer would be the session's end.
        let room = match spec.emit {
            Some(_) => pending.min(step).max(1) + spec.emit_beside as u64,
            None => 1,
        };
        let (_, reads) = input_reader(&session.pipeline, n);
        let writer_stopped = session
            .pipeline
            .writer(reads)
            .is_some_and(|w| session.nodes[w].stopped());
        let beside = session.pipeline.nodes[n]
            .inputs
            .get(1)
            .is_some_and(|&s| session.streams[s].head() > self.beside);
        (pending >= step
            || end.is_some()
            || (pending > 0 && (writer_stopped || self.live))
            || beside)
            && main.credit() >= room
    }

    /// The node's next step: a stride of its input, with as much before it as the stepper looks back over, and
    /// a page for each fresh position if the stepper emits pages; None if the arena has none to give.
    pub(super) fn step(
        &mut self,
        spec: &Manifest,
        arena: &mut Arena,
        pipeline: &Pipeline,
        n: usize,
        streams: &[Stream],
    ) -> Option<(StepKind, Resource)> {
        let Advance::Window {
            stride,
            lookback,
            first,
        } = spec.advance
        else {
            unreachable!("a window node's stepper advances by a window")
        };
        let (_, input) = input_reader(pipeline, n);
        let input = &streams[input];
        let consumed = self.consumed;
        // A step stays within the stretch it is in: it takes nothing past its end, and looks back to nothing
        // before its start.
        let end = input.stretch_end(self.stretch);
        let beside: Vec<Element> = pipeline.nodes[n]
            .inputs
            .get(1)
            .and_then(|&s| streams[s].range(self.beside, streams[s].head()).next())
            .into_iter()
            .cloned()
            .collect();
        let whole = window_step(stride, first, consumed - self.start);
        let pending = end.unwrap_or(input.head()) - consumed;
        // A step for what came beside takes no part of a stride: the rest of it is still to come.
        let n_pos = match beside.is_empty() || pending >= whole || end.is_some() {
            true => pending.min(whole),
            false => 0,
        };
        let from = consumed
            .saturating_sub(lookback)
            .max(self.start)
            .max(input.oldest());
        let to = consumed + n_pos;
        let last = end == Some(to);
        if let Some((class, n)) = spec.state_pages {
            if self.state.is_empty() {
                match arena.alloc_or_evict(class, n as usize) {
                    Ok(p) => self.state = p,
                    Err(OutOfMemory) => return None,
                }
            }
        }
        let elements: Vec<Element> = input.range(from, to).cloned().collect();
        // A stepper that emits pages gets one per fresh position, and those it may fill beside them: what it
        // does not put in what it makes goes back.
        let emit = match spec.emit {
            Some(class) if n_pos > 0 || !beside.is_empty() => {
                match arena.alloc_or_evict(class, n_pos as usize + spec.emit_beside as usize) {
                    Ok(p) => p,
                    Err(OutOfMemory) => return None,
                }
            }
            _ => Vec::new(),
        };
        let res = Resource {
            rows: 1,
            tokens: n_pos.max(1),
            ..Default::default()
        };
        Some((
            StepKind::Window {
                elements,
                from,
                to,
                fresh: n_pos,
                last,
                emit,
                beside,
                cond: self.cond.clone(),
                state: self.state.clone(),
            },
            res,
        ))
    }

    /// A node as it stands before its first step: nothing read yet of the stream it must have to step over.
    pub(super) fn open(node: &Node, cond: Option<Payload>) -> Result<Self, String> {
        if node.inputs.is_empty() {
            return Err(format!("node {} has no stream to step over", node.name));
        }
        Ok(Window {
            live: false,
            consumed: 0,
            stretch: 0,
            start: 0,
            beside: 0,
            cond,
            done: false,
            state: Vec::new(),
        })
    }

    /// Its resident state goes back to the arena.
    pub(super) fn free(&mut self, spec: &Manifest, arena: &mut Arena) {
        if let Some((class, _)) = spec.state_pages {
            for p in self.state.drain(..) {
                arena.free(class, p);
            }
        }
    }

    /// The stretch of its input the node is in was closed by whoever reads what it makes of it, at `head`:
    /// it makes no more of it, and begins again with what comes next.  Whether it was still in it.
    pub(super) fn skip(&mut self, head: u64, stretches: u32) -> bool {
        let was_in = self.stretch < stretches;
        if was_in {
            self.consumed = head;
            self.start = head;
            self.stretch = stretches;
        }
        was_in
    }

    /// Every stretch of `input` is flushed, and it has ended: the node is over.
    pub(super) fn settled(&self, input: &Stream) -> Option<Settled> {
        (!self.done && input.stretch_end(self.stretch).is_none() && input.ended())
            .then_some(Settled::Node)
    }

    /// Output positions it has made per step so far (0 before its first).
    fn rate(&self, out: &Stream, stride: u64) -> u64 {
        out.head()
            .checked_div(self.consumed.div_ceil(stride))
            .unwrap_or(0)
    }

    /// The position of its output that position `pos` of its input goes into.  Before its first step, at
    /// the rate its stepper's steps made in other sessions (`elsewhere`): taken as none, every position
    /// of its input went to its first output, and was due with it.  A video's second block was then due
    /// before the frames of its first, made first, and the first frames came a block later.
    pub(super) fn out_of(&self, out: &Stream, stride: u64, pos: u64, elsewhere: u64) -> u64 {
        let rate = match self.rate(out, stride) {
            0 => elsewhere,
            rate => rate,
        };
        (pos / stride) * rate
    }

    /// The position of its input that its step making output position `pos` consumes: `out_of` the other
    /// way.  For a position not yet made, the first the next step consumes, and a stride more for every
    /// step's worth beyond it.
    pub(super) fn in_of(&self, out: &Stream, stride: u64, pos: u64) -> u64 {
        let per_step = self.rate(out, stride);
        if per_step == 0 {
            self.consumed
        } else if pos >= out.head() {
            self.consumed + (pos - out.head()) / per_step * stride
        } else {
            (pos / per_step) * stride
        }
    }

    /// Rolled back: what is left of its output was made of its input up to `made_of`, and its input may itself
    /// have been cut back to before what it had read.  It reads again from the earlier of the two, on a stride:
    /// its steps begin where they began, so that a step it makes again is the step it made.
    pub(super) fn rewind(&mut self, made_of: u64, stride: u64, input: &mut Stream, reader: usize) {
        let held = if input.head() < self.consumed {
            input.head() / stride * stride
        } else {
            self.consumed
        };
        self.consumed = held.min(made_of);
        // The stretches it has read through are those that ended by there; it is in the one after.
        self.stretch = input.stretches_by(self.consumed);
        self.start = match self.stretch {
            0 => 0,
            i => input
                .stretch_end(i - 1)
                .expect("counted among those that ended"),
        };
        input.reread(reader, self.consumed);
        self.done = false;
    }
}
