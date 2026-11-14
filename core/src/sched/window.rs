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
        let StepKind::Window { to, last, emit, .. } = kind else {
            return Err("step kind does not match node state".into());
        };
        let Window { consumed, done, .. } = self;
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
        for (payload, len) in checked? {
            streams[main]
                .push(payload, len)
                .expect("credit was checked");
        }
        if *last {
            *done = true;
            finished = true;
            streams[main].close();
        }
        Ok(Applied {
            consumed_input: Some(*to),
            finished,
        })
    }

    /// Whether the node has a step to take now: a stride of its input pending, or its input closed (which
    /// always gets one last step, so that the node can flush and complete), and room for what it makes.
    pub(super) fn runnable(&self, spec: &Manifest, session: &Session, n: usize) -> bool {
        if self.done {
            return false;
        }
        let Advance::Window { stride, first, .. } = spec.advance else {
            unreachable!("a window node's stepper advances by a window")
        };
        let main = &session.streams[session.pipeline.nodes[n].outputs[0]];
        let (reader, input) = input_of(session, n);
        (input.pending(reader) >= window_step(stride, first, self.consumed)
            || input.closed().is_some())
            && main.credit() >= 1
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
        let (reader, input) = input_reader(pipeline, n);
        let input = &streams[input];
        let consumed = self.consumed;
        let n_pos = input
            .pending(reader)
            .min(window_step(stride, first, consumed));
        let from = consumed.saturating_sub(lookback).max(input.oldest());
        let to = consumed + n_pos;
        let last = input.closed() == Some(to);
        let elements: Vec<Element> = input.range(from, to).cloned().collect();
        // A stepper that emits pages gets one per fresh position.
        let emit = match spec.emit {
            Some(class) if n_pos > 0 => match arena.alloc_or_evict(class, n_pos as usize) {
                Ok(p) => p,
                Err(OutOfMemory) => return None,
            },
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
                cond: self.cond.clone(),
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
            consumed: 0,
            cond,
            done: false,
        })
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
        input.reread(reader, self.consumed);
        self.done = false;
    }
}
