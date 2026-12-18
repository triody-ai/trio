//! A node of a session, whichever way its stepper advances it.  Which way that is, is this file's alone to
//! know: the parts of the scheduler hold a `NodeState` and ask it, and cannot tell one way from another.

use super::{
    Advance, Applied, Autoregressive, Denoise, Manifest, SamplingParams, Session, Settled,
    StepKind, StepOutput, StepperId, Window,
};
use crate::cost::Resource;
use crate::page::{Arena, ClassId};
use crate::pipeline::{Node, Pipeline};
use crate::stream::{Payload, Stream};

/// A node of a session.
#[derive(Debug)]
pub(super) struct NodeState(Way);

/// The ways a node advances: each is a type, with what it keeps.
#[derive(Debug)]
enum Way {
    Autoregressive(Autoregressive),
    Window(Window),
    Denoise(Denoise),
}

impl NodeState {
    pub(super) fn live_pair(
        nodes: &mut [Self],
    ) -> Result<(&mut Window, &mut Autoregressive), String> {
        match nodes {
            [NodeState(Way::Window(encoder)), NodeState(Way::Autoregressive(lm))]
                if !encoder.done && !lm.done =>
            {
                Ok((encoder, lm))
            }
            _ => Err("expected an open encoder and decoder".into()),
        }
    }

    /// A node as it stands before its first step, by the way its stepper advances it: the one place a way to
    /// advance is turned into the node that advances that way.
    pub(super) fn open(
        node: &Node,
        stepper: StepperId,
        spec: &Manifest,
        prompt: Option<&Payload>,
        sampling: SamplingParams,
        cond: Option<Payload>,
        now_ns: u64,
    ) -> Result<Self, String> {
        Ok(NodeState(match spec.advance {
            Advance::Autoregressive => Way::Autoregressive(Autoregressive::open(
                node, stepper, spec, prompt, sampling, cond, now_ns,
            )?),
            Advance::Window { .. } => Way::Window(Window::open(node, cond)?),
            Advance::Denoise { .. } => Way::Denoise(Denoise::open(prompt, cond)),
        }))
    }

    /// The node, if it advances a token at a time.
    fn autoregressive(&self) -> Option<&Autoregressive> {
        match &self.0 {
            Way::Autoregressive(node) => Some(node),
            _ => None,
        }
    }

    /// The node, if it advances over a window of its input.
    fn window(&self) -> Option<&Window> {
        match &self.0 {
            Way::Window(node) => Some(node),
            _ => None,
        }
    }

    /// Every page the node holds goes back to the arena.
    pub(super) fn free(&mut self, spec: &Manifest, arena: &mut Arena) {
        match &mut self.0 {
            Way::Autoregressive(node) => node.free(spec, arena),
            Way::Denoise(node) => node.free(spec, arena),
            Way::Window(node) => node.free(spec, arena),
        }
    }

    /// Over, outside a step: done, and holding no page.
    pub(super) fn end(&mut self, spec: &Manifest, arena: &mut Arena) {
        self.free(spec, arena);
        match &mut self.0 {
            Way::Autoregressive(Autoregressive { done, .. })
            | Way::Window(Window { done, .. })
            | Way::Denoise(Denoise { done, .. }) => *done = true,
        }
    }

    pub(super) fn done(&self) -> bool {
        match &self.0 {
            Way::Autoregressive(Autoregressive { done, .. })
            | Way::Window(Window { done, .. })
            | Way::Denoise(Denoise { done, .. }) => *done,
        }
    }

    /// Still in its prompt: nothing said yet, and positions of the prompt left to compute.
    pub(super) fn in_prompt(&self) -> bool {
        self.autoregressive().is_some_and(Autoregressive::in_prompt)
    }

    /// The node has stopped reading the stretch of its input it is in: it says no more of it.
    pub(super) fn stopped(&self) -> bool {
        self.autoregressive()
            .and_then(|node| node.reading.as_ref())
            .is_some_and(|r| r.stopped)
    }

    /// The node has nothing left to read of the stretch of `input` it is in, and nothing left to say of it:
    /// what is over, the stretch or the node, if either is.
    pub(super) fn settled(&self, input: &Stream) -> Option<Settled> {
        match &self.0 {
            Way::Autoregressive(node) => node.settled(input),
            Way::Window(node) => node.settled(input),
            Way::Denoise(_) => None,
        }
    }

    /// Whether the node takes an element of what it reads whole and says a piece of it, a position at a time
    /// (`Manifest::per_element` other than 1).
    pub(super) fn says_pieces(&self, spec: &Manifest) -> bool {
        spec.per_element != 1
            && self
                .autoregressive()
                .is_some_and(|node| node.reading.is_some())
    }

    /// Positions of context a step of the node attends to once its session is under way: all it will ever
    /// keep.
    pub(super) fn kept_context(&self, spec: &Manifest) -> u64 {
        self.autoregressive()
            .map_or(0, |node| node.kept_context(spec))
    }

    /// Whether the node has a step to take now.
    pub(super) fn runnable(&self, spec: &Manifest, session: &Session, n: usize) -> bool {
        match &self.0 {
            Way::Autoregressive(node) => node.runnable(spec, session, n),
            Way::Window(node) => node.runnable(spec, session, n),
            Way::Denoise(node) => node.runnable(session, n),
        }
    }

    /// The node's next step, of at most `room` positions, with its pages taken from the arena; None if the
    /// arena has none to give.
    pub(super) fn step(
        &mut self,
        spec: &Manifest,
        arena: &mut Arena,
        pipeline: &Pipeline,
        n: usize,
        streams: &[Stream],
        room: u32,
    ) -> Option<(StepKind, Resource)> {
        match &mut self.0 {
            Way::Autoregressive(node) => node.step(spec, arena, pipeline, n, streams, room),
            Way::Window(node) => node.step(spec, arena, pipeline, n, streams),
            Way::Denoise(node) => node.step(spec, arena, pipeline, n, streams),
        }
    }

    /// A step that did not make it into a batch is undone: what the node took for it goes back.
    pub(super) fn unstep(&mut self, spec: &Manifest, arena: &mut Arena) {
        if let Way::Autoregressive(node) = &mut self.0 {
            node.unstep(spec, arena);
        }
    }

    /// What a step of the node's made, applied: to the node, and to the streams it writes.
    pub(super) fn apply(
        &mut self,
        kind: &StepKind,
        out: StepOutput,
        spec: &Manifest,
        arena: &mut Arena,
        node: &Node,
        streams: &mut [Stream],
    ) -> Result<Applied, String> {
        match &mut self.0 {
            Way::Autoregressive(state) => state.apply(kind, out, spec, arena, node, streams),
            Way::Window(state) => state.apply(kind, out, spec, arena, node, streams),
            Way::Denoise(state) => state.apply(kind, out, spec, arena, node, streams),
        }
    }

    /// Whether the node, as it was opened, can run on `pipeline` at all.
    pub(super) fn fits(
        &self,
        node: &Node,
        spec: &Manifest,
        pipeline: &Pipeline,
    ) -> Result<(), String> {
        match &self.0 {
            Way::Autoregressive(state) => state.fits(node, spec, pipeline),
            _ => Ok(()),
        }
    }

    /// What the door counts of the node (`Autoregressive::holds`): the pages of KV it may still take, the
    /// pages of resident state it holds, and the stream it emits pages on.
    pub(super) fn holds<'a>(
        &self,
        spec: &Manifest,
        outputs: &'a [usize],
    ) -> (Option<(ClassId, usize)>, usize, Option<&'a usize>) {
        match &self.0 {
            Way::Autoregressive(node) => node.holds(spec, outputs),
            Way::Denoise(node) => (None, node.pages.len(), None),
            Way::Window(node) => (None, node.state.len(), outputs.first()),
        }
    }

    /// The positions of its input the node's prompt takes, while it has computed nothing.
    pub(super) fn waits_for(&self) -> Option<u64> {
        self.autoregressive().and_then(Autoregressive::waits_for)
    }

    /// Positions of context a step of the node attends to as it stands.
    pub(super) fn context(&self) -> u64 {
        self.autoregressive().map_or(0, Autoregressive::context)
    }

    /// The node takes the next element of its input, if it is one that takes them whole and is ready to.
    pub(super) fn feed(&mut self, spec: &Manifest, input: &Stream) {
        if let Way::Autoregressive(node) = &mut self.0 {
            node.feed(spec, input);
        }
    }

    /// The node's second output was closed by whoever reads it: its next step tells its stepper.
    pub(super) fn cut(&mut self) {
        if let Way::Autoregressive(node) = &mut self.0 {
            node.cut = true;
        }
    }

    /// The stretch of its input the node is in was closed by whoever reads what it makes of it, at `head`:
    /// it makes no more of it.  Whether it was still in it.
    pub(super) fn skip(
        &mut self,
        head: u64,
        stretches: u32,
        spec: &Manifest,
        arena: &mut Arena,
    ) -> Result<bool, String> {
        match &mut self.0 {
            Way::Autoregressive(node) => node.skip(head, stretches, spec, arena),
            Way::Window(node) => Ok(node.skip(head, stretches)),
            // It reads a stream once it has closed, and is then on its way.
            Way::Denoise(_) => Ok(false),
        }
    }

    /// The stretch the node was reading is over outside a step: it starts over from its prompt.
    pub(super) fn rest(&mut self, spec: &Manifest, arena: &mut Arena) -> Result<(), String> {
        match &mut self.0 {
            Way::Autoregressive(node) => node.rest(spec, arena),
            _ => unreachable!("a window ends a stretch in the step that flushes it"),
        }
    }

    /// Whether what the node made can be made again once its pages are taken back.
    pub(super) fn restartable(&self) -> bool {
        self.autoregressive()
            .is_none_or(Autoregressive::restartable)
    }

    /// The node has computed something that pages taken back would undo.
    pub(super) fn running(&self) -> bool {
        self.autoregressive().is_some_and(Autoregressive::running)
    }

    /// The node gives up its pages, to compute again from its prompt later.
    pub(super) fn forget(&mut self, spec: &Manifest, arena: &mut Arena) {
        if let Way::Autoregressive(node) = &mut self.0 {
            node.forget(spec, arena);
        }
    }

    /// Whether the node can be rolled back, and if not, why.
    pub(super) fn rewindable(&self) -> Result<(), String> {
        match &self.0 {
            Way::Autoregressive(node) if !node.rewindable() => {
                Err("cannot truncate a node that reads pages".into())
            }
            Way::Denoise(_) => Err("cannot truncate a denoising node".into()),
            // What it keeps between steps is of everything it read: it cannot be had again as it was earlier.
            Way::Window(node) if !node.state.is_empty() => {
                Err("cannot truncate a node that keeps state between its steps".into())
            }
            _ => Ok(()),
        }
    }

    /// Whether the node, rolled back to `head` positions of its output, can go on from there, and if not, why.
    pub(super) fn keeps(&self, spec: &Manifest, head: u64) -> Result<(), String> {
        match &self.0 {
            Way::Autoregressive(node) if !node.keeps(spec, head) => Err(format!(
                "cannot truncate to {head}: the node no longer keeps what it would go on from"
            )),
            _ => Ok(()),
        }
    }

    /// What the node read of its input to make its output up to `pos`, by what it has made so far: where
    /// it reads again from when it is rolled back to there.  A window says; any other begins again.
    pub(super) fn made_of(&self, spec: &Manifest, main: &Stream, pos: u64) -> u64 {
        self.window()
            .map_or(0, |node| node.in_of(main, spec.advance.stride(), pos))
    }

    /// What the node has made of its input up to `pos`: where its own output is rolled back to when its
    /// input is cut back to there.  A window says; any other begins again.
    pub(super) fn made_from(&self, spec: &Manifest, main: &Stream, pos: u64) -> u64 {
        self.window()
            .map_or(0, |node| node.out_of(main, spec.advance.stride(), pos, 0))
    }

    /// Rolled back: its first output now ends at `head`, and of a window's input what is left was made of
    /// it up to `made_of`.  `input`: the stream it reads, if it reads one, and its reader of it.
    pub(super) fn rewind(
        &mut self,
        head: u64,
        made_of: u64,
        spec: &Manifest,
        arena: &mut Arena,
        input: Option<&mut Stream>,
        reader: usize,
    ) {
        match &mut self.0 {
            Way::Autoregressive(node) => node.rewind(head, spec, arena),
            Way::Window(node) => {
                let input = input.expect("a window reads a stream");
                node.rewind(made_of, spec.advance.stride(), input, reader);
            }
            Way::Denoise(_) => unreachable!("refused by rewindable"),
        }
    }

    /// Batches the node still runs after its next before its next output is made: a denoiser's steps
    /// after this one, a prompt's chunks after this one.
    pub(super) fn batches_after(&self, spec: &Manifest) -> u64 {
        match &self.0 {
            Way::Autoregressive(node) => node.batches_after(spec),
            Way::Denoise(node) => node.batches_after(spec),
            Way::Window(_) => 0,
        }
    }

    /// The position of the node's outputs (they advance together) that position `pos` of its input goes
    /// into; `main` is its first output.
    pub(super) fn out_of(&self, spec: &Manifest, main: &Stream, pos: u64, elsewhere: u64) -> u64 {
        match &self.0 {
            Way::Autoregressive(node) => node.out_of(spec, main, pos),
            Way::Window(node) => node.out_of(main, spec.advance.stride(), pos, elsewhere),
            Way::Denoise(_) => 0,
        }
    }

    /// The position of the node's input that its step making output position `pos` consumes.
    pub(super) fn in_of(&self, spec: &Manifest, main: &Stream, pos: u64) -> u64 {
        match &self.0 {
            Way::Autoregressive(node) => node.in_of(spec, main, pos),
            Way::Window(node) => node.in_of(main, spec.advance.stride(), pos),
            Way::Denoise(_) => 0,
        }
    }
}

/// What a test of the scheduler sets a node to, and reads of it.
#[cfg(test)]
impl NodeState {
    pub(super) fn tokens(&self) -> &Autoregressive {
        self.autoregressive().expect("an autoregressive node")
    }

    pub(super) fn windowed(&self) -> &Window {
        self.window().expect("a window node")
    }

    pub(super) fn windowed_mut(&mut self) -> &mut Window {
        match &mut self.0 {
            Way::Window(node) => node,
            _ => panic!("not a window node"),
        }
    }
}

#[cfg(test)]
impl From<Autoregressive> for NodeState {
    fn from(node: Autoregressive) -> Self {
        NodeState(Way::Autoregressive(node))
    }
}

#[cfg(test)]
impl From<Window> for NodeState {
    fn from(node: Window) -> Self {
        NodeState(Way::Window(node))
    }
}
