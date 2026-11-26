//! Scheduler: turns sessions on pipelines into batches on one device.
//!
//! The unit of scheduling is a step, never a session.  Every tick, for each
//! stepper, the runnable nodes are ordered by the deadline of what they will
//! produce next (earliest first, undated last) and packed into one batch
//! until the stepper's token budget, its time budget or the earliest
//! deadline would be violated.  Memory is taken from the arena as steps are
//! packed; when it runs out, the most recently admitted running session is
//! preempted and recomputed later.
//!
//! The scheduler owns the arena and the streams.  Python owns the bytes and
//! the math; it receives batches, executes them and reports outputs back.

use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};

use crate::cost::{CostModel, Resource};
use crate::count::Counts;
use crate::page::{Arena, ClassId, OutOfMemory, PageId};
use crate::pipeline::{Node, Pipeline};
use crate::stream::{Clock, Element, Payload, Stream};

mod autoregressive;
mod complete;
mod deadline;
mod denoise;
mod door;
mod rewind;
mod tick;
mod window;

pub type SessionId = u64;
pub type StepperId = usize;

#[derive(Clone, Debug, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub max_new: u32,
    pub eos: Vec<i32>,
    pub seed: Option<u64>,
    pub repetition_penalty: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: -1,
            max_new: 16,
            eos: Vec::new(),
            seed: None,
            repetition_penalty: 1.0,
        }
    }
}

/// How a stepper advances a node: one of three modes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Advance {
    /// One position a step, each sampled token the next one's input.  A node
    /// that reads a stream takes pages from it: one for every -1 of its
    /// prompt, then one a step.
    #[default]
    Autoregressive,
    /// Every step takes up to `stride` new positions of the node's input with
    /// `lookback` before them.  With `first`, the steps start at `first` and
    /// grow with what came before (first, first, 2 first, ...) up to `stride`:
    /// a short first step for a reader that wants its first output soon.
    Window {
        stride: u64,
        lookback: u64,
        first: u64,
    },
    /// `steps` steps over resident state, then one output.  A node that reads
    /// a stream runs once it has closed, and every step sees all of it.
    Denoise { num_inference_steps: u32 },
}

impl Advance {
    pub fn check(&self) -> Result<(), String> {
        match *self {
            Advance::Window { stride: 0, .. } => Err("a window needs a stride".into()),
            Advance::Window { stride, first, .. } if first > stride => {
                Err("a window's first step is longer than its stride".into())
            }
            Advance::Denoise {
                num_inference_steps: 0,
            } => Err("denoising needs a step".into()),
            _ => Ok(()),
        }
    }
}

impl Advance {
    /// A window's stride, and its lookback: 0 for any other way to advance.
    pub(super) fn stride(&self) -> u64 {
        match *self {
            Advance::Window { stride, .. } => stride,
            _ => 0,
        }
    }

    pub(super) fn lookback(&self) -> u64 {
        match *self {
            Advance::Window { lookback, .. } => lookback,
            _ => 0,
        }
    }

    /// Positions of its input a node that advances this way takes a step, as the world gives them: a
    /// window its stride, a conversation one.  None for a denoiser, which reads a stream once it has closed.
    pub(super) fn positions(&self) -> Option<u64> {
        match *self {
            Advance::Window { stride, .. } => Some(stride),
            Advance::Autoregressive => Some(1),
            Advance::Denoise { .. } => None,
        }
    }

    /// Whether a node that advances this way may read more than one stream: a denoiser does, each whole.
    pub(super) fn reads_several(&self) -> bool {
        matches!(self, Advance::Denoise { .. })
    }
}

/// Positions a window takes in its next step, having consumed `consumed` (see `Advance::Window`).
pub fn window_step(stride: u64, first: u64, consumed: u64) -> u64 {
    if first == 0 {
        stride
    } else {
        consumed.max(first).min(stride)
    }
}

/// What the scheduler needs to know about a stepper.  Everything else about
/// the model stays in Python.
/// What a stepper says of itself.  Every field but the name has a default that asks for nothing (no pages, no
/// reservation, no second output), so that a manifest says only what its stepper needs.
#[derive(Clone, Debug, Default)]
pub struct Manifest {
    pub name: String,
    pub advance: Advance,
    /// Page class and tokens per page for autoregressive KV state.
    pub kv_class: Option<ClassId>,
    pub tokens_per_page: u32,
    /// Bytes of state read per token of context (cost model input).
    pub state_bytes_per_token: u64,
    /// Pages of resident state per session (what a denoiser or recurrent layers keep).
    pub state_pages: Option<(ClassId, u32)>,
    pub max_num_batched_tokens: u32,
    pub max_batch_size: u32,
    /// Seconds between the steps it is promised: a real-time reservation.
    /// Deadlines inherit through it in place of the measured step time.
    pub period: Option<f64>,
    /// Seconds a batch must fit.
    pub budget: Option<f64>,
    /// Page class of what the stepper emits on its second output: one page per position
    /// it computes, plus `emit_extra` per autoregressive step.  The scheduler
    /// hands a step its pages; the stepper only fills them.
    pub emit: Option<ClassId>,
    /// Pages an autoregressive step may emit beyond its positions (what it adds around them).
    pub emit_extra: u32,
    /// Pages a window step may emit beside one a position: what else it makes of what it took, which is
    /// there some steps and not others (a second of a call's microphone, and the frame its camera sent in it).
    pub emit_beside: u32,
    /// Tokens a decode step may sample in one batch, each the next one's input on the device: the
    /// host reads them back once, not once a token.  Rows that penalize repeats or read pages take one.
    pub decode_steps: u32,
    /// An autoregressive node that reads a stream: tokens it samples per element it reads before it
    /// takes the next, or 0 to sample until a stop token.  With 1 the page rides with the token, one
    /// position a step (a talker); otherwise an element's positions are the node's, a page each, and
    /// what it samples follows them.
    pub per_element: u32,
    /// Positions of KV an autoregressive node keeps (0: all of them): as it computes on, the pages wholly
    /// before its window are freed and `base` moves up, so a conversation's memory is bounded.  The node's
    /// step attends to its pages from `base`; positions stay absolute.
    pub sliding_window: u64,
    /// With a window: the pages of the node's prompt are kept when the window moves past them, and the node's
    /// step attends to them and then to its window.  A call that outlasts its window still knows what it was
    /// told it is.
    pub keep_prompt: bool,
    /// The programs the stepper runs chunks of prompts as, if it runs them apart from single positions.
    pub chunks: Option<Chunks>,
    /// The programs the stepper runs a batch of single positions as, by their rows (ascending): a batch is run
    /// as the smallest that holds it, the rows it is short of made up, and takes what that many take.  Empty:
    /// a batch takes what its own rows do.
    pub position_rows: Vec<u32>,
    /// What runs it: steppers of one worker take turns, and those of different workers run at once.  The
    /// door counts a round's time so.
    pub worker: u32,
    /// Sessions it has room for at once, where it keeps a session's state in a slot of its own and not in
    /// pages (0: it keeps none, and takes as many as come).  The door holds no more than the fewest.
    pub slots: u32,
}

/// A stepper's programs for chunks of prompts: a batch of chunks is at most `rows` of them, run as the
/// smallest program of `tokens` (ascending) that holds the batch's.  Such a stepper gets a batch of chunks or
/// a batch of single positions and never one of both, since a batch of both would run every row as the slower
/// kind; positions go first, so this is for a stepper whose positions come on the world's clock and leave
/// time between them.  And what a batch of chunks takes is then what its program takes, whatever is in it, which the
/// scheduler sees once and knows: a batch that has to end by some time is given the program that does.
impl Manifest {
    /// The class of an autoregressive stepper's KV pages, and the tokens a page of it holds.  `open` refuses a
    /// node whose autoregressive stepper names no class, so a node that is stepped has one.
    pub(super) fn kv(&self) -> (ClassId, u32) {
        let class = self
            .kv_class
            .expect("an autoregressive node is not opened on a stepper without a KV class");
        (class, self.tokens_per_page)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Chunks {
    pub rows: u32,
    pub tokens: Vec<u32>,
}

impl NodeState {
    /// Still in its prompt: nothing said yet, and positions of the prompt left to compute.
    fn in_prompt(&self) -> bool {
        match self {
            NodeState::Autoregressive(Autoregressive {
                tokens,
                num_computed_tokens,
                generated,
                reading,
                ..
            }) => *generated == 0 && *num_computed_tokens < prompt_of(tokens, *generated, reading),
            _ => false,
        }
    }
}

impl StepKind {
    /// A chunk of a prompt, or of an element's positions: more than one position of a conversation, or
    /// positions nothing is sampled after.  Not the one position a step that is under way takes and answers.
    fn chunk(&self) -> bool {
        matches!(self, StepKind::Autoregressive { tokens, sample, .. } if tokens.len() != 1 || !sample)
    }
}

#[derive(Clone, Debug)]
pub enum StepKind {
    Autoregressive {
        /// Tokens to process this step (-1 where a page of the node's input goes).
        tokens: Vec<i32>,
        /// Position of the first of them.
        start: u64,
        /// Page table after allocation, from `base` on.
        pages: Vec<PageId>,
        /// Position of `pages[0]`: what the step attends to starts there.
        base: u64,
        /// Resident per-session state (recurrent layers), if the stepper has any.
        state: Vec<PageId>,
        /// A node that reads pages: one per position of this step; a decode
        /// step with none means the input is exhausted.
        embeds: Vec<PageId>,
        /// Whether this step produces a token.
        sample: bool,
        sampling: SamplingParams,
        /// Tokens the node generated before this step.
        generated: u32,
        /// A node that reads pages: positions of its prompt they fill (0 otherwise).
        warmup: u64,
        /// Pages for what this step emits on the node's second output: its positions plus two.
        emit: Vec<PageId>,
        /// Tokens the step may sample this batch: more than one only for decode, up to the manifest's `decode_steps`.
        decode_steps: u32,
        /// What the stepper needs of the tokens before `start`: all of them for
        /// a prompt chunk that reads pages (it lays out positions from what came before);
        /// for a step that penalizes repeats, the distinct ones, in order of
        /// value (a penalty counts a token once, and the set is bounded by the
        /// vocabulary where the history is not).
        context: Vec<i32>,
        /// A node that reads a stream: the stretch of it ends with what this step reads, and what the node
        /// says now is the last it says of it.
        last: bool,
        /// Since the node's last step its second output was closed by whoever reads it (`Scheduler::close`):
        /// the stretch it was writing is over, though it did not say so.
        cut: bool,
        cond: Option<Payload>,
    },
    Window {
        elements: Vec<Element>,
        from: u64,
        to: u64,
        /// Positions consumed for the first time in this step (zero on a final flush).
        fresh: u64,
        /// Pages for what this step emits: one per fresh position, when the stepper emits pages.
        emit: Vec<PageId>,
        last: bool,
        cond: Option<Payload>,
    },
    Denoise {
        denoise_step: u32,
        num_inference_steps: u32,
        pages: Vec<PageId>,
        /// The whole of the stream the node reads, if it reads one.
        elements: Vec<Element>,
        cond: Option<Payload>,
    },
}

#[derive(Clone, Debug)]
pub struct Step {
    pub session: SessionId,
    pub node: usize,
    /// Which of the node's lives the step was made in (`Session::lives`): what it makes is the node's only
    /// if the node is still in it.
    pub life: u32,
    pub kind: StepKind,
}

#[derive(Clone, Debug)]
pub struct Batch {
    pub id: u64,
    pub stepper: StepperId,
    pub steps: Vec<Step>,
    pub resource: Resource,
}

/// What a step made, whatever way its node advances: the positions it sampled, and the elements it made.
#[derive(Clone, Debug, Default)]
pub struct StepOutput {
    /// What an autoregressive step sampled, a position each (at most the step's `decode_steps`, the last
    /// perhaps the end): the token the node continues from first, then the values that ride with it
    /// downstream.  None for a chunk of a prompt, and for any other way to advance.
    pub sampled: Vec<Vec<i32>>,
    /// The elements the step made, each with the positions it covers: a window's or a denoiser's output; of an
    /// autoregressive step, what goes on the node's second output.
    pub elements: Vec<(Payload, u64)>,
    /// An autoregressive step's elements are the last of their stretch: the node's second output closes
    /// behind them, and opens again with the next the node makes.
    pub last: bool,
}

impl StepOutput {
    /// Nothing made: a chunk of a prompt, a denoising step before the last.
    pub fn nothing() -> Self {
        Self::default()
    }

    /// One sampled token.
    pub fn token(t: i32) -> Self {
        Self::tokens(vec![t], Vec::new())
    }

    /// One sampled position that carries more than its token.
    pub fn position(values: Vec<i32>) -> Self {
        StepOutput {
            sampled: vec![values],
            ..Self::default()
        }
    }

    /// One sampled token, and elements for the node's second output.
    pub fn token_and(t: i32, elements: Vec<(Payload, u64)>) -> Self {
        Self::tokens(vec![t], elements)
    }

    /// Tokens sampled one after another in a batch of several steps, and elements for the second output.
    pub fn tokens(ts: Vec<i32>, elements: Vec<(Payload, u64)>) -> Self {
        StepOutput {
            sampled: ts.into_iter().map(|t| vec![t]).collect(),
            elements,
            last: false,
        }
    }

    /// Elements made, and nothing sampled.
    pub fn elements(elements: Vec<(Payload, u64)>) -> Self {
        StepOutput {
            elements,
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// An element of a stream the client reads.
    Output {
        session: SessionId,
        stream: String,
        element: ElementOut,
    },
    /// A stream the client reads closed, and its session goes on: a stretch of it is whole, and what the
    /// node says next opens it again.
    Paused {
        session: SessionId,
        stream: String,
    },
    Finished {
        session: SessionId,
    },
    Failed {
        session: SessionId,
        reason: String,
    },
}

/// Why the door did not let a session in.  It is no fault of the session's: another engine takes it, or
/// this one later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The scheduler has shut: what is open runs to its end, and nothing more opens.
    Closing,
    /// As many sessions are open as it was told to hold at once.
    Sessions,
    /// A session the world feeds, whose pages do not fit beside what the sessions open may still take.
    Memory,
    /// A session the world feeds, with which a round of steps would no longer fit a beat of the world's clock.
    Late,
}

impl Refusal {
    /// Every reason: what is counted by reason is read out for each, the ones that never were at nothing.
    pub const ALL: [Refusal; 4] = [
        Refusal::Closing,
        Refusal::Sessions,
        Refusal::Memory,
        Refusal::Late,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Refusal::Closing => "closing",
            Refusal::Sessions => "sessions",
            Refusal::Memory => "memory",
            Refusal::Late => "late",
        }
    }
}

/// Why `open` opened nothing: the session cannot run, and what is wrong with it; or it could, and the door
/// refused it.
#[derive(Clone, Debug, PartialEq)]
pub enum NotOpened {
    Invalid(String),
    Refused(Refusal),
}

impl std::fmt::Display for NotOpened {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NotOpened::Invalid(why) => f.write_str(why),
            NotOpened::Refused(why) => f.write_str(why.as_str()),
        }
    }
}

impl From<String> for NotOpened {
    fn from(why: String) -> NotOpened {
        NotOpened::Invalid(why)
    }
}

impl From<&str> for NotOpened {
    fn from(why: &str) -> NotOpened {
        NotOpened::Invalid(why.into())
    }
}

/// What the world gave on a stream that keeps its pace (`Scheduler::pace`) set its session's clock, or moved it:
/// where the clock now starts, and the beats that went without the session since it last was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Paced {
    pub start_ns: u64,
    pub slipped: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ElementOut {
    pub pos: u64,
    pub len: u64,
    pub payload: Payload,
}

/// An autoregressive node's reading of the stream it reads.
#[derive(Debug)]
struct Reading {
    /// Tokens of the prompt, placeholders included.
    prompt: usize,
    /// Positions of the stream that form the prompt (its -1s).
    warmup: u32,
    /// Positions of the stream consumed so far.
    consumed: u64,
    /// Tokens sampled since it last took a position of the stream.
    said: u32,
    /// It sampled a stop token since then, or said nothing when asked: its piece on what it read is said.
    stopped: bool,
    /// Stretches of the stream it has read to the end.
    stretch: u32,
}

impl Reading {
    /// Whether the node has nothing to say until it reads more: it has read nothing, stopped, or said
    /// its `per_element` tokens.
    fn quiet(&self, per_element: u32) -> bool {
        self.consumed == 0 || self.stopped || (per_element > 0 && self.said >= per_element)
    }
}

/// What a step's output, applied, leaves the scheduler to do for any node: how far its input is now read, if it
/// reads one as it goes, and whether it is done.
struct Applied {
    consumed_input: Option<u64>,
    finished: bool,
}

/// A node of a session, by the way its stepper advances it: each way is a type, with what it keeps.
#[derive(Debug)]
enum NodeState {
    Autoregressive(Autoregressive),
    Window(Window),
    Denoise(Denoise),
}

/// A node that advances a token at a time: its prompt, what it has computed and said, and the pages of both.
#[derive(Debug)]
struct Autoregressive {
    tokens: Vec<i32>,
    num_computed_tokens: usize,
    pages: Vec<PageId>,
    /// The position the node's table of pages counts from: a multiple of tokens per page, 0 until a context
    /// bound frees pages.  It is the position of `pages[0]`, unless the pages of its prompt are kept
    /// (`Manifest::keep_prompt`): then, once the window has moved past them, those come first and the
    /// window's are counted on from them.
    base: usize,
    state: Vec<PageId>,
    /// Full blocks already published to the content index.
    indexed: usize,
    hashes: Vec<u64>,
    /// What the first block's hash starts from (`build`).
    seed: u64,
    generated: u32,
    sampling: SamplingParams,
    reading: Option<Reading>,
    /// Its second output was closed by its reader, which its next step tells its stepper.
    cut: bool,
    cond: Option<Payload>,
    done: bool,
}

/// A node that advances over a window of its input: how far it has read.
#[derive(Debug)]
struct Window {
    consumed: u64,
    /// Stretches of its input it has read to the end, and where the one it is in began: a window looks
    /// back no further, and its first steps are short again.
    stretch: u32,
    start: u64,
    cond: Option<Payload>,
    done: bool,
}

/// A node that denoises its state a fixed number of times: which step it is at, and the state's pages.
#[derive(Debug)]
struct Denoise {
    denoise_step: u32,
    pages: Vec<PageId>,
    cond: Option<Payload>,
    done: bool,
}

impl NodeState {
    /// A node as it stands before its first step, by the way its stepper advances it: the one place a way to
    /// advance is turned into the node that advances that way.
    fn open(
        node: &Node,
        stepper: StepperId,
        spec: &Manifest,
        prompt: Option<&Payload>,
        sampling: SamplingParams,
        cond: Option<Payload>,
        now_ns: u64,
    ) -> Result<Self, String> {
        Ok(match spec.advance {
            Advance::Autoregressive => NodeState::Autoregressive(Autoregressive::open(
                node, stepper, spec, prompt, sampling, cond, now_ns,
            )?),
            Advance::Window { .. } => NodeState::Window(Window::open(node, cond)?),
            Advance::Denoise { .. } => NodeState::Denoise(Denoise::open(prompt, cond)),
        })
    }

    /// The node, if it advances a token at a time.
    fn autoregressive(&self) -> Option<&Autoregressive> {
        match self {
            NodeState::Autoregressive(node) => Some(node),
            _ => None,
        }
    }

    /// The node, if it advances over a window of its input.
    fn window(&self) -> Option<&Window> {
        match self {
            NodeState::Window(node) => Some(node),
            _ => None,
        }
    }

    /// Every page the node holds goes back to the arena.
    fn free(&mut self, spec: &Manifest, arena: &mut Arena) {
        match self {
            NodeState::Autoregressive(node) => node.free(spec, arena),
            NodeState::Denoise(node) => node.free(spec, arena),
            NodeState::Window(_) => {}
        }
    }

    /// Over, outside a step: done, and holding no page.
    fn end(&mut self, spec: &Manifest, arena: &mut Arena) {
        self.free(spec, arena);
        match self {
            NodeState::Autoregressive(Autoregressive { done, .. })
            | NodeState::Window(Window { done, .. })
            | NodeState::Denoise(Denoise { done, .. }) => *done = true,
        }
    }

    fn done(&self) -> bool {
        match self {
            NodeState::Autoregressive(Autoregressive { done, .. })
            | NodeState::Window(Window { done, .. })
            | NodeState::Denoise(Denoise { done, .. }) => *done,
        }
    }

    /// Whether the node has a step to take now.
    fn runnable(&self, spec: &Manifest, session: &Session, n: usize) -> bool {
        match self {
            NodeState::Autoregressive(node) => node.runnable(spec, session, n),
            NodeState::Window(node) => node.runnable(spec, session, n),
            NodeState::Denoise(node) => node.runnable(session, n),
        }
    }

    /// The node's next step, of at most `room` positions, with its pages taken from the arena; None if the
    /// arena has none to give.
    fn step(
        &mut self,
        spec: &Manifest,
        arena: &mut Arena,
        pipeline: &Pipeline,
        n: usize,
        streams: &[Stream],
        room: u32,
    ) -> Option<(StepKind, Resource)> {
        match self {
            NodeState::Autoregressive(node) => node.step(spec, arena, pipeline, n, streams, room),
            NodeState::Window(node) => node.step(spec, arena, pipeline, n, streams),
            NodeState::Denoise(node) => node.step(spec, arena, pipeline, n, streams),
        }
    }

    /// A step that did not make it into a batch is undone: what the node took for it goes back.
    fn unstep(&mut self, spec: &Manifest, arena: &mut Arena) {
        if let NodeState::Autoregressive(node) = self {
            node.unstep(spec, arena);
        }
    }

    /// What a step of the node's made, applied: to the node, and to the streams it writes.
    fn apply(
        &mut self,
        kind: &StepKind,
        out: StepOutput,
        spec: &Manifest,
        arena: &mut Arena,
        node: &Node,
        streams: &mut [Stream],
    ) -> Result<Applied, String> {
        match self {
            NodeState::Autoregressive(state) => state.apply(kind, out, spec, arena, node, streams),
            NodeState::Window(state) => state.apply(kind, out, spec, arena, node, streams),
            NodeState::Denoise(state) => state.apply(kind, out, spec, arena, node, streams),
        }
    }

    /// Whether the node, as it was opened, can run on `pipeline` at all.
    fn fits(&self, node: &Node, spec: &Manifest, pipeline: &Pipeline) -> Result<(), String> {
        match self {
            NodeState::Autoregressive(state) => state.fits(node, spec, pipeline),
            _ => Ok(()),
        }
    }

    /// What the door counts of the node (`Autoregressive::holds`): the pages of KV it may still take, the
    /// pages of resident state it holds, and the stream it emits pages on.
    fn holds<'a>(
        &self,
        spec: &Manifest,
        outputs: &'a [usize],
    ) -> (Option<(ClassId, usize)>, usize, Option<&'a usize>) {
        match self {
            NodeState::Autoregressive(node) => node.holds(spec, outputs),
            NodeState::Denoise(node) => (None, node.pages.len(), None),
            NodeState::Window(_) => (None, 0, outputs.first()),
        }
    }

    /// The positions of its input the node's prompt takes, while it has computed nothing.
    fn waits_for(&self) -> Option<u64> {
        self.autoregressive().and_then(Autoregressive::waits_for)
    }

    /// Positions of context a step of the node attends to as it stands.
    fn context(&self) -> u64 {
        self.autoregressive().map_or(0, Autoregressive::context)
    }

    /// The node takes the next element of its input, if it is one that takes them whole and is ready to.
    fn feed(&mut self, per_element: u32, input: &Stream) {
        if let NodeState::Autoregressive(node) = self {
            node.feed(per_element, input);
        }
    }

    /// The node's second output was closed by whoever reads it: its next step tells its stepper.
    fn cut(&mut self) {
        if let NodeState::Autoregressive(node) = self {
            node.cut = true;
        }
    }

    /// The stretch of its input the node is in was closed by whoever reads what it makes of it, at `head`:
    /// it makes no more of it.  Whether it was still in it.
    fn skip(
        &mut self,
        head: u64,
        stretches: u32,
        spec: &Manifest,
        arena: &mut Arena,
    ) -> Result<bool, String> {
        match self {
            NodeState::Autoregressive(node) => node.skip(head, stretches, spec, arena),
            NodeState::Window(node) => Ok(node.skip(head, stretches)),
            // It reads a stream once it has closed, and is then on its way.
            NodeState::Denoise(_) => Ok(false),
        }
    }

    /// The stretch the node was reading is over outside a step: it starts over from its prompt.
    fn rest(&mut self, spec: &Manifest, arena: &mut Arena) -> Result<(), String> {
        match self {
            NodeState::Autoregressive(node) => node.rest(spec, arena),
            _ => unreachable!("a window ends a stretch in the step that flushes it"),
        }
    }

    /// Whether what the node made can be made again once its pages are taken back.
    fn restartable(&self) -> bool {
        self.autoregressive()
            .is_none_or(Autoregressive::restartable)
    }

    /// The node has computed something that pages taken back would undo.
    fn running(&self) -> bool {
        self.autoregressive().is_some_and(Autoregressive::running)
    }

    /// The node gives up its pages, to compute again from its prompt later.
    fn forget(&mut self, spec: &Manifest, arena: &mut Arena) {
        if let NodeState::Autoregressive(node) = self {
            node.forget(spec, arena);
        }
    }

    /// Whether the node can be rolled back, and if not, why.
    fn rewindable(&self) -> Result<(), String> {
        match self {
            NodeState::Autoregressive(node) if !node.restartable() => {
                Err("cannot truncate a node that reads pages".into())
            }
            NodeState::Denoise(_) => Err("cannot truncate a denoising node".into()),
            _ => Ok(()),
        }
    }

    /// What the node read of its input to make its output up to `pos`, by what it has made so far: where
    /// it reads again from when it is rolled back to there.  A window says; any other begins again.
    fn made_of(&self, spec: &Manifest, main: &Stream, pos: u64) -> u64 {
        self.window()
            .map_or(0, |node| node.in_of(main, spec.advance.stride(), pos))
    }

    /// What the node has made of its input up to `pos`: where its own output is rolled back to when its
    /// input is cut back to there.  A window says; any other begins again.
    fn made_from(&self, spec: &Manifest, main: &Stream, pos: u64) -> u64 {
        self.window()
            .map_or(0, |node| node.out_of(main, spec.advance.stride(), pos))
    }

    /// Rolled back: its first output now ends at `head`, and of a window's input what is left was made of
    /// it up to `made_of`.  `input`: the stream it reads, if it reads one, and its reader of it.
    fn rewind(
        &mut self,
        head: u64,
        made_of: u64,
        spec: &Manifest,
        arena: &mut Arena,
        input: Option<&mut Stream>,
        reader: usize,
    ) {
        match self {
            NodeState::Autoregressive(node) => node.rewind(head, spec, arena),
            NodeState::Window(node) => {
                let input = input.expect("a window reads a stream");
                node.rewind(made_of, spec.advance.stride(), input, reader);
            }
            NodeState::Denoise(_) => unreachable!("refused by rewindable"),
        }
    }

    /// Batches the node still runs after its next before its next output is made: a denoiser's steps
    /// after this one, a prompt's chunks after this one.
    fn batches_after(&self, spec: &Manifest) -> u64 {
        match self {
            NodeState::Autoregressive(node) => node.batches_after(spec),
            NodeState::Denoise(node) => node.batches_after(spec),
            NodeState::Window(_) => 0,
        }
    }

    /// The position of the node's outputs (they advance together) that position `pos` of its input goes
    /// into; `main` is its first output.
    fn out_of(&self, spec: &Manifest, main: &Stream, pos: u64) -> u64 {
        match self {
            NodeState::Autoregressive(node) => node.out_of(spec, main, pos),
            NodeState::Window(node) => node.out_of(main, spec.advance.stride(), pos),
            NodeState::Denoise(_) => 0,
        }
    }

    /// The position of the node's input that its step making output position `pos` consumes.
    fn in_of(&self, spec: &Manifest, main: &Stream, pos: u64) -> u64 {
        match self {
            NodeState::Autoregressive(node) => node.in_of(spec, main, pos),
            NodeState::Window(node) => node.in_of(main, spec.advance.stride(), pos),
            NodeState::Denoise(_) => 0,
        }
    }
}

/// An event as it waits to be read.  Whether an output is late is known only when it is handed over, and by
/// then its session may be over: so what that takes rides with it.
struct Made {
    event: Event,
    /// An output's time by its stream's clock, where the stream has one: that of its first position.
    due: Option<u64>,
    /// For a session's first output on a stream: when the session opened.
    opened: Option<u64>,
}

impl From<Event> for Made {
    fn from(event: Event) -> Made {
        Made {
            event,
            due: None,
            opened: None,
        }
    }
}

struct Session {
    pipeline: Pipeline,
    /// The stepper of each node.
    steppers: Vec<StepperId>,
    nodes: Vec<NodeState>,
    /// One per stream of the pipeline.  Reader `i` of a stream is the `i`-th node
    /// that reads it, in pipeline order; the client, if it reads the stream, comes
    /// last.
    streams: Vec<Stream>,
    arrival: u64,
    /// Order of admission into running state, for preemption.
    seq: u64,
    failed: bool,
    /// For each stream the client reads: the stretches of it the client was told have closed.
    told: Vec<u32>,
    /// The streams that keep the world's pace (`Scheduler::pace`), each with the rate and the lead its clock
    /// has: they are dated together, when the world starts giving, and move together when it falls behind.
    paced: Vec<(usize, f64, u64)>,
    /// For each node: how often it was taken back or stopped outside a step of its own (a truncation, a
    /// stream closed by its reader).  A step in flight then was made of what is no longer so, and what it
    /// makes lands on nothing.
    lives: Vec<u32>,
}

struct StepperState {
    spec: Manifest,
    cost: CostModel,
    /// Seconds each program of chunks was seen to take (`Manifest::chunks`, in its order), None until it has
    /// run: the longest of late, since it is asked whether a batch will be over by some time (`program`).
    took: Vec<Option<f64>>,
    /// A batch of this stepper is in flight: it gets no other until that one is back.
    busy: bool,
}

impl StepperState {
    /// What a batch of `r` is taken to cost as.  One of single positions, on a stepper that runs those as
    /// programs of fixed rows (`Manifest::position_rows`), ran as the smallest program that holds it: in the
    /// rows that ran its time is a line, where in the batch's own it is a staircase, which a line through
    /// two batches foresees nothing of.
    fn as_run(&self, r: Resource) -> Resource {
        let holds = |rows: &&u32| r.tokens == r.rows && **rows as u64 >= r.rows;
        match self.spec.position_rows.iter().find(holds) {
            Some(&rows) => Resource {
                rows: rows as u64,
                tokens: rows as u64,
                ..r
            },
            None => r,
        }
    }

    /// Seconds a batch of `r` is predicted to take, once enough batches have been seen.
    fn predict(&self, r: Resource) -> Option<f64> {
        self.cost.predict(self.as_run(r))
    }
}

pub struct Scheduler {
    pub arena: Arena,
    steppers: Vec<StepperState>,
    stepper_by_name: HashMap<String, StepperId>,
    sessions: HashMap<SessionId, Session>,
    /// Admission order, oldest first.
    order: VecDeque<SessionId>,
    batches: HashMap<u64, Batch>,
    next_batch: u64,
    next_seq: u64,
    /// Events not yet read, each with what the count needs of an output when it is (`Made`).
    events: Vec<Made>,
    pub counts: Counts,
    /// When a batch the last tick held back should go: the earliest deadline among its steps, less the time
    /// the batch is predicted to take.  None when nothing was held.
    held: Option<u64>,
    /// The door (`open`): sessions it lets be open at once, if that is bounded, and whether it has shut.
    max_sessions: Option<usize>,
    shut: bool,
}

/// What a held batch leaves itself over its prediction: the cost model's error, and the engine's.
const HOLD_GUARD_NS: u64 = 8_000_000;

/// How much longer than it was seen to take a program of chunks is taken to take.  It is first seen when
/// nothing else is running, and trusted when frames are: on an H200 a program that took 58 ms alone took 68
/// beside the frames of sixty-four calls, and the calls were a frame late for it, once.
const PROGRAM_ALLOWANCE: f64 = 1.25;

impl Scheduler {
    pub fn new(arena: Arena) -> Scheduler {
        Scheduler {
            arena,
            steppers: Vec::new(),
            stepper_by_name: HashMap::new(),
            sessions: HashMap::new(),
            order: VecDeque::new(),
            batches: HashMap::new(),
            next_batch: 0,
            next_seq: 0,
            events: Vec::new(),
            counts: Counts::default(),
            held: None,
            max_sessions: None,
            shut: false,
        }
    }

    /// When the batch the last `tick` held back is due to go, if it held one: the moment to tick again, unless
    /// something comes in first.
    pub fn wake(&self) -> Option<u64> {
        self.held
    }

    pub fn register(&mut self, spec: Manifest) -> StepperId {
        assert!(spec.max_num_batched_tokens > 0 && spec.max_batch_size > 0);
        spec.advance
            .check()
            .expect("a manifest is checked by whoever makes it (the binding does, and says why)");
        let id = self.steppers.len();
        self.counts.steppers.push(Default::default());
        self.stepper_by_name.insert(spec.name.clone(), id);
        self.steppers.push(StepperState {
            took: vec![None; spec.chunks.as_ref().map_or(0, |c| c.tokens.len())],
            spec,
            cost: CostModel::new(0.995),
            busy: false,
        });
        id
    }

    /// Count from here.  What came before is not what was served: a server warms itself with sessions of its
    /// own, whose first token waits for a kernel to compile.
    pub fn recount(&mut self) {
        self.counts = Counts {
            steppers: vec![Default::default(); self.steppers.len()],
            ..Default::default()
        };
    }

    /// The steppers' names, in the order they were registered.
    pub fn steppers(&self) -> impl Iterator<Item = &str> {
        self.steppers.iter().map(|s| s.spec.name.as_str())
    }

    pub fn stepper(&self, name: &str) -> Option<StepperId> {
        self.stepper_by_name.get(name).copied()
    }

    /// Seconds a batch of `stepper` that asks for `r` is predicted to take.
    pub fn predict(&self, stepper: StepperId, r: Resource) -> Option<f64> {
        self.steppers[stepper].predict(r)
    }

    /// Seconds each of `stepper`'s programs of chunks was last seen to take, by its tokens.
    pub fn took(&self, stepper: StepperId) -> Vec<(u32, Option<f64>)> {
        let s = &self.steppers[stepper];
        let tokens = s.spec.chunks.iter().flat_map(|c| c.tokens.iter().copied());
        tokens.zip(s.took.iter().copied()).collect()
    }

    /// The largest of `stepper`'s programs of chunks that will be over within `left` seconds, in tokens.  One
    /// that has not run is taken for its nearest smaller one that has, token for token, which is more than
    /// it will take; or with none, for the nearest larger.  Where none has run at all the smallest goes, which
    /// is how the first is found out.  None when not even the smallest will be over.
    fn program(&self, stepper: StepperId, left: f64) -> Option<u32> {
        let s = &self.steppers[stepper];
        let tokens = &s.spec.chunks.as_ref()?.tokens;
        if left <= 0.0 {
            return None;
        }
        let expected = |i: usize| {
            let scaled = |j: usize| s.took[j].map(|t| t * tokens[i] as f64 / tokens[j] as f64);
            s.took[i]
                .or_else(|| (0..i).rev().find_map(scaled))
                .or_else(|| s.took[i..].iter().flatten().next().copied())
        };
        let within = |i: usize| expected(i).is_some_and(|t| t * PROGRAM_ALLOWANCE <= left);
        let fits = (0..tokens.len()).rev().find(|&i| within(i));
        match fits {
            Some(i) => Some(tokens[i]),
            None => s.took.iter().all(Option::is_none).then(|| tokens[0]),
        }
    }
}

/// Node `n`'s input, the one stream it advances over: (its reader index on the stream, the stream).
fn input_reader(pipeline: &Pipeline, n: usize) -> (usize, usize) {
    let s = pipeline.nodes[n].inputs[0];
    let reader = pipeline.readers(s).position(|m| m == n).unwrap();
    (reader, s)
}

/// Of the pages a step was given for what it emits, those it did not put in what it made go back to the arena:
/// all of them, if what it made is refused.
fn give_back(arena: &mut Arena, class: ClassId, given: &[PageId], made: Option<&[(Payload, u64)]>) {
    let used: Vec<PageId> = made
        .into_iter()
        .flatten()
        .filter_map(|(payload, _)| match payload {
            Payload::Pages { pages, .. } => Some(pages.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    let back: Vec<PageId> = given
        .iter()
        .copied()
        .filter(|p| !used.contains(p))
        .collect();
    arena.free_all(class, &back);
}

/// The pages a step was given for what its step emits.
fn emit_pages(kind: &StepKind) -> &[PageId] {
    match kind {
        StepKind::Autoregressive { emit, .. } | StepKind::Window { emit, .. } => emit,
        StepKind::Denoise { .. } => &[],
    }
}

/// Node `n`'s reader index on its input stream, and the stream.
fn input_of(session: &Session, n: usize) -> (usize, &Stream) {
    let (reader, s) = input_reader(&session.pipeline, n);
    (reader, &session.streams[s])
}

/// How far the placeholders a node that reads pages has to run reach, when it has some: its prompt, as
/// long as that has not run; then an element it took (`feed`).  A node that samples one token a position
/// has none pending once it has a token: the page rides with it.
fn holes(tokens: &[i32], num_computed_tokens: usize, reading: &Reading) -> Option<usize> {
    if num_computed_tokens < reading.prompt {
        Some(reading.prompt)
    } else if tokens[num_computed_tokens..].iter().any(|&t| t < 0) {
        Some(tokens.len())
    } else {
        None
    }
}

/// What is over for a node outside a step, its input having closed where the node had read to.
enum Settled {
    /// The stretch: the input may open again, and the node with it.
    Stretch,
    /// The node: its input has ended.
    Node,
}

/// A node with nothing left to read of its input's stretch and nothing left to say of it: the input closed
/// where the node consumed, no placeholders pending, and the node stopped (or read nothing, its prompt run);
/// a window, with every stretch flushed.  Whether that is the node's end is whether its input has ended.
fn settled(session: &Session, n: usize) -> Option<Settled> {
    let over = |input: usize| match session.streams[input].ended() {
        true => Settled::Node,
        false => Settled::Stretch,
    };
    match &session.nodes[n] {
        NodeState::Autoregressive(Autoregressive {
            tokens,
            num_computed_tokens,
            reading: Some(r),
            done: false,
            ..
        }) => {
            let (_, s) = input_reader(&session.pipeline, n);
            let quiet = !tokens[*num_computed_tokens..].iter().any(|&t| t < 0)
                && (r.stopped || (r.consumed == 0 && *num_computed_tokens >= r.prompt));
            // The stretch it is in, closed where it read to; or none it has not read through, and none to come.
            match session.streams[s].stretch_end(r.stretch) {
                Some(end) if quiet && end == r.consumed => Some(over(s)),
                None if quiet && session.streams[s].ended() => Some(Settled::Node),
                _ => None,
            }
        }
        NodeState::Window(Window {
            stretch,
            done: false,
            ..
        }) => {
            let (_, s) = input_reader(&session.pipeline, n);
            let input = &session.streams[s];
            (input.stretch_end(*stretch).is_none() && input.ended()).then_some(Settled::Node)
        }
        _ => None,
    }
}

/// Whether node `n` is fed by the world: it, or a node before it, reads a stream the client gives and has not
/// closed.  A node behind only closed streams and other nodes is fed by the scheduler.
fn fed_by_world(session: &Session, n: usize) -> bool {
    session.pipeline.nodes[n]
        .inputs
        .iter()
        .any(|&s| match session.pipeline.writer(s) {
            None => session.streams[s].closed().is_none(),
            Some(w) => fed_by_world(session, w),
        })
}

/// The streams of `session` the world still gives: no node writes them, and the client has not closed them.
fn given(session: &Session) -> impl Iterator<Item = usize> + '_ {
    (0..session.streams.len())
        .filter(|&s| session.pipeline.writer(s).is_none() && session.streams[s].closed().is_none())
}

/// Whether the world still feeds `session`: a stream the client gives is open.  Its input comes when the world
/// sends it, and what it needs it needs then.
fn fed(session: &Session) -> bool {
    given(session).next().is_some()
}

/// Once the client has closed every stream it gives, none of them opens again: they have ended, and their
/// readers with what is there.  Until then one that closed is closed for now (a camera turned off).
fn end_given(session: &mut Session) {
    if !fed(session) {
        for s in 0..session.streams.len() {
            if session.pipeline.writer(s).is_none() {
                session.streams[s].end();
            }
        }
    }
}

/// A step of a node as `make_step` counts it: a stride of a window, a position of a conversation with
/// `context` positions behind it, a denoising step.
fn a_step(spec: &Manifest, context: u64) -> Resource {
    match spec.advance {
        Advance::Window { stride, .. } => Resource {
            rows: 1,
            tokens: stride,
            ..Default::default()
        },
        Advance::Autoregressive => Resource {
            rows: 1,
            tokens: 1,
            tokens_ctx: context,
            state_bytes: spec.state_bytes_per_token * context,
        },
        Advance::Denoise { .. } => Resource {
            rows: 1,
            tokens: 1,
            ..Default::default()
        },
    }
}

/// The prompt of a conversation: what it was opened with, before it said anything.
fn prompt_of(tokens: &[i32], generated: u32, reading: &Option<Reading>) -> usize {
    reading
        .as_ref()
        .map_or(tokens.len() - generated as usize, |r| r.prompt)
}

/// What a step of a node costs once its session is under way: a conversation's, with all the context it will
/// ever keep (`kept`; every position it has, where its stepper keeps no window).
fn steady(spec: &Manifest, node: &NodeState) -> Resource {
    let context = match node {
        NodeState::Autoregressive(Autoregressive {
            tokens,
            generated,
            sampling,
            reading,
            ..
        }) => kept(
            spec,
            prompt_of(tokens, *generated, reading),
            sampling.max_new as usize,
        )
        .unwrap_or(tokens.len()),
        _ => 0,
    };
    a_step(spec, context as u64)
}

/// Positions of context a node keeps at most, when its stepper keeps a window of it: the window, or all it
/// will ever have where that is less.  A node that may say only `max_new` never has a window's worth: a call
/// that may last only so long is read only so far back.
fn kept(spec: &Manifest, prompt: usize, max_new: usize) -> Option<usize> {
    let window = spec.sliding_window as usize;
    // A prompt that is kept is kept beside the window, to the page it ends in.
    let beside = match spec.keep_prompt {
        true => prompt.next_multiple_of(spec.tokens_per_page.max(1) as usize),
        false => 0,
    };
    (window > 0).then(|| (window + beside).min(prompt.saturating_add(max_new)))
}

/// Pages of KV a node holds at most, when its stepper keeps a window of it: what it keeps (`kept`), and the
/// page its newest position is in.  A step attends to that and writes what it computes: one position, but for
/// a chunk of a prompt longer than the window, which is in the table with the window before it.
fn kv_bound(spec: &Manifest, prompt: usize, max_new: usize) -> Option<usize> {
    let kept = kept(spec, prompt, max_new)?;
    let chunk = if prompt > spec.sliding_window as usize {
        prompt.min(spec.max_num_batched_tokens as usize)
    } else {
        0
    };
    Some((kept + chunk).div_ceil(spec.tokens_per_page as usize) + 1)
}

/// Whether what the world still feeds node `n` comes on a clock: every open stream the client gives, behind it,
/// is dated.  A batch is held for steps the world is still to feed; a stream without a clock promises nothing
/// (a caller who has not spoken yet, a prompt typed whenever), and nobody waits on it.
fn dated_by_world(session: &Session, n: usize) -> bool {
    session.pipeline.nodes[n]
        .inputs
        .iter()
        .all(|&s| match session.pipeline.writer(s) {
            None => session.streams[s].closed().is_some() || session.streams[s].clock.is_some(),
            Some(w) => dated_by_world(session, w),
        })
}

/// When position `pos` of `stream` must be ready: its clock's time, less the clock's lead.
fn deadline_of(stream: &Stream, pos: u64) -> Option<u64> {
    stream
        .clock
        .map(|c| c.time_ns(pos).saturating_sub(c.lead_ns))
}

/// One page per position for `[from, from + n)` of a stream of page elements.
fn pages_at(input: &Stream, from: u64, n: u64) -> Vec<PageId> {
    let mut out = Vec::with_capacity(n as usize);
    for e in input.range(from, from + n) {
        let Payload::Pages { pages, .. } = &e.payload else {
            continue;
        };
        let lo = from.max(e.pos) - e.pos;
        let hi = (from + n).min(e.end()) - e.pos;
        out.extend_from_slice(&pages[lo as usize..hi as usize]);
    }
    out
}

/// The earlier of two deadlines, when there is one.
fn earliest(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// Which way a deadline is sought from a node: through what reads its outputs, or what it reads.
#[derive(Clone, Copy)]
enum Way {
    Down,
    Up,
}

/// The distinct tokens (placeholders aside), in order of value.
fn distinct(tokens: &[i32]) -> Vec<i32> {
    let mut v: Vec<i32> = tokens.iter().copied().filter(|&t| t >= 0).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// The end of the longest run of `tokens` from `num_computed_tokens` whose positions are all there: every
/// placeholder (-1) in it has one of the `pending` positions of the input the node has not read yet.
fn arrived(tokens: &[i32], num_computed_tokens: usize, pending: u64) -> usize {
    let mut left = pending;
    for (i, &t) in tokens[num_computed_tokens..].iter().enumerate() {
        if t < 0 {
            if left == 0 {
                return num_computed_tokens + i;
            }
            left -= 1;
        }
    }
    tokens.len()
}

/// Chained hashes of every full block of `tokens` starting at block
/// `from_token / tpp`, given the hashes of earlier blocks; the first block's parent is `seed`.
fn block_hashes(
    tokens: &[i32],
    tpp: usize,
    from_token: usize,
    prev: &[u64],
    seed: u64,
) -> Vec<u64> {
    let mut out = Vec::new();
    let mut b = from_token / tpp;
    let mut parent = if b == 0 { seed } else { prev[b - 1] };
    while (b + 1) * tpp <= tokens.len() {
        if b < prev.len() {
            parent = prev[b];
            b += 1;
            continue;
        }
        let mut h = DefaultHasher::new();
        parent.hash(&mut h);
        tokens[b * tpp..(b + 1) * tpp].hash(&mut h);
        parent = h.finish();
        out.push(parent);
        b += 1;
    }
    out
}

#[cfg(test)]
mod denoise_reads_tests;
#[cfg(test)]
mod fed_tests;
#[cfg(test)]
mod stateful_tests;
#[cfg(test)]
mod stretch_tests;
#[cfg(test)]
mod tests;
