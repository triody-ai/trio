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
use node::NodeState;

mod autoregressive;
mod complete;
mod deadline;
mod denoise;
mod door;
mod node;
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
    /// a short first step for a reader that wants its first output soon.  A
    /// node may read a second stream beside its window, which waits for no
    /// stride: an element of it comes, and the next step takes it.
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

    /// The most streams a node that advances this way reads: a denoiser any number, each whole; a window its
    /// window and one beside it.
    pub(super) fn reads(&self) -> usize {
        match self {
            Advance::Autoregressive => 1,
            Advance::Window { .. } => 2,
            Advance::Denoise { .. } => usize::MAX,
        }
    }

    /// Of a node's `inputs`, those its steps wait for: a window's, its window alone, since what comes beside
    /// it comes when it comes and is taken then.
    pub(super) fn waits_on<'a>(&self, inputs: &'a [usize]) -> &'a [usize] {
        match self {
            Advance::Window { .. } => &inputs[..inputs.len().min(1)],
            _ => inputs,
        }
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
    /// Accepts a frozen source for the first continuation step.
    pub restores_prefix: bool,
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
    /// An autoregressive node that reads its input for what conditions it, not for positions to advance over:
    /// each step is handed the newest element the input has (as the step's `cond`), and the node goes on without
    /// waiting for another; it waits only for the first.  What it reads is gone once a newer one comes, so it
    /// cannot start over from its prompt; it can be rolled back over the positions it still keeps.
    pub reads_newest: bool,
    /// Elements of the stream it reads an autoregressive node keeps (0: as many as `sliding_window` leaves):
    /// what it read of each, from the token it waited on for the element to all it said of it, is a stretch
    /// of its context, and once it has more than this many the oldest is forgotten.  What it forgot stays
    /// where it is, hidden from its steps (`StepKind::Autoregressive::forgot`), and the pages wholly of it go
    /// back: what it keeps is where it was computed, and is attended to as though nothing had come before it
    /// but the prompt.  Its prompt, but for the token it last waited on, is kept.
    /// Only elements a clock dates are counted (`Element::beside`), though the oldest forgotten may be
    /// either: an element that came beside widens the window by one for good, which is what a model held to
    /// a window of seconds does with what it is told between them.
    pub sliding_elements: u64,
    /// With `sliding_elements`: the most positions one element is to the node, with the token it waited on
    /// and all it may say of it.  What the door books a stretch at.
    pub element_context: u64,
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
        /// Immutable recurrent pages to copy into state before a continuation.
        restore: Vec<PageId>,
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
        /// The positions the node has forgotten, (from, len) (`Manifest::sliding_elements`; (0, 0), none): their
        /// keys are still in its pages, where no query of the step may see them.  What it keeps after them,
        /// `start` with it, is `len` positions further on than it would be had they never been: a query sees
        /// the keys before `from` from `len` positions sooner, where it is among what the node keeps.
        forgot: (u64, u64),
        /// A node that reads a stream: what it reads this step (`embeds`) came beside its writer's window
        /// (`Element::beside`), with no clock dating it.
        beside: bool,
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
        /// What came beside the window since the node's last step: the next element of its second input,
        /// whole, if there is one.
        beside: Vec<Element>,
        cond: Option<Payload>,
        /// The node's resident state, where its stepper keeps one: the same pages every step.
        state: Vec<PageId>,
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
    /// When it was made (the tick's clock): what it waited after that to start is the engine's, not the batch's.
    pub made_ns: u64,
    /// The earliest deadline of its steps (`u64::MAX`: none).  Of the batches waiting for one worker, the one
    /// due first runs first.
    pub due_ns: u64,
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
    /// The node that writes `stream` was told, at the step that said its position `pos`, that whoever reads
    /// its second output wanted no more of the stretch it was in (`step.cut`).  What it says from `pos` on, it
    /// says knowing; what it said before, it said not.
    Cut {
        session: SessionId,
        stream: String,
        pos: u64,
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
    /// A live prompt can grow between decoder steps. If a sample is in flight,
    /// these positions belong after it, never before it.
    live: Option<Vec<i32>>,
    /// The live encoder and this decoder take turns on one worker.
    serial_media: bool,
    /// Compute this prefix without sampling. A later fragment supplies the
    /// remaining input on the same KV and recurrent pages.
    prefill_only: bool,
    /// Save once at this full-page boundary, before reading private input.
    checkpoint: Option<(StepperId, usize)>,
    restore: Vec<PageId>,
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
    /// With a window of elements (`Manifest::sliding_elements`): where what it read of each element it still
    /// keeps begins (the token it waited on for it), oldest first.
    kept: VecDeque<usize>,
    /// Elements it read that came beside (`Element::beside`) since it last rested, each a stretch its window
    /// keeps more; and their positions, which the door books apart from the window's.
    widened: u64,
    beside: u64,
    /// The token its prompt ends with, which the first stretch forgotten takes with it: its prompt is whole
    /// again when it rests.
    waited: i32,
    /// Positions it has forgotten since it last rested, from its prompt's last on (`StepKind::forgot`).
    forgot: usize,
}

impl Reading {
    /// Whether the node has nothing to say until it reads more: it has read nothing, stopped, or said
    /// its `per_element` tokens.
    fn quiet(&self, per_element: u32) -> bool {
        if self.live.is_some() {
            return self.stopped;
        }
        self.consumed == 0 || self.stopped || (per_element > 0 && self.said >= per_element)
    }
}

/// What a step's output, applied, leaves the scheduler to do for any node: how far its input is now read, if it
/// reads one as it goes, and whether it is done.
struct Applied {
    consumed_input: Option<u64>,
    /// Of a node that takes an element whole and says a piece of it, where the step read one: the step's
    /// positions, and those it said of the element before it (`Seen`).
    read: Option<u64>,
    said: Option<u64>,
    /// How far a window's step read the stream beside it, if it took anything of it.
    consumed_beside: Option<u64>,
    finished: bool,
    /// The step told its node of a cut (`Event::Cut`): the position of its first output it said first.
    cut: Option<u64>,
}

/// A node that advances a token at a time: its prompt, what it has computed and said, and the pages of both.
#[derive(Debug)]
struct Autoregressive {
    tokens: Vec<i32>,
    num_computed_tokens: usize,
    pages: Vec<PageId>,
    /// The position the node's table of pages counts from: a multiple of tokens per page, 0 until a context
    /// bound frees pages.  It is the position of `pages[0]`, unless the pages of its prompt are kept
    /// (`Manifest::keep_prompt`, `Manifest::sliding_elements`): then, once what it keeps has left pages
    /// behind, those come first and the rest are counted on from them.
    base: usize,
    state: Vec<PageId>,
    /// Full blocks already published to the content index.
    indexed: usize,
    hashes: Vec<u64>,
    /// What the first block's hash starts from (`build`).
    seed: u64,
    generated: u32,
    sampling: SamplingParams,
    /// What it reads, if it reads a stream: boxed, as most nodes read none.
    reading: Option<Box<Reading>>,
    /// Its second output was closed by its reader, which its next step tells its stepper.
    cut: bool,
    cond: Option<Payload>,
    /// It reads the newest element of its input as its cond (`Manifest::reads_newest`).
    newest: bool,
    done: bool,
}

/// A node that advances over a window of its input: how far it has read.
#[derive(Debug)]
struct Window {
    /// Live media arrives in complete elements, without closing the input.
    live: bool,
    consumed: u64,
    /// Stretches of its input it has read to the end, and where the one it is in began: a window looks
    /// back no further, and its first steps are short again.
    stretch: u32,
    start: u64,
    /// How far it has read the stream beside its window.
    beside: u64,
    cond: Option<Payload>,
    done: bool,
    /// Its resident state, where its stepper keeps one (`Manifest.state_pages`): taken at its first step, held
    /// to its end.
    state: Vec<PageId>,
}

/// A node that denoises its state a fixed number of times: which step it is at, and the state's pages.
#[derive(Debug)]
struct Denoise {
    denoise_step: u32,
    pages: Vec<PageId>,
    cond: Option<Payload>,
    done: bool,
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
    /// What the last batches took over what was foreseen of them (`Knobs::samples` of them): how far a
    /// prediction is to be trusted (`jitter`).
    missed: VecDeque<f64>,
    /// A batch of this stepper is in flight: it gets no other until that one is back.
    busy: bool,
    /// How this deployment runs the stepper.  Read for this stepper's decisions and no other's.
    knobs: Knobs,
    /// Seconds the last batches waited between being made and starting to run: the engine's part of a guard.
    waited: VecDeque<f64>,
    /// Under `Release::Window`: when the stepper last had a step to take and sent nothing.
    gathering: Option<u64>,
    /// Output positions its last step made, of whatever session: a window's rate in a session where it has
    /// made none yet (`Window::out_of`).
    made: u64,
    /// What its nodes that read an element and say a piece of it were seen to do with one (`Seen`).
    seen: Seen,
}

/// What the nodes of a stepper that take an element whole and say a piece of it (`per_element` other than 1)
/// were seen to do with one: the most positions of a step that read one since the stepper came, and the
/// positions said of each of the last `Knobs::samples` elements.  What the door books a beat of such a node
/// at (`Scheduler::foresee`): the model's to say, as it runs, and no manifest's.
#[derive(Clone, Debug, Default)]
struct Seen {
    read: u64,
    said: VecDeque<u64>,
}

impl StepperState {
    /// Seconds a batch of `r` is predicted to take, once enough batches have been seen.
    fn predict(&self, r: Resource) -> Option<f64> {
        self.cost.predict(r).map(|t| t * self.knobs.scale)
    }

    /// A batch that took `took`, `foreseen` having been foreseen of it, told to the cost model.  What took
    /// more than `Knobs::clamp` times what was foreseen stalled on something besides the batch (a collection,
    /// another process on the card), and is told as that: one stall moved the fit for seconds, and the door
    /// refused for them (a/real-fix, replayed); a machine that is slower for good still drags it up.  Nor is a
    /// stall jitter: the door does not foresee one, and three stalls in the window of one run held its
    /// jitter up for twenty seconds of calls coming in, and the door at 128 calls where the run beside it took
    /// 158 (a-door, sense/scale1.0).  What jitter is, is the spread of batches that ran.
    fn ran(&mut self, r: Resource, took: f64, foreseen: Option<f64>) {
        let stalled = foreseen.is_some_and(|foreseen| took > self.knobs.clamp * foreseen);
        if let (Some(foreseen), false) = (foreseen, stalled) {
            keep(&mut self.missed, took - foreseen, self.knobs.samples);
        }
        let told = foreseen.map_or(took, |foreseen| took.min(self.knobs.clamp * foreseen));
        self.cost.update(r, told);
    }

    /// The `Knobs::quantile` of `samples`, none until there are `Knobs::least` of them.
    fn quantile(&self, samples: &VecDeque<f64>, q: f64) -> Option<f64> {
        if samples.len() < self.knobs.least {
            return None;
        }
        let mut sorted: Vec<f64> = samples.iter().copied().collect();
        sorted.sort_unstable_by(f64::total_cmp);
        Some(sorted[((sorted.len() - 1) as f64 * q) as usize])
    }

    /// How much more than foreseen a batch may take: the quantile of what the last batches missed by, over
    /// the median.  A few stalls among them move neither.  Nothing until a few have been seen.
    fn jitter(&self) -> f64 {
        let q = self.knobs.quantile;
        match (
            self.quantile(&self.missed, q),
            self.quantile(&self.missed, 0.5),
        ) {
            (Some(high), Some(median)) => (high - median).max(0.0),
            _ => 0.0,
        }
    }

    /// What a held batch leaves itself over its prediction: the knobs' guard, if they set one; else what the
    /// cost model misses by (`jitter`) and what a batch waits to start once it is made, each the quantile of
    /// the last batches'.  Both are this machine's, measured as it runs.
    fn guard(&self) -> f64 {
        if let Some(ns) = self.knobs.guard_ns {
            return ns as f64 / 1e9;
        }
        self.jitter()
            + self
                .quantile(&self.waited, self.knobs.quantile)
                .unwrap_or(0.0)
    }

    /// Whether its guard is known: set by the knobs, or measured of enough batches (`Knobs::least`).
    fn guarded(&self) -> bool {
        self.knobs.guard_ns.is_some() || self.missed.len() >= self.knobs.least
    }

    /// A batch made at `made_ns` started at `started_ns`.
    fn started(&mut self, made_ns: u64, started_ns: u64) {
        let waited = started_ns.saturating_sub(made_ns) as f64 / 1e9;
        keep(&mut self.waited, waited, self.knobs.samples);
    }

    /// A bound of what a program of chunks takes, `was` of late and `now` this once: longer than before is
    /// believed at once, shorter `Knobs::settle` of the way at a time, since a bound is wanted and not a mean.
    fn bound(&self, was: Option<f64>, now: f64) -> f64 {
        was.map_or(now, |was| (was + self.knobs.settle * (now - was)).max(now))
    }
}

/// `sample` kept among the last `window`.
fn keep<T>(samples: &mut VecDeque<T>, sample: T, window: usize) {
    samples.push_back(sample);
    while samples.len() > window {
        samples.pop_front();
    }
}

/// When a batch that could go now goes (`Knobs::release`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Release {
    /// When it has to start to meet its earliest deadline, less the guard: until then it waits for the steps
    /// the world is still to give, and they ride along (`pack`).
    Hold,
    /// Now: as soon as a step can be taken.
    Greedy,
    /// A fixed time (ns) after the stepper first had a step to take, whatever the deadlines: a gather window.
    Window(u64),
    /// Now, and in the order the sessions came, deadlines unread: every stepper a queue of its own.
    Fifo,
}

/// How this deployment runs one stepper: every number the scheduler decides that stepper's batches and
/// sessions by that is neither the model's (`Manifest`) nor a unit.  Each stepper has its own, registered with
/// it (`register`) from the recipe it is served by, and the scheduler reads a stepper's knobs only for that
/// stepper: what a recipe sets for one model moves no other.  There is no default; a recipe says every one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knobs {
    pub release: Release,
    /// What a held batch leaves itself over its prediction, if set; None: what is measured of the stepper,
    /// the cost model's error and the engine's wait (`StepperState::guard`).
    pub guard_ns: Option<u64>,
    /// Sessions through this stepper the door lets be open at once; None: as many as memory and time allow.
    pub sessions: Option<usize>,
    /// Batches the jitter and the wait to start are read from.
    pub samples: usize,
    /// Samples there have to be before either is read: until then the guard is nothing.
    pub least: usize,
    /// Which of them is read: the guard covers that share of batches.
    pub quantile: f64,
    /// What the cost model keeps of what it knew at each sample (its forgetting factor).
    pub forget: f64,
    /// A batch that took more than this many times its prediction is told to the cost model as that.
    pub clamp: f64,
    /// How far a program's bound comes down toward a shorter run, each time it runs.
    pub settle: f64,
    /// What every prediction is multiplied by: 1 is the cost model as fit; else it is made wrong on purpose,
    /// to measure.
    pub scale: f64,
    /// Whether the door lets in a session the world feeds that the cost model foresees making the round late
    /// (`Refusal::Late`), where every stepper it runs through says so.  Only to measure: where a policy falls
    /// behind when nothing but memory and the session count is refused.
    pub admit_late: bool,
}

impl Knobs {
    /// Why these cannot be served by, if they cannot.
    pub fn check(&self) -> Result<(), String> {
        let bad = |what: &str| Err(format!("knob {what}"));
        if self.samples == 0 || self.least == 0 || self.least > self.samples {
            return bad("least must be between 1 and samples");
        }
        if !(self.quantile > 0.5 && self.quantile < 1.0) {
            return bad("quantile must be over 0.5 and under 1");
        }
        if !(self.forget > 0.0 && self.forget <= 1.0) {
            return bad("forget must be over 0 and at most 1");
        }
        if self.clamp.is_nan() || self.clamp < 1.0 {
            return bad("clamp must be at least 1");
        }
        if !(self.settle > 0.0 && self.settle <= 1.0) {
            return bad("settle must be over 0 and at most 1");
        }
        if self.scale.is_nan() || self.scale <= 0.0 {
            return bad("scale must be over 0");
        }
        Ok(())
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
    /// Before when the world gives nothing (`quiet`): a server that takes its calls' input on a beat says its
    /// next one.  0 when nothing is said, and a world that gives at any time.
    quiet_ns: u64,
    /// Whether the door (`open`) has shut.
    shut: bool,
    /// What the door foresaw of the last session it refused for time (`Refusal::Late`).
    late: Option<Foreseen>,
}

/// A round as the door foresaw it, for a session it refused for time: the beat it had to fit in, and what a
/// beat is of each stepper the session runs through.  Why a session was refused, where it was not for want of
/// time.
#[derive(Clone, Debug)]
pub struct Foreseen {
    pub beat_ns: u64,
    pub steppers: Vec<Beat>,
}

/// A beat of a stepper as the door foresees it: a batch of every step its nodes take once a beat (`once`),
/// then `then` batches of a position of every node that says a piece of what it read (`each`); and what
/// those are predicted to take and the jitter allowed over that, in seconds.
#[derive(Clone, Copy, Debug)]
pub struct Beat {
    pub stepper: StepperId,
    pub once: Resource,
    pub each: Resource,
    pub then: u64,
    pub seconds: f64,
    pub jitter: f64,
}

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
            quiet_ns: 0,
            shut: false,
            late: None,
        }
    }

    pub fn knobs(&self, stepper: StepperId) -> Knobs {
        self.steppers[stepper].knobs
    }

    /// Run `stepper` by `knobs` from the next tick on.  What is in flight runs out as it was sent; what was
    /// measured is kept, read by the new knobs from here on.
    pub fn set_knobs(&mut self, stepper: StepperId, knobs: Knobs) -> Result<(), String> {
        knobs.check()?;
        let s = &mut self.steppers[stepper];
        s.knobs = knobs;
        s.cost.forget(knobs.forget);
        s.gathering = None;
        Ok(())
    }

    /// When the batch the last `tick` held back is due to go, if it held one: the moment to tick again, unless
    /// something comes in first.
    pub fn wake(&self) -> Option<u64> {
        self.held
    }

    /// Register a stepper, `spec` what the model is and `knobs` how this deployment runs it.
    pub fn register(&mut self, spec: Manifest, knobs: Knobs) -> StepperId {
        assert!(spec.max_num_batched_tokens > 0 && spec.max_batch_size > 0);
        spec.advance
            .check()
            .expect("a manifest is checked by whoever makes it (the binding does, and says why)");
        knobs
            .check()
            .expect("knobs are checked by whoever makes them (the binding does, and says why)");
        let id = self.steppers.len();
        self.counts.steppers.push(Default::default());
        self.stepper_by_name.insert(spec.name.clone(), id);
        self.steppers.push(StepperState {
            took: vec![None; spec.chunks.as_ref().map_or(0, |c| c.tokens.len())],
            missed: VecDeque::with_capacity(knobs.samples + 1),
            waited: VecDeque::with_capacity(knobs.samples + 1),
            cost: CostModel::of_programs(knobs.forget, &spec.position_rows),
            spec,
            busy: false,
            knobs,
            gathering: None,
            made: 0,
            seen: Seen::default(),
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

    /// That a batch of `r` of `stepper`'s took `seconds`, though the scheduler sent none: told to its cost
    /// model as a batch it sent would be.
    pub fn observe(&mut self, stepper: StepperId, r: Resource, seconds: f64) {
        self.steppers[stepper].cost.update(r, seconds);
    }

    /// Nanoseconds a held batch of `stepper` leaves itself over its prediction (`StepperState::guard`).
    pub(super) fn guard_ns(&self, stepper: StepperId) -> u64 {
        (self.steppers[stepper].guard() * 1e9) as u64
    }

    /// The world gives nothing before `until_ns`: what it gave is all there is until then.  A batch held for
    /// steps still to come from it (`Release::Hold`) is not held past what can come (`pack`).
    pub fn quiet(&mut self, until_ns: u64) {
        self.quiet_ns = until_ns;
    }

    /// What the door foresaw of the last session it refused for time; None if it has refused none for time.
    pub fn late(&self) -> Option<&Foreseen> {
        self.late.as_ref()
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
    ///
    /// A program is first seen when nothing else runs and is trusted when frames do, beside which it may take
    /// longer (on an H200, 58 ms alone and 68 beside sixty-four calls): what it was last seen to take is a
    /// bound that believes a longer run at once (`bound`), and over that it leaves itself the stepper's
    /// measured guard, as a held batch does.  No allowance is assumed of a model or a card.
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
        let guard = s.guard();
        let within = |i: usize| expected(i).is_some_and(|t| t + guard <= left);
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

/// A node with nothing left to read of its input's stretch and nothing left to say of it: whether that is the
/// node's end is whether its input has ended.  Each way to advance says when it is so of a node of its own.
fn settled(session: &Session, n: usize) -> Option<Settled> {
    let &input = session.pipeline.nodes[n].inputs.first()?;
    session.nodes[n].settled(&session.streams[input])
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
        Advance::Autoregressive => positions(spec, 1, context),
        Advance::Denoise { .. } => Resource {
            rows: 1,
            tokens: 1,
            ..Default::default()
        },
    }
}

/// The prompt of a conversation: what it was opened with, before it said anything.
fn prompt_of(tokens: &[i32], generated: u32, reading: &Option<Box<Reading>>) -> usize {
    reading
        .as_ref()
        .map_or(tokens.len() - generated as usize, |r| r.prompt)
}

/// A row of `positions` positions of a conversation with `context` positions behind it.
fn positions(spec: &Manifest, positions: u64, context: u64) -> Resource {
    Resource {
        rows: 1,
        tokens: positions,
        tokens_ctx: positions * context,
        state_bytes: spec.state_bytes_per_token * context,
    }
}

/// Positions of context a node keeps at most, when its stepper keeps a window of it: the window, or all it
/// will ever have where that is less.  A node that may say only `max_new` never has a window's worth: a call
/// that may last only so long is read only so far back.  A window of elements is its prompt, the stretches
/// of its window and the one it reads before the oldest goes, each at the most an element is; and what came
/// beside, `widened` elements of `beside` positions, which its window keeps on top (`Reading::widened`).
fn kept(
    spec: &Manifest,
    prompt: usize,
    max_new: usize,
    widened: u64,
    beside: u64,
) -> Option<usize> {
    if spec.sliding_elements > 0 {
        let stretches = spec.sliding_elements + widened + 1;
        return Some(prompt + (stretches * spec.element_context + beside) as usize);
    }
    let window = spec.sliding_window as usize;
    let tpp = spec.tokens_per_page.max(1) as usize;
    // A prompt that is kept is kept to the page it ends in, and is in the window: what follows it is what it
    // leaves of the window, a page at least (`Autoregressive::release`).
    let prompt_pages = match spec.keep_prompt {
        true => prompt.next_multiple_of(tpp),
        false => 0,
    };
    (window > 0).then(|| {
        window
            .max(prompt_pages + tpp)
            .min(prompt.saturating_add(max_new))
    })
}

/// Pages of KV a node holds at most, when its stepper keeps a window of it: what it keeps (`kept`), and the
/// page its newest position is in.  A step attends to that and writes what it computes: one position, but for
/// a chunk of a prompt longer than the window, which is in the table with the window before it.  A window of
/// elements keeps what it forgot where it was, but for the pages wholly of it: the page that ends it is part
/// what it forgot, and one more.
fn kv_bound(
    spec: &Manifest,
    prompt: usize,
    max_new: usize,
    widened: u64,
    beside: u64,
) -> Option<usize> {
    let kept = kept(spec, prompt, max_new, widened, beside)?;
    let chunk = if spec.sliding_elements == 0 && prompt > spec.sliding_window as usize {
        prompt.min(spec.max_num_batched_tokens as usize)
    } else {
        0
    };
    let forgot = usize::from(spec.sliding_elements > 0);
    Some((kept + chunk).div_ceil(spec.tokens_per_page as usize) + 1 + forgot)
}

/// Whether what the world still feeds node `n` comes on a clock: every open stream the client gives, behind it,
/// is dated.  A batch is held for steps the world is still to feed; a stream without a clock promises nothing
/// (a caller who has not spoken yet, a prompt typed whenever), and nobody waits on it.
fn dated_by_world(steppers: &[StepperState], session: &Session, n: usize) -> bool {
    let advance = steppers[session.steppers[n]].spec.advance;
    advance
        .waits_on(&session.pipeline.nodes[n].inputs)
        .iter()
        .all(|&s| match session.pipeline.writer(s) {
            None => session.streams[s].closed().is_some() || session.streams[s].clock.is_some(),
            Some(w) => dated_by_world(steppers, session, w),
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
mod beside_tests;
#[cfg(test)]
mod denoise_reads_tests;
#[cfg(test)]
mod elements_tests;
#[cfg(test)]
mod fed_tests;
#[cfg(test)]
mod isolation_tests;
#[cfg(test)]
mod newest_tests;
#[cfg(test)]
mod stateful_tests;
#[cfg(test)]
mod stretch_tests;
#[cfg(test)]
mod tests;

/// The knobs the tests run steppers by: the numbers the scheduler held as its own before they were knobs.
#[cfg(test)]
pub(crate) const KNOBS: Knobs = Knobs {
    release: Release::Hold,
    guard_ns: None,
    sessions: None,
    samples: 256,
    least: 16,
    quantile: 0.99,
    forget: 0.995,
    clamp: 2.0,
    settle: 0.1,
    scale: 1.0,
    admit_late: false,
};

#[cfg(test)]
impl Scheduler {
    /// Every stepper's knobs, changed by `change`.
    pub(crate) fn turn(&mut self, change: impl Fn(&mut Knobs)) {
        for stepper in 0..self.steppers.len() {
            let mut knobs = self.knobs(stepper);
            change(&mut knobs);
            self.set_knobs(stepper, knobs).unwrap();
        }
    }
}
