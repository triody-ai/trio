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
use crate::pipeline::Pipeline;
use crate::stream::{Clock, Element, Payload, Stream};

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
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Advance {
    /// One position a step, each sampled token the next one's input.  A node
    /// that reads a stream takes pages from it: one for every -1 of its
    /// prompt, then one a step.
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
#[derive(Clone, Debug)]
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
    /// The programs the stepper runs chunks of prompts as, if it runs them apart from single positions.
    pub chunks: Option<Chunks>,
    /// The programs the stepper runs a batch of single positions as, by their rows (ascending): a batch is run
    /// as the smallest that holds it, the rows it is short of made up, and takes what that many take.  Empty:
    /// a batch takes what its own rows do.
    pub position_rows: Vec<u32>,
}

/// A stepper's programs for chunks of prompts: a batch of chunks is at most `rows` of them, run as the
/// smallest program of `tokens` (ascending) that holds the batch's.  Such a stepper gets a batch of chunks or
/// a batch of single positions and never one of both, since a batch of both would run every row as the slower
/// kind; positions go first, so this is for a stepper whose positions come on the world's clock and leave
/// time between them.  And what a batch of chunks takes is then what its program takes, whatever is in it, which the
/// scheduler sees once and knows: a batch that has to end by some time is given the program that does.
#[derive(Clone, Debug, PartialEq)]
pub struct Chunks {
    pub rows: u32,
    pub tokens: Vec<u32>,
}

impl NodeState {
    /// Still in its prompt: nothing said yet, and positions of the prompt left to compute.
    fn in_prompt(&self) -> bool {
        match self {
            NodeState::Autoregressive {
                tokens,
                num_computed_tokens,
                generated,
                reading,
                ..
            } => *generated == 0 && *num_computed_tokens < prompt_of(tokens, *generated, reading),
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
    pub kind: StepKind,
}

#[derive(Clone, Debug)]
pub struct Batch {
    pub id: u64,
    pub stepper: StepperId,
    pub steps: Vec<Step>,
    pub resource: Resource,
}

/// What Python reports for one step.
#[derive(Clone, Debug)]
pub enum StepOutput {
    /// A sampled token (autoregressive steps with `sample`).
    Token(i32),
    /// A sampled position that carries more than its token: the token the node continues from, then
    /// the values that ride with it downstream.
    Position(Vec<i32>),
    /// A sampled token plus elements for the node's second output.
    TokenAnd(i32, Vec<(Payload, u64)>),
    /// Tokens sampled one after another in a batch of several steps (at most the step's `decode_steps`, the
    /// last perhaps the end), plus elements for the second output.
    Tokens(Vec<i32>, Vec<(Payload, u64)>),
    /// Produced elements, each with the positions it covers.  For an
    /// autoregressive step that does not sample they go to the second output.
    Elements(Vec<(Payload, u64)>),
    /// Nothing produced (prefill chunk, intermediate denoising step).
    Nothing,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// An element of a stream the client reads.
    Output {
        session: SessionId,
        stream: String,
        element: ElementOut,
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
    /// Every reason, in the order of its number (`as usize`): what is counted by reason is counted so.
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
    warmup: u64,
    /// Positions of the stream consumed so far.
    consumed: u64,
    /// Tokens sampled since it last took a position of the stream.
    said: u32,
    /// It sampled a stop token since then: its piece on what it read is said.
    stopped: bool,
}

impl Reading {
    /// Whether the node has nothing to say until it reads more: it has read nothing, stopped, or said
    /// its `per_element` tokens.
    fn quiet(&self, per_element: u32) -> bool {
        self.consumed == 0 || self.stopped || (per_element > 0 && self.said >= per_element)
    }
}

#[derive(Debug)]
enum NodeState {
    Autoregressive {
        tokens: Vec<i32>,
        num_computed_tokens: usize,
        pages: Vec<PageId>,
        /// Position of `pages[0]`: a multiple of tokens per page, 0 until a context bound frees pages.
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
        cond: Option<Payload>,
        done: bool,
    },
    Window {
        consumed: u64,
        cond: Option<Payload>,
        done: bool,
    },
    Denoise {
        denoise_step: u32,
        pages: Vec<PageId>,
        cond: Option<Payload>,
        done: bool,
    },
}

impl NodeState {
    fn done(&self) -> bool {
        match self {
            NodeState::Autoregressive { done, .. }
            | NodeState::Window { done, .. }
            | NodeState::Denoise { done, .. } => *done,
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
        spec.advance.check().unwrap();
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

    pub fn cost(&self, stepper: StepperId) -> &CostModel {
        &self.steppers[stepper].cost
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

    // ----- the door ----------------------------------------------------------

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
                NodeState::Autoregressive {
                    tokens,
                    pages,
                    state,
                    generated,
                    sampling,
                    reading,
                    ..
                } => {
                    let prompt = prompt_of(tokens, *generated, reading);
                    (
                        kv_bound(spec, prompt, sampling.max_new as usize)
                            .map(|most| (spec.kv_class.unwrap(), most.saturating_sub(pages.len()))),
                        state.len(),
                        outputs.get(1),
                    )
                }
                NodeState::Denoise { pages, .. } => (None, pages.len(), None),
                NodeState::Window { .. } => (None, 0, outputs.first()),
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
                    NodeState::Autoregressive {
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
                    }
                }
                Advance::Window { .. } if !reads => {
                    return Err(format!("node {} has no stream to step over", node.name))
                }
                Advance::Window { .. } => NodeState::Window {
                    consumed: 0,
                    cond,
                    done: false,
                },
                Advance::Denoise { .. } => NodeState::Denoise {
                    denoise_step: 0,
                    pages: Vec::new(),
                    cond: cond.or_else(|| prompts.get(&n).cloned()),
                    done: false,
                },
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

    // ----- deadlines ---------------------------------------------------------

    /// Seconds a step of `stepper` takes, for the deadlines that inherit through it: its promised period, or
    /// what the cost model predicts for a step with every live session in it, as a live conversation's steps are.
    fn period(&self, stepper: StepperId) -> f64 {
        let s = &self.steppers[stepper];
        s.spec
            .period
            .or_else(|| {
                let rows = self.sessions.len().max(1) as u64;
                s.predict(Resource {
                    rows,
                    tokens: rows,
                    ..Default::default()
                })
            })
            .unwrap_or(0.0)
    }

    /// Deadline for producing position `pos` of node `n`'s outputs (they advance together): the earliest
    /// of what depends on it and of what it depends on.  Downstream, a reader's deadline for what it makes
    /// of the position, a period of the reader early, as a listener's clock reaches up through the nodes
    /// before it; upstream, when the input positions the step consumes are due, as a microphone's clock
    /// reaches down through the nodes after it.  One walk, in each direction.
    fn deadline(&self, session: &Session, n: usize, pos: u64) -> Option<u64> {
        earliest(
            self.due(session, n, pos, Way::Down),
            self.due(session, n, pos, Way::Up),
        )
    }

    fn due(&self, session: &Session, n: usize, pos: u64, way: Way) -> Option<u64> {
        let mut d = deadline_of(&session.streams[session.pipeline.nodes[n].outputs[0]], pos);
        match way {
            Way::Down => {
                for m in session.pipeline.downstream(n) {
                    let period = (self.period(session.steppers[m]) * 1e9) as u64;
                    let out = self.out_of(session, m, pos);
                    let dm = self
                        .due(session, m, out, way)
                        .map(|dm| dm.saturating_sub(period));
                    d = earliest(d, dm);
                }
            }
            Way::Up => {
                for &s in &session.pipeline.nodes[n].inputs {
                    let q = self.in_of(session, n, pos);
                    let mut ds = deadline_of(&session.streams[s], q);
                    if let Some(w) = session.pipeline.writer(s) {
                        ds = earliest(ds, self.due(session, w, q, way));
                    }
                    d = earliest(d, ds);
                }
            }
        }
        d
    }

    /// Nanoseconds node `n` still runs after its next batch before its next output is made: a denoiser's
    /// steps after this one, a prompt's chunks after this one, a period each.  The output's deadline is
    /// the last batch's; the next batch is due that much sooner, and it is the next batch the scheduler
    /// orders, splits and holds.
    fn after_batch(&self, session: &Session, n: usize) -> u64 {
        let spec = &self.steppers[session.steppers[n]].spec;
        let more = match (&session.nodes[n], spec.advance) {
            (
                NodeState::Denoise { denoise_step, .. },
                Advance::Denoise {
                    num_inference_steps,
                },
            ) => num_inference_steps.saturating_sub(denoise_step + 1) as u64,
            (
                NodeState::Autoregressive {
                    tokens,
                    num_computed_tokens,
                    ..
                },
                _,
            ) => (tokens.len().saturating_sub(*num_computed_tokens) as u64)
                .div_ceil(spec.max_num_batched_tokens.max(1) as u64)
                .saturating_sub(1),
            _ => 0,
        };
        more * (self.period(session.steppers[n]) * 1e9) as u64
    }

    /// Position of reader `m`'s outputs that position `pos` of its input goes into.
    fn out_of(&self, session: &Session, m: usize, pos: u64) -> u64 {
        let spec = &self.steppers[session.steppers[m]].spec;
        let main = &session.streams[session.pipeline.nodes[m].outputs[0]];
        match (&session.nodes[m], spec.advance) {
            (_, Advance::Window { stride, .. }) => window_out(&session.nodes[m], main, stride, pos),
            // One token a position: the prompt yields output 0, every later position one more.
            (
                NodeState::Autoregressive {
                    reading: Some(r), ..
                },
                _,
            ) if spec.per_element == 1 => pos.saturating_sub(r.warmup.saturating_sub(1)),
            // What it says of an element comes after what it has said: from its next output on.
            (
                NodeState::Autoregressive {
                    reading: Some(_), ..
                },
                _,
            ) => main.head(),
            _ => 0,
        }
    }

    /// Position of node `n`'s input that its step producing output position `pos` consumes: the first it
    /// has not yet, for the next step, since the earliest due of what a step reads binds it.
    fn in_of(&self, session: &Session, n: usize, pos: u64) -> u64 {
        let spec = &self.steppers[session.steppers[n]].spec;
        let main = &session.streams[session.pipeline.nodes[n].outputs[0]];
        match (&session.nodes[n], spec.advance) {
            (_, Advance::Window { stride, .. }) => window_in(&session.nodes[n], main, stride, pos),
            (
                NodeState::Autoregressive {
                    reading: Some(r), ..
                },
                _,
            ) => {
                if pos >= main.head() {
                    // One token a position reads one more position for every output further on.
                    r.consumed
                        + if spec.per_element == 1 {
                            pos - main.head()
                        } else {
                            0
                        }
                } else if spec.per_element == 1 {
                    pos + r.warmup.saturating_sub(1)
                } else {
                    r.consumed
                }
            }
            _ => 0,
        }
    }

    // ----- tick --------------------------------------------------------------

    pub fn schedule(&mut self, now_ns: u64) -> Vec<Batch> {
        let starved: Vec<(SessionId, String)> = self
            .sessions
            .iter()
            .filter(|(_, r)| !r.failed)
            .filter_map(|(&id, r)| Self::starved(r).map(|why| (id, why)))
            .collect();
        for (id, why) in starved {
            self.fail(id, why);
        }
        // A node whose input closed after it said its piece has nothing to read and nothing to say.
        let settled: Vec<(SessionId, usize)> = self
            .sessions
            .iter()
            .filter(|(_, r)| !r.failed)
            .flat_map(|(&id, r)| {
                (0..r.nodes.len())
                    .filter(move |&n| settled(r, n))
                    .map(move |n| (id, n))
            })
            .collect();
        for (id, n) in settled {
            self.finish(id, n);
        }
        self.feed();
        self.held = None;
        let mut batches = Vec::new();
        for stepper in 0..self.steppers.len() {
            if let Some(l) = self.pack(stepper, now_ns) {
                batches.push(l);
            }
        }
        batches
    }

    fn pack(&mut self, stepper: StepperId, now_ns: u64) -> Option<Batch> {
        if self.steppers[stepper].busy {
            return None;
        }
        let spec = self.steppers[stepper].spec.clone();
        // Candidates: (deadline, arrival, session, node)
        let mut cands: Vec<(u64, u64, SessionId, usize)> = Vec::new();
        for &id in &self.order {
            let session = &self.sessions[&id];
            if session.failed {
                continue;
            }
            for (n, node) in session.pipeline.nodes.iter().enumerate() {
                if session.steppers[n] != stepper || !self.runnable(session, n) {
                    continue;
                }
                let pos = session.streams[node.outputs[0]].head();
                // The output's deadline, less what the node still has to run after this batch to make it.
                let d = self
                    .deadline(session, n, pos)
                    .map(|d| d.saturating_sub(self.after_batch(session, n)))
                    .unwrap_or(u64::MAX);
                cands.push((d, session.arrival, id, n));
            }
        }
        if cands.is_empty() {
            return None;
        }
        cands.sort_unstable();
        let all_dated = cands.last().unwrap().0 != u64::MAX;
        // On a stepper that runs chunks of prompts apart, a conversation under way goes before a prompt,
        // whatever their deadlines: a session whose prompt is unread is late of its own making, and the
        // batch is of the kind of its first step.
        if spec.chunks.is_some() {
            cands.sort_by_key(|&(_, _, id, n)| self.sessions[&id].nodes[n].in_prompt());
        }

        let mut steps: Vec<Step> = Vec::new();
        let mut total = Resource::default();
        let mut used_tokens: u32 = 0;
        let mut earliest: u64 = u64::MAX;
        let budget = spec.budget;
        let ahead = self.ahead(stepper, now_ns);
        for (deadline, _, id, n) in cands {
            if !self.sessions.contains_key(&id) {
                continue; // failed earlier in this loop
            }
            if steps.len() as u32 >= spec.max_batch_size {
                break;
            }
            let room = spec.max_num_batched_tokens - used_tokens;
            if room == 0 {
                break;
            }
            // A running session that cannot grow its KV preempts a newer one
            // rather than stalling; admission of new work just waits.
            let running = matches!(self.sessions[&id].nodes[n], NodeState::Autoregressive { num_computed_tokens, .. } if num_computed_tokens > 0);
            let step = match self.make_step(id, n, &spec, room) {
                Some(r) => r,
                None if running => {
                    // Preempt a newer session; failing that, fail the newest one that cannot be
                    // preempted, so memory comes back and nothing spins forever.
                    if !self.preempt(id) && !self.evict_for(id) {
                        continue;
                    }
                    match self.make_step(id, n, &spec, room) {
                        Some(r) => r,
                        None => continue,
                    }
                }
                None => continue,
            };
            // A stepper that runs chunks of prompts apart (`Manifest::chunks`) gets a batch of chunks or a batch
            // of positions, positions when there are any, and of chunks as many rows as a program takes.
            // A stepper runs a batch to its end, so a chunk goes only in a program that will be over by when
            // the step the world is about to give has to start: the batch is filled to that program's
            // tokens, and where none will be over the chunk waits.  Whatever deadline the chunk has: a call
            // that speaks before its prompt is read is late of its own making, and the calls that are
            // talking are not made late for it.
            let mut step = step;
            let chunk = spec.chunks.is_some() && step.0.chunk();
            if let Some(programs) = &spec.chunks {
                if steps
                    .first()
                    .is_some_and(|first| first.kind.chunk() != chunk)
                {
                    self.unmake_step(id, n, &step.0);
                    continue;
                }
                if chunk && steps.len() as u32 >= programs.rows {
                    self.unmake_step(id, n, &step.0);
                    break;
                }
            }
            if let (true, Some((due, go))) = (chunk, ahead) {
                let left = go.saturating_sub(now_ns) as f64 / 1e9;
                let room = self
                    .program(stepper, left)
                    .map(|tokens| tokens.saturating_sub(used_tokens));
                if room.is_none_or(|room| (step.1.tokens as u32) > room) {
                    self.unmake_step(id, n, &step.0);
                    step = match room
                        .filter(|&room| room > 0)
                        .and_then(|room| self.make_step(id, n, &spec, room))
                    {
                        Some(shorter) => shorter,
                        None => {
                            // What it gave way to may never come: the scheduler is woken when that can no
                            // longer be on time, and waits for it no more.
                            self.held = Some(self.held.map_or(due, |h| h.min(due)));
                            continue;
                        }
                    };
                }
            }
            let (kind, res) = step;
            let next = total + res;
            if !steps.is_empty() && !chunk {
                let cost = &self.steppers[stepper];
                if let (Some(t), Some(before)) = (cost.predict(next), cost.predict(total)) {
                    let slack = earliest.min(deadline).saturating_sub(now_ns) as f64 / 1e9;
                    // A step that would make an on-time batch late waits; a batch that is late
                    // anyway takes it, since splitting it would only make the rest later still.
                    // And it waits only when waiting costs it less than taking it would cost the
                    // batch: left out, it finishes a step of its own after this one, and that
                    // step pays again whatever a step costs however few its rows (a captured
                    // graph, the weights read once).  Where cost is all per row the wait is free
                    // and the batch is split as before; where a step costs the same for 5 rows
                    // as for 128, steps due together stay together.
                    let dated = earliest.min(deadline) != u64::MAX;
                    let late = t - slack;
                    let wait = before + cost.predict(res).unwrap_or(0.0) - t;
                    if budget.is_some_and(|b| t > b)
                        || (dated && late > 0.0 && before <= slack && wait <= late)
                    {
                        self.unmake_step(id, n, &kind);
                        break;
                    }
                }
            }
            total = next;
            used_tokens += res.tokens as u32;
            earliest = earliest.min(deadline);
            steps.push(Step {
                session: id,
                node: n,
                kind,
            });
        }
        if steps.is_empty() {
            return None;
        }
        // Sooner than the clock is worth nothing.  When every candidate has a deadline and the earliest leaves
        // more than the batch is predicted to take, the batch waits for what is still coming: the steps ride
        // along, and a step is paid for once (the weights read once) rather than once per arrival.  It waits
        // only for steps the world is still to feed (`world_coming`): a step behind another node the scheduler
        // can feed now, and does, so holding for it would idle the stepper for nothing.  One undated candidate
        // and the batch goes now, as it always did.  Predicted from the steps as made (a prompt's chunk is
        // its tokens, not one), so the steps are made first and unmade if they wait.
        if all_dated && self.world_coming(stepper) {
            let cost = &self.steppers[stepper];
            // No prediction yet (no samples, no period): nothing to wait on, the batch goes.
            if let Some(predicted) = cost.predict(total).or(spec.period) {
                let go = earliest.saturating_sub((predicted * 1e9) as u64 + HOLD_GUARD_NS);
                if go > now_ns {
                    for step in &steps {
                        self.unmake_step(step.session, step.node, &step.kind);
                    }
                    self.held = Some(self.held.map_or(go, |h| h.min(go)));
                    return None;
                }
            }
        }
        let batch = Batch {
            id: self.next_batch,
            stepper,
            steps,
            resource: total,
        };
        self.next_batch += 1;
        self.steppers[stepper].busy = true;
        self.batches.insert(batch.id, batch.clone());
        Some(batch)
    }

    /// A node whose input closed before its prompt was whole can never run.
    fn starved(session: &Session) -> Option<String> {
        for (n, node) in session.nodes.iter().enumerate() {
            if let NodeState::Autoregressive {
                num_computed_tokens: 0,
                reading: Some(reading),
                ..
            } = node
            {
                let (_, input) = input_of(session, n);
                if input.closed().is_some() && input.head() < reading.warmup {
                    return Some(format!(
                        "node {} got {} of its {} prompt positions",
                        session.pipeline.nodes[n].name,
                        input.head(),
                        reading.warmup
                    ));
                }
            }
        }
        None
    }

    /// A node that has said its piece on what it read takes the next element of its input: the
    /// element's positions become placeholders of the node's tokens, a page each, and run as a prompt
    /// chunk does.  A node that samples one token a position takes the page with the token instead,
    /// in `make_step`, once it has a token: its first element, after a prompt that sampled nothing,
    /// is a position of its own like any other's.
    fn feed(&mut self) {
        for session in self.sessions.values_mut().filter(|r| !r.failed) {
            for n in 0..session.nodes.len() {
                let per_element = self.steppers[session.steppers[n]].spec.per_element;
                let input = match &session.nodes[n] {
                    NodeState::Autoregressive {
                        tokens,
                        num_computed_tokens,
                        reading: Some(_),
                        done: false,
                        ..
                    } if per_element != 1 || *num_computed_tokens == tokens.len() => {
                        &session.streams[session.pipeline.nodes[n].inputs[0]]
                    }
                    _ => continue,
                };
                let NodeState::Autoregressive {
                    tokens,
                    num_computed_tokens,
                    reading: Some(r),
                    sampling,
                    ..
                } = &mut session.nodes[n]
                else {
                    unreachable!()
                };
                let pending = tokens[*num_computed_tokens..].iter().any(|&t| t < 0);
                if sampling.max_new == 0
                    || *num_computed_tokens < r.prompt
                    || pending
                    || !r.quiet(per_element)
                {
                    continue;
                }
                // The element at its cursor, or what is left of one its prompt began.
                if let Some(e) = input.range(r.consumed, r.consumed + 1).next() {
                    tokens.extend(std::iter::repeat_n(-1, (e.end() - r.consumed) as usize));
                }
            }
        }
    }

    /// Whether node `n` of `session` is a step of `stepper` still to come from the world: not done and not
    /// runnable, behind a stream the client gives and has not closed.  Its next element comes on the world's
    /// clock.
    fn coming(&self, session: &Session, n: usize, stepper: StepperId) -> bool {
        !session.failed
            && session.steppers[n] == stepper
            && !session.nodes[n].done()
            && !self.runnable(session, n)
            && fed_by_world(session, n)
            && dated_by_world(session, n)
    }

    /// Whether a batch of `stepper` has steps still to come from the world, which it may wait for.
    fn world_coming(&self, stepper: StepperId) -> bool {
        self.order.iter().any(|id| {
            let session = &self.sessions[id];
            (0..session.nodes.len()).any(|n| self.coming(session, n, stepper))
        })
    }

    /// What runs between an element coming from the world and node `n`'s step on it: a step of each node the
    /// element goes through first.
    fn upstream(&self, session: &Session, n: usize) -> u64 {
        let through = session.pipeline.nodes[n].inputs.iter();
        through
            .filter_map(|&s| session.pipeline.writer(s))
            .map(|w| (self.period(session.steppers[w]) * 1e9) as u64 + self.upstream(session, w))
            .max()
            .unwrap_or(0)
    }

    /// When a batch of `stepper` has to be over, for the steps the world is about to give it (`coming`): the
    /// earliest of their deadlines, and when a batch of them has to start to meet it, which is that less what
    /// they are predicted to take together and the guard, and less what has to run first on what the world
    /// gives (a stepper that shares its worker with this one waits for this batch too).  A step whose deadline
    /// has passed is late whatever is done now, and is not waited for: one that never comes holds nothing up
    /// for longer than that.  None when nothing is coming that can still be on time, or when nothing is known
    /// of what a step takes.
    fn ahead(&self, stepper: StepperId, now_ns: u64) -> Option<(u64, u64)> {
        let s = &self.steppers[stepper];
        let (mut due, mut start, mut rows) = (u64::MAX, u64::MAX, Resource::default());
        for id in &self.order {
            let session = &self.sessions[id];
            for n in (0..session.nodes.len()).filter(|&n| self.coming(session, n, stepper)) {
                let pos = session.streams[session.pipeline.nodes[n].outputs[0]].head();
                if let Some(d) = self.deadline(session, n, pos) {
                    let d = d.saturating_sub(self.after_batch(session, n));
                    if d <= now_ns {
                        continue;
                    }
                    due = due.min(d);
                    start = start.min(d.saturating_sub(self.upstream(session, n)));
                    // The step as it will be made: with the context the node has now, not all it may come to.
                    let context = match &session.nodes[n] {
                        NodeState::Autoregressive {
                            num_computed_tokens,
                            base,
                            ..
                        } => num_computed_tokens - base,
                        _ => 0,
                    };
                    rows += a_step(&s.spec, context as u64);
                }
            }
        }
        if due == u64::MAX {
            return None;
        }
        let predicted = s.predict(rows).or(s.spec.period)?;
        let go = start.saturating_sub((predicted * 1e9) as u64 + HOLD_GUARD_NS);
        Some((due, go))
    }

    fn runnable(&self, session: &Session, n: usize) -> bool {
        let outputs = &session.pipeline.nodes[n].outputs;
        let main = &session.streams[outputs[0]];
        match &session.nodes[n] {
            NodeState::Autoregressive {
                tokens,
                num_computed_tokens,
                sampling,
                reading,
                done,
                ..
            } => {
                if *done || *num_computed_tokens >= tokens.len() {
                    return false;
                }
                // Further outputs must have room for everything one step can push: its
                // positions and two more.
                let spec = &self.steppers[session.steppers[n]].spec;
                let step = (tokens.len() - *num_computed_tokens)
                    .min(spec.max_num_batched_tokens as usize) as u64
                    + spec.emit_extra as u64;
                let room = outputs[1..]
                    .iter()
                    .all(|&s| session.streams[s].credit() >= step);
                if let Some(reading) = reading {
                    let (_, input) = input_of(session, n);
                    let ready = if let Some(scope) = holes(tokens, *num_computed_tokens, reading) {
                        // Placeholders run as far as their positions have come, a chunk at a time.
                        arrived(&tokens[..scope], *num_computed_tokens, input.head())
                            > *num_computed_tokens
                    } else if !reading.quiet(spec.per_element) {
                        // It has more to say of what it read.
                        true
                    } else {
                        // Its piece is said: the next position, or, the input over, it pads to a stop.
                        input.head() > reading.consumed
                            || (input.closed() == Some(reading.consumed)
                                && reading.consumed > 0
                                && !reading.stopped)
                    };
                    return ready && main.credit() >= 1 && room;
                }
                // Prefill, or decode of the last sampled token.
                let will_sample = sampling.max_new > 0;
                (!will_sample || main.credit() >= 1) && room
            }
            NodeState::Window { done, .. } => {
                if *done {
                    return false;
                }
                let (reader, input) = input_of(session, n);
                let Advance::Window { stride, first, .. } =
                    self.steppers[session.steppers[n]].spec.advance
                else {
                    unreachable!()
                };
                let NodeState::Window { consumed, .. } = &session.nodes[n] else {
                    unreachable!()
                };
                let pending = input.pending(reader);
                // A closed input always gets one last step, so the node can flush and complete.
                (pending >= window_step(stride, first, *consumed) || input.closed().is_some())
                    && main.credit() >= 1
            }
            NodeState::Denoise { cond, done, .. } => {
                // A node that reads streams sees all of them at every step: it waits for every one to close.
                let whole = session.pipeline.nodes[n]
                    .inputs
                    .iter()
                    .all(|&s| session.streams[s].closed().is_some());
                !*done && cond.is_some() && whole && main.credit() >= 1
            }
        }
    }

    fn make_step(
        &mut self,
        id: SessionId,
        n: usize,
        spec: &Manifest,
        room: u32,
    ) -> Option<(StepKind, Resource)> {
        if let Advance::Window {
            stride,
            lookback,
            first,
        } = spec.advance
        {
            let session = &self.sessions[&id];
            let NodeState::Window { consumed, cond, .. } = &session.nodes[n] else {
                unreachable!()
            };
            let (reader, input) = input_of(session, n);
            let n_pos = input
                .pending(reader)
                .min(window_step(stride, first, *consumed));
            let from = consumed.saturating_sub(lookback).max(input.oldest());
            let to = consumed + n_pos;
            let last = input.closed() == Some(to);
            let elements: Vec<Element> = input.range(from, to).cloned().collect();
            let cond = cond.clone();
            // A stepper that emits pages gets one per fresh position.
            let emit = match spec.emit {
                Some(class) if n_pos > 0 => {
                    match self.arena.alloc_or_evict(class, n_pos as usize) {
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
            return Some((
                StepKind::Window {
                    elements,
                    from,
                    to,
                    fresh: n_pos,
                    last,
                    emit,
                    cond,
                },
                res,
            ));
        }
        if let Advance::Denoise {
            num_inference_steps,
        } = spec.advance
        {
            let session = &self.sessions[&id];
            // Every stream it reads, whole, one after another.
            let elements: Vec<Element> = session.pipeline.nodes[n]
                .inputs
                .iter()
                .flat_map(|&s| {
                    let input = &session.streams[s];
                    input.range(input.oldest(), input.head()).cloned()
                })
                .collect();
            let session = self.sessions.get_mut(&id).unwrap();
            let NodeState::Denoise {
                denoise_step,
                pages,
                cond,
                ..
            } = &mut session.nodes[n]
            else {
                unreachable!()
            };
            if let Some((class, n_pages)) = spec.state_pages {
                if pages.is_empty() {
                    match self.arena.alloc_or_evict(class, n_pages as usize) {
                        Ok(p) => *pages = p,
                        Err(OutOfMemory) => return None,
                    }
                }
            }
            let kind = StepKind::Denoise {
                denoise_step: *denoise_step,
                num_inference_steps,
                pages: pages.clone(),
                elements,
                cond: cond.clone(),
            };
            let res = Resource {
                rows: 1,
                tokens: 1,
                ..Default::default()
            };
            return Some((kind, res));
        }
        // A node that reads pages takes its positions' from its input before anything is borrowed mutably.
        // With the pages, where a chunk of placeholders ends: as far as the input has come.
        let (read_pages, chunk_end): (Option<Vec<PageId>>, Option<usize>) = {
            let session = &self.sessions[&id];
            match &session.nodes[n] {
                NodeState::Autoregressive {
                    tokens,
                    num_computed_tokens,
                    reading: Some(reading),
                    ..
                } => {
                    let (_, input) = input_of(session, n);
                    if let Some(scope) = holes(tokens, *num_computed_tokens, reading) {
                        // The pages of the placeholders in this chunk, in order.
                        let end = (*num_computed_tokens + room as usize).min(arrived(
                            &tokens[..scope],
                            *num_computed_tokens,
                            input.head(),
                        ));
                        let count = |range: &[i32]| range.iter().filter(|&&t| t < 0).count() as u64;
                        let pages = pages_at(
                            input,
                            count(&tokens[..*num_computed_tokens]),
                            count(&tokens[*num_computed_tokens..end]),
                        );
                        (Some(pages), Some(end))
                    } else if spec.per_element == 1 && input.head() > reading.consumed {
                        // One token a position: the page rides with the token.
                        (Some(pages_at(input, reading.consumed, 1)), None)
                    } else {
                        (Some(Vec::new()), None)
                    }
                }
                _ => (None, None),
            }
        };
        let session = self.sessions.get_mut(&id).unwrap();
        let outputs = &session.pipeline.nodes[n].outputs;
        match &mut session.nodes[n] {
            NodeState::Autoregressive {
                tokens,
                num_computed_tokens,
                pages,
                base,
                state,
                hashes,
                sampling,
                generated,
                reading,
                cond,
                ..
            } => {
                let (class, tpp) = (spec.kv_class.unwrap(), spec.tokens_per_page);
                if let Some((state_class, n_pages)) = spec.state_pages {
                    if state.is_empty() {
                        match self.arena.alloc_or_evict(state_class, n_pages as usize) {
                            Ok(p) => *state = p,
                            Err(OutOfMemory) => return None,
                        }
                    }
                }
                let embeds = read_pages.unwrap_or_default();
                // Cached KV cannot rebuild recurrent state, nor the pages a step emits for its
                // positions, so such nodes skip the index.  A node that reads a stream does not: its
                // prompt is positions like any other's, and a call with the voice and the persona of one
                // before it finds that call's prompt computed.
                if *num_computed_tokens == 0
                    && pages.is_empty()
                    && spec.state_pages.is_none()
                    && spec.emit.is_none()
                {
                    // First step: reuse any cached prefix.
                    let mut cached = 0;
                    for (i, h) in hashes.iter().enumerate() {
                        let Some((_, ps)) = self.arena.lookup(*h) else {
                            break;
                        };
                        let p = ps[0];
                        self.arena.share(class, p);
                        pages.push(p);
                        cached = (i + 1) * tpp as usize;
                    }
                    // The last token must be recomputed to produce logits.
                    *num_computed_tokens = cached.min(tokens.len().saturating_sub(1));
                }
                // Placeholders run as far as their positions have come (the pages taken above are that far).
                let n_tok = match chunk_end {
                    Some(end) => end - *num_computed_tokens,
                    None => (tokens.len() - *num_computed_tokens).min(room as usize),
                };
                let end = *num_computed_tokens + n_tok;
                // A decode step may run several steps, each sampled token the next one's input.
                let decode =
                    n_tok == 1 && *generated > 0 && end == tokens.len() && reading.is_none();
                let steps = if decode && sampling.repetition_penalty == 1.0 {
                    let mut k = spec.decode_steps.min(sampling.max_new - *generated).max(1);
                    if let Some(&second) = outputs.get(1) {
                        let credit = session.streams[second]
                            .credit()
                            .saturating_sub(spec.emit_extra as u64);
                        k = k.min(credit.max(1) as u32);
                    }
                    k.min(session.streams[outputs[0]].credit().max(1) as u32)
                } else {
                    1
                };
                let need = (end + steps as usize - 1).div_ceil(tpp as usize) - *base / tpp as usize;
                if pages.len() < need {
                    let want = need - pages.len();
                    match self.arena.alloc_or_evict(class, want) {
                        Ok(mut p) => pages.append(&mut p),
                        Err(OutOfMemory) => return None,
                    }
                }
                let emit = match (outputs.len() > 1, spec.emit) {
                    (true, Some(class)) => match self.arena.alloc_or_evict(
                        class,
                        n_tok + steps as usize - 1 + spec.emit_extra as usize,
                    ) {
                        Ok(p) => p,
                        Err(OutOfMemory) => return None,
                    },
                    _ => Vec::new(),
                };
                // A node asked for no tokens (`max_new` 0) runs its prompt and samples nothing; one that
                // reads a stream samples once it has read something.
                let sample = end == tokens.len()
                    && sampling.max_new > 0
                    && reading
                        .as_ref()
                        .is_none_or(|r| r.consumed + embeds.len() as u64 > 0);
                let chunk = tokens[*num_computed_tokens..end].to_vec();
                let positions = n_tok + steps as usize - 1;
                let res = Resource {
                    rows: 1,
                    tokens: positions as u64,
                    tokens_ctx: (positions * (end - *base)) as u64,
                    // What the step reads: the positions it still has, from `base`, not every one it ever made.
                    state_bytes: spec.state_bytes_per_token * (*num_computed_tokens - *base) as u64,
                };
                // A chunk that lays positions out from what came before: the prompt, or an element's
                // placeholders, of a node that reads pages.
                let prompt_chunk = reading.as_ref().is_some_and(|r| {
                    *num_computed_tokens < r.prompt || chunk.iter().any(|&t| t < 0)
                });
                let context = if prompt_chunk {
                    tokens[..*num_computed_tokens].to_vec()
                } else if sample && sampling.repetition_penalty != 1.0 {
                    distinct(&tokens[..*num_computed_tokens])
                } else {
                    Vec::new()
                };
                let kind = StepKind::Autoregressive {
                    tokens: chunk,
                    start: *num_computed_tokens as u64,
                    pages: pages.clone(),
                    base: *base as u64,
                    state: state.clone(),
                    embeds,
                    sample,
                    sampling: sampling.clone(),
                    generated: *generated,
                    warmup: reading.as_ref().map_or(0, |f| f.warmup),
                    emit,
                    decode_steps: steps,
                    context,
                    cond: cond.clone(),
                };
                Some((kind, res))
            }
            NodeState::Window { .. } | NodeState::Denoise { .. } => unreachable!("handled above"),
        }
    }

    /// Undo page allocation of a step that did not make it into the batch.
    fn unmake_step(&mut self, id: SessionId, n: usize, kind: &StepKind) {
        let session = self.sessions.get_mut(&id).unwrap();
        let spec = &self.steppers[session.steppers[n]].spec;
        if let Some(class) = spec.emit {
            self.arena.free_all(class, emit_pages(kind));
        }
        if let StepKind::Autoregressive { .. } = kind {
            let (class, tpp) = (spec.kv_class.unwrap(), spec.tokens_per_page);
            if let NodeState::Autoregressive {
                num_computed_tokens,
                pages,
                base,
                ..
            } = &mut session.nodes[n]
            {
                let need = num_computed_tokens.div_ceil(tpp as usize) - *base / tpp as usize;
                for p in pages.drain(need..) {
                    self.arena.free(class, p);
                }
            }
        }
    }

    // ----- completion --------------------------------------------------------

    pub fn complete(
        &mut self,
        batch: u64,
        outputs: Vec<StepOutput>,
        elapsed_s: f64,
    ) -> Result<(), String> {
        let l = self.batches.remove(&batch).ok_or("unknown batch")?;
        self.steppers[l.stepper].busy = false;
        if outputs.len() != l.steps.len() {
            return Err(format!(
                "batch {batch}: {} steps, {} outputs",
                l.steps.len(),
                outputs.len()
            ));
        }
        let ran = &mut self.steppers[l.stepper];
        match &ran.spec.chunks {
            // A batch of chunks ran as a program, and took what that program takes: longer than before is
            // believed at once, shorter a little at a time, since it is a bound that is wanted and not a mean.
            Some(programs) if l.steps.first().is_some_and(|step| step.kind.chunk()) => {
                let program = programs
                    .tokens
                    .iter()
                    .position(|&t| t as u64 >= l.resource.tokens);
                if let Some(took) = program.map(|i| &mut ran.took[i]) {
                    *took = Some(took.map_or(elapsed_s, |was| {
                        (was + 0.1 * (elapsed_s - was)).max(elapsed_s)
                    }));
                }
            }
            _ => {
                let ran_as = ran.as_run(l.resource);
                ran.cost.update(ran_as, elapsed_s)
            }
        }
        let ran = &mut self.counts.steppers[l.stepper];
        ran.seconds.observe(elapsed_s);
        ran.rows.observe(l.steps.len() as f64);
        let emit_class = self.steppers[l.stepper].spec.emit;
        for (step, out) in l.steps.into_iter().zip(outputs) {
            if !self.sessions.contains_key(&step.session) {
                // Aborted while in flight: nothing of its output has a home.
                if let Some(class) = emit_class {
                    self.arena.free_all(class, emit_pages(&step.kind));
                }
                continue;
            }
            if let Err(e) = self.apply(&step, out) {
                self.fail(step.session, e);
            }
        }
        Ok(())
    }

    fn apply(&mut self, step: &Step, out: StepOutput) -> Result<(), String> {
        let id = step.session;
        let n = step.node;
        let spec = self.steppers[self.sessions[&id].steppers[n]].spec.clone();
        let session = self.sessions.get_mut(&id).unwrap();
        let main = session.pipeline.nodes[n].outputs[0];
        let second = session.pipeline.nodes[n].outputs.get(1).copied();
        let mut consumed_input: Option<u64> = None;
        let mut finished = false;
        match (&step.kind, &mut session.nodes[n]) {
            (
                StepKind::Autoregressive {
                    tokens: chunk,
                    embeds,
                    sample,
                    emit,
                    decode_steps: steps,
                    ..
                },
                NodeState::Autoregressive {
                    tokens,
                    num_computed_tokens,
                    pages,
                    base,
                    state,
                    indexed,
                    hashes,
                    seed,
                    generated,
                    sampling,
                    reading,
                    done,
                    ..
                },
            ) => {
                // What each sampled position carries: its token first, then what rides with it.
                let (sampled, extras): (Vec<Vec<i32>>, _) = match out {
                    StepOutput::Token(t) => (vec![vec![t]], Vec::new()),
                    StepOutput::Position(values) if !values.is_empty() => {
                        (vec![values], Vec::new())
                    }
                    StepOutput::Position(_) => return Err("an empty position".into()),
                    StepOutput::TokenAnd(t, extras) => (vec![vec![t]], extras),
                    StepOutput::Tokens(ts, extras) => {
                        (ts.into_iter().map(|t| vec![t]).collect(), extras)
                    }
                    StepOutput::Elements(extras) => (Vec::new(), extras),
                    StepOutput::Nothing => (Vec::new(), Vec::new()),
                };
                // The step num_computed_tokens the chunk and each sampled token but the last, as the next one's input.
                *num_computed_tokens += chunk.len() + sampled.len().saturating_sub(1);
                // Until the extras are pushed, the step's emit pages are ours to give back.
                let checked = (|| -> Result<(), &'static str> {
                    if *sample == sampled.is_empty() {
                        return Err(if *sample {
                            "expected a token"
                        } else {
                            "unexpected token"
                        });
                    }
                    if sampled.len() > *steps as usize {
                        return Err("more tokens than the step's steps");
                    }
                    if sampled.len() as u64 > session.streams[main].credit() {
                        return Err("output window full");
                    }
                    let total: u64 = extras.iter().map(|(_, len)| len).sum();
                    match second {
                        None if !extras.is_empty() => {
                            return Err("node has no second output for extra elements")
                        }
                        Some(s) if total > session.streams[s].credit() => {
                            return Err("second output window full")
                        }
                        _ => {}
                    }
                    Ok(())
                })();
                if let Some(class) = spec.emit {
                    let used: Vec<PageId> = extras
                        .iter()
                        .filter_map(|(p, _)| match p {
                            Payload::Pages { pages, .. } => Some(pages.clone()),
                            _ => None,
                        })
                        .flatten()
                        .collect();
                    let back: Vec<PageId> = emit
                        .iter()
                        .copied()
                        .filter(|p| checked.is_err() || !used.contains(p))
                        .collect();
                    self.arena.free_all(class, &back);
                }
                checked?;
                for (payload, len) in extras {
                    session.streams[second.unwrap()]
                        .push(payload, len)
                        .expect("credit was checked");
                }
                if let Some(f) = reading.as_mut() {
                    // Every page the step took is an input position consumed, and a new piece to say.
                    if !embeds.is_empty() {
                        f.consumed += embeds.len() as u64;
                        f.said = 0;
                        f.stopped = false;
                    }
                    consumed_input = Some(f.consumed);
                }
                // Over when it has nothing left to say and nothing left to read: a node that reads a
                // stream stops at a stop token until the stream brings more, and ends once it closed.
                let drained = match (&session.pipeline.nodes[n].inputs[..], reading.as_ref()) {
                    ([s, ..], Some(f)) => session.streams[*s].closed() == Some(f.consumed),
                    _ => true,
                };
                let mut over = false;
                for values in sampled {
                    let t = values[0];
                    tokens.push(t);
                    *generated += 1;
                    let tpp = spec.tokens_per_page;
                    if reading.is_none() {
                        let from = tokens.len() - 1;
                        let more = block_hashes(tokens, tpp as usize, from, hashes, *seed);
                        hashes.extend(more);
                    }
                    session.streams[main]
                        .push(Payload::Tokens(values), 1)
                        .map_err(|_| "output window full")?;
                    let stop = sampling.eos.contains(&t);
                    if let Some(f) = reading.as_mut() {
                        f.said += 1;
                        f.stopped |= stop;
                    }
                    if (stop && drained) || *generated >= sampling.max_new {
                        over = true;
                        break; // what a batch of several steps sampled past the end is not the answer's
                    }
                    if stop {
                        break; // its piece is said: a batch of several steps may not go on past it
                    }
                }
                // A node asked for no tokens is over once its whole prompt has run.
                over |= sampling.max_new == 0 && *num_computed_tokens == tokens.len();
                if over {
                    *done = true;
                    finished = true;
                    for &s in &session.pipeline.nodes[n].outputs {
                        session.streams[s].close();
                    }
                }
                // Publish newly completed blocks.
                let (class, tpp) = (spec.kv_class.unwrap(), spec.tokens_per_page);
                let full = *num_computed_tokens / tpp as usize;
                // Blocks that have a name (a node that reads a stream has them for its prompt only), and
                // while the node still holds its first page: once its window has moved, its pages are no
                // longer where their blocks say.
                while *indexed < full.min(hashes.len())
                    && spec.state_pages.is_none()
                    && spec.emit.is_none()
                    && *base == 0
                {
                    self.arena
                        .insert(hashes[*indexed], class, &pages[*indexed..*indexed + 1]);
                    *indexed += 1;
                }
                if *done {
                    for p in pages.drain(..) {
                        self.arena.free(class, p);
                    }
                    if let Some((state_class, _)) = spec.state_pages {
                        for p in state.drain(..) {
                            self.arena.free(state_class, p);
                        }
                    }
                } else if spec.sliding_window > 0 {
                    // The next step, at position `num_computed_tokens`, attends to the `context` positions ending
                    // with its own: the pages wholly before those go back.
                    let tpp = tpp as usize;
                    let first = (*num_computed_tokens + 1)
                        .saturating_sub(spec.sliding_window as usize)
                        / tpp;
                    let have = *base / tpp;
                    for p in pages.drain(..first.saturating_sub(have)) {
                        self.arena.free(class, p);
                    }
                    *base = first.max(have) * tpp;
                }
            }
            (StepKind::Window { to, last, emit, .. }, NodeState::Window { consumed, done, .. }) => {
                *consumed = *to;
                let elems = match out {
                    StepOutput::Elements(e) => Ok(e),
                    _ => Err("expected elements"),
                };
                let total: u64 = elems
                    .as_ref()
                    .map_or(0, |e| e.iter().map(|(_, len)| len).sum());
                let checked = elems.and_then(|e| {
                    if total > session.streams[main].credit() {
                        Err("output window full")
                    } else {
                        Ok(e)
                    }
                });
                if let Some(class) = spec.emit {
                    let used: Vec<PageId> = checked
                        .as_ref()
                        .map(|e| {
                            e.iter()
                                .filter_map(|(p, _)| match p {
                                    Payload::Pages { pages, .. } => Some(pages.clone()),
                                    _ => None,
                                })
                                .flatten()
                                .collect()
                        })
                        .unwrap_or_default();
                    let back: Vec<PageId> =
                        emit.iter().copied().filter(|p| !used.contains(p)).collect();
                    self.arena.free_all(class, &back);
                }
                for (payload, len) in checked? {
                    session.streams[main]
                        .push(payload, len)
                        .expect("credit was checked");
                }
                if *last {
                    *done = true;
                    finished = true;
                    session.streams[main].close();
                }
                consumed_input = Some(*to);
            }
            (
                StepKind::Denoise { .. },
                NodeState::Denoise {
                    denoise_step,
                    pages,
                    cond,
                    done,
                },
            ) => {
                *denoise_step += 1;
                let Advance::Denoise {
                    num_inference_steps,
                } = spec.advance
                else {
                    unreachable!()
                };
                let last = *denoise_step >= num_inference_steps;
                let elems = match out {
                    StepOutput::Elements(elems) => elems,
                    _ => Vec::new(),
                };
                // The state is the output: on its last step a denoiser hands its state pages to the stream
                // rather than copying them into new ones.  Before that they are still being denoised.
                let handed: Vec<PageId> = match spec.state_pages {
                    Some((class, _)) => elems
                        .iter()
                        .filter_map(|(p, _)| match p {
                            Payload::Pages {
                                class: c,
                                pages: ps,
                            } if *c == class => Some(ps),
                            _ => None,
                        })
                        .flatten()
                        .copied()
                        .collect(),
                    None => Vec::new(),
                };
                if handed.iter().any(|p| !pages.contains(p)) {
                    return Err("a denoiser can hand on only its own state".into());
                }
                if !handed.is_empty() && !last {
                    return Err("a denoiser hands its state on only at its last step".into());
                }
                if elems.iter().map(|(_, len)| len).sum::<u64>() > session.streams[main].credit() {
                    return Err("output window full".into());
                }
                // From here the stream owns what was handed: the node must not free it too.
                pages.retain(|p| !handed.contains(p));
                for (payload, len) in elems {
                    session.streams[main]
                        .push(payload, len)
                        .expect("credit was checked");
                }
                if last {
                    *done = true;
                    finished = true;
                    *cond = None;
                    session.streams[main].close();
                    if let Some((class, _)) = spec.state_pages {
                        for p in pages.drain(..) {
                            self.arena.free(class, p);
                        }
                    }
                }
            }
            _ => return Err("step kind does not match node state".into()),
        }
        let mut dropped = Vec::new();
        if let Some(to) = consumed_input {
            let lookback = match spec.advance {
                Advance::Window { lookback, .. } => lookback,
                _ => 0,
            };
            let (reader, input) = input_reader(session, n);
            dropped = session.streams[input].advance(reader, to, lookback);
        }
        if finished {
            // A done node reads no more: its cursors must not hold their writers back.
            for s in session.pipeline.nodes[n].inputs.clone() {
                let reader = session.pipeline.readers(s).position(|m| m == n).unwrap();
                dropped.extend(session.streams[s].release(reader));
            }
        }
        self.release_elements(dropped);
        self.emit(id);
        Ok(())
    }

    /// Hand client-visible output to the events queue and notice completion.
    fn emit(&mut self, id: SessionId) {
        let session = self.sessions.get_mut(&id).unwrap();
        let mut dropped = Vec::new();
        for &o in &session.pipeline.outputs {
            let client = session.pipeline.readers(o).count();
            let s = &mut session.streams[o];
            let elems: Vec<ElementOut> = s
                .read(client)
                .map(|e| ElementOut {
                    pos: e.pos,
                    len: e.len,
                    payload: e.payload.clone(),
                })
                .collect();
            if let Some(last) = elems.last() {
                let end = last.pos + last.len;
                dropped.extend(s.advance(client, end, 0));
            }
            for element in elems {
                self.events.push(Made {
                    due: s.clock.map(|c| c.time_ns(element.pos)),
                    opened: (element.pos == 0).then_some(session.arrival),
                    event: Event::Output {
                        session: id,
                        stream: session.pipeline.streams[o].name.clone(),
                        element,
                    },
                });
            }
        }
        let finished = session.nodes.iter().all(NodeState::done);
        self.release_elements(dropped);
        if finished {
            let mut session = self.sessions.remove(&id).unwrap();
            self.order.retain(|&r| r != id);
            self.release_all(&mut session);
            self.events.push(Event::Finished { session: id }.into());
            self.counts.closed("finished");
        }
    }

    /// A batch that could not be executed: every session in it fails.
    pub fn fail_batch(&mut self, batch: u64, reason: &str) -> Result<(), String> {
        let l = self.batches.remove(&batch).ok_or("unknown batch")?;
        self.steppers[l.stepper].busy = false;
        let mut seen = Vec::new();
        for step in &l.steps {
            if let Some(class) = self.steppers[l.stepper].spec.emit {
                self.arena.free_all(class, emit_pages(&step.kind));
            }
            if !seen.contains(&step.session) {
                seen.push(step.session);
                self.fail(step.session, reason.to_string());
            }
        }
        Ok(())
    }

    fn fail(&mut self, id: SessionId, reason: String) {
        if let Some(mut session) = self.sessions.remove(&id) {
            self.order.retain(|&r| r != id);
            self.release_all(&mut session);
            self.events.push(
                Event::Failed {
                    session: id,
                    reason,
                }
                .into(),
            );
            self.counts.closed("failed");
        }
    }

    /// Node `n` of session `id` is over outside a step: its outputs close, its pages go back, and it
    /// holds nothing of its input back.
    fn finish(&mut self, id: SessionId, n: usize) {
        let session = self.sessions.get_mut(&id).unwrap();
        let spec = &self.steppers[session.steppers[n]].spec;
        for &s in &session.pipeline.nodes[n].outputs {
            session.streams[s].close();
        }
        match &mut session.nodes[n] {
            NodeState::Autoregressive {
                pages, state, done, ..
            } => {
                *done = true;
                let class = spec.kv_class.unwrap();
                for p in pages.drain(..) {
                    self.arena.free(class, p);
                }
                if let Some((state_class, _)) = spec.state_pages {
                    for p in state.drain(..) {
                        self.arena.free(state_class, p);
                    }
                }
            }
            NodeState::Window { done, .. } | NodeState::Denoise { done, .. } => *done = true,
        }
        let mut dropped = Vec::new();
        for s in session.pipeline.nodes[n].inputs.clone() {
            let reader = session.pipeline.readers(s).position(|m| m == n).unwrap();
            dropped.extend(session.streams[s].release(reader));
        }
        self.release_elements(dropped);
        self.emit(id);
    }

    fn release_elements(&mut self, elems: Vec<Element>) {
        for e in elems {
            if let Payload::Pages { class, pages } = e.payload {
                self.arena.free_all(class, &pages);
            }
        }
    }

    fn release_all(&mut self, session: &mut Session) {
        for (n, state) in session.nodes.iter_mut().enumerate() {
            let spec = &self.steppers[session.steppers[n]].spec;
            match state {
                NodeState::Autoregressive { pages, state, .. } => {
                    let class = spec.kv_class.unwrap();
                    for p in pages.drain(..) {
                        self.arena.free(class, p);
                    }
                    if let Some((state_class, _)) = spec.state_pages {
                        for p in state.drain(..) {
                            self.arena.free(state_class, p);
                        }
                    }
                }
                NodeState::Denoise { pages, .. } => {
                    if let Some((class, _)) = spec.state_pages {
                        for p in pages.drain(..) {
                            self.arena.free(class, p);
                        }
                    }
                }
                NodeState::Window { .. } => {}
            }
        }
        for s in &mut session.streams {
            let dropped = s.truncate(0);
            self.release_elements(dropped);
        }
    }

    // ----- preemption and truncation ------------------------------------------

    /// Out of memory with nothing to preempt: fail the newest other session that
    /// holds pages (one that reads pages, which preemption cannot restart), or
    /// `keep` itself when it is alone.  Returns whether `keep` survived.
    fn evict_for(&mut self, keep: SessionId) -> bool {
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

/// Node `n`'s input, the one stream it advances over: (its reader index on the stream, the stream).
fn input_reader(session: &Session, n: usize) -> (usize, usize) {
    let s = session.pipeline.nodes[n].inputs[0];
    let reader = session.pipeline.readers(s).position(|m| m == n).unwrap();
    (reader, s)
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
    let (reader, s) = input_reader(session, n);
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

/// A node that reads a stream with nothing left to read and nothing left to say: its input closed where
/// it consumed, no placeholders pending, and it stopped (or read nothing, its prompt run).
fn settled(session: &Session, n: usize) -> bool {
    let NodeState::Autoregressive {
        tokens,
        num_computed_tokens,
        reading: Some(r),
        done: false,
        ..
    } = &session.nodes[n]
    else {
        return false;
    };
    let (_, input) = input_of(session, n);
    input.closed() == Some(r.consumed)
        && !tokens[*num_computed_tokens..].iter().any(|&t| t < 0)
        && (r.stopped || (r.consumed == 0 && *num_computed_tokens >= r.prompt))
}

/// When position `pos` of `stream` must be ready: its clock's time, less the clock's lead.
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
        NodeState::Autoregressive {
            tokens,
            generated,
            sampling,
            reading,
            ..
        } => kept(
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
    (window > 0).then(|| window.min(prompt.saturating_add(max_new)))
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

/// Output positions a window node has made per step so far (0 before its first).
fn window_rate(state: &NodeState, out: &Stream, stride: u64) -> u64 {
    let NodeState::Window { consumed, .. } = state else {
        return 0;
    };
    out.head()
        .checked_div(consumed.div_ceil(stride))
        .unwrap_or(0)
}

/// Output position of a window node that corresponds to input position `pos`.
fn window_out(state: &NodeState, out: &Stream, stride: u64, pos: u64) -> u64 {
    (pos / stride) * window_rate(state, out, stride)
}

/// Input position of a window node whose step makes output position `pos`: `window_out` the other
/// way.  For a position not yet made, the first the next step consumes, and a stride more for every
/// step's worth beyond it.
fn window_in(state: &NodeState, out: &Stream, stride: u64, pos: u64) -> u64 {
    let NodeState::Window { consumed, .. } = state else {
        return 0;
    };
    let per_step = window_rate(state, out, stride);
    if per_step == 0 {
        *consumed
    } else if pos >= out.head() {
        consumed + (pos - out.head()) / per_step * stride
    } else {
        (pos / per_step) * stride
    }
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

/// The end of the longest prefix of a prompt whose positions are all there: from `num_computed_tokens`, every
/// placeholder (-1) up to it has one of the `head` input positions that have arrived.
fn arrived(prompt: &[i32], num_computed_tokens: usize, head: u64) -> usize {
    let mut holes = prompt[..num_computed_tokens]
        .iter()
        .filter(|&&t| t < 0)
        .count() as u64;
    for (i, &t) in prompt[num_computed_tokens..].iter().enumerate() {
        if t < 0 {
            if holes == head {
                return num_computed_tokens + i;
            }
            holes += 1;
        }
    }
    prompt.len()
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
mod tests {
    use super::*;
    use crate::page::Arena;
    use std::collections::BTreeMap;

    const MB: usize = 1 << 20;

    fn sched(arena_mb: usize, max_num_batched_tokens: u32) -> (Scheduler, StepperId, ClassId) {
        let mut arena = Arena::new(arena_mb * MB, 2 * MB);
        let kv = arena.class("kv", 512 * 1024);
        let mut s = Scheduler::new(arena);
        let id = s.register(Manifest {
            name: "ar".into(),
            advance: Advance::Autoregressive,
            kv_class: Some(kv),
            tokens_per_page: 4,
            state_bytes_per_token: 1000,
            state_pages: None,
            max_num_batched_tokens,
            max_batch_size: 8,
            period: None,
            budget: None,
            emit: None,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            sliding_window: 0,
            chunks: None,
            position_rows: Vec::new(),
        });
        (s, id, kv)
    }

    fn lm_pipeline() -> Pipeline {
        let mut p = Pipeline::default();
        p.outputs = p.add("ar", "ar", None, &["tokens"], 1 << 20);
        p
    }

    fn open(s: &mut Scheduler, id: u64, prompt: &[i32], max_new: u32) {
        knock(s, id, prompt, max_new).unwrap();
    }

    /// `open`, with what the door said.
    fn knock(s: &mut Scheduler, id: u64, prompt: &[i32], max_new: u32) -> Result<(), NotOpened> {
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(prompt.to_vec()));
        let mut sampling = HashMap::new();
        sampling.insert(
            0,
            SamplingParams {
                max_new,
                eos: vec![-1],
                ..Default::default()
            },
        );
        s.open(
            id,
            lm_pipeline(),
            prompts,
            sampling,
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
    }

    /// Run the scheduler with a fake model that always samples `tok`.
    fn run(s: &mut Scheduler, tok: i32, max_ticks: usize) -> Vec<Event> {
        let mut events = Vec::new();
        for _ in 0..max_ticks {
            let batches = s.schedule(0);
            if batches.is_empty() {
                break;
            }
            for l in batches {
                let outs = l
                    .steps
                    .iter()
                    .map(|r| match &r.kind {
                        StepKind::Autoregressive { sample: true, .. } => StepOutput::Token(tok),
                        StepKind::Autoregressive { .. } => StepOutput::Nothing,
                        StepKind::Window { elements, .. } => {
                            let n: usize = elements.iter().map(|e| e.len as usize).sum();
                            StepOutput::Elements(vec![(Payload::Bytes(vec![0; n]), 2)])
                        }
                        StepKind::Denoise {
                            denoise_step: step,
                            num_inference_steps: steps,
                            ..
                        } if step + 1 == *steps => {
                            StepOutput::Elements(vec![(Payload::Bytes(vec![1]), 1)])
                        }
                        StepKind::Denoise { .. } => StepOutput::Nothing,
                    })
                    .collect();
                s.complete(l.id, outs, 0.001).unwrap();
            }
            events.extend(s.drain_events(0));
        }
        events
    }

    #[test]
    fn window_steps_grow_from_first_to_stride() {
        let steps: Vec<u64> = [0, 24, 48, 96, 192, 312]
            .iter()
            .map(|&c| window_step(120, 24, c))
            .collect();
        assert_eq!(steps, vec![24, 24, 48, 96, 120, 120]);
        assert_eq!(window_step(120, 0, 0), 120);
    }

    #[test]
    fn a_node_advances_as_its_stepper_says_and_reads_what_that_needs() {
        let mut s = window_sched();
        let mut p = Pipeline::default();
        p.outputs = p.add("window", "window", None, &["out"], 8);
        let err = s.open(
            1,
            p,
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        );
        assert_eq!(err, Err("node window has no stream to step over".into()));
        let mut p = lm_pipeline();
        p.add("downstream", "ar", Some(0), &["tokens"], 8);
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(vec![1]));
        let err = s.open(
            1,
            p,
            prompts,
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        );
        assert_eq!(err, Err("node downstream needs a prompt of tokens".into()));
        let bad = Advance::Window {
            stride: 2,
            lookback: 0,
            first: 3,
        };
        assert!(
            bad.check().is_err()
                && Advance::Denoise {
                    num_inference_steps: 0
                }
                .check()
                .is_err()
        );
    }

    #[test]
    fn prefill_is_chunked_then_decodes() {
        let (mut s, _, kv) = sched(8, 5);
        open(&mut s, 1, &[1, 2, 3, 4, 5, 6, 7], 3);
        let l = s.schedule(0);
        assert_eq!(l.len(), 1);
        let StepKind::Autoregressive {
            tokens,
            start,
            sample,
            pages,
            ..
        } = &l[0].steps[0].kind
        else {
            panic!()
        };
        assert_eq!(
            (tokens.as_slice(), *start, *sample),
            ([1, 2, 3, 4, 5].as_slice(), 0, false)
        );
        assert_eq!(pages.len(), 2);
        s.complete(l[0].id, vec![StepOutput::Nothing], 0.001)
            .unwrap();
        let l = s.schedule(0);
        let StepKind::Autoregressive {
            tokens,
            start,
            sample,
            pages,
            ..
        } = &l[0].steps[0].kind
        else {
            panic!()
        };
        assert_eq!(
            (tokens.as_slice(), *start, *sample),
            ([6, 7].as_slice(), 5, true)
        );
        assert_eq!(pages.len(), 2);
        s.complete(l[0].id, vec![StepOutput::Token(9)], 0.001)
            .unwrap();
        let l = s.schedule(0);
        let StepKind::Autoregressive {
            tokens,
            start,
            pages,
            ..
        } = &l[0].steps[0].kind
        else {
            panic!()
        };
        assert_eq!((tokens.as_slice(), *start), ([9].as_slice(), 7));
        assert_eq!(pages.len(), 2);
        s.complete(l[0].id, vec![StepOutput::Token(9)], 0.001)
            .unwrap();
        let events = run(&mut s, 9, 10);
        assert_eq!(events.last(), Some(&Event::Finished { session: 1 }));
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, Event::Output { .. }))
                .count(),
            3
        );
        assert!(s.is_empty());
        // Everything freed except what the index holds: 10 tokens, 2 full blocks.
        assert_eq!(s.arena.available(kv), 16 - 2);
    }

    #[test]
    fn eos_and_max_new_finish_the_request() {
        let (mut s, _, _) = sched(8, 64);
        open(&mut s, 1, &[1, 2, 3], 100);
        let ev = run(&mut s, -1, 10);
        assert_eq!(
            ev,
            vec![
                Event::Output {
                    session: 1,
                    stream: "ar.tokens".into(),
                    element: ElementOut {
                        pos: 0,
                        len: 1,
                        payload: Payload::Tokens(vec![-1])
                    }
                },
                Event::Finished { session: 1 }
            ]
        );
        open(&mut s, 2, &[1, 2, 3], 4);
        let ev = run(&mut s, 7, 10);
        assert_eq!(
            ev.iter()
                .filter(|e| matches!(e, Event::Output { .. }))
                .count(),
            4
        );
        assert_eq!(ev.last(), Some(&Event::Finished { session: 2 }));
    }

    #[test]
    fn a_prompt_is_whole_at_submit_and_only_a_given_stream_takes_more() {
        let (mut s, _, _) = sched(8, 64);
        open(&mut s, 1, &[1, 2], 1);
        assert_eq!(
            s.append(1, 0, &[(Payload::Tokens(vec![3]), 1)]),
            Err("the client cannot give ar.tokens, which a node writes".into())
        );
        assert_eq!(
            s.close(1, 0),
            Err("the client cannot give ar.tokens, which a node writes".into())
        );
        for prompt in [None, Some(Payload::Tokens(vec![]))] {
            let prompts: HashMap<usize, Payload> = prompt.into_iter().map(|p| (0, p)).collect();
            let err = s.open(
                2,
                lm_pipeline(),
                prompts,
                HashMap::new(),
                HashMap::new(),
                HashMap::new(),
                0,
                HashMap::new(),
            );
            assert_eq!(err, Err("node ar needs a prompt of tokens".into()));
        }
    }

    #[test]
    fn the_door_holds_as_many_sessions_as_it_was_told_and_none_once_it_has_shut() {
        let (mut s, _, _) = sched(8, 64);
        assert_eq!(s.room(), None, "unless told, as many as come");
        s.hold(Some(2));
        open(&mut s, 1, &[1, 2], 1);
        open(&mut s, 2, &[1, 2], 3);
        assert_eq!(s.room(), Some(0));
        assert_eq!(
            knock(&mut s, 3, &[1, 2], 1),
            Err(NotOpened::Refused(Refusal::Sessions))
        );
        // A session that cannot run is told so, full or not: that is its own to mend.
        assert_eq!(
            knock(&mut s, 3, &[], 1),
            Err("node ar needs a prompt of tokens".into())
        );
        // Refused, it left nothing behind, and the two that are open run as if it had never come.
        assert_eq!(s.len(), 2);
        let l = s.schedule(0);
        assert_eq!(l[0].steps.len(), 2);
        s.complete(l[0].id, vec![StepOutput::Token(7); 2], 0.001)
            .unwrap();
        assert!(s.drain_events(0).contains(&Event::Finished { session: 1 }));
        // One ended: there is room for one.
        assert_eq!(s.room(), Some(1));
        open(&mut s, 3, &[1, 2], 1);

        s.shut();
        assert_eq!(s.room(), Some(0));
        assert_eq!(
            knock(&mut s, 4, &[1, 2], 1),
            Err(NotOpened::Refused(Refusal::Closing))
        );
        // Shut, it empties: what is open runs to its end.
        let events = run(&mut s, 7, 10);
        for id in [2, 3] {
            assert!(events.contains(&Event::Finished { session: id }));
        }
        assert!(s.is_empty());
        s.hold(None);
        assert_eq!(
            knock(&mut s, 5, &[1, 2], 1),
            Err(NotOpened::Refused(Refusal::Closing)),
            "shut is for good"
        );
    }

    #[test]
    fn what_is_handed_over_is_counted_and_what_comes_after_its_time_is_late() {
        let (mut s, _, _) = sched(8, 64);
        s.hold(Some(2));
        // Two answers of three tokens.  One has a listener: its tokens are due at 1.0 s, 1.1, 1.2.
        let dated = |s: &mut Scheduler, id, clock: Option<Clock>| {
            s.open(
                id,
                lm_pipeline(),
                HashMap::from([(0, Payload::Tokens(vec![1, 2]))]),
                HashMap::from([(
                    0,
                    SamplingParams {
                        max_new: 3,
                        eos: vec![-1],
                        ..Default::default()
                    },
                )]),
                clock.into_iter().map(|c| (0, c)).collect(),
                HashMap::new(),
                500_000_000, // opened at 0.5 s
                HashMap::new(),
            )
        };
        let clock = Clock {
            start_ns: 1_000_000_000,
            rate: 10.0,
            lead_ns: 0,
        };
        dated(&mut s, 1, Some(clock)).unwrap();
        dated(&mut s, 2, None).unwrap();
        assert_eq!(
            dated(&mut s, 3, None),
            Err(NotOpened::Refused(Refusal::Sessions))
        );
        // A batch a token, both sessions in each; the tokens are read at 0.9 s, 1.1 and 1.35.
        for read_at in [900_000_000, 1_100_000_000, 1_350_000_000] {
            let l = s.schedule(0);
            s.complete(l[0].id, vec![StepOutput::Token(7); 2], 0.003)
                .unwrap();
            s.drain_events(read_at);
        }
        assert!(s.is_empty());
        let c = &s.counts;
        assert_eq!(c.opened, 2);
        assert_eq!(c.refused[Refusal::Sessions as usize], 1);
        assert_eq!(c.refused.iter().sum::<u64>(), 1);
        assert_eq!(c.closed, BTreeMap::from([("finished".to_string(), 2)]));
        // Six tokens on the one stream.  Three had a time: two met it (on the stroke is on time), and the
        // last came 150 ms after, between 80 and 160.
        let tokens = &c.streams["ar.tokens"];
        assert_eq!((tokens.positions, tokens.late), (6, 1));
        assert_eq!(tokens.lateness.count(), 3);
        assert_eq!(
            (tokens.lateness.counts[0], tokens.lateness.counts[6]),
            (2, 1)
        );
        assert!((tokens.lateness.sum - 0.15).abs() < 1e-9);
        // A first token a session, 0.4 s after it opened.
        assert_eq!(tokens.first.count(), 2);
        assert_eq!(tokens.first.counts[4], 2, "at 0.4 s");
        // Three batches of two rows, 3 ms each.
        let ran = &c.steppers[0];
        assert_eq!((ran.rows.count(), ran.rows.counts[1]), (3, 3));
        assert_eq!(ran.seconds.counts[2], 3, "under 4 ms");
        // A session ended from outside is counted over by the word it was ended with.
        s.hold(None);
        dated(&mut s, 4, None).unwrap();
        s.abort(4, "idle");
        s.abort(4, "idle"); // gone already: once
        assert_eq!(s.counts.closed["idle"], 1);
        assert_eq!(s.counts.preemptions, 0);
        // Counted from here, nothing has happened yet, to the same steppers.
        s.recount();
        assert_eq!(s.counts.opened, 0);
        assert!(s.counts.closed.is_empty() && s.counts.streams.is_empty());
        assert_eq!(
            (s.counts.steppers.len(), s.counts.steppers[0].rows.count()),
            (1, 0)
        );
    }

    #[test]
    fn requests_share_a_launch_and_respect_the_budget() {
        let (mut s, _, _) = sched(8, 6);
        open(&mut s, 1, &[1, 2, 3, 4], 1);
        open(&mut s, 2, &[5, 6, 7, 8], 1);
        let l = s.schedule(0);
        assert_eq!(l[0].steps.len(), 2);
        let StepKind::Autoregressive { tokens, .. } = &l[0].steps[0].kind else {
            panic!()
        };
        assert_eq!(tokens.len(), 4);
        let StepKind::Autoregressive { tokens, .. } = &l[0].steps[1].kind else {
            panic!()
        };
        assert_eq!(tokens.len(), 2);
        assert_eq!(l[0].resource.tokens, 6);
    }

    #[test]
    fn a_position_may_carry_several_tokens() {
        let (mut s, _, _) = sched(8, 64);
        open(&mut s, 1, &[1, 2], 2);
        let l = s.schedule(0);
        s.complete(l[0].id, vec![StepOutput::Position(vec![7, 30, 31])], 0.001)
            .unwrap();
        let l = s.schedule(0);
        let StepKind::Autoregressive { tokens, .. } = &l[0].steps[0].kind else {
            panic!()
        };
        assert_eq!(
            tokens,
            &vec![7],
            "the node continues from the position's first token"
        );
        s.complete(l[0].id, vec![StepOutput::Position(vec![8, 40, 41])], 0.001)
            .unwrap();
        let positions: Vec<Payload> = s
            .drain_events(0)
            .into_iter()
            .filter_map(|e| match e {
                Event::Output { element, .. } => Some(element.payload),
                _ => None,
            })
            .collect();
        assert_eq!(
            positions,
            vec![
                Payload::Tokens(vec![7, 30, 31]),
                Payload::Tokens(vec![8, 40, 41])
            ]
        );
    }

    #[test]
    fn a_decode_row_takes_several_steps_and_stops_at_the_end() {
        let (mut s, id, _) = sched(8, 64);
        s.steppers[id].spec.decode_steps = 4;
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(vec![5, 6, 7]));
        let mut sampling = HashMap::new();
        sampling.insert(
            0,
            SamplingParams {
                max_new: 9,
                eos: vec![99],
                ..Default::default()
            },
        );
        s.open(
            1,
            lm_pipeline(),
            prompts,
            sampling,
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
        let shape = |l: &Batch| match &l.steps[0].kind {
            StepKind::Autoregressive {
                decode_steps: steps,
                start,
                pages,
                ..
            } => (*steps, *start, pages.len()),
            _ => panic!(),
        };
        // The prompt samples one token; decode then takes four a batch, with pages for all four.
        let l = s.schedule(0).remove(0);
        assert_eq!(shape(&l).0, 1);
        s.complete(l.id, vec![StepOutput::Token(10)], 0.001)
            .unwrap();
        let l = s.schedule(0).remove(0);
        assert_eq!(shape(&l), (4, 3, 2)); // positions 3..7 over pages of four
        s.complete(
            l.id,
            vec![StepOutput::Tokens(vec![11, 12, 13, 14], Vec::new())],
            0.001,
        )
        .unwrap();
        // Four tokens in: the next batch starts after them; nine at most, so four left.
        let l = s.schedule(0).remove(0);
        assert_eq!(shape(&l), (4, 7, 3));
        // The end in the middle finishes the answer; what came after it is dropped.
        s.complete(
            l.id,
            vec![StepOutput::Tokens(vec![15, 99, 16], Vec::new())],
            0.001,
        )
        .unwrap();
        let out: Vec<i32> = s
            .drain_events(0)
            .into_iter()
            .filter_map(|e| match e {
                Event::Output { element, .. } => match element.payload {
                    Payload::Tokens(t) => Some(t[0]),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(out, [10, 11, 12, 13, 14, 15, 99]);
        assert!(s.schedule(0).is_empty());
    }

    #[test]
    fn a_penalized_row_gets_its_distinct_tokens() {
        let (mut s, _, _) = sched(8, 64);
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(vec![5, 3, 5, 9]));
        let mut sampling = HashMap::new();
        sampling.insert(
            0,
            SamplingParams {
                max_new: 4,
                eos: vec![-1],
                repetition_penalty: 1.1,
                ..Default::default()
            },
        );
        s.open(
            1,
            lm_pipeline(),
            prompts,
            sampling,
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
        let mut seen = Vec::new();
        for tok in [3, 7, 7] {
            let l = s.schedule(0).remove(0);
            let StepKind::Autoregressive { context, .. } = &l.steps[0].kind else {
                panic!()
            };
            seen.push(context.clone());
            s.complete(l.id, vec![StepOutput::Token(tok)], 0.001)
                .unwrap();
        }
        // The prompt chunk samples too; then each decode step: the set before its token, not the history.
        assert_eq!(seen, [vec![], vec![3, 5, 9], vec![3, 5, 9]]);
    }

    #[test]
    fn deadlines_order_the_batch() {
        let (mut s, _, _) = sched(8, 64);
        open(&mut s, 1, &[1, 2], 1);
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(vec![3, 4]));
        let mut clocks = HashMap::new();
        clocks.insert(
            0,
            Clock {
                start_ns: 1_000,
                rate: 10.0,
                lead_ns: 0,
            },
        );
        s.open(
            2,
            lm_pipeline(),
            prompts,
            HashMap::new(),
            clocks,
            HashMap::new(),
            5,
            HashMap::new(),
        )
        .unwrap();
        let l = s.schedule(0);
        assert_eq!(l[0].steps[0].session, 2);
        assert_eq!(l[0].steps[1].session, 1);
    }

    /// Two prompts of two tokens due at `due_ns`, on a stepper that has learned a step costs 10 ms.
    fn two_dated_prompts(due_ns: u64) -> Scheduler {
        two_dated_prompts_costing(due_ns, 0.0, 0.01)
    }

    /// Two prompts due together, on a stepper whose step has cost `fixed + per_row * rows` seconds.
    fn two_dated_prompts_costing(due_ns: u64, fixed: f64, per_row: f64) -> Scheduler {
        let (mut s, _, _) = sched(8, 64);
        for round in 0..4 {
            for k in 1..=12u64 {
                // Rows of one token or of three, so the fit can tell a row's cost from a step's.
                let r = Resource {
                    rows: k,
                    tokens: 2 * k,
                    tokens_ctx: 4 * k + 2 * round * k,
                    state_bytes: 0,
                };
                s.steppers[0].cost.update(r, fixed + per_row * k as f64);
            }
        }
        for id in 1..=2 {
            let mut prompts = HashMap::new();
            prompts.insert(0, Payload::Tokens(vec![3, 4]));
            let mut clocks = HashMap::new();
            clocks.insert(
                0,
                Clock {
                    start_ns: due_ns,
                    rate: 10.0,
                    lead_ns: 0,
                },
            );
            s.open(
                id,
                lm_pipeline(),
                prompts,
                HashMap::new(),
                clocks,
                HashMap::new(),
                0,
                HashMap::new(),
            )
            .unwrap();
        }
        s
    }

    #[test]
    fn a_batch_with_slack_but_nothing_coming_goes_now() {
        let (mut s, _, _) = sched(8, 64);
        // Two dated sessions: text due at 1 s and 2 s on the clock, each a token a second.
        for (id, start) in [(1u64, 1_000_000_000u64), (2, 2_000_000_000)] {
            let mut prompts = HashMap::new();
            prompts.insert(0, Payload::Tokens(vec![1, 2]));
            let mut sampling = HashMap::new();
            sampling.insert(
                0,
                SamplingParams {
                    max_new: 4,
                    eos: vec![],
                    ..Default::default()
                },
            );
            let mut clocks = HashMap::new();
            clocks.insert(
                0,
                Clock {
                    start_ns: start,
                    rate: 1.0,
                    lead_ns: 0,
                },
            );
            s.open(
                id,
                lm_pipeline(),
                prompts,
                sampling,
                clocks,
                HashMap::new(),
                0,
                HashMap::new(),
            )
            .unwrap();
        }
        // Without a prediction (no samples, no period) nothing is held: the prompts run at once.
        let l = s.schedule(0);
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].steps.len(), 2);
        assert_eq!(s.wake(), None);
        s.complete(
            l[0].id,
            vec![StepOutput::Token(5), StepOutput::Token(5)],
            0.01,
        )
        .unwrap();
        // The prompts made position 0 of each.  With a period of 10 ms, position 1 (due at 2 s and 3 s) has
        // slack; but no stream the client gives is open, so nothing more is coming that waiting could take
        // along, and the batch goes now rather than idle the stepper until 2 s.
        s.steppers[0].spec.period = Some(0.01);
        let l = s.schedule(0);
        assert_eq!(l.len(), 1, "both steps go in one batch");
        assert_eq!(l[0].steps.len(), 2);
        assert_eq!(s.wake(), None);
        s.complete(
            l[0].id,
            vec![StepOutput::Token(5), StepOutput::Token(5)],
            0.01,
        )
        .unwrap();
        // An undated session beside them: the batch goes now, as before, and takes the dated along.
        open(&mut s, 3, &[7, 8, 9], 2);
        let l = s.schedule(2_000_000_000);
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].steps.len(), 3);
        assert_eq!(s.wake(), None);
    }

    #[test]
    fn a_row_that_would_make_an_on_time_batch_late_waits() {
        let mut s = two_dated_prompts(1_000_000_000 + 15_000_000); // 15 ms of slack: room for one step
        assert_eq!(s.schedule(1_000_000_000)[0].steps.len(), 1);
    }

    #[test]
    fn steps_due_together_are_not_split_when_a_step_costs_the_same_for_one_row_as_for_two() {
        // A step is 30 ms and a millisecond a row; the two are due in 31.5 ms.  One row makes it (31 ms), two
        // would be half a millisecond late.  Split, the second waits out a 31 ms step of its own to save the
        // first that half millisecond: it rides.
        let mut s = two_dated_prompts_costing(1_000_000_000 + 31_500_000, 0.03, 0.001);
        assert_eq!(s.schedule(1_000_000_000)[0].steps.len(), 2);
    }

    #[test]
    fn a_batch_late_anyway_still_batches() {
        let mut s = two_dated_prompts(0); // due long ago: splitting would make the second later still
        assert_eq!(s.schedule(1_000_000_000)[0].steps.len(), 2);
    }

    #[test]
    fn admission_waits_for_memory() {
        // 2 chunks of 2 MB = 8 pages of 512 KB, 4 tokens each.
        let (mut s, _, kv) = sched(4, 64);
        open(&mut s, 1, &(0..20).collect::<Vec<i32>>(), 50);
        open(&mut s, 2, &(100..120).collect::<Vec<i32>>(), 50);
        let l = s.schedule(0);
        assert_eq!(l[0].steps.len(), 1, "second session does not fit");
        assert_eq!(l[0].steps[0].session, 1);
        s.complete(l[0].id, vec![StepOutput::Token(1)], 0.001)
            .unwrap();
        assert_eq!(s.arena.available(kv), 3);
        // Session 1 keeps decoding; session 2 keeps waiting: its pages are
        // held by a running session, so nothing is evictable.
        for _ in 0..3 {
            let l = s.schedule(0);
            assert_eq!(l[0].steps.len(), 1);
            assert_eq!(l[0].steps[0].session, 1);
            s.complete(l[0].id, vec![StepOutput::Token(1)], 0.001)
                .unwrap();
        }
        assert_eq!(s.arena.available(kv), 2);
    }

    #[test]
    fn preempted_request_recovers_from_the_cache() {
        let (mut s, _, kv) = sched(4, 64);
        open(&mut s, 1, &(0..20).collect::<Vec<i32>>(), 50);
        for _ in 0..4 {
            let l = s.schedule(0);
            s.complete(l[0].id, vec![StepOutput::Token(1)], 0.001)
                .unwrap();
        }
        // 23 tokens num_computed_tokens: 5 full blocks in the index plus one partial page.
        assert_eq!(s.arena.available(kv), 2);
        assert!(s.preempt(u64::MAX));
        assert_eq!(s.arena.available(kv), 3);
        assert_eq!(s.arena.index_len(), 5);
        // 24 tokens known, 20 come back from the cache, 4 are recomputed.
        let l = s.schedule(0);
        let StepKind::Autoregressive {
            tokens,
            start,
            pages,
            ..
        } = &l[0].steps[0].kind
        else {
            panic!()
        };
        assert_eq!((tokens.len(), *start, pages.len()), (4, 20, 6));
    }

    #[test]
    fn running_request_preempts_a_newer_one_when_memory_runs_out() {
        // 8 pages.  Two 12-token sessions take 3 pages each and both decode;
        // at 16 tokens each they need a 5th page and only one can have it.
        let (mut s, _, kv) = sched(4, 64);
        open(&mut s, 1, &(0..12).collect::<Vec<i32>>(), 50);
        open(&mut s, 2, &(100..112).collect::<Vec<i32>>(), 50);
        for _ in 0..5 {
            let l = s.schedule(0);
            let outs = l[0].steps.iter().map(|_| StepOutput::Token(1)).collect();
            s.complete(l[0].id, outs, 0.001).unwrap();
        }
        assert_eq!(s.arena.available(kv), 0);
        // Both need another page for token 17: session 2 is preempted and
        // session 1 takes its partial page.
        let l = s.schedule(0);
        assert_eq!(l[0].steps.len(), 1);
        assert_eq!(l[0].steps[0].session, 1);
        let StepKind::Autoregressive { pages, .. } = &l[0].steps[0].kind else {
            panic!()
        };
        assert_eq!(pages.len(), 5);
        let session = &s.sessions[&2];
        let NodeState::Autoregressive {
            num_computed_tokens,
            pages,
            ..
        } = &session.nodes[0]
        else {
            panic!()
        };
        assert_eq!((*num_computed_tokens, pages.len()), (0, 0));
    }

    #[test]
    fn prefix_cache_skips_computed_blocks() {
        let (mut s, _, _) = sched(8, 64);
        open(&mut s, 1, &[1, 2, 3, 4, 5, 6, 7, 8, 9], 1);
        let ev = run(&mut s, 7, 10);
        assert_eq!(ev.last(), Some(&Event::Finished { session: 1 }));
        // Same 8-token prefix: two blocks come from the cache.
        open(&mut s, 2, &[1, 2, 3, 4, 5, 6, 7, 8, 42], 1);
        let l = s.schedule(0);
        let StepKind::Autoregressive {
            tokens,
            start,
            pages,
            ..
        } = &l[0].steps[0].kind
        else {
            panic!()
        };
        assert_eq!((tokens.as_slice(), *start), ([42].as_slice(), 8));
        assert_eq!(pages.len(), 3);
        // A prompt that is exactly the cached blocks recomputes its last token.
        s.complete(l[0].id, vec![StepOutput::Token(7)], 0.001)
            .unwrap();
        run(&mut s, 7, 10);
        open(&mut s, 3, &[1, 2, 3, 4, 5, 6, 7, 8], 1);
        let l = s.schedule(0);
        let StepKind::Autoregressive { tokens, start, .. } = &l[0].steps[0].kind else {
            panic!()
        };
        assert_eq!((tokens.as_slice(), *start), ([8].as_slice(), 7));
    }

    fn window_pipeline() -> Pipeline {
        let mut p = Pipeline::default();
        let ar = p.add("ar", "ar", None, &["tokens"], 4);
        p.outputs = p.add("window", "window", Some(ar[0]), &["out"], 1 << 20);
        p
    }

    fn window_sched() -> Scheduler {
        let (mut s, _, _) = sched(8, 64);
        s.register(Manifest {
            name: "window".into(),
            advance: Advance::Window {
                stride: 2,
                lookback: 2,
                first: 0,
            },
            kv_class: None,
            tokens_per_page: 0,
            state_bytes_per_token: 0,
            state_pages: None,
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            period: Some(0.01),
            budget: Some(0.005),
            emit: None,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            sliding_window: 0,
            chunks: None,
            position_rows: Vec::new(),
        });
        s
    }

    #[test]
    fn a_window_consumes_in_strides_with_lookback_and_backpressure() {
        let mut s = window_sched();
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(vec![1]));
        let mut sampling = HashMap::new();
        sampling.insert(
            0,
            SamplingParams {
                max_new: 5,
                eos: vec![],
                ..Default::default()
            },
        );
        s.open(
            1,
            window_pipeline(),
            prompts,
            sampling,
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
        let mut seen: Vec<(u64, u64, u64)> = Vec::new(); // (from, to, n elements)
        let mut outputs = 0;
        for _ in 0..20 {
            let batches = s.schedule(0);
            if batches.is_empty() {
                break;
            }
            for l in batches {
                let outs = l
                    .steps
                    .iter()
                    .map(|r| match &r.kind {
                        StepKind::Autoregressive { .. } => StepOutput::Token(3),
                        StepKind::Window {
                            elements, from, to, ..
                        } => {
                            seen.push((*from, *to, elements.len() as u64));
                            StepOutput::Elements(vec![(Payload::Bytes(vec![0, 0]), 2)])
                        }
                        _ => unreachable!(),
                    })
                    .collect();
                s.complete(l.id, outs, 0.001).unwrap();
            }
            for e in s.drain_events(0) {
                if matches!(e, Event::Output { stream, .. } if stream == "window.out") {
                    outputs += 1;
                }
            }
        }
        assert_eq!(seen, vec![(0, 2, 2), (0, 4, 4), (2, 5, 3)]);
        assert_eq!(outputs, 3);
        assert!(s.is_empty());
    }

    #[test]
    fn a_stepper_in_flight_gets_no_second_launch_while_others_run_on() {
        let mut s = window_sched();
        let mut p = window_pipeline();
        p.streams[0].buffer = 64;
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(vec![1]));
        let mut sampling = HashMap::new();
        sampling.insert(
            0,
            SamplingParams {
                max_new: 8,
                eos: vec![],
                ..Default::default()
            },
        );
        s.open(
            1,
            p,
            prompts,
            sampling,
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
        // The window takes its first two tokens and stays out; the ar node goes on without it.
        let mut held = None;
        for _ in 0..8 {
            for l in s.schedule(0) {
                match &l.steps[0].kind {
                    StepKind::Autoregressive { .. } => {
                        s.complete(l.id, vec![StepOutput::Token(3)], 0.001).unwrap()
                    }
                    StepKind::Window { .. } => {
                        assert!(
                            held.is_none(),
                            "a second window batch while the first is in flight"
                        );
                        held = Some(l.id);
                    }
                    _ => unreachable!(),
                }
            }
        }
        let held = held.expect("the window ran");
        s.complete(
            held,
            vec![StepOutput::Elements(vec![(Payload::Bytes(vec![0]), 1)])],
            0.001,
        )
        .unwrap();
        // Back from flight, it takes everything the ar node made meanwhile.
        let l = s
            .schedule(0)
            .into_iter()
            .find(|l| matches!(l.steps[0].kind, StepKind::Window { .. }));
        let Some(StepKind::Window { from, to, .. }) = l.map(|l| l.steps[0].kind.clone()) else {
            panic!("the window runs again")
        };
        assert_eq!((from, to), (0, 4));
    }

    #[test]
    fn a_windows_steps_grow_from_its_first() {
        let mut s = window_sched();
        s.steppers[1].spec.advance = Advance::Window {
            stride: 8,
            lookback: 0,
            first: 2,
        };
        let mut p = Pipeline::default();
        let ar = p.add("ar", "ar", None, &["tokens"], 16);
        p.outputs = p.add("window", "window", Some(ar[0]), &["out"], 1 << 20);
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(vec![1]));
        let mut sampling = HashMap::new();
        sampling.insert(
            0,
            SamplingParams {
                max_new: 22,
                eos: vec![],
                ..Default::default()
            },
        );
        s.open(
            1,
            p,
            prompts,
            sampling,
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
        let mut seen: Vec<(u64, u64)> = Vec::new();
        for _ in 0..40 {
            let batches = s.schedule(0);
            if batches.is_empty() {
                break;
            }
            for l in batches {
                let outs = l
                    .steps
                    .iter()
                    .map(|r| match &r.kind {
                        StepKind::Autoregressive { .. } => StepOutput::Token(3),
                        StepKind::Window { from, to, .. } => {
                            seen.push((*from, *to));
                            StepOutput::Elements(vec![(Payload::Bytes(vec![0]), 1)])
                        }
                        _ => unreachable!(),
                    })
                    .collect();
                s.complete(l.id, outs, 0.001).unwrap();
            }
            s.drain_events(0);
        }
        // 2, then what came before (2, 4), then the stride (8), then the tail.
        assert_eq!(seen, vec![(0, 2), (2, 4), (4, 8), (8, 16), (16, 22)]);
        assert!(s.is_empty());
    }

    #[test]
    fn a_window_flushes_when_its_input_ends_on_a_boundary() {
        // ar -> filter (stride 1) -> window (stride 2).  The filter drops the
        // final token, so the window's input closes with nothing pending.
        let mut s = window_sched();
        s.register(Manifest {
            name: "filter".into(),
            advance: Advance::Window {
                stride: 1,
                lookback: 0,
                first: 0,
            },
            kv_class: None,
            tokens_per_page: 0,
            state_bytes_per_token: 0,
            state_pages: None,
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            period: None,
            budget: None,
            emit: None,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            sliding_window: 0,
            chunks: None,
            position_rows: Vec::new(),
        });
        s.steppers[1].spec.advance = Advance::Window {
            stride: 2,
            lookback: 0,
            first: 0,
        };
        let mut p = Pipeline::default();
        let ar = p.add("ar", "ar", None, &["tokens"], 8);
        let kept = p.add("filter", "filter", Some(ar[0]), &["tokens"], 8);
        p.outputs = p.add("window", "window", Some(kept[0]), &["out"], 1 << 20);
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(vec![1]));
        let mut sampling = HashMap::new();
        sampling.insert(
            0,
            SamplingParams {
                max_new: 5,
                eos: vec![9],
                ..Default::default()
            },
        );
        s.open(
            1,
            p,
            prompts,
            sampling,
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
        let mut produced = 0;
        let mut window_launches = Vec::new();
        for _ in 0..30 {
            let ls = s.schedule(0);
            if ls.is_empty() {
                break;
            }
            for l in ls {
                let outs = l
                    .steps
                    .iter()
                    .map(|r| match (l.stepper, &r.kind) {
                        (_, StepKind::Autoregressive { .. }) => {
                            produced += 1;
                            StepOutput::Token(if produced == 5 { 9 } else { 3 })
                        }
                        (2, StepKind::Window { elements, .. }) => StepOutput::Elements(
                            elements
                                .iter()
                                .filter(|e| e.payload != Payload::Tokens(vec![9]))
                                .map(|_| (Payload::Tokens(vec![3]), 1))
                                .collect(),
                        ),
                        (_, StepKind::Window { fresh, last, .. }) => {
                            window_launches.push((*fresh, *last));
                            StepOutput::Elements(if *fresh > 0 {
                                vec![(Payload::Bytes(vec![0, 0]), 2)]
                            } else {
                                vec![]
                            })
                        }
                        _ => unreachable!(),
                    })
                    .collect();
                s.complete(l.id, outs, 0.001).unwrap();
            }
        }
        assert_eq!(window_launches, vec![(2, false), (2, false), (0, true)]);
        assert!(matches!(
            s.drain_events(0).last(),
            Some(Event::Finished { session: 1 })
        ));
        assert!(s.is_empty());
    }

    #[test]
    fn deadline_propagates_upstream() {
        let s = window_sched();
        let mut session = Session {
            pipeline: window_pipeline(),
            steppers: vec![0, 1],
            nodes: vec![
                NodeState::Autoregressive {
                    tokens: vec![1],
                    num_computed_tokens: 1,
                    pages: vec![],
                    base: 0,
                    state: vec![],
                    indexed: 0,
                    hashes: vec![],
                    seed: 0,
                    generated: 0,
                    sampling: Default::default(),
                    reading: None,
                    cond: None,
                    done: false,
                },
                NodeState::Window {
                    consumed: 0,
                    cond: None,
                    done: false,
                },
            ],
            streams: vec![
                Stream::new(4, 1, None),
                Stream::new(
                    100,
                    1,
                    Some(Clock {
                        start_ns: 0,
                        rate: 1.0,
                        lead_ns: 0,
                    }),
                ),
            ],
            arrival: 0,
            seq: 0,
            failed: false,
        };
        // The window produces 2 positions per step; its period is 10 ms.
        session.streams[1]
            .push(Payload::Bytes(vec![0, 0]), 2)
            .unwrap();
        if let NodeState::Window { consumed, .. } = &mut session.nodes[1] {
            *consumed = 2;
        }
        // Token 2 goes to the window's step 1, whose output starts at position 2 -> 2 s.
        assert_eq!(s.deadline(&session, 0, 2), Some(2_000_000_000 - 10_000_000));
        assert_eq!(s.deadline(&session, 0, 3), Some(2_000_000_000 - 10_000_000));
        assert_eq!(s.deadline(&session, 0, 4), Some(4_000_000_000 - 10_000_000));
    }

    #[test]
    fn truncate_rolls_back_generation_and_consumers() {
        let mut s = window_sched();
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(vec![1, 2, 3]));
        let mut sampling = HashMap::new();
        sampling.insert(
            0,
            SamplingParams {
                max_new: 8,
                eos: vec![],
                ..Default::default()
            },
        );
        s.open(
            1,
            window_pipeline(),
            prompts,
            sampling,
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
        // Prefill + 4 decodes; the window consumes the first 2 tokens.
        for _ in 0..6 {
            for l in s.schedule(0) {
                let outs = l
                    .steps
                    .iter()
                    .map(|r| match &r.kind {
                        StepKind::Autoregressive { .. } => StepOutput::Token(5),
                        StepKind::Window { .. } => {
                            StepOutput::Elements(vec![(Payload::Bytes(vec![0, 0]), 2)])
                        }
                        _ => unreachable!(),
                    })
                    .collect();
                s.complete(l.id, outs, 0.001).unwrap();
            }
        }
        s.drain_events(0);
        let session = &s.sessions[&1];
        let NodeState::Autoregressive { generated, .. } = &session.nodes[0] else {
            panic!()
        };
        assert!(*generated >= 3, "generated {generated}");
        s.truncate(1, 0, 1).unwrap();
        let session = &s.sessions[&1];
        let NodeState::Autoregressive {
            tokens,
            generated,
            num_computed_tokens,
            done,
            ..
        } = &session.nodes[0]
        else {
            panic!()
        };
        assert_eq!(
            (tokens.as_slice(), *generated, *done),
            ([1, 2, 3, 5].as_slice(), 1, false)
        );
        assert!(*num_computed_tokens <= 4);
        assert_eq!(session.streams[0].head(), 1);
        let NodeState::Window { consumed, .. } = &session.nodes[1] else {
            panic!()
        };
        assert_eq!(*consumed, 0);
        assert_eq!(session.streams[1].head(), 0);
        // Generation resumes from the kept token.
        let l = s.schedule(0);
        let StepKind::Autoregressive { tokens, start, .. } = &l[0].steps[0].kind else {
            panic!()
        };
        assert_eq!(*start + tokens.len() as u64, 4);
    }

    #[test]
    fn a_denoiser_with_more_steps_to_go_is_due_sooner() {
        // Two videos on a denoiser of three steps, a step a period of 10 ms.  The first has one step left and
        // is due at 1.000 s; the second has all three and is due at 1.010 s.  By their outputs the first is
        // the earlier; by what each must still run, the second's next step is due at 0.990 s, and goes first.
        let mut arena = Arena::new(8 * MB, 2 * MB);
        let resident = arena.class("resident", MB);
        let mut s = Scheduler::new(arena);
        s.register(Manifest {
            name: "denoise".into(),
            advance: Advance::Denoise {
                num_inference_steps: 3,
            },
            kv_class: None,
            tokens_per_page: 0,
            state_bytes_per_token: 0,
            state_pages: Some((resident, 2)),
            max_num_batched_tokens: 8,
            max_batch_size: 8,
            period: Some(0.01),
            budget: None,
            emit: None,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            sliding_window: 0,
            chunks: None,
            position_rows: Vec::new(),
        });
        let video = |s: &mut Scheduler, id: SessionId, due_ns: u64| {
            let mut p = Pipeline::default();
            p.outputs = p.add("denoise", "denoise", None, &["out"], 4);
            let mut prompts = HashMap::new();
            prompts.insert(0, Payload::Tokens(vec![207]));
            let mut clocks = HashMap::new();
            clocks.insert(
                0,
                Clock {
                    start_ns: due_ns,
                    rate: 1.0,
                    lead_ns: 0,
                },
            );
            s.open(
                id,
                p,
                prompts,
                HashMap::new(),
                clocks,
                HashMap::new(),
                0,
                HashMap::new(),
            )
            .unwrap();
        };
        video(&mut s, 1, 1_000_000_000);
        for _ in 0..2 {
            let l = s.schedule(0).remove(0);
            s.complete(l.id, vec![StepOutput::Nothing], 0.01).unwrap();
        }
        video(&mut s, 2, 1_010_000_000);
        let l = s.schedule(0).remove(0);
        let order: Vec<SessionId> = l.steps.iter().map(|r| r.session).collect();
        assert_eq!(order, vec![2, 1]);
    }

    #[test]
    fn denoising_runs_fixed_steps_then_emits() {
        let mut arena = Arena::new(8 * MB, 2 * MB);
        let resident = arena.class("resident", MB);
        let mut s = Scheduler::new(arena);
        s.register(Manifest {
            name: "denoise".into(),
            advance: Advance::Denoise {
                num_inference_steps: 3,
            },
            kv_class: None,
            tokens_per_page: 0,
            state_bytes_per_token: 0,
            state_pages: Some((resident, 2)),
            max_num_batched_tokens: 8,
            max_batch_size: 8,
            period: None,
            budget: None,
            emit: None,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            sliding_window: 0,
            chunks: None,
            position_rows: Vec::new(),
        });
        let mut p = Pipeline::default();
        p.outputs = p.add("denoise", "denoise", None, &["out"], 4);
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(vec![207]));
        s.open(
            1,
            p,
            prompts,
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
        let mut steps = Vec::new();
        let mut events = Vec::new();
        for _ in 0..10 {
            let batches = s.schedule(0);
            if batches.is_empty() {
                break;
            }
            for l in batches {
                let outs = l
                    .steps
                    .iter()
                    .map(|r| match &r.kind {
                        StepKind::Denoise {
                            denoise_step: step,
                            num_inference_steps: total,
                            pages,
                            elements,
                            cond,
                        } => {
                            assert!(elements.is_empty());
                            assert_eq!(pages.len(), 2);
                            assert_eq!(cond, &Some(Payload::Tokens(vec![207])));
                            steps.push(*step);
                            if step + 1 == *total {
                                StepOutput::Elements(vec![(Payload::Bytes(vec![1]), 1)])
                            } else {
                                StepOutput::Nothing
                            }
                        }
                        _ => unreachable!(),
                    })
                    .collect();
                s.complete(l.id, outs, 0.001).unwrap();
            }
            events.extend(s.drain_events(0));
        }
        assert_eq!(steps, vec![0, 1, 2]);
        assert_eq!(events.len(), 2);
        assert_eq!(events[1], Event::Finished { session: 1 });
        assert_eq!(s.arena.available(resident), 8);
    }

    #[test]
    fn failed_launch_fails_its_requests_and_frees_memory() {
        let (mut s, _, kv) = sched(8, 64);
        open(&mut s, 1, &(0..10).collect::<Vec<i32>>(), 50);
        open(&mut s, 2, &(0..3).collect::<Vec<i32>>(), 50);
        let l = s.schedule(0);
        assert_eq!(l[0].steps.len(), 2);
        s.fail_batch(l[0].id, "kernel exploded").unwrap();
        let ev = s.drain_events(0);
        assert_eq!(ev.len(), 2);
        assert!(ev
            .iter()
            .all(|e| matches!(e, Event::Failed { reason, .. } if reason == "kernel exploded")));
        assert!(s.is_empty());
        assert_eq!(s.arena.available(kv), 16);
        assert!(s.fail_batch(l[0].id, "again").is_err());
    }

    #[test]
    fn abort_frees_everything() {
        let (mut s, _, kv) = sched(8, 64);
        open(&mut s, 1, &(0..10).collect::<Vec<i32>>(), 50);
        let l = s.schedule(0);
        s.complete(l[0].id, vec![StepOutput::Token(1)], 0.001)
            .unwrap();
        s.abort(1, "aborted");
        assert!(s.is_empty());
        // Two full blocks stay in the index; the rest is free.
        assert_eq!(s.arena.available(kv), 14);
        assert!(s.arena.evict_one());
        assert!(s.arena.evict_one());
        assert_eq!(s.arena.available(kv), 16);
    }

    #[test]
    fn block_hashes_chain_and_resume() {
        let t: Vec<i32> = (0..10).collect();
        let all = block_hashes(&t, 4, 0, &[], 0);
        assert_eq!(all.len(), 2);
        let first = block_hashes(&t[..5], 4, 0, &[], 0);
        let rest = block_hashes(&t, 4, 5, &first, 0);
        assert_eq!(first.len(), 1);
        assert_eq!(rest.len(), 1);
        assert_eq!([first, rest].concat(), all);
        let other = block_hashes(&[0, 1, 2, 3, 9, 9, 9, 9], 4, 0, &[], 0);
        assert_eq!(other[0], all[0]);
        assert_ne!(other[1], all[1]);
    }
}

#[cfg(test)]
mod stateful_tests {
    use super::*;
    use crate::page::Arena;

    const MB: usize = 1 << 20;

    fn pipeline() -> Pipeline {
        let mut p = Pipeline::default();
        p.outputs = p.add("ar", "recurrent", None, &["tokens"], 1 << 20);
        p
    }

    #[test]
    fn recurrent_state_pages_follow_the_request() {
        let mut arena = Arena::new(8 * MB, 2 * MB);
        let kv = arena.class("kv", 512 * 1024);
        let state = arena.class("state", MB);
        let mut s = Scheduler::new(arena);
        s.register(Manifest {
            name: "recurrent".into(),
            advance: Advance::Autoregressive,
            kv_class: Some(kv),
            tokens_per_page: 4,
            state_bytes_per_token: 0,
            state_pages: Some((state, 2)),
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            period: None,
            budget: None,
            emit: None,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            sliding_window: 0,
            chunks: None,
            position_rows: Vec::new(),
        });
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens((0..9).collect()));
        let mut sampling = HashMap::new();
        sampling.insert(
            0,
            SamplingParams {
                max_new: 2,
                eos: vec![],
                ..Default::default()
            },
        );
        s.open(
            1,
            pipeline(),
            prompts,
            sampling,
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
        let l = s.schedule(0);
        let StepKind::Autoregressive {
            state: st, pages, ..
        } = &l[0].steps[0].kind
        else {
            panic!()
        };
        assert_eq!((st.len(), pages.len()), (2, 3));
        // One chunk became a state slab, one a KV slab; two chunks remain free.
        assert_eq!(s.arena.available(state), 4);
        s.complete(l[0].id, vec![StepOutput::Token(5)], 0.001)
            .unwrap();
        // Nothing is published to the index: cached KV could not rebuild the state.
        assert_eq!(s.arena.index_len(), 0);
        // Truncating output 0 restarts from the prompt with fresh state.
        s.truncate(1, 0, 0).unwrap();
        let l = s.schedule(0);
        let StepKind::Autoregressive {
            tokens,
            start,
            state: st,
            ..
        } = &l[0].steps[0].kind
        else {
            panic!()
        };
        assert_eq!((tokens.len(), *start, st.len()), (9, 0, 2));
        s.complete(l[0].id, vec![StepOutput::Token(5)], 0.001)
            .unwrap();
        let l = s.schedule(0);
        s.complete(l[0].id, vec![StepOutput::Token(5)], 0.001)
            .unwrap();
        s.drain_events(0);
        assert!(s.is_empty());
        // Everything is free again; the slabs stay with their classes until reclaimed.
        assert_eq!(s.arena.available(state), 6);
        assert_eq!(s.arena.available(kv), 12);
    }
}

#[cfg(test)]
mod fed_tests {
    use super::*;
    use crate::page::Arena;

    const MB: usize = 1 << 20;

    /// upstream (writes tokens, and pages with `window` positions of room) -> downstream (reads the
    /// pages).
    fn setup(window: u64) -> (Scheduler, ClassId, Pipeline) {
        let mut arena = Arena::new(16 * MB, 2 * MB);
        let kv = arena.class("kv", 512 * 1024);
        let page_class = arena.class("pages", 64 * 1024);
        let mut s = Scheduler::new(arena);
        for name in ["upstream", "downstream"] {
            s.register(Manifest {
                name: name.into(),
                advance: Advance::Autoregressive,
                kv_class: Some(kv),
                tokens_per_page: 4,
                state_bytes_per_token: 0,
                state_pages: None,
                max_num_batched_tokens: 64,
                max_batch_size: 8,
                period: None,
                budget: None,
                emit: (name == "upstream").then_some(page_class),
                emit_extra: 2,
                decode_steps: 1,
                per_element: 1,
                sliding_window: 0,
                chunks: None,
                position_rows: Vec::new(),
            });
        }
        let mut p = Pipeline::default();
        let upstream = p.add("upstream", "upstream", None, &["tokens", "pages"], window);
        p.streams[upstream[0]].buffer = 1 << 20;
        let codes = p.add(
            "downstream",
            "downstream",
            Some(upstream[1]),
            &["tokens"],
            1 << 20,
        );
        p.outputs = vec![upstream[0], codes[0]];
        (s, page_class, p)
    }

    #[test]
    fn a_prompt_of_pages_comes_from_upstream_then_one_page_per_step() {
        let (mut s, page_class, p) = setup(16);
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(vec![1, 2, 3, 4, 5])); // 5 prompt tokens
        prompts.insert(1, Payload::Tokens(vec![-1; 6])); // downstream prompt: 5 prompt vectors + the first reply vector
        let mut sampling = HashMap::new();
        sampling.insert(
            0,
            SamplingParams {
                max_new: 3,
                eos: vec![],
                ..Default::default()
            },
        );
        sampling.insert(
            1,
            SamplingParams {
                max_new: 5,
                eos: vec![],
                ..Default::default()
            },
        );
        let mut conds = HashMap::new();
        conds.insert(1, Payload::Tokens(vec![42]));
        s.open(
            1,
            p,
            prompts,
            sampling,
            HashMap::new(),
            conds,
            0,
            HashMap::new(),
        )
        .unwrap();

        let mut downstream_rows: Vec<(usize, usize, bool, Vec<i32>)> = Vec::new(); // (start, embeds, sample, tokens)
        let mut events = Vec::new();
        for _ in 0..40 {
            let batches = s.schedule(0);
            if batches.is_empty() {
                break;
            }
            for l in batches {
                let mut outs = Vec::new();
                for r in &l.steps {
                    let StepKind::Autoregressive {
                        tokens,
                        start,
                        embeds,
                        sample,
                        cond,
                        emit,
                        ..
                    } = &r.kind
                    else {
                        panic!()
                    };
                    if l.stepper == 0 {
                        // The upstream fills one of its pages per position; the two spare ones go back.
                        assert_eq!(emit.len(), tokens.len() + 2);
                        let pages = emit[..tokens.len()].to_vec();
                        let extra = (
                            Payload::Pages {
                                class: page_class,
                                pages,
                            },
                            tokens.len() as u64,
                        );
                        outs.push(if *sample {
                            StepOutput::TokenAnd(7, vec![extra])
                        } else {
                            StepOutput::Elements(vec![extra])
                        });
                    } else {
                        assert_eq!(cond, &Some(Payload::Tokens(vec![42])));
                        downstream_rows.push((
                            *start as usize,
                            embeds.len(),
                            *sample,
                            tokens.clone(),
                        ));
                        outs.push(if *sample {
                            StepOutput::Token(9)
                        } else {
                            StepOutput::Nothing
                        });
                    }
                }
                s.complete(l.id, outs, 0.001).unwrap();
            }
            events.extend(s.drain_events(0));
        }
        // Prefill as the upstream's pages come: its 5 prompt positions as soon as they are
        // there, then the first page after it, sampling at the end.
        assert_eq!(downstream_rows[0], (0, 5, false, vec![-1; 5]));
        assert_eq!(downstream_rows[1], (5, 1, true, vec![-1]));
        // The upstream num_computed_tokens 7 positions (5 prompt, 2 decode inputs); after the
        // 6 the prompt took, one page remains, then the downstream runs on nothing.
        let decode: Vec<(usize, usize)> = downstream_rows[2..].iter().map(|r| (r.0, r.1)).collect();
        assert_eq!(decode, vec![(6, 1), (7, 0), (8, 0), (9, 0)]);
        assert!(downstream_rows[2..].iter().all(|r| r.2 && r.3 == vec![9]));
        let upstream_out = events
            .iter()
            .filter(|e| matches!(e, Event::Output { stream, .. } if stream == "upstream.tokens"))
            .count();
        let downstream_out = events
            .iter()
            .filter(|e| matches!(e, Event::Output { stream, .. } if stream == "downstream.tokens"))
            .count();
        assert_eq!((upstream_out, downstream_out), (3, 5));
        assert_eq!(events.last(), Some(&Event::Finished { session: 1 }));
        assert!(s.is_empty());
        // Every page was consumed and freed; one chunk stays a KV slab.
        assert_eq!(s.arena.available(page_class), 16 * MB / (64 * 1024) - 32);
    }

    fn open(s: &mut Scheduler, p: Pipeline, id: SessionId, prompt: &[i32], upstream_new: u32) {
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(prompt.to_vec()));
        prompts.insert(1, Payload::Tokens(vec![-1; prompt.len() + 1]));
        let mut sampling = HashMap::new();
        for (n, max_new) in [(0, upstream_new), (1, 2)] {
            sampling.insert(
                n,
                SamplingParams {
                    max_new,
                    eos: vec![],
                    ..Default::default()
                },
            );
        }
        s.open(
            id,
            p,
            prompts,
            sampling,
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
    }

    /// Tick until nothing batches.  Upstream steps emit one page per position when `pages`.
    fn drive(s: &mut Scheduler, page_class: ClassId, pages: bool) -> Vec<Event> {
        let mut events = Vec::new();
        for _ in 0..40 {
            let batches = s.schedule(0);
            events.extend(s.drain_events(0));
            if batches.is_empty() {
                break;
            }
            for l in batches {
                let outs = l
                    .steps
                    .iter()
                    .map(|r| {
                        let StepKind::Autoregressive {
                            tokens,
                            sample,
                            emit,
                            ..
                        } = &r.kind
                        else {
                            panic!()
                        };
                        if l.stepper != 0 {
                            return if *sample {
                                StepOutput::Token(9)
                            } else {
                                StepOutput::Nothing
                            }; // a downstream chunk before its last samples nothing
                        }
                        let extras = if pages {
                            let pages = emit[..tokens.len()].to_vec();
                            vec![(
                                Payload::Pages {
                                    class: page_class,
                                    pages,
                                },
                                tokens.len() as u64,
                            )]
                        } else {
                            vec![]
                        };
                        if *sample {
                            StepOutput::TokenAnd(7, extras)
                        } else {
                            StepOutput::Elements(extras)
                        }
                    })
                    .collect();
                s.complete(l.id, outs, 0.001).unwrap();
            }
            events.extend(s.drain_events(0));
        }
        events
    }

    #[test]
    fn a_cached_prompt_is_recomputed_for_the_node_downstream() {
        let (mut s, page_class, p) = setup(16);
        open(&mut s, p.clone(), 1, &[1, 2, 3, 4, 5], 2);
        let events = drive(&mut s, page_class, true);
        assert_eq!(events.last(), Some(&Event::Finished { session: 1 }));
        // The same prompt again: its KV is in the index, but the downstream needs every page.
        open(&mut s, p, 2, &[1, 2, 3, 4, 5], 2);
        let l = s.schedule(0);
        let StepKind::Autoregressive { tokens, start, .. } = &l[0].steps[0].kind else {
            panic!()
        };
        assert_eq!((*start, tokens.len()), (0, 5));
    }

    #[test]
    fn pages_that_end_short_fail_the_request() {
        let (mut s, page_class, p) = setup(16);
        let before = s.arena.available(page_class);
        open(&mut s, p, 1, &[1, 2, 3, 4, 5], 1);
        let events = drive(&mut s, page_class, false);
        assert!(matches!(
            events.last(),
            Some(Event::Failed { session: 1, reason }) if reason == "node downstream got 0 of its 6 prompt positions"
        ));
        assert!(s.is_empty());
        // The pages the upstream did not use went back; one chunk stays a KV slab.
        assert_eq!(s.arena.available(page_class), before - 32);
    }

    #[test]
    fn an_abort_in_flight_gives_the_emit_pages_back() {
        let (mut s, page_class, p) = setup(16);
        let before = s.arena.available(page_class);
        open(&mut s, p, 1, &[1, 2, 3, 4, 5], 2);
        let l = s.schedule(0).remove(0);
        let StepKind::Autoregressive { tokens, emit, .. } = &l.steps[0].kind else {
            panic!()
        };
        assert_eq!(emit.len(), tokens.len() + 2);
        let pages = emit[..tokens.len()].to_vec();
        s.abort(1, "aborted");
        let out = StepOutput::TokenAnd(
            7,
            vec![(
                Payload::Pages {
                    class: page_class,
                    pages,
                },
                tokens.len() as u64,
            )],
        );
        s.complete(l.id, vec![out], 0.001).unwrap();
        assert!(s.is_empty());
        assert_eq!(
            s.arena.available(page_class),
            before - 32,
            "one chunk stays a KV slab"
        );
    }

    #[test]
    fn a_failed_launch_gives_the_emit_pages_back() {
        let (mut s, page_class, p) = setup(16);
        let before = s.arena.available(page_class);
        open(&mut s, p, 1, &[1, 2, 3, 4, 5], 2);
        let l = s.schedule(0).remove(0);
        s.fail_batch(l.id, "kernel exploded").unwrap();
        assert!(s.is_empty());
        assert_eq!(
            s.arena.available(page_class),
            before - 32,
            "one chunk stays a KV slab"
        );
    }

    #[test]
    fn a_refused_truncate_changes_nothing() {
        let (mut s, page_class, p) = setup(16);
        open(&mut s, p, 1, &[1, 2, 3, 4, 5], 3);
        let events = drive(&mut s, page_class, true);
        assert_eq!(events.last(), Some(&Event::Finished { session: 1 }));
        // On a live session: the downstream reads pages, so it cannot be rewound, and its stream stays put.
        let (mut s, page_class, p) = setup(16);
        open(&mut s, p, 1, &[1, 2, 3, 4, 5], 8);
        while s.sessions[&1].streams[2].head() == 0 {
            let batches = s.schedule(0);
            assert!(!batches.is_empty());
            for l in batches {
                let outs = l
                    .steps
                    .iter()
                    .map(|r| {
                        let StepKind::Autoregressive {
                            tokens,
                            sample,
                            emit,
                            ..
                        } = &r.kind
                        else {
                            panic!()
                        };
                        if l.stepper != 0 {
                            return if *sample {
                                StepOutput::Token(9)
                            } else {
                                StepOutput::Nothing
                            };
                        }
                        let pages = emit[..tokens.len()].to_vec();
                        let extras = vec![(
                            Payload::Pages {
                                class: page_class,
                                pages,
                            },
                            tokens.len() as u64,
                        )];
                        if *sample {
                            StepOutput::TokenAnd(7, extras)
                        } else {
                            StepOutput::Elements(extras)
                        }
                    })
                    .collect();
                s.complete(l.id, outs, 0.001).unwrap();
            }
        }
        let head = s.sessions[&1].streams[2].head();
        assert!(head > 0);
        assert_eq!(
            s.truncate(1, 2, 0),
            Err("cannot truncate a node that reads pages".into())
        );
        assert_eq!(s.sessions[&1].streams[2].head(), head);
        assert_eq!(
            s.truncate(1, 0, 0),
            Err("cannot truncate a node that writes more than one stream".into())
        );
    }

    #[test]
    fn out_of_memory_with_nothing_to_preempt_fails_instead_of_spinning() {
        // Two chunks: one holds the pages upstream writes, the other four KV pages of four tokens.
        let mut arena = Arena::new(4 * MB, 2 * MB);
        let kv = arena.class("kv", 512 * 1024);
        let page_class = arena.class("pages", 64 * 1024);
        let mut s = Scheduler::new(arena);
        for name in ["upstream", "downstream"] {
            s.register(Manifest {
                name: name.into(),
                advance: Advance::Autoregressive,
                kv_class: Some(kv),
                tokens_per_page: 4,
                state_bytes_per_token: 0,
                state_pages: None,
                max_num_batched_tokens: 64,
                max_batch_size: 8,
                period: None,
                budget: None,
                emit: (name == "upstream").then_some(page_class),
                emit_extra: 2,
                decode_steps: 1,
                per_element: 1,
                sliding_window: 0,
                chunks: None,
                position_rows: Vec::new(),
            });
        }
        let mut p = Pipeline::default();
        let upstream = p.add("upstream", "upstream", None, &["tokens", "pages"], 1 << 20);
        let codes = p.add(
            "downstream",
            "downstream",
            Some(upstream[1]),
            &["tokens"],
            1 << 20,
        );
        p.outputs = vec![upstream[0], codes[0]];
        open(&mut s, p.clone(), 1, &[1, 2, 3, 4, 5], 30);
        open(&mut s, p, 2, &[1, 2, 3, 4, 5], 30);
        let events = drive(&mut s, page_class, true);
        assert!(
            events
                .iter()
                .any(|e| matches!(e, Event::Failed { reason, .. } if reason == "out of memory")),
            "{events:?}"
        );
        assert!(s.is_empty(), "every session ended, none spins");
    }

    /// bytes (the client gives them) -> encoder (a window, emits one page per position) -> upstream (reads:
    /// tokens with -1 where the encoder's pages go).
    #[test]
    fn a_given_stream_reaches_an_encoder_whose_pages_fill_a_prompts_placeholders() {
        let mut arena = Arena::new(16 * MB, 2 * MB);
        let kv = arena.class("kv", 512 * 1024);
        let page_class = arena.class("pages", 64 * 1024);
        let mut s = Scheduler::new(arena);
        s.register(Manifest {
            name: "encoder".into(),
            advance: Advance::Window {
                stride: 1 << 20,
                lookback: 0,
                first: 0,
            },
            kv_class: None,
            tokens_per_page: 0,
            state_bytes_per_token: 0,
            state_pages: None,
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            period: None,
            budget: None,
            emit: Some(page_class),
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            sliding_window: 0,
            chunks: None,
            position_rows: Vec::new(),
        });
        s.register(Manifest {
            name: "upstream".into(),
            advance: Advance::Autoregressive,
            kv_class: Some(kv),
            tokens_per_page: 4,
            state_bytes_per_token: 0,
            state_pages: None,
            max_num_batched_tokens: 3, // the prompt takes two chunks
            max_batch_size: 8,
            period: None,
            budget: None,
            emit: None,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            sliding_window: 0,
            chunks: None,
            position_rows: Vec::new(),
        });
        let mut p = Pipeline::default();
        let given = p.input("bytes");
        let embeds = p.add("encoder", "encoder", Some(given), &["pages"], 8);
        p.outputs = p.add(
            "upstream",
            "upstream",
            Some(embeds[0]),
            &["tokens"],
            1 << 20,
        );
        let t = 1;
        let mut prompts = HashMap::new();
        prompts.insert(t, Payload::Tokens(vec![10, -1, -1, -1, 11]));
        let mut sampling = HashMap::new();
        sampling.insert(
            t,
            SamplingParams {
                max_new: 2,
                eos: vec![],
                ..Default::default()
            },
        );
        let mut inputs = HashMap::new();
        inputs.insert(given, vec![(Payload::Bytes(vec![1, 2, 3]), 3)]); // one element, three positions
        let before = s.arena.available(page_class);
        s.open(
            1,
            p,
            prompts,
            sampling,
            HashMap::new(),
            HashMap::new(),
            0,
            inputs,
        )
        .unwrap();
        // The encoder runs once over the whole element; meanwhile upstream runs the tokens before it.
        let mut batches = s.schedule(0);
        assert_eq!(batches.len(), 2);
        let prompt = batches.pop().unwrap();
        let StepKind::Autoregressive {
            tokens,
            embeds,
            sample,
            ..
        } = &prompt.steps[0].kind
        else {
            panic!()
        };
        assert_eq!(
            (tokens.as_slice(), embeds.len(), *sample),
            (&[10][..], 0, false)
        );
        s.complete(prompt.id, vec![StepOutput::Nothing], 0.001)
            .unwrap();
        let l = batches.pop().unwrap();
        assert_eq!(l.stepper, 0);
        let StepKind::Window {
            elements,
            fresh,
            last,
            emit,
            ..
        } = &l.steps[0].kind
        else {
            panic!()
        };
        assert_eq!((elements.len(), *fresh, *last, emit.len()), (1, 3, true, 3));
        let pages = emit.clone();
        s.complete(
            l.id,
            vec![StepOutput::Elements(vec![(
                Payload::Pages {
                    class: page_class,
                    pages: pages.clone(),
                },
                3,
            )])],
            0.001,
        )
        .unwrap();
        // Now the rest of the upstream's prefill, in chunks of three: each carries the pages of
        // its own placeholders and the tokens before it, since where a prompt's positions
        // go depends on what came before.
        let l = s.schedule(0).into_iter().next().unwrap();
        assert_eq!(l.stepper, 1);
        let StepKind::Autoregressive {
            tokens,
            embeds,
            warmup,
            sample,
            context,
            ..
        } = &l.steps[0].kind
        else {
            panic!()
        };
        assert_eq!(
            (
                tokens.as_slice(),
                embeds.as_slice(),
                *warmup,
                *sample,
                context.as_slice()
            ),
            (&[-1, -1, -1][..], &pages[..], 3, false, &[10][..])
        );
        s.complete(l.id, vec![StepOutput::Nothing], 0.001).unwrap();
        let l = s.schedule(0).into_iter().next().unwrap();
        let StepKind::Autoregressive {
            tokens,
            embeds,
            sample,
            context,
            ..
        } = &l.steps[0].kind
        else {
            panic!()
        };
        assert_eq!(
            (
                tokens.as_slice(),
                embeds.as_slice(),
                *sample,
                context.as_slice()
            ),
            (&[11][..], &[][..], true, &[10, -1, -1, -1][..])
        );
        s.complete(l.id, vec![StepOutput::Token(7)], 0.001).unwrap();
        // Decode: the input is finished, so steps get no page and the upstream goes on alone.
        let l = s.schedule(0).into_iter().next().unwrap();
        let StepKind::Autoregressive { tokens, embeds, .. } = &l.steps[0].kind else {
            panic!()
        };
        assert_eq!((tokens.as_slice(), embeds.len()), (&[7][..], 0));
        s.complete(l.id, vec![StepOutput::Token(8)], 0.001).unwrap();
        let events = s.drain_events(0);
        assert_eq!(events.last(), Some(&Event::Finished { session: 1 }));
        assert!(s.is_empty());
        assert_eq!(
            s.arena.available(page_class),
            before - 32,
            "the pages came back; one chunk is a KV slab"
        );
    }

    #[test]
    fn truncating_into_a_node_that_reads_pages_refuses_before_rewinding_anything() {
        let mut arena = Arena::new(16 * MB, 2 * MB);
        let kv = arena.class("kv", 512 * 1024);
        let page_class = arena.class("pages", 64 * 1024);
        let mut s = Scheduler::new(arena);
        for (name, kv_class, emit) in [
            ("encoder", None, Some(page_class)),
            ("upstream", Some(kv), None),
        ] {
            s.register(Manifest {
                name: name.into(),
                advance: if kv_class.is_some() {
                    Advance::Autoregressive
                } else {
                    Advance::Window {
                        stride: 1 << 20,
                        lookback: 0,
                        first: 0,
                    }
                },
                kv_class,
                tokens_per_page: 4,
                state_bytes_per_token: 0,
                state_pages: None,
                max_num_batched_tokens: 64,
                max_batch_size: 8,
                period: None,
                budget: None,
                emit,
                emit_extra: 2,
                decode_steps: 1,
                per_element: 1,
                sliding_window: 0,
                chunks: None,
                position_rows: Vec::new(),
            });
        }
        let mut p = Pipeline::default();
        let given = p.input("bytes");
        let embeds = p.add("encoder", "encoder", Some(given), &["pages"], 8)[0];
        p.outputs = p.add("upstream", "upstream", Some(embeds), &["tokens"], 1 << 20);
        let (e, t) = (0, 1);
        let mut prompts = HashMap::new();
        prompts.insert(t, Payload::Tokens(vec![10, -1, -1, 11]));
        let mut inputs = HashMap::new();
        inputs.insert(given, vec![(Payload::Bytes(vec![1, 2]), 2)]);
        s.open(
            1,
            p,
            prompts,
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            0,
            inputs,
        )
        .unwrap();
        // The encoder, and upstream's tokens before the element, which sample nothing.
        let mut batches = s.schedule(0);
        let prompt = batches.pop().unwrap();
        s.complete(prompt.id, vec![StepOutput::Nothing], 0.001)
            .unwrap();
        let l = batches.pop().unwrap();
        let StepKind::Window { emit, .. } = &l.steps[0].kind else {
            panic!()
        };
        let pages = emit.clone();
        s.complete(
            l.id,
            vec![StepOutput::Elements(vec![(
                Payload::Pages {
                    class: page_class,
                    pages,
                },
                2,
            )])],
            0.001,
        )
        .unwrap();
        assert_eq!(
            s.truncate(1, embeds, 0),
            Err("cannot truncate a node that reads pages".into())
        );
        assert_eq!(
            s.append(1, embeds, &[(Payload::Bytes(vec![1]), 1)]),
            Err("the client cannot give encoder.pages, which a node writes".into())
        );
        assert_eq!(
            s.close(1, given),
            Err("stream bytes is already closed".into())
        );
        // The encoder is as it was: done, its output whole; the upstream still runs.
        let session = &s.sessions[&1];
        assert!(matches!(
            session.nodes[e],
            NodeState::Window {
                consumed: 2,
                done: true,
                ..
            }
        ));
        assert_eq!(session.streams[embeds].head(), 2);
        assert_eq!(s.schedule(0).len(), 1);
    }

    /// An encoder (a window of `stride`, emitting one page per position) over a stream the client gives.
    fn encoder_sched(stride: u64) -> (Scheduler, ClassId) {
        let mut arena = Arena::new(16 * MB, 2 * MB);
        let page_class = arena.class("pages", 64 * 1024);
        let mut s = Scheduler::new(arena);
        s.register(Manifest {
            name: "encoder".into(),
            advance: Advance::Window {
                stride,
                lookback: 0,
                first: 0,
            },
            kv_class: None,
            tokens_per_page: 0,
            state_bytes_per_token: 0,
            state_pages: None,
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            period: None,
            budget: None,
            emit: Some(page_class),
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            sliding_window: 0,
            chunks: None,
            position_rows: Vec::new(),
        });
        (s, page_class)
    }

    #[test]
    fn a_given_stream_cannot_be_written_by_a_node_or_truncated() {
        let (mut s, _) = encoder_sched(1);
        let mut p = Pipeline::default();
        let given = p.input("bytes");
        p.outputs = p.add("encoder", "encoder", Some(given), &["pages"], 8);
        let mut written = HashMap::new();
        written.insert(1, vec![(Payload::Bytes(vec![0]), 2)]);
        let err = s
            .open(
                1,
                p.clone(),
                HashMap::new(),
                HashMap::new(),
                HashMap::new(),
                HashMap::new(),
                0,
                written,
            )
            .unwrap_err();
        assert_eq!(
            err,
            "the client cannot give encoder.pages, which a node writes".into()
        );
        let mut inputs = HashMap::new();
        inputs.insert(given, vec![(Payload::Bytes(vec![0]), 2)]);
        s.open(
            1,
            p,
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            0,
            inputs,
        )
        .unwrap();
        assert_eq!(
            s.truncate(1, given, 0),
            Err("cannot truncate a stream the client gives".into())
        );
    }

    /// The encoder's output for a window step: one page per fresh position, from the pages it was given.
    fn encode(page_class: ClassId, kind: &StepKind) -> StepOutput {
        let StepKind::Window { fresh, emit, .. } = kind else {
            panic!("not a window step")
        };
        if *fresh == 0 {
            return StepOutput::Elements(vec![]);
        }
        StepOutput::Elements(vec![(
            Payload::Pages {
                class: page_class,
                pages: emit.clone(),
            },
            *fresh,
        )])
    }

    #[test]
    fn a_given_stream_stays_open_and_its_reader_keeps_up_until_it_closes() {
        let (mut s, page_class) = encoder_sched(1);
        let mut p = Pipeline::default();
        let mic = p.input("mic");
        p.streams[mic].buffer = 4;
        p.outputs = p.add("encoder", "encoder", Some(mic), &["pages"], 8);
        s.open(
            1,
            p,
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
        assert!(s.schedule(0).is_empty(), "nothing has come yet");
        // Elements come one at a time, and the encoder takes each as it comes.
        for frame in 0..3u64 {
            s.append(1, mic, &[(Payload::Bytes(vec![frame as u8]), 1)])
                .unwrap();
            let l = s.schedule(0).remove(0);
            let StepKind::Window { from, to, last, .. } = &l.steps[0].kind else {
                panic!()
            };
            assert_eq!((*from, *to, *last), (frame, frame + 1, false));
            let out = encode(page_class, &l.steps[0].kind);
            s.complete(l.id, vec![out], 0.001).unwrap();
            assert!(s.schedule(0).is_empty(), "it waits for the next element");
        }
        // The window bounds the client: the reader has them all, so four more fit, five do not.
        assert_eq!(
            s.append(1, mic, &[(Payload::Bytes(vec![0; 5]), 5)]),
            Err("stream mic has room for 4 positions, not 5".into())
        );
        s.append(1, mic, &[(Payload::Bytes(vec![0; 4]), 4)])
            .unwrap();
        for _ in 0..4 {
            let l = s.schedule(0).remove(0);
            let out = encode(page_class, &l.steps[0].kind);
            s.complete(l.id, vec![out], 0.001).unwrap();
        }
        // Closing ends it: one last step flushes, and the node is done.
        s.close(1, mic).unwrap();
        assert_eq!(
            s.append(1, mic, &[(Payload::Bytes(vec![0]), 1)]),
            Err("stream mic is closed".into())
        );
        assert_eq!(s.close(1, mic), Err("stream mic is already closed".into()));
        let l = s.schedule(0).remove(0);
        let StepKind::Window { fresh, last, .. } = &l.steps[0].kind else {
            panic!()
        };
        assert_eq!((*fresh, *last), (0, true));
        let out = encode(page_class, &l.steps[0].kind);
        s.complete(l.id, vec![out], 0.001).unwrap();
        let events = s.drain_events(0);
        assert_eq!(events.last(), Some(&Event::Finished { session: 1 }));
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, Event::Output { .. }))
                .count(),
            7
        );
        assert!(s.is_empty());
    }

    /// mic (given, with a clock) -> encoder (window) -> lm (reads a page a step) -> out, with a clock
    /// of its own: deadlines come down from the microphone and up from the listener, and the earlier
    /// binds.
    fn duplex_sched() -> (Scheduler, ClassId, Pipeline) {
        let (mut s, page_class) = encoder_sched(2);
        let kv = s.arena.class("kv", 512 * 1024);
        s.register(Manifest {
            name: "lm".into(),
            advance: Advance::Autoregressive,
            kv_class: Some(kv),
            tokens_per_page: 4,
            state_bytes_per_token: 0,
            state_pages: None,
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            period: Some(0.01),
            budget: None,
            emit: None,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            sliding_window: 0,
            chunks: None,
            position_rows: Vec::new(),
        });
        let mut p = Pipeline::default();
        let mic = p.input("mic");
        let heard = p.add("encoder", "encoder", Some(mic), &["pages"], 64)[0];
        p.outputs = p.add("lm", "lm", Some(heard), &["text"], 64);
        (s, page_class, p)
    }

    #[test]
    fn a_batch_waits_for_the_frames_the_world_is_still_to_give_and_says_when_to_wake() {
        let (mut s, _, p) = duplex_sched();
        let (mic, text) = (0, 2);
        s.steppers[0].spec.period = Some(0.01); // the encoder
        for id in 1..=2 {
            let mut prompts = HashMap::new();
            prompts.insert(1, Payload::Tokens(vec![-1]));
            let mut clocks = HashMap::new();
            // The microphone's position 0 is due at 2 s; the text much later.
            clocks.insert(
                mic,
                Clock {
                    start_ns: 2_000_000_000,
                    rate: 1.0,
                    lead_ns: 0,
                },
            );
            clocks.insert(
                text,
                Clock {
                    start_ns: 100_000_000_000,
                    rate: 1.0,
                    lead_ns: 0,
                },
            );
            s.open(
                id,
                p.clone(),
                prompts,
                HashMap::new(),
                clocks,
                HashMap::new(),
                0,
                HashMap::new(),
            )
            .unwrap();
        }
        // Call 1's frame is here and call 2's is not: the batch waits for it, until the frame is due less
        // the period and the guard, so that both ride in one batch.
        s.append(1, mic, &[(Payload::Bytes(vec![0, 0]), 2)])
            .unwrap();
        assert!(s.schedule(0).is_empty());
        assert_eq!(s.wake(), Some(2_000_000_000 - 10_000_000 - HOLD_GUARD_NS));
        assert!(s.schedule(1_000_000_000).is_empty());
        // Call 2's frame comes: nothing more is coming, and the batch goes now with both.
        s.append(2, mic, &[(Payload::Bytes(vec![0, 0]), 2)])
            .unwrap();
        let l = s.schedule(1_000_000_000);
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].steps.len(), 2);
        assert_eq!(s.wake(), None);
    }

    #[test]
    fn deadlines_come_down_from_an_input_clock_and_up_from_an_output_clock() {
        let (mut s, page_class, p) = duplex_sched();
        let (mic, heard, text) = (0, 1, 2);
        let mut prompts = HashMap::new();
        prompts.insert(1, Payload::Tokens(vec![-1]));
        let mut clocks = HashMap::new();
        // Position p of the microphone is due at p seconds; of the text, at 100 + p seconds.
        clocks.insert(
            mic,
            Clock {
                start_ns: 0,
                rate: 1.0,
                lead_ns: 0,
            },
        );
        clocks.insert(
            text,
            Clock {
                start_ns: 100_000_000_000,
                rate: 1.0,
                lead_ns: 0,
            },
        );
        let mut two = p.clone();
        let hidden = two.streams.len();
        two.streams.push(crate::pipeline::Stream {
            name: "lm.hidden".into(),
            buffer: 64,
        });
        two.nodes[1].outputs.push(hidden);
        let mut bad = clocks.clone();
        bad.insert(
            hidden,
            Clock {
                start_ns: 0,
                rate: 1.0,
                lead_ns: 0,
            },
        );
        assert_eq!(
            s.open(
                1,
                two,
                prompts.clone(),
                HashMap::new(),
                bad,
                HashMap::new(),
                0,
                HashMap::new()
            ),
            Err("a clock dates lm.hidden, which is neither given nor a node's first output".into())
        );
        let _ = heard;
        s.open(
            1,
            p,
            prompts,
            HashMap::new(),
            clocks,
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
        let (e, lm) = (0, 1);
        {
            let session = &s.sessions[&1];
            // Nothing has come: the encoder's next step consumes position 0 of the mic, due at 0; the
            // text it leads to is due far later.  Down the graph the microphone binds, both nodes.
            assert_eq!(s.deadline(session, e, 0), Some(0));
            assert_eq!(s.deadline(session, lm, 0), Some(0));
        }
        // Once the encoder has stepped, what a step makes of its stride is known (here a page a
        // position, two a step): the microphone's clock reaches the lm through it.  Text 3 reads page 3,
        // which the step over mic positions 2 and 3 makes, due when mic 2 is: at 2 s, long before the
        // listener wants the text (103 s, a period early).
        s.append(1, mic, &[(Payload::Bytes(vec![0, 0]), 2)])
            .unwrap();
        let l = s.schedule(0).remove(0);
        let out = encode(page_class, &l.steps[0].kind);
        s.complete(l.id, vec![out], 0.001).unwrap();
        {
            let session = &s.sessions[&1];
            assert_eq!(s.deadline(session, lm, 3), Some(2_000_000_000));
            assert_eq!(s.deadline(session, lm, 5), Some(4_000_000_000));
            assert_eq!(s.deadline(session, lm, 0), Some(0), "text 0 reads mic 0");
        }
        // Once the microphone runs far ahead, what it says of a position is due when the listener wants
        // it: the listener's clock, less the lm's period, binds the encoder.
        let mut late = HashMap::new();
        late.insert(
            mic,
            Clock {
                start_ns: 1_000_000_000_000,
                rate: 1.0,
                lead_ns: 0,
            },
        );
        late.insert(
            text,
            Clock {
                start_ns: 100_000_000_000,
                rate: 1.0,
                lead_ns: 0,
            },
        );
        let (mut s, _, p) = duplex_sched();
        let mut prompts = HashMap::new();
        prompts.insert(1, Payload::Tokens(vec![-1]));
        s.open(
            2,
            p,
            prompts,
            HashMap::new(),
            late,
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
        let session = &s.sessions[&2];
        assert_eq!(
            s.deadline(session, e, 0),
            Some(100_000_000_000 - 10_000_000),
            "encoder output 0 is lm's prompt, whose text 0 is due at 100 s, a period early"
        );
    }

    /// An encoder of `stride` over a given `mic`, and an lm that reads its pages and samples until a stop
    /// token (0), up to a hundred, after a prompt.
    fn talking_sched(stride: u64, prompt: &[i32]) -> (Scheduler, ClassId, ClassId, usize) {
        let (mut s, page_class) = encoder_sched(stride);
        let kv = s.arena.class("kv", 512 * 1024);
        s.register(Manifest {
            name: "lm".into(),
            advance: Advance::Autoregressive,
            kv_class: Some(kv),
            tokens_per_page: 4,
            state_bytes_per_token: 0,
            state_pages: None,
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            period: None,
            budget: None,
            emit: None,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 0,
            sliding_window: 0,
            chunks: None,
            position_rows: Vec::new(),
        });
        let mut p = Pipeline::default();
        let mic = p.input("mic");
        let heard = p.add("encoder", "encoder", Some(mic), &["pages"], 64)[0];
        p.outputs = p.add("lm", "lm", Some(heard), &["text"], 64);
        let mut prompts = HashMap::new();
        prompts.insert(1, Payload::Tokens(prompt.to_vec()));
        let mut sampling = HashMap::new();
        sampling.insert(
            1,
            SamplingParams {
                max_new: 100,
                eos: vec![0],
                ..Default::default()
            },
        );
        s.open(
            1,
            p,
            prompts,
            sampling,
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
        (s, page_class, kv, mic)
    }

    /// Tick, running the encoder's batches, until the lm has one; None when nothing runs.
    fn lm_launch(s: &mut Scheduler, page_class: ClassId) -> Option<Batch> {
        loop {
            let batches = s.schedule(0);
            if batches.is_empty() {
                return None;
            }
            let mut lm = None;
            for l in batches {
                if l.stepper == 1 {
                    lm = Some(l);
                } else {
                    let out = encode(page_class, &l.steps[0].kind);
                    s.complete(l.id, vec![out], 0.001).unwrap();
                }
            }
            if lm.is_some() {
                return lm;
            }
        }
    }

    #[test]
    fn a_reader_takes_an_element_whole_says_its_piece_and_waits_for_the_next() {
        let (mut s, page_class, _, mic) = talking_sched(3, &[5]); // a system prompt; elements follow it
                                                                  // The prompt runs, reads nothing, and so says nothing.
        let l = lm_launch(&mut s, page_class).unwrap();
        let StepKind::Autoregressive { tokens, sample, .. } = &l.steps[0].kind else {
            panic!()
        };
        assert_eq!((tokens.as_slice(), *sample), (&[5][..], false));
        s.complete(l.id, vec![StepOutput::Nothing], 0.001).unwrap();
        assert!(
            lm_launch(&mut s, page_class).is_none(),
            "nothing to read, nothing to say"
        );
        // An element of three positions: the encoder makes one element of three pages of it, and the lm
        // takes them whole, as three positions of its own, and samples at their end.
        s.append(1, mic, &[(Payload::Bytes(vec![1, 2, 3]), 3)])
            .unwrap();
        let l = lm_launch(&mut s, page_class).unwrap();
        let StepKind::Autoregressive {
            tokens,
            embeds,
            sample,
            context,
            start,
            ..
        } = &l.steps[0].kind
        else {
            panic!()
        };
        assert_eq!(
            (
                tokens.as_slice(),
                embeds.len(),
                *sample,
                context.as_slice(),
                *start
            ),
            (&[-1, -1, -1][..], 3, true, &[5][..], 1)
        );
        s.complete(l.id, vec![StepOutput::Token(7)], 0.001).unwrap();
        // It goes on sampling, no page, until it stops; then it waits for the next element.
        let l = lm_launch(&mut s, page_class).unwrap();
        let StepKind::Autoregressive { tokens, embeds, .. } = &l.steps[0].kind else {
            panic!()
        };
        assert_eq!((tokens.as_slice(), embeds.len()), (&[7][..], 0));
        s.complete(l.id, vec![StepOutput::Token(0)], 0.001).unwrap();
        assert!(lm_launch(&mut s, page_class).is_none(), "its piece is said");
        assert!(!s.is_empty(), "and the session goes on");
        // The next element: the stop token and the element's positions run as one chunk, laid out from
        // everything before.
        s.append(1, mic, &[(Payload::Bytes(vec![4, 5, 6]), 3)])
            .unwrap();
        let l = lm_launch(&mut s, page_class).unwrap();
        let StepKind::Autoregressive {
            tokens,
            embeds,
            sample,
            context,
            ..
        } = &l.steps[0].kind
        else {
            panic!()
        };
        assert_eq!(
            (tokens.as_slice(), embeds.len(), *sample, context.as_slice()),
            (&[0, -1, -1, -1][..], 3, true, &[5, -1, -1, -1, 7][..])
        );
        s.complete(l.id, vec![StepOutput::Token(8)], 0.001).unwrap();
        // The input closes while it is still talking: it finishes its piece, and the stop ends it.
        s.close(1, mic).unwrap();
        let l = lm_launch(&mut s, page_class).unwrap();
        let StepKind::Autoregressive { tokens, .. } = &l.steps[0].kind else {
            panic!()
        };
        assert_eq!(tokens.as_slice(), &[8][..]);
        s.complete(l.id, vec![StepOutput::Token(0)], 0.001).unwrap();
        assert!(lm_launch(&mut s, page_class).is_none());
        let events = s.drain_events(0);
        let text: Vec<i32> = events
            .iter()
            .filter_map(|e| match e {
                Event::Output {
                    stream, element, ..
                } if stream == "lm.text" => match &element.payload {
                    Payload::Tokens(t) => Some(t[0]),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(text, vec![7, 0, 8, 0]);
        assert_eq!(
            events.last(),
            Some(&Event::Finished { session: 1 }),
            "{events:?}"
        );
        assert!(s.is_empty());
    }

    #[test]
    fn a_context_bound_frees_the_pages_before_the_window_and_moves_the_base() {
        let (mut s, page_class) = encoder_sched(1);
        let kv = s.arena.class("kv", 512 * 1024);
        s.register(Manifest {
            name: "lm".into(),
            advance: Advance::Autoregressive,
            kv_class: Some(kv),
            tokens_per_page: 2,
            state_bytes_per_token: 10,
            state_pages: None,
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            period: None,
            budget: None,
            emit: None,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            sliding_window: 6,
            chunks: None,
            position_rows: Vec::new(),
        });
        let mut p = Pipeline::default();
        let mic = p.input("mic");
        let heard = p.add("encoder", "encoder", Some(mic), &["pages"], 64)[0];
        p.outputs = p.add("lm", "lm", Some(heard), &["text"], 64);
        let mut prompts = HashMap::new();
        prompts.insert(1, Payload::Tokens(vec![5, 6]));
        let mut sampling = HashMap::new();
        sampling.insert(
            1,
            SamplingParams {
                max_new: 100,
                eos: vec![0],
                ..Default::default()
            },
        );
        s.open(
            1,
            p,
            prompts,
            sampling,
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
        let l = lm_launch(&mut s, page_class).unwrap();
        s.complete(l.id, vec![StepOutput::Nothing], 0.001).unwrap();
        // Positions 2.. come one an element.  The step at position q attends to [q - 5, q]: pages of two,
        // so the first page goes back before the step at 7, the second before the step at 9.
        let mut seen = Vec::new();
        for i in 0..9u8 {
            s.append(1, mic, &[(Payload::Bytes(vec![i]), 1)]).unwrap();
            let l = lm_launch(&mut s, page_class).unwrap();
            let StepKind::Autoregressive {
                start, base, pages, ..
            } = &l.steps[0].kind
            else {
                panic!()
            };
            seen.push((*start, *base, pages.len() as u64));
            assert_eq!(
                pages.len() as u64,
                (*start + 1).div_ceil(2) - *base / 2,
                "the table covers base..=start"
            );
            assert_eq!(l.resource.tokens_ctx, start + 1 - base);
            assert_eq!(
                l.resource.state_bytes,
                10 * (start - base),
                "it reads the state it still has, not all it ever made"
            );
            s.complete(l.id, vec![StepOutput::Token(7)], 0.001).unwrap();
        }
        let bases: Vec<u64> = seen.iter().map(|&(_, b, _)| b).collect();
        assert_eq!(bases, vec![0, 0, 0, 0, 0, 2, 2, 4, 4]);
        let starts: Vec<u64> = seen.iter().map(|&(s, _, _)| s).collect();
        assert_eq!(starts, (2..11).collect::<Vec<u64>>());
    }

    /// Calls: a microphone left open, an encoder a page a frame, a model that keeps a window of six
    /// positions, two a page.  A call holds at most four pages of KV, a chunk, and its buffer of the encoder's
    /// pages is two chunks: three chunks a call, of the arena's eight.
    fn calls() -> (
        Scheduler,
        ClassId,
        impl Fn(&mut Scheduler, u64) -> Result<(), NotOpened>,
    ) {
        let (mut s, page_class) = encoder_sched(1);
        let kv = s.arena.class("kv", 512 * 1024);
        s.register(Manifest {
            name: "lm".into(),
            advance: Advance::Autoregressive,
            kv_class: Some(kv),
            tokens_per_page: 2,
            state_bytes_per_token: 0,
            state_pages: None,
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            period: None,
            budget: None,
            emit: None,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            sliding_window: 6,
            chunks: None,
            position_rows: Vec::new(),
        });
        let call = |s: &mut Scheduler, id: u64| {
            let mut p = Pipeline::default();
            let mic = p.input("mic");
            let heard = p.add("encoder", "encoder", Some(mic), &["pages"], 64)[0];
            p.outputs = p.add("lm", "lm", Some(heard), &["text"], 64);
            let prompts = HashMap::from([(1, Payload::Tokens(vec![5, 6]))]);
            let sampling = HashMap::from([(
                1,
                SamplingParams {
                    max_new: 1 << 30,
                    eos: vec![0],
                    ..Default::default()
                },
            )]);
            s.open(
                id,
                p,
                prompts,
                sampling,
                HashMap::new(),
                HashMap::new(),
                0,
                HashMap::new(),
            )
        };
        (s, page_class, call)
    }

    /// A frame of microphone to each of `ids`, and every step it leads to; the most pages of KV a step held.
    fn frame(s: &mut Scheduler, page_class: ClassId, ids: &[u64]) -> usize {
        for &id in ids {
            s.append(id, 0, &[(Payload::Bytes(vec![0]), 1)]).unwrap();
        }
        let mut most = 0;
        loop {
            let batches = s.schedule(0);
            if batches.is_empty() {
                return most;
            }
            for l in batches {
                let outs = l
                    .steps
                    .iter()
                    .map(|step| match &step.kind {
                        StepKind::Window { .. } => encode(page_class, &step.kind),
                        StepKind::Autoregressive { sample, pages, .. } => {
                            most = most.max(pages.len());
                            if *sample {
                                StepOutput::Token(7)
                            } else {
                                StepOutput::Nothing
                            }
                        }
                        StepKind::Denoise { .. } => unreachable!(),
                    })
                    .collect();
                s.complete(l.id, outs, 0.001).unwrap();
            }
        }
    }

    #[test]
    fn a_session_the_world_feeds_is_let_in_only_with_its_memory() {
        let (mut s, page_class, call) = calls();
        call(&mut s, 1).unwrap();
        call(&mut s, 2).unwrap();
        // Neither has taken a page yet, and both are owed all of theirs: there is no third call's worth.
        assert_eq!(s.arena.free_chunks(), 8);
        assert_eq!(call(&mut s, 3), Err(NotOpened::Refused(Refusal::Memory)));
        assert_eq!(s.len(), 2);
        // What was promised is there: through a window's worth of frames and four more, neither call is
        // short of a page, and neither holds more than its bound.
        let most = (0..10)
            .map(|_| frame(&mut s, page_class, &[1, 2]))
            .max()
            .unwrap();
        assert_eq!(most, 4);
        assert!(s
            .drain_events(0)
            .iter()
            .all(|e| matches!(e, Event::Output { .. })));
        // Under way, they are owed less than at the door, and still there is no room for a third.
        assert_eq!(call(&mut s, 3), Err(NotOpened::Refused(Refusal::Memory)));
        // A session whose input is whole waits for its memory, as it always did: the door lets it in.
        let prompts = HashMap::from([(0, Payload::Tokens(vec![1, 2, 3]))]);
        let mut whole = Pipeline::default();
        whole.outputs = whole.add("lm", "lm", None, &["text"], 64);
        s.open(
            9,
            whole,
            prompts,
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
        s.abort(9, "aborted");
        // A call hangs up, and its place is another's.
        s.abort(1, "aborted");
        call(&mut s, 3).unwrap();
        frame(&mut s, page_class, &[2, 3]);
        assert_eq!(s.len(), 2);
    }

    #[test]
    fn a_session_the_world_feeds_is_not_let_in_when_a_round_would_no_longer_fit_the_beat() {
        let (mut s, _, call) = calls();
        call(&mut s, 1).unwrap();
        // A step of the encoder takes 10 ms and 10 a row; one of the model, 35 ms a row, each row a window.
        let learn = |s: &mut Scheduler| {
            for _ in 0..4 {
                for k in 1..=4u64 {
                    let frames = Resource {
                        rows: k,
                        tokens: k,
                        ..Default::default()
                    };
                    s.steppers[0].cost.update(frames, 0.010 + 0.010 * k as f64);
                    let positions = Resource {
                        rows: k,
                        tokens: k,
                        tokens_ctx: 6 * k,
                        state_bytes: 0,
                    };
                    s.steppers[1].cost.update(positions, 0.035 * k as f64);
                }
            }
        };
        let frames_a_second = |s: &mut Scheduler, rate| {
            let clock = Clock {
                start_ns: 1_000_000_000,
                rate,
                lead_ns: 10_000_000,
            };
            s.clock(1, 0, clock).unwrap();
        };
        // Ten frames a second, each ready 10 ms early: a beat of 90 ms.  But nothing is known yet of what
        // a step takes, and where nothing is foreseen nothing is refused.
        frames_a_second(&mut s, 10.0);
        call(&mut s, 2).unwrap();
        s.abort(2, "aborted");
        // Known: a round of two calls is 30 ms and 70, and does not fit.  The call that is open is not
        // touched; the one that came is told.
        learn(&mut s);
        assert_eq!(call(&mut s, 2), Err(NotOpened::Refused(Refusal::Late)));
        assert_eq!(s.len(), 1);
        // A session whose input is whole is no part of the beat: it waits its turn, as it always did.
        let mut whole = Pipeline::default();
        whole.outputs = whole.add("lm", "lm", None, &["text"], 64);
        s.open(
            9,
            whole,
            HashMap::from([(0, Payload::Tokens(vec![1, 2, 3]))]),
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
        s.abort(9, "aborted");
        // At five frames a second the beat is 190 ms, and there is time for two.
        frames_a_second(&mut s, 5.0);
        call(&mut s, 2).unwrap();
        s.abort(2, "aborted");
        // Before its first frame a call has no clock, and with no clock open there is no beat to miss.
        frames_a_second(&mut s, 10.0);
        s.abort(1, "aborted");
        call(&mut s, 2).unwrap();
        call(&mut s, 3).unwrap();
    }

    #[test]
    fn a_batch_of_positions_takes_what_the_program_that_runs_it_takes() {
        let (mut s, _, call) = calls();
        // The model runs single positions as programs of one row and of four.
        s.steppers[1].spec.position_rows = vec![1, 4];
        let positions = |rows: u64| Resource {
            rows,
            tokens: rows,
            tokens_ctx: 6 * rows,
            state_bytes: 0,
        };
        let model = &s.steppers[1];
        let rows = |asked: u64| model.as_run(positions(asked)).rows;
        assert_eq!((rows(1), rows(2), rows(4)), (1, 4, 4));
        // The rows made up read nothing: the context is the batch's own.
        assert_eq!(model.as_run(positions(2)).tokens_ctx, 12);
        // More rows than any program holds run as none, and a chunk of a prompt is not a position.
        assert_eq!(model.as_run(positions(5)), positions(5));
        let chunk = Resource {
            rows: 2,
            tokens: 6,
            ..Default::default()
        };
        assert_eq!(model.as_run(chunk), chunk);
        // The program of one takes 10 ms and the program of four 70, whatever the rows in it; a step of the
        // encoder, 20.
        for _ in 0..4 {
            for k in 1..=4u64 {
                let frames = Resource {
                    rows: k,
                    tokens: k,
                    ..Default::default()
                };
                s.steppers[0].cost.update(frames, 0.020);
                let ran_as = s.steppers[1].as_run(positions(k));
                let took = if k == 1 { 0.010 } else { 0.070 };
                s.steppers[1].cost.update(ran_as, took);
            }
        }
        // One call is talking, ten frames a second, each ready 10 ms early: a beat of 90 ms.  A second makes
        // two rows, which a line through one row and four puts at 30 ms; they run as the program of four, a
        // round is 90 ms, and the door says so.
        call(&mut s, 1).unwrap();
        let clock = Clock {
            start_ns: 1_000_000_000,
            rate: 10.0,
            lead_ns: 10_000_000,
        };
        s.clock(1, 0, clock).unwrap();
        assert_eq!(call(&mut s, 2), Err(NotOpened::Refused(Refusal::Late)));
        s.steppers[1].spec.position_rows.clear();
        call(&mut s, 2).unwrap();
    }

    /// `calls`, on a model that runs chunks of prompts apart, two rows at most, in programs of 2, 4 and 8
    /// tokens; and a session with `tokens` of prompt and no clock.
    #[allow(clippy::type_complexity)]
    fn programs() -> (
        Scheduler,
        ClassId,
        impl Fn(&mut Scheduler, u64) -> Result<(), NotOpened>,
        impl Fn(&mut Scheduler, u64, usize),
    ) {
        let (mut s, page_class, call) = calls();
        s.steppers[1].spec.chunks = Some(Chunks {
            rows: 2,
            tokens: vec![2, 4, 8],
        });
        s.steppers[1].took = vec![None; 3];
        let prompt = |s: &mut Scheduler, id: u64, tokens: usize| {
            let mut whole = Pipeline::default();
            whole.outputs = whole.add("lm", "lm", None, &["text"], 64);
            let sampling = SamplingParams {
                max_new: 0,
                ..Default::default()
            };
            s.open(
                id,
                whole,
                // A prompt of its own: one like another's would find the other's pages (the index).
                HashMap::from([(0, Payload::Tokens(vec![id as i32; tokens]))]),
                HashMap::from([(0, sampling)]),
                HashMap::new(),
                HashMap::new(),
                0,
                HashMap::new(),
            )
            .unwrap();
        };
        (s, page_class, call, prompt)
    }

    /// The batch of the model in `l`, as (session, tokens) a step.
    fn rows(l: &[Batch]) -> Vec<(u64, usize)> {
        let of = |step: &Step| match &step.kind {
            StepKind::Autoregressive { tokens, .. } => (step.session, tokens.len()),
            _ => unreachable!(),
        };
        let model = l.iter().find(|b| b.stepper == 1);
        model.map_or(Vec::new(), |b| b.steps.iter().map(of).collect())
    }

    #[test]
    fn a_stepper_that_runs_chunks_apart_gets_batches_of_one_kind_and_of_a_programs_rows() {
        let (mut s, page_class, call, prompt) = programs();
        // Call 1 is under way and has a frame for the model; three sessions have just come, prompts unread.
        call(&mut s, 1).unwrap();
        frame(&mut s, page_class, &[1]);
        s.append(1, 0, &[(Payload::Bytes(vec![0]), 1)]).unwrap();
        let l = s.schedule(0);
        s.complete(
            l[0].id,
            vec![encode(page_class, &l[0].steps[0].kind)],
            0.001,
        )
        .unwrap();
        for id in 2..=4 {
            prompt(&mut s, id, 3);
        }
        // The frame's step first, since it came first, and alone; then prompts, two rows at a time.
        let l = s.schedule(0);
        assert_eq!(rows(&l), [(1, 1)]);
        let positions = s.steppers[1].cost.samples();
        s.complete(l[0].id, vec![StepOutput::Token(7)], 0.001)
            .unwrap();
        assert_eq!(s.steppers[1].cost.samples(), positions + 1);
        let l = s.schedule(0);
        assert_eq!(rows(&l), [(2, 3), (3, 3)]);
        // What the prompts took is their program's, the one of eight tokens that holds six, and no part of
        // what a step of positions is known to take.
        s.complete(l[0].id, vec![StepOutput::Nothing; 2], 0.5)
            .unwrap();
        assert_eq!(s.steppers[1].cost.samples(), positions + 1);
        // (The call's own prompt was the program of two.)
        assert_eq!(s.took(1), [(2, Some(0.001)), (4, None), (8, Some(0.5))]);
        assert_eq!(rows(&s.schedule(0)), [(4, 3)]);
    }

    #[test]
    fn what_a_program_took_is_believed_at_once_when_longer_and_a_little_at_a_time_when_shorter() {
        let (mut s, _, _, prompt) = programs();
        let run = |s: &mut Scheduler, id: u64, seconds: f64| {
            prompt(s, id, 8);
            let l = s.schedule(0);
            assert_eq!(rows(&l), [(id, 8)]);
            s.complete(l[0].id, vec![StepOutput::Nothing], seconds)
                .unwrap();
            s.took(1)[2].1.unwrap()
        };
        assert_eq!(run(&mut s, 1, 0.030), 0.030);
        assert_eq!(run(&mut s, 2, 0.050), 0.050);
        // One slow run (a kernel compiled, a neighbour on the device) is not what it takes for good.
        assert!((run(&mut s, 3, 0.030) - 0.048).abs() < 1e-9);
        assert!((run(&mut s, 4, 0.030) - 0.0462).abs() < 1e-9);
    }

    #[test]
    fn a_chunk_gives_way_to_the_frame_a_call_is_about_to_give() {
        let (mut s, page_class, call, prompt) = programs();
        // Nothing is known of what a program takes: the smallest goes, which is how it is found out.
        assert_eq!((s.program(1, 0.050), s.program(1, 0.0)), (Some(2), None));
        // Call 1 is talking: ten frames a second, frame p due at 1 s and p tenths.  It has given one, and a
        // step of the model is promised in 10 ms: the next has to start that and the guard before 1.1 s.
        s.steppers[1].spec.period = Some(0.010);
        call(&mut s, 1).unwrap();
        let clock = Clock {
            start_ns: 1_000_000_000,
            rate: 10.0,
            lead_ns: 0,
        };
        s.clock(1, 0, clock).unwrap();
        frame(&mut s, page_class, &[1]);
        let (due, go) = s.ahead(1, 0).unwrap();
        assert_eq!(due, 1_100_000_000);
        assert!(go.abs_diff(due - 10_000_000 - HOLD_GUARD_NS) < 1_000_000);
        // `at(n)`: n milliseconds before the frame's step has to start.
        let at = |before: u64| go - before * 1_000_000;
        // A session comes with twenty tokens of prompt and no clock.  The call's own prompt ran as the
        // smallest program and took 1 ms.  With 50 ms left the largest goes, taken for four of the smallest
        // until it has run; it took 30.
        prompt(&mut s, 2, 20);
        assert_eq!(s.took(1), [(2, Some(0.001)), (4, None), (8, None)]);
        // Nor does a clock of its own change anything, one that is already running: a session whose prompt
        // is unread is late of its own making, and gives way all the same.
        let running = Clock {
            start_ns: 0,
            rate: 10.0,
            lead_ns: 0,
        };
        s.clock(2, 0, running).unwrap();
        let l = s.schedule(at(50));
        assert_eq!(rows(&l), [(2, 8)]);
        s.complete(l[0].id, vec![StepOutput::Nothing], 0.030)
            .unwrap();
        // With 20 ms, then, not that one, but the one of four tokens, taken for two of the smallest.
        let l = s.schedule(at(20));
        assert_eq!(rows(&l), [(2, 4)]);
        s.complete(l[0].id, vec![StepOutput::Nothing], 0.006)
            .unwrap();
        // With half a millisecond none will be over; nor once the frame's step should have started, while
        // the frame can still be on time.  The scheduler asks to be woken when it no longer can.
        assert_eq!(rows(&s.schedule(go - 500_000)), []);
        assert_eq!(rows(&s.schedule(go + 5_000_000)), []);
        assert_eq!(s.wake(), Some(due));
        // The frame comes, and its step goes: the prompt is not put before it, nor in its batch.
        s.append(1, 0, &[(Payload::Bytes(vec![0]), 1)]).unwrap();
        let l = s.schedule(go - 500_000);
        s.complete(
            l[0].id,
            vec![encode(page_class, &l[0].steps[0].kind)],
            0.001,
        )
        .unwrap();
        let l = s.schedule(go - 400_000);
        assert_eq!(rows(&l), [(1, 1)]);
        s.complete(l[0].id, vec![StepOutput::Token(7)], 0.010)
            .unwrap();
        // Had the frame not come by its deadline, nothing would be waited for, and the rest of the prompt
        // would go as far as the stepper takes: what is late whatever is done holds nothing up.
        assert_eq!(s.ahead(1, due + 100_000_000), None);
        assert_eq!(rows(&s.schedule(due + 100_000_000)), [(2, 8)]);
    }

    #[test]
    fn a_call_finds_the_prompt_of_a_call_like_it_computed() {
        let (mut s, page_class, _) = calls();
        // A call with a prompt of six positions, three pages of KV, conditioned on a voice.
        let call = |s: &mut Scheduler, id: u64, voice: &[u8]| {
            let mut p = Pipeline::default();
            let mic = p.input("mic");
            let heard = p.add("encoder", "encoder", Some(mic), &["pages"], 64)[0];
            p.outputs = p.add("lm", "lm", Some(heard), &["text"], 64);
            let sampling = SamplingParams {
                max_new: 1 << 30,
                eos: vec![0],
                ..Default::default()
            };
            s.open(
                id,
                p,
                HashMap::from([(1, Payload::Tokens(vec![7; 6]))]),
                HashMap::from([(1, sampling)]),
                HashMap::new(),
                HashMap::from([(1, Payload::Bytes(voice.to_vec()))]),
                0,
                HashMap::new(),
            )
            .unwrap();
        };
        // The step of its prompt: (how many tokens, from where, on which pages).
        let prompt = |s: &mut Scheduler| {
            let l = s.schedule(0);
            let read = match &l[0].steps[0].kind {
                StepKind::Autoregressive {
                    tokens,
                    start,
                    pages,
                    ..
                } => (tokens.len(), *start, pages.clone()),
                _ => unreachable!(),
            };
            s.complete(l[0].id, vec![StepOutput::Nothing], 0.001)
                .unwrap();
            read
        };
        // The first call of a voice reads its prompt whole, and hangs up.
        call(&mut s, 1, b"alto");
        let (tokens, start, pages) = prompt(&mut s);
        assert_eq!((tokens, start, pages.len()), (6, 0, 3));
        s.abort(1, "aborted");
        // The next call of that voice finds the prompt's pages and reads its last position only (as a
        // prompt that is found whole always does); they are the first call's pages, which outlived it.
        call(&mut s, 2, b"alto");
        assert_eq!(prompt(&mut s), (1, 5, pages.clone()));
        s.abort(2, "aborted");
        // A call of another voice has the same positions and none of the pages.
        call(&mut s, 3, b"bass");
        let (tokens, start, other) = prompt(&mut s);
        assert_eq!((tokens, start), (6, 0));
        assert!(other.iter().all(|p| !pages.contains(p)));
        let _ = page_class;
    }

    #[test]
    fn a_window_of_kv_is_bounded_by_the_window_and_a_prompt_longer_than_it() {
        let spec = |sliding_window, max_num_batched_tokens| Manifest {
            name: "lm".into(),
            advance: Advance::Autoregressive,
            kv_class: Some(0),
            tokens_per_page: 16,
            state_bytes_per_token: 0,
            state_pages: None,
            max_num_batched_tokens,
            max_batch_size: 8,
            period: None,
            budget: None,
            emit: None,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            sliding_window,
            chunks: None,
            position_rows: Vec::new(),
        };
        let any = 1 << 30; // a call that may go on as long as it likes
        assert_eq!(
            kv_bound(&spec(0, 4096), 300, any),
            None,
            "it keeps everything"
        );
        assert_eq!(kv_bound(&spec(2048, 4096), 300, any), Some(129));
        assert_eq!(kv_bound(&spec(2048, 4096), 2048, any), Some(129));
        // A call that may say only 375 frames, half a minute, never fills its window: 675 positions.
        assert_eq!(kv_bound(&spec(2048, 4096), 300, 375), Some(43 + 1));
        assert_eq!(kv_bound(&spec(2048, 4096), 300, 5000), Some(129));
        // And that is as far back as a step of it ever reads, which is what the door reckons its round with.
        assert_eq!(kept(&spec(2048, 4096), 300, 375), Some(675));
        assert_eq!(kept(&spec(2048, 4096), 300, any), Some(2048));
        assert_eq!(kept(&spec(0, 4096), 300, 375), None);
        // Longer than the window, a prompt runs a chunk at a time with the window before it.
        assert_eq!(
            kv_bound(&spec(2048, 4096), 3000, any),
            Some(2048 / 16 + 3000_usize.div_ceil(16) + 1)
        );
        assert_eq!(
            kv_bound(&spec(2048, 512), 3000, any),
            Some(2048 / 16 + 512 / 16 + 1)
        );
    }

    #[test]
    fn a_reader_of_one_token_a_position_takes_its_first_element_as_a_position_after_a_whole_prompt()
    {
        let (mut s, page_class) = encoder_sched(1);
        let kv = s.arena.class("kv", 512 * 1024);
        s.register(Manifest {
            name: "lm".into(),
            advance: Advance::Autoregressive,
            kv_class: Some(kv),
            tokens_per_page: 4,
            state_bytes_per_token: 0,
            state_pages: None,
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            period: None,
            budget: None,
            emit: None,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            sliding_window: 0,
            chunks: None,
            position_rows: Vec::new(),
        });
        let mut p = Pipeline::default();
        let mic = p.input("mic");
        let heard = p.add("encoder", "encoder", Some(mic), &["pages"], 64)[0];
        p.outputs = p.add("lm", "lm", Some(heard), &["text"], 64);
        let mut prompts = HashMap::new();
        prompts.insert(1, Payload::Tokens(vec![5, 6])); // whole: no page in it
        let mut sampling = HashMap::new();
        sampling.insert(
            1,
            SamplingParams {
                max_new: 100,
                eos: vec![0],
                ..Default::default()
            },
        );
        s.open(
            1,
            p,
            prompts,
            sampling,
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
        // The prompt runs and samples nothing; the first element is a position of its own, sampled at.
        let l = lm_launch(&mut s, page_class).unwrap();
        let StepKind::Autoregressive { tokens, sample, .. } = &l.steps[0].kind else {
            panic!()
        };
        assert_eq!((tokens.as_slice(), *sample), (&[5, 6][..], false));
        s.complete(l.id, vec![StepOutput::Nothing], 0.001).unwrap();
        assert!(lm_launch(&mut s, page_class).is_none());
        s.append(1, mic, &[(Payload::Bytes(vec![1]), 1)]).unwrap();
        let l = lm_launch(&mut s, page_class).unwrap();
        let StepKind::Autoregressive {
            tokens,
            embeds,
            sample,
            context,
            ..
        } = &l.steps[0].kind
        else {
            panic!()
        };
        assert_eq!(
            (tokens.as_slice(), embeds.len(), *sample, context.as_slice()),
            (&[-1][..], 1, true, &[5, 6][..])
        );
        s.complete(l.id, vec![StepOutput::Token(7)], 0.001).unwrap();
        // From then on the page rides with the token, one a step, as a talker's does.
        s.append(1, mic, &[(Payload::Bytes(vec![2]), 1)]).unwrap();
        let l = lm_launch(&mut s, page_class).unwrap();
        let StepKind::Autoregressive {
            tokens,
            embeds,
            sample,
            context,
            ..
        } = &l.steps[0].kind
        else {
            panic!()
        };
        assert_eq!(
            (tokens.as_slice(), embeds.len(), *sample, context.len()),
            (&[7][..], 1, true, 0)
        );
        s.complete(l.id, vec![StepOutput::Token(8)], 0.001).unwrap();
        assert!(
            lm_launch(&mut s, page_class).is_none(),
            "the next position has not come"
        );
    }

    #[test]
    fn a_prompt_that_no_step_could_push_on_a_second_output_is_refused() {
        let (mut s, page_class, p) = setup(6);
        let _ = page_class;
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(vec![1, 2, 3, 4, 5]));
        prompts.insert(1, Payload::Tokens(vec![-1; 6]));
        let err = s.open(
            1,
            p,
            prompts,
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        );
        assert_eq!(
            err,
            Err("node upstream has a prompt of 5 tokens, and a step of it would push 7 positions on upstream.pages, whose buffer is 6".into())
        );
    }

    #[test]
    fn a_reader_that_stopped_ends_when_its_input_closes() {
        let (mut s, page_class, kv, mic) = talking_sched(1, &[-1]); // the first element is the prompt
        s.append(1, mic, &[(Payload::Bytes(vec![1]), 1)]).unwrap();
        let before = s.arena.available(kv);
        let l = lm_launch(&mut s, page_class).unwrap();
        s.complete(l.id, vec![StepOutput::Token(0)], 0.001).unwrap();
        assert!(
            lm_launch(&mut s, page_class).is_none(),
            "stopped: it waits for more"
        );
        assert!(!s.is_empty());
        // Nothing more comes: with nothing to read and nothing to say, it ends, and its KV goes back.
        s.close(1, mic).unwrap();
        assert!(
            lm_launch(&mut s, page_class).is_none(),
            "the encoder flushes, and the lm settles"
        );
        let events = s.drain_events(0);
        assert_eq!(
            events.last(),
            Some(&Event::Finished { session: 1 }),
            "{events:?}"
        );
        assert!(s.is_empty());
        assert_eq!(
            s.arena.available(kv),
            before - 4,
            "one chunk stays a slab of the encoder's pages"
        );
    }

    #[test]
    fn deadlines_inherit_through_pages_by_position() {
        let (mut s, _feed, p) = setup(16);
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(vec![1, 2, 3, 4, 5]));
        prompts.insert(1, Payload::Tokens(vec![-1; 6]));
        let mut clocks = HashMap::new();
        clocks.insert(
            2,
            Clock {
                start_ns: 0,
                rate: 1.0,
                lead_ns: 0,
            },
        );
        s.open(
            1,
            p,
            prompts,
            HashMap::new(),
            clocks,
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
        let session = &s.sessions[&1];
        let period = (s.period(1) * 1e9) as u64;
        // Position 8 of what the downstream reads is its output 3 (6 prompt positions yield output 0).
        assert_eq!(
            s.deadline(session, 0, 8),
            Some(3_000_000_000u64.saturating_sub(period))
        );
        assert_eq!(s.deadline(session, 0, 2), Some(0u64.saturating_sub(period)));
    }

    #[test]
    fn a_second_outputs_window_holds_its_writer_back() {
        let (mut s, page_class, p) = setup(6);
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(vec![1, 2, 3]));
        prompts.insert(1, Payload::Tokens(vec![-1; 4]));
        let mut sampling = HashMap::new();
        sampling.insert(
            0,
            SamplingParams {
                max_new: 20,
                eos: vec![],
                ..Default::default()
            },
        );
        s.open(
            1,
            p,
            prompts,
            sampling,
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
        // Run only the upstream: 3 prompt positions + 3 decode feeds fill the window of 6.
        let mut upstream_launches = 0;
        for _ in 0..10 {
            let batches = s.schedule(0);
            let Some(l) = batches.into_iter().find(|l| l.stepper == 0) else {
                break;
            };
            upstream_launches += 1;
            let outs = l
                .steps
                .iter()
                .map(|r| {
                    let StepKind::Autoregressive {
                        tokens,
                        sample,
                        emit,
                        ..
                    } = &r.kind
                    else {
                        panic!()
                    };
                    let pages = emit[..tokens.len()].to_vec();
                    let extra = (
                        Payload::Pages {
                            class: page_class,
                            pages,
                        },
                        tokens.len() as u64,
                    );
                    if *sample {
                        StepOutput::TokenAnd(7, vec![extra])
                    } else {
                        StepOutput::Elements(vec![extra])
                    }
                })
                .collect();
            s.complete(l.id, outs, 0.001).unwrap();
        }
        // The prefill pushes 3 of the window's 6; one decode fits its three (page, bos, eos);
        // the next must wait for room for three more.
        assert_eq!(
            upstream_launches, 2,
            "prefill plus one decode fill the window"
        );
    }
}

#[cfg(test)]
mod denoise_reads_tests {
    use super::*;
    use crate::page::Arena;

    const MB: usize = 1 << 20;

    /// encoder (autoregressive, writes text and a page per position) -> denoiser (3 steps, reads the pages).
    fn setup() -> (Scheduler, ClassId, ClassId, Pipeline) {
        let mut arena = Arena::new(16 * MB, 2 * MB);
        let kv = arena.class("kv", 512 * 1024);
        let hidden = arena.class("hidden", 64 * 1024);
        let latent = arena.class("latent", MB);
        let mut s = Scheduler::new(arena);
        s.register(Manifest {
            name: "encoder".into(),
            advance: Advance::Autoregressive,
            kv_class: Some(kv),
            tokens_per_page: 4,
            state_bytes_per_token: 0,
            state_pages: None,
            max_num_batched_tokens: 4,
            max_batch_size: 8,
            period: None,
            budget: None,
            emit: Some(hidden),
            emit_extra: 0,
            decode_steps: 1,
            per_element: 1,
            sliding_window: 0,
            chunks: None,
            position_rows: Vec::new(),
        });
        s.register(Manifest {
            name: "denoiser".into(),
            advance: Advance::Denoise {
                num_inference_steps: 3,
            },
            kv_class: None,
            tokens_per_page: 0,
            state_bytes_per_token: 0,
            state_pages: Some((latent, 1)),
            max_num_batched_tokens: 8,
            max_batch_size: 8,
            period: None,
            budget: None,
            emit: None,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            sliding_window: 0,
            chunks: None,
            position_rows: Vec::new(),
        });
        let mut p = Pipeline::default();
        let encoder = p.add("encoder", "encoder", None, &["text", "hidden"], 1 << 20);
        p.outputs = p.add(
            "denoiser",
            "denoiser",
            Some(encoder[1]),
            &["latents"],
            1 << 20,
        );
        (s, hidden, latent, p)
    }

    fn open(s: &mut Scheduler, p: Pipeline, prompt: &[i32], max_new: u32) {
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(prompt.to_vec()));
        let mut sampling = HashMap::new();
        sampling.insert(
            0,
            SamplingParams {
                max_new,
                ..Default::default()
            },
        );
        let mut conds = HashMap::new();
        conds.insert(1, Payload::Tokens(vec![42]));
        s.open(
            1,
            p,
            prompts,
            sampling,
            HashMap::new(),
            conds,
            0,
            HashMap::new(),
        )
        .unwrap();
    }

    /// The denoiser's output on its last step: a byte.
    fn a_byte(_: &StepKind) -> StepOutput {
        StepOutput::Elements(vec![(Payload::Bytes(vec![1]), 1)])
    }

    /// The encoder fills a page per position (sampling 7 when asked); the denoiser gives `last` on its last
    /// step.  Returns the batches as (stepper, steps) and the events.
    fn run(
        s: &mut Scheduler,
        hidden: ClassId,
        last: impl Fn(&StepKind) -> StepOutput,
    ) -> (Vec<(StepperId, Vec<StepKind>)>, Vec<Event>) {
        let (mut batches, mut events) = (Vec::new(), Vec::new());
        for _ in 0..20 {
            let ls = s.schedule(0);
            if ls.is_empty() {
                break;
            }
            for l in ls {
                let outs = l
                    .steps
                    .iter()
                    .map(|r| match &r.kind {
                        StepKind::Autoregressive {
                            tokens,
                            sample,
                            emit,
                            ..
                        } => {
                            let extra = (
                                Payload::Pages {
                                    class: hidden,
                                    pages: emit[..tokens.len()].to_vec(),
                                },
                                tokens.len() as u64,
                            );
                            if *sample {
                                StepOutput::TokenAnd(7, vec![extra])
                            } else {
                                StepOutput::Elements(vec![extra])
                            }
                        }
                        StepKind::Denoise {
                            denoise_step: step,
                            num_inference_steps: steps,
                            ..
                        } if step + 1 == *steps => last(&r.kind),
                        StepKind::Denoise { .. } => StepOutput::Nothing,
                        StepKind::Window { .. } => unreachable!(),
                    })
                    .collect();
                batches.push((l.stepper, l.steps.iter().map(|r| r.kind.clone()).collect()));
                s.complete(l.id, outs, 0.001).unwrap();
            }
            events.extend(s.drain_events(0));
        }
        (batches, events)
    }

    /// The pages of every element of a denoising step's input, in order.
    fn input_pages(kind: &StepKind) -> Vec<PageId> {
        let StepKind::Denoise { elements, .. } = kind else {
            panic!("not a denoising step")
        };
        elements
            .iter()
            .flat_map(|e| match &e.payload {
                Payload::Pages { pages, .. } => pages.clone(),
                _ => panic!("not pages"),
            })
            .collect()
    }

    #[test]
    fn a_denoiser_behind_its_encoder_is_not_waited_for() {
        // Two videos wanted in 100 s, on a denoiser with a period.  The first's encoder is done and its
        // denoiser ready; the second's denoiser waits on its encoder.  The scheduler feeds that one itself,
        // so the first's step goes now rather than wait until 100 s for the second to ride along.
        let (mut s, hidden, _, p) = setup();
        s.steppers[1].spec.period = Some(0.01);
        let latents = p.nodes[1].outputs[0];
        let video = |s: &mut Scheduler, id: SessionId| {
            let mut prompts = HashMap::new();
            prompts.insert(0, Payload::Tokens(vec![1, 2, 3, 4]));
            let mut sampling = HashMap::new();
            sampling.insert(
                0,
                SamplingParams {
                    max_new: 1,
                    ..Default::default()
                },
            );
            let mut conds = HashMap::new();
            conds.insert(1, Payload::Tokens(vec![42]));
            let mut clocks = HashMap::new();
            clocks.insert(
                latents,
                Clock {
                    start_ns: 100_000_000_000,
                    rate: 1.0,
                    lead_ns: 0,
                },
            );
            s.open(
                id,
                p.clone(),
                prompts,
                sampling,
                clocks,
                conds,
                0,
                HashMap::new(),
            )
            .unwrap();
        };
        video(&mut s, 1);
        let l = s.schedule(0).remove(0);
        assert_eq!(l.stepper, 0, "the first video's encoder");
        let StepKind::Autoregressive { tokens, emit, .. } = &l.steps[0].kind else {
            unreachable!()
        };
        let pages = (
            Payload::Pages {
                class: hidden,
                pages: emit[..tokens.len()].to_vec(),
            },
            tokens.len() as u64,
        );
        s.complete(l.id, vec![StepOutput::TokenAnd(7, vec![pages])], 0.001)
            .unwrap();
        video(&mut s, 2);
        let batches = s.schedule(0);
        let steppers: Vec<StepperId> = batches.iter().map(|l| l.stepper).collect();
        assert_eq!(
            steppers,
            vec![0, 1],
            "the second's encoder, and the first's denoiser, now"
        );
        assert_eq!(batches[1].steps[0].session, 1);
        assert_eq!(s.wake(), None);
    }

    #[test]
    fn a_denoiser_waits_for_its_stream_to_close_then_sees_all_of_it_every_step() {
        let (mut s, hidden, latent, p) = setup();
        open(&mut s, p, &[1, 2, 3, 4, 5, 6], 1);
        let (batches, events) = run(&mut s, hidden, a_byte);
        let steppers: Vec<StepperId> = batches.iter().map(|l| l.0).collect();
        // Two prefill chunks of four and two (the second samples, and the answer is over), then three steps.
        assert_eq!(steppers, vec![0, 0, 1, 1, 1]);
        let first = input_pages(&batches[2].1[0]);
        assert_eq!(first.len(), 6);
        for (_, steps) in &batches[3..] {
            assert_eq!(input_pages(&steps[0]), first);
        }
        assert_eq!(
            events.last(),
            Some(&Event::Finished { session: 1 }),
            "{events:?}"
        );
        // What it read goes back once it is done, and so do its latents.
        assert!(first.iter().all(|&p| s.arena.refcount(hidden, p) == 0));
        let StepKind::Denoise { pages, .. } = &batches[2].1[0] else {
            unreachable!()
        };
        assert!(pages.iter().all(|&p| s.arena.refcount(latent, p) == 0));
    }

    #[test]
    fn a_denoiser_reads_several_streams_whole_one_after_another() {
        let (mut s, hidden, _, mut p) = setup();
        // The denoiser reads the encoder's hidden states, then what the client gives: say, a keyframe's bytes.
        let given = p.input("keyframes");
        p.nodes[1].inputs.push(given);
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(vec![1, 2, 3, 4, 5, 6]));
        let mut conds = HashMap::new();
        conds.insert(1, Payload::Tokens(vec![42]));
        let mut inputs = HashMap::new();
        inputs.insert(given, vec![(Payload::Bytes(vec![9, 9]), 1)]);
        let sampling = HashMap::from([(
            0,
            SamplingParams {
                max_new: 1,
                ..Default::default()
            },
        )]);
        s.open(1, p, prompts, sampling, HashMap::new(), conds, 0, inputs)
            .unwrap();
        let (batches, events) = run(&mut s, hidden, a_byte);
        assert_eq!(
            batches.iter().map(|l| l.0).collect::<Vec<_>>(),
            vec![0, 0, 1, 1, 1]
        );
        for (_, steps) in &batches[2..] {
            let StepKind::Denoise { elements, .. } = &steps[0] else {
                unreachable!()
            };
            // Every hidden state (an element a prefill chunk, a page a position), then the bytes.
            let (bytes, hidden) = elements.split_last().unwrap();
            let pages: usize = hidden
                .iter()
                .map(|e| match &e.payload {
                    Payload::Pages { pages, .. } => pages.len(),
                    _ => panic!("the hidden states come first"),
                })
                .sum();
            assert_eq!(pages, 6);
            assert_eq!(bytes.payload, Payload::Bytes(vec![9, 9]));
        }
        assert_eq!(
            events.last(),
            Some(&Event::Finished { session: 1 }),
            "{events:?}"
        );
    }

    #[test]
    fn only_a_denoiser_reads_more_than_one_stream() {
        let (mut s, _, _, mut p) = setup();
        let given = p.input("more");
        p.nodes[0].inputs = vec![given, p.find("denoiser.latents").unwrap()];
        p.nodes[1].inputs.clear();
        let err = s
            .open(
                1,
                p,
                HashMap::new(),
                HashMap::new(),
                HashMap::new(),
                HashMap::new(),
                0,
                HashMap::new(),
            )
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("only a denoising node reads more than one"),
            "{err}"
        );
    }

    #[test]
    fn a_node_asked_for_no_tokens_stops_after_its_prompt() {
        let (mut s, hidden, _, p) = setup();
        open(&mut s, p, &[1, 2, 3, 4, 5, 6], 0);
        let (batches, events) = run(&mut s, hidden, a_byte);
        // Its prompt in two chunks, neither of which samples, and it is done: the denoiser has all six positions.
        let encoder: Vec<(usize, bool)> = batches
            .iter()
            .filter(|l| l.0 == 0)
            .map(|l| match &l.1[0] {
                StepKind::Autoregressive { tokens, sample, .. } => (tokens.len(), *sample),
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(encoder, vec![(4, false), (2, false)]);
        assert_eq!(batches.len(), 2 + 3);
        assert_eq!(input_pages(&batches[2].1[0]).len(), 6);
        assert_eq!(
            events.last(),
            Some(&Event::Finished { session: 1 }),
            "{events:?}"
        );
    }

    #[test]
    fn a_denoiser_hands_its_state_to_its_output() {
        let (mut s, hidden, latent, p) = setup();
        open(&mut s, p, &[1, 2, 3, 4, 5, 6], 0);
        let own = |kind: &StepKind| {
            let StepKind::Denoise { pages, .. } = kind else {
                unreachable!()
            };
            StepOutput::Elements(vec![(
                Payload::Pages {
                    class: latent,
                    pages: pages.clone(),
                },
                1,
            )])
        };
        let (batches, events) = run(&mut s, hidden, own);
        let StepKind::Denoise { pages, .. } = &batches.last().unwrap().1[0] else {
            unreachable!()
        };
        // The client gets the very page that was denoised, and once it has read it the page goes back.
        let Event::Output { element, .. } = &events[0] else {
            panic!("{events:?}")
        };
        assert_eq!(
            element.payload,
            Payload::Pages {
                class: latent,
                pages: pages.clone()
            }
        );
        assert_eq!(events[1], Event::Finished { session: 1 });
        assert!(pages.iter().all(|&p| s.arena.refcount(latent, p) == 0));
    }

    #[test]
    fn a_denoiser_hands_on_only_its_own_state_and_only_at_the_end() {
        for early in [false, true] {
            let (mut s, hidden, latent, p) = setup();
            open(&mut s, p, &[1, 2, 3, 4, 5, 6], 0);
            let other = s.arena.alloc(latent, 1).unwrap();
            let mut events = Vec::new();
            for _ in 0..20 {
                let ls = s.schedule(0);
                if ls.is_empty() {
                    break;
                }
                for l in ls {
                    let outs = l
                        .steps
                        .iter()
                        .map(|r| match &r.kind {
                            StepKind::Autoregressive { tokens, emit, .. } => {
                                StepOutput::Elements(vec![(
                                    Payload::Pages {
                                        class: hidden,
                                        pages: emit[..tokens.len()].to_vec(),
                                    },
                                    tokens.len() as u64,
                                )])
                            }
                            StepKind::Denoise {
                                denoise_step: step,
                                pages,
                                ..
                            } if early && *step == 0 => StepOutput::Elements(vec![(
                                Payload::Pages {
                                    class: latent,
                                    pages: pages.clone(),
                                },
                                1,
                            )]),
                            StepKind::Denoise {
                                denoise_step: step,
                                num_inference_steps: steps,
                                ..
                            } if step + 1 == *steps => StepOutput::Elements(vec![(
                                Payload::Pages {
                                    class: latent,
                                    pages: other.clone(),
                                },
                                1,
                            )]),
                            _ => StepOutput::Nothing,
                        })
                        .collect();
                    s.complete(l.id, outs, 0.001).unwrap();
                }
                events.extend(s.drain_events(0));
            }
            let why = if early {
                "a denoiser hands its state on only at its last step"
            } else {
                "a denoiser can hand on only its own state"
            };
            assert_eq!(
                events,
                vec![Event::Failed {
                    session: 1,
                    reason: why.into()
                }]
            );
            // The page it did not own is untouched; its own went back with the session.
            assert_eq!(s.arena.refcount(latent, other[0]), 1);
        }
    }
}
