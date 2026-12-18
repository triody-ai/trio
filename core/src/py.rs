//! Python bindings.  One object, `Scheduler`, owns the arena, the streams
//! and the sessions; Python drives it with `schedule` and `complete`.
//!
//! Values cross the boundary as plain Python data: batches and steps are
//! small frozen objects, payloads are tuples:
//!   ("tokens", [int]) | ("pages", class, [int]) | ("bytes", bytes)

use std::collections::HashMap;

use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};

use crate::cost::Resource;
use crate::count::Histogram;
use crate::page::Arena;
use crate::pipeline::{Node, Pipeline, Stream};
use crate::sched::{
    Advance, Chunks, Event, Manifest, NotOpened, Refusal, SamplingParams, Scheduler, StepKind,
    StepOutput,
};
use crate::stream::{Clock, Element, Payload};

/// A round the door foresaw (`PyScheduler::late`): the beat, and by stepper the rows, tokens and positions of
/// context of a beat's batch of steps, the batches of a position after it, predicted seconds and jitter.
type Foresight = (f64, Vec<(usize, u64, u64, u64, u64, f64, f64)>);

/// Knobs, from any object that says what `trio_engine.recipe.Knobs` says, by the same names; each is read here by
/// its name and nowhere else.  `release` is "hold", "greedy", "fifo" or "window" (with `window_ms`); `guard_ms`
/// None is the measured guard; `sessions` None is as many as memory and time allow.
fn knobs_of(knobs: &Bound<'_, PyAny>) -> Result<crate::sched::Knobs, String> {
    use crate::sched::{Knobs, Release};
    macro_rules! says {
        ($($field:ident: $kind:ty),* $(,)?) => {
            $(let $field: $kind = knobs
                .getattr(stringify!($field))
                .and_then(|v| v.extract())
                .map_err(|e| format!("knob {}: {e}", stringify!($field)))?;)*
        };
    }
    says!(
        release: String,
        window_ms: Option<f64>,
        guard_ms: Option<f64>,
        sessions: Option<usize>,
        samples: usize,
        least: usize,
        quantile: f64,
        forget: f64,
        clamp: f64,
        settle: f64,
        scale: f64,
        admit_late: bool,
    );
    let ns = |ms: f64| (ms * 1e6).round() as u64;
    let release = match (release.as_str(), window_ms) {
        ("hold", None) => Release::Hold,
        ("greedy", None) => Release::Greedy,
        ("fifo", None) => Release::Fifo,
        ("window", Some(ms)) if ms >= 0.0 => Release::Window(ns(ms)),
        _ => return Err("release is hold, greedy, fifo, or window with window_ms >= 0".into()),
    };
    if guard_ms.is_some_and(|ms| ms < 0.0) {
        return Err("knob guard_ms is at least 0, or None for the measured guard".into());
    }
    let knobs = Knobs {
        release,
        guard_ns: guard_ms.map(ns),
        sessions,
        samples,
        least,
        quantile,
        forget,
        clamp,
        settle,
        scale,
        admit_late,
    };
    knobs.check()?;
    Ok(knobs)
}

pyo3::create_exception!(
    _core,
    Refused,
    pyo3::exceptions::PyException,
    "A session the door did not let in.  Its one argument is why, in a word: the scheduler's `Refusal`."
);

fn payload_to_py(py: Python<'_>, p: &Payload) -> PyResult<Py<PyAny>> {
    let t = match p {
        Payload::Tokens(v) => PyTuple::new(
            py,
            [
                ("tokens").into_pyobject(py)?.into_any(),
                v.clone().into_pyobject(py)?.into_any(),
            ],
        )?,
        Payload::Pages { class, pages } => PyTuple::new(
            py,
            [
                "pages".into_pyobject(py)?.into_any(),
                class.into_pyobject(py)?.into_any(),
                pages.clone().into_pyobject(py)?.into_any(),
            ],
        )?,
        Payload::Bytes(b) => PyTuple::new(
            py,
            [
                "bytes".into_pyobject(py)?.into_any(),
                PyBytes::new(py, b).into_any(),
            ],
        )?,
    };
    Ok(t.into_any().unbind())
}

fn payload_from_py(obj: &Bound<'_, PyAny>) -> PyResult<Payload> {
    let t = obj.cast::<PyTuple>()?;
    let tag: String = t.get_item(0)?.extract()?;
    match tag.as_str() {
        "tokens" => Ok(Payload::Tokens(t.get_item(1)?.extract()?)),
        "pages" => Ok(Payload::Pages {
            class: t.get_item(1)?.extract()?,
            pages: t.get_item(2)?.extract()?,
        }),
        "bytes" => Ok(Payload::Bytes(
            t.get_item(1)?.cast::<PyBytes>()?.as_bytes().to_vec(),
        )),
        other => Err(PyValueError::new_err(format!(
            "unknown payload tag {other}"
        ))),
    }
}

fn elements_from_py(obj: &Bound<'_, PyAny>) -> PyResult<Vec<(Payload, u64)>> {
    let mut elems = Vec::new();
    for e in obj.try_iter()? {
        let e = e?;
        let e = e.cast::<PyTuple>()?;
        elems.push((payload_from_py(&e.get_item(0)?)?, e.get_item(1)?.extract()?));
    }
    Ok(elems)
}

/// A clock as it comes: (start_ns, rate, lead_ns).  One whose start is None has not started: its stream keeps
/// the world's pace, and is dated when the world starts giving (`Scheduler::pace`).
enum Dated {
    Clock(Clock),
    Paced { rate: f64, lead_ns: u64 },
}

fn clock_from_py(obj: &Bound<'_, PyAny>) -> PyResult<Option<Dated>> {
    if obj.is_none() {
        return Ok(None);
    }
    let (start_ns, rate, lead_ns): (Option<u64>, f64, u64) = obj.extract()?;
    Ok(Some(match start_ns {
        Some(start_ns) => Dated::Clock(Clock {
            start_ns,
            rate,
            lead_ns,
        }),
        None => Dated::Paced { rate, lead_ns },
    }))
}

fn sampling_from_py(d: &Bound<'_, PyDict>) -> PyResult<SamplingParams> {
    let mut s = SamplingParams::default();
    if let Some(v) = d.get_item("temperature")? {
        s.temperature = v.extract()?;
    }
    if let Some(v) = d.get_item("top_p")? {
        s.top_p = v.extract()?;
    }
    if let Some(v) = d.get_item("top_k")? {
        s.top_k = v.extract()?;
    }
    if let Some(v) = d.get_item("max_new")? {
        s.max_new = v.extract()?;
    }
    if let Some(v) = d.get_item("eos")? {
        s.eos = v.extract()?;
    }
    if let Some(v) = d.get_item("seed")? {
        s.seed = v.extract()?;
    }
    if let Some(v) = d.get_item("repetition_penalty")? {
        s.repetition_penalty = v.extract()?;
    }
    Ok(s)
}

fn sampling_to_py(py: Python<'_>, s: &SamplingParams) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("temperature", s.temperature)?;
    d.set_item("top_p", s.top_p)?;
    d.set_item("top_k", s.top_k)?;
    d.set_item("max_new", s.max_new)?;
    d.set_item("eos", s.eos.clone())?;
    d.set_item("seed", s.seed)?;
    d.set_item("repetition_penalty", s.repetition_penalty)?;
    Ok(d.into_any().unbind())
}

fn item<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    d.get_item(key)?
        .ok_or_else(|| PyKeyError::new_err(key.to_string()))
}

/// A pipeline as Python writes it: nodes and streams, a node's inputs and outputs and the pipeline's outputs
/// named by their streams.
fn pipeline_from_py(d: &Bound<'_, PyDict>) -> PyResult<Pipeline> {
    let mut pipeline = Pipeline::default();
    for s in item(d, "streams")?.try_iter()? {
        let s = s?;
        let s = s.cast::<PyDict>()?;
        pipeline.streams.push(Stream {
            name: item(s, "name")?.extract()?,
            buffer: s.get_item("buffer")?.map_or(Ok(1 << 20), |v| v.extract())?,
        });
    }
    let find = |name: String| {
        pipeline
            .find(&name)
            .ok_or_else(|| PyKeyError::new_err(format!("no stream {name}")))
    };
    let mut nodes = Vec::new();
    for n in item(d, "nodes")?.try_iter()? {
        let n = n?;
        let n = n.cast::<PyDict>()?;
        let inputs: Vec<String> = n
            .get_item("inputs")?
            .map_or(Ok(Vec::new()), |v| v.extract())?;
        let outputs: Vec<String> = item(n, "outputs")?.extract()?;
        nodes.push(Node {
            name: item(n, "name")?.extract()?,
            stepper: item(n, "stepper")?.extract()?,
            inputs: inputs.into_iter().map(find).collect::<PyResult<_>>()?,
            outputs: outputs.into_iter().map(find).collect::<PyResult<_>>()?,
        });
    }
    let outputs: Vec<String> = d
        .get_item("outputs")?
        .map_or(Ok(Vec::new()), |v| v.extract())?;
    pipeline.outputs = outputs.into_iter().map(find).collect::<PyResult<_>>()?;
    pipeline.nodes = nodes;
    pipeline.validate().map_err(PyValueError::new_err)?;
    Ok(pipeline)
}

/// `d`, keyed by name, keyed by index instead: `index` finds a name's.
fn by_index<T>(
    d: Option<&Bound<'_, PyDict>>,
    index: impl Fn(&str) -> Option<usize>,
    what: &str,
    value: impl Fn(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<HashMap<usize, T>> {
    let mut out = HashMap::new();
    for (k, v) in d.into_iter().flat_map(|d| d.iter()) {
        let name: String = k.extract()?;
        let i = index(&name).ok_or_else(|| PyKeyError::new_err(format!("no {what} {name}")))?;
        out.insert(i, value(&v)?);
    }
    Ok(out)
}

/// One step of a batch.  Only the fields of its `kind` are set.
#[pyclass(frozen, get_all, module = "trio_engine._core")]
pub(crate) struct Step {
    pub session: u64,
    pub node: usize,
    /// How its node advances: "autoregressive" | "window" | "denoise"
    pub kind: String,
    pub tokens: Vec<i32>,
    pub start: u64,
    /// The page table from `base` on: position `p` is in `pages[(p - base) / tokens_per_page]`.
    pub pages: Vec<u32>,
    pub base: u64,
    pub state: Vec<u32>,
    pub restore: Vec<u32>,
    /// A node that reads pages: one per position of this step.
    pub embeds: Vec<u32>,
    pub sample: bool,
    pub sampling: Option<Py<PyAny>>,
    pub generated: u32,
    pub warmup: u64,
    /// Pages for what this step emits on its node's second output (nodes with one).
    pub emit: Vec<u32>,
    /// Every token before `start`, for the repetition penalty or the positions of a prompt that reads pages.
    pub context: Vec<i32>,
    /// A window's elements, or the whole stream a denoising node reads: (pos, len, payload).
    pub elements: Vec<(u64, u64, Py<PyAny>)>,
    /// A window's element of the stream beside it, taken whole when it comes: (pos, len, payload).  Of a node
    /// that reads a stream, what it reads this step if that came beside its writer's window, with no clock
    /// dating it: (the position of the first of it, its pages, None).
    pub beside: Vec<(u64, u64, Py<PyAny>)>,
    pub from_pos: u64,
    pub to_pos: u64,
    pub fresh: u64,
    /// The stretch of the node's input ends with what this step reads: a window's last step of it, and of
    /// an autoregressive node that reads a stream, a step with nothing more to come of what it reads.
    pub last: bool,
    /// An autoregressive node with a second output: whoever reads it closed it since the node's last step.
    pub cut: bool,
    /// Tokens a decode step may sample in this batch, one after another.
    pub decode_steps: u32,
    /// The positions the node has forgotten, (from, len), or (0, 0): their keys are in its pages, and no query
    /// of the step sees them; a query sees the keys before `from` as from `len` positions sooner
    /// (`Manifest.sliding_elements`).
    pub forgot: (u64, u64),
    pub denoise_step: u32,
    pub num_inference_steps: u32,
    pub cond: Option<Py<PyAny>>,
}

#[pyclass(frozen, get_all, module = "trio_engine._core")]
pub(crate) struct Batch {
    pub id: u64,
    pub stepper: usize,
    pub steps: Vec<Py<Step>>,
    pub tokens: u64,
    pub due_ns: u64,
}

fn elements_to_py(py: Python<'_>, elements: &[Element]) -> PyResult<Vec<(u64, u64, Py<PyAny>)>> {
    elements
        .iter()
        .map(|e| Ok((e.pos, e.len, payload_to_py(py, &e.payload)?)))
        .collect()
}

fn step_to_py(py: Python<'_>, r: &crate::sched::Step) -> PyResult<Py<Step>> {
    let mut step = Step {
        session: r.session,
        node: r.node,
        kind: String::new(),
        tokens: Vec::new(),
        start: 0,
        pages: Vec::new(),
        base: 0,
        state: Vec::new(),
        restore: Vec::new(),
        embeds: Vec::new(),
        sample: false,
        sampling: None,
        generated: 0,
        warmup: 0,
        emit: Vec::new(),
        context: Vec::new(),
        elements: Vec::new(),
        beside: Vec::new(),
        from_pos: 0,
        to_pos: 0,
        fresh: 0,
        last: false,
        cut: false,
        decode_steps: 0,
        forgot: (0, 0),
        denoise_step: 0,
        num_inference_steps: 0,
        cond: None,
    };
    match &r.kind {
        StepKind::Autoregressive {
            tokens,
            start,
            pages,
            base,
            state,
            restore,
            embeds,
            sample,
            sampling,
            generated,
            warmup,
            emit,
            decode_steps,
            forgot,
            beside,
            context,
            last,
            cut,
            cond,
        } => {
            step.forgot = *forgot;
            if *beside {
                let first = tokens.iter().position(|&t| t < 0).unwrap_or(0) as u64;
                step.beside = vec![(start + first, embeds.len() as u64, py.None())];
            }
            step.last = *last;
            step.cut = *cut;
            step.decode_steps = *decode_steps;
            step.generated = *generated;
            step.warmup = *warmup;
            step.emit = emit.clone();
            step.kind = "autoregressive".into();
            step.tokens = tokens.clone();
            step.start = *start;
            step.pages = pages.clone();
            step.base = *base;
            step.state = state.clone();
            step.restore = restore.clone();
            step.embeds = embeds.clone();
            step.cond = cond.as_ref().map(|c| payload_to_py(py, c)).transpose()?;
            step.sample = *sample;
            step.sampling = Some(sampling_to_py(py, sampling)?);
            step.context = context.clone();
        }
        StepKind::Window {
            elements,
            from,
            to,
            fresh,
            last,
            emit,
            beside,
            cond,
            state,
        } => {
            step.kind = "window".into();
            step.state = state.clone();
            step.fresh = *fresh;
            step.emit = emit.clone();
            step.cond = cond.as_ref().map(|c| payload_to_py(py, c)).transpose()?;
            step.elements = elements_to_py(py, elements)?;
            step.beside = elements_to_py(py, beside)?;
            step.from_pos = *from;
            step.to_pos = *to;
            step.last = *last;
        }
        StepKind::Denoise {
            denoise_step,
            num_inference_steps,
            pages,
            elements,
            cond,
        } => {
            step.kind = "denoise".into();
            step.denoise_step = *denoise_step;
            step.num_inference_steps = *num_inference_steps;
            step.pages = pages.clone();
            step.elements = elements_to_py(py, elements)?;
            step.cond = cond.as_ref().map(|c| payload_to_py(py, c)).transpose()?;
        }
    }
    Py::new(py, step)
}

#[pyclass(module = "trio_engine._core")]
pub(crate) struct PyScheduler {
    inner: Scheduler,
    /// The events' types (trio_engine.events): tuples whose places have names.
    output: Py<PyAny>,
    paused: Py<PyAny>,
    cut: Py<PyAny>,
    finished: Py<PyAny>,
    failed: Py<PyAny>,
}

impl PyScheduler {
    /// Stream `name` of session `id`'s pipeline.
    fn stream(&self, id: u64, name: &str) -> PyResult<usize> {
        self.inner
            .pipeline(id)
            .ok_or_else(|| PyValueError::new_err("unknown session"))?
            .find(name)
            .ok_or_else(|| PyKeyError::new_err(format!("no stream {name}")))
    }
}

#[pymethods]
impl PyScheduler {
    #[new]
    fn new(py: Python<'_>, arena_bytes: usize, chunk_bytes: usize) -> PyResult<PyScheduler> {
        let events = py.import("trio_engine.events")?;
        Ok(PyScheduler {
            inner: Scheduler::new(Arena::new(arena_bytes, chunk_bytes)),
            output: events.getattr("Output")?.unbind(),
            paused: events.getattr("Paused")?.unbind(),
            cut: events.getattr("Cut")?.unbind(),
            finished: events.getattr("Finished")?.unbind(),
            failed: events.getattr("Failed")?.unbind(),
        })
    }

    /// Add a pool of memory (another device).  Returns its id.
    fn pool(&mut self, bytes: usize) -> usize {
        self.inner.arena.pool(bytes)
    }

    /// First chunk of a pool.
    fn base(&self, pool: usize) -> u32 {
        self.inner.arena.base(pool)
    }

    #[pyo3(signature = (name, page_bytes, pool=0))]
    fn page_class(&mut self, name: &str, page_bytes: usize, pool: usize) -> usize {
        self.inner.arena.class_in(name, page_bytes, pool)
    }

    #[pyo3(signature = (chunks, pool=0))]
    fn reserve(&mut self, chunks: u32, pool: usize) -> PyResult<u32> {
        self.inner
            .arena
            .reserve_in(chunks, pool)
            .map_err(|_| PyValueError::new_err("out of memory"))
    }

    fn release(&mut self, start: u32) {
        self.inner.arena.release(start)
    }

    fn available(&self, class: usize) -> usize {
        self.inner.arena.available(class)
    }

    fn free_chunks(&self) -> usize {
        self.inner.arena.free_chunks()
    }

    fn alloc(&mut self, class: usize, n: usize) -> PyResult<Vec<u32>> {
        self.inner
            .arena
            .alloc_or_evict(class, n)
            .map_err(|_| PyValueError::new_err("out of memory"))
    }

    fn free(&mut self, class: usize, pages: Vec<u32>) {
        self.inner.arena.free_all(class, &pages)
    }

    /// Register a stepper by its manifest: any object that says what `trio_engine.stepper.Manifest` says, by the
    /// same names.  What a manifest says in bytes the engine has made page classes of (`kv_class`,
    /// `state_class`, `emit_class`), and `worker` is what runs it.  A field is read here by its name and
    /// nowhere else on the way from the stepper: a new one is a field of the manifest, a field of the
    /// scheduler's `Manifest`, and a name in the list below.  `knobs`: how this deployment runs the stepper,
    /// any object that says what `trio_engine.recipe.Knobs` says (`knobs_of`).
    #[pyo3(signature = (manifest, knobs, kv_class=None, state_class=None, emit_class=None, worker=0))]
    fn register(
        &mut self,
        manifest: &Bound<'_, PyAny>,
        knobs: &Bound<'_, PyAny>,
        kv_class: Option<usize>,
        state_class: Option<usize>,
        emit_class: Option<usize>,
        worker: u32,
    ) -> PyResult<usize> {
        macro_rules! says {
            ($($field:ident: $kind:ty),* $(,)?) => {
                $(let $field: $kind = manifest.getattr(stringify!($field))?.extract()?;)*
            };
        }
        says!(
            name: String,
            autoregressive: bool,
            stride: u64,
            lookback: u64,
            first: u64,
            num_inference_steps: u32,
            max_num_batched_tokens: u32,
            max_batch_size: u32,
            tokens_per_page: u32,
            state_bytes_per_token: u64,
            state_pages: Option<(u64, u32)>,
            period: Option<f64>,
            budget: Option<f64>,
            emit_extra: u32,
            emit_beside: u32,
            decode_steps: u32,
            per_element: u32,
            sliding_window: u64,
            keep_prompt: bool,
            reads_newest: bool,
            sliding_elements: u64,
            element_context: u64,
            chunk_rows: u32,
            chunk_tokens: Vec<u32>,
            position_rows: Vec<u32>,
            slots: u32,
        );
        let (mut chunk_tokens, mut position_rows) = (chunk_tokens, position_rows);
        chunk_tokens.sort_unstable();
        chunk_tokens.dedup();
        position_rows.sort_unstable();
        position_rows.dedup();
        let chunks = (chunk_rows > 0 && !chunk_tokens.is_empty()).then_some(Chunks {
            rows: chunk_rows,
            tokens: chunk_tokens,
        });
        let advance = match (autoregressive, stride, num_inference_steps) {
            (true, 0, 0) => Advance::Autoregressive,
            (false, 1.., 0) => Advance::Window {
                stride,
                lookback,
                first,
            },
            (false, 0, 1..) => Advance::Denoise {
                num_inference_steps,
            },
            _ => {
                return Err(PyValueError::new_err(format!(
                    "stepper {name} must advance one way: autoregressive, a stride or steps"
                )))
            }
        };
        if !matches!(advance, Advance::Window { .. }) && (lookback > 0 || first > 0) {
            return Err(PyValueError::new_err(format!(
                "stepper {name} has a lookback or a first step but no stride"
            )));
        }
        if sliding_elements > 0
            && (!autoregressive || sliding_window > 0 || keep_prompt || element_context == 0)
        {
            return Err(PyValueError::new_err(format!(
                "stepper {name} keeps a window of elements: it is autoregressive, keeps no window of \
                 positions besides, and says the most positions an element is (element_context)"
            )));
        }
        advance
            .check()
            .map_err(|e| PyValueError::new_err(format!("stepper {name}: {e}")))?;
        let state_pages = state_class.zip(state_pages.map(|(_, pages)| pages));
        let knobs =
            knobs_of(knobs).map_err(|e| PyValueError::new_err(format!("stepper {name}: {e}")))?;
        Ok(self.inner.register(
            Manifest {
                name,
                advance,
                kv_class,
                tokens_per_page,
                state_bytes_per_token,
                state_pages,
                restores_prefix: manifest
                    .getattr("restores_prefix")
                    .and_then(|v| v.extract())
                    .unwrap_or(false),
                max_num_batched_tokens,
                max_batch_size,
                period,
                budget,
                emit: emit_class,
                emit_extra,
                decode_steps,
                per_element,
                sliding_window,
                chunks,
                position_rows,
                worker,
                emit_beside,
                keep_prompt,
                reads_newest,
                sliding_elements,
                element_context,
                slots,
            },
            knobs,
        ))
    }

    fn stepper(&self, name: &str) -> Option<usize> {
        self.inner.stepper(name)
    }

    /// Seconds each of a stepper's programs of chunks was last seen to take, by its tokens: [(tokens, seconds
    /// or None)].  Empty for a stepper that has none.
    fn took(&self, stepper: usize) -> Vec<(u32, Option<f64>)> {
        self.inner.took(stepper)
    }

    /// That a batch of `rows` rows, `tokens` tokens and `tokens_ctx` positions of context read took
    /// `seconds`, outside any batch the scheduler sent: a stepper's programs timed once it is bound.
    fn observe(&mut self, stepper: usize, rows: u64, tokens: u64, tokens_ctx: u64, seconds: f64) {
        let r = Resource {
            rows,
            tokens,
            tokens_ctx,
            state_bytes: 0,
        };
        self.inner.observe(stepper, r, seconds)
    }

    /// What the door foresaw of the last session it refused for time: (the beat in seconds, and of each stepper
    /// the session runs through [(stepper, rows, tokens, tokens_ctx, then, predicted seconds, jitter seconds)]:
    /// the batch of a beat's steps, and how many of a position after it, `Beat`); None if it has refused none
    /// for time.
    fn late(&self) -> Option<Foresight> {
        self.inner.late().map(|f| {
            let steppers = f.steppers.iter();
            let steppers = steppers.map(|b| {
                (
                    b.stepper,
                    b.once.rows,
                    b.once.tokens,
                    b.once.tokens_ctx,
                    b.then,
                    b.seconds,
                    b.jitter,
                )
            });
            (f.beat_ns as f64 / 1e9, steppers.collect())
        })
    }

    /// The round the door foresees now for open session `id`, as `late` says one: None where the session is
    /// not open, keeps no beat, or a stepper has no prediction yet.
    fn foreseen(&self, id: u64) -> Option<Foresight> {
        self.inner.foreseen(id).map(|f| {
            let steppers = f.steppers.iter();
            let steppers = steppers.map(|b| {
                (
                    b.stepper,
                    b.once.rows,
                    b.once.tokens,
                    b.once.tokens_ctx,
                    b.then,
                    b.seconds,
                    b.jitter,
                )
            });
            (f.beat_ns as f64 / 1e9, steppers.collect())
        })
    }

    #[pyo3(signature = (stepper, tokens, tokens_ctx, state_bytes, rows=1))]
    fn predict(
        &self,
        stepper: usize,
        tokens: u64,
        tokens_ctx: u64,
        state_bytes: u64,
        rows: u64,
    ) -> Option<f64> {
        let asked = Resource {
            rows,
            tokens,
            tokens_ctx,
            state_bytes,
        };
        self.inner.predict(stepper, asked)
    }

    /// `prompts`, `sampling` and `conds` are keyed by node, `clocks` and `inputs` by stream: by name.
    #[pyo3(signature = (id, pipeline, prompts, sampling=None, clocks=None, conds=None, now_ns=0, inputs=None))]
    #[allow(clippy::too_many_arguments)]
    fn open(
        &mut self,
        id: u64,
        pipeline: &Bound<'_, PyDict>,
        prompts: &Bound<'_, PyDict>,
        sampling: Option<&Bound<'_, PyDict>>,
        clocks: Option<&Bound<'_, PyDict>>,
        conds: Option<&Bound<'_, PyDict>>,
        now_ns: u64,
        inputs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let pipeline = pipeline_from_py(pipeline)?;
        let node = |name: &str| pipeline.nodes.iter().position(|n| n.name == name);
        let stream = |name: &str| pipeline.find(name);
        let prompts = by_index(Some(prompts), node, "node", payload_from_py)?;
        let sampling = by_index(sampling, node, "node", |v| {
            sampling_from_py(v.cast::<PyDict>()?)
        })?;
        let conds = by_index(conds, node, "node", payload_from_py)?;
        let mut paced = Vec::new();
        let clocks = by_index(clocks, stream, "stream", clock_from_py)?
            .into_iter()
            .filter_map(|(s, c)| match c? {
                Dated::Clock(clock) => Some((s, clock)),
                Dated::Paced { rate, lead_ns } => {
                    paced.push((s, rate, lead_ns));
                    None
                }
            })
            .collect();
        if !paced.is_empty() && paced.iter().all(|&(s, ..)| pipeline.writer(s).is_some()) {
            return Err(PyValueError::new_err(
                "a clock with no start starts when the client first gives its stream: none of these is one the client gives",
            ));
        }
        // What the client gives on a stream: its elements, (payload, positions).
        let inputs = by_index(inputs, stream, "stream", elements_from_py)?;
        self.inner
            .open(
                id, pipeline, prompts, sampling, clocks, conds, now_ns, inputs,
            )
            .map_err(|e| match e {
                NotOpened::Invalid(why) => PyValueError::new_err(why),
                NotOpened::Refused(why) => Refused::new_err(why.as_str()),
            })?;
        for (s, rate, lead_ns) in paced {
            if let Err(why) = self.inner.pace(id, s, rate, lead_ns) {
                self.inner.abort(id, "invalid");
                return Err(PyValueError::new_err(why));
            }
        }
        Ok(())
    }

    /// Run stepper `stepper` by `knobs` (as `register` takes them) from the next tick on.
    fn set_knobs(&mut self, stepper: usize, knobs: &Bound<'_, PyAny>) -> PyResult<()> {
        if stepper >= self.inner.steppers().count() {
            return Err(PyKeyError::new_err(stepper));
        }
        let knobs = knobs_of(knobs).map_err(PyValueError::new_err)?;
        self.inner
            .set_knobs(stepper, knobs)
            .map_err(PyValueError::new_err)
    }

    /// The knobs stepper `stepper` is run by, by the names `trio_engine.recipe.Knobs` has.
    fn knobs<'py>(&self, py: Python<'py>, stepper: usize) -> PyResult<Bound<'py, PyDict>> {
        use crate::sched::Release;
        if stepper >= self.inner.steppers().count() {
            return Err(PyKeyError::new_err(stepper));
        }
        let k = self.inner.knobs(stepper);
        let d = PyDict::new(py);
        let (release, window) = match k.release {
            Release::Hold => ("hold", None),
            Release::Greedy => ("greedy", None),
            Release::Fifo => ("fifo", None),
            Release::Window(ns) => ("window", Some(ns as f64 / 1e6)),
        };
        d.set_item("release", release)?;
        d.set_item("window_ms", window)?;
        d.set_item("guard_ms", k.guard_ns.map(|ns| ns as f64 / 1e6))?;
        d.set_item("sessions", k.sessions)?;
        d.set_item("samples", k.samples)?;
        d.set_item("least", k.least)?;
        d.set_item("quantile", k.quantile)?;
        d.set_item("forget", k.forget)?;
        d.set_item("clamp", k.clamp)?;
        d.set_item("settle", k.settle)?;
        d.set_item("scale", k.scale)?;
        d.set_item("admit_late", k.admit_late)?;
        Ok(d)
    }

    /// Shut the door, for good: every `open` from here on is refused, and what is open runs to its end.
    fn shut(&mut self) {
        self.inner.shut()
    }

    /// Sessions the door would still let in by their number, where that is bounded: 0 once it has shut.
    fn room(&self) -> Option<usize> {
        self.inner.room()
    }

    fn cache_prefix(&mut self, id: u64, positions: usize) -> usize {
        self.inner.cache_prefix(id, positions)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (id, stream, tokens, elements, limit, prefill_only, condition=None))]
    fn inject(
        &mut self,
        id: u64,
        stream: &str,
        tokens: Vec<i32>,
        elements: &Bound<'_, PyAny>,
        limit: usize,
        prefill_only: bool,
        condition: Option<Vec<i32>>,
    ) -> PyResult<u32> {
        let s = self.stream(id, stream)?;
        self.inner
            .inject_conditioned(
                id,
                s,
                tokens,
                &elements_from_py(elements)?,
                limit,
                prefill_only,
                condition.unwrap_or_default(),
            )
            .map_err(PyValueError::new_err)
    }

    /// More of a stream the client gives: its elements, [(payload, positions), ...], given at `now_ns`.  On a
    /// stream that keeps the world's pace that may set the session's clock, or move it: then (start_ns, the
    /// beats that went without the session), and None otherwise.
    #[pyo3(signature = (id, stream, elements, now_ns=0))]
    fn append(
        &mut self,
        id: u64,
        stream: &str,
        elements: &Bound<'_, PyAny>,
        now_ns: u64,
    ) -> PyResult<Option<(u64, u64)>> {
        let s = self.stream(id, stream)?;
        let elements = elements_from_py(elements)?;
        self.inner
            .append(id, s, &elements, now_ns)
            .map(|paced| paced.map(|p| (p.start_ns, p.slipped)))
            .map_err(PyValueError::new_err)
    }

    /// Nothing more comes on a stream the client gives.
    fn close(&mut self, id: u64, stream: &str) -> PyResult<()> {
        let s = self.stream(id, stream)?;
        self.inner.close(id, s).map_err(PyValueError::new_err)
    }

    /// The world gives nothing before `until_ns` (`Scheduler::quiet`).
    fn quiet(&mut self, until_ns: u64) {
        self.inner.quiet(until_ns)
    }

    /// Of each session, whether it has read its prompts (false for one that is not open).
    fn prompted(&self, ids: Vec<u64>) -> Vec<bool> {
        ids.into_iter().map(|id| self.inner.prompted(id)).collect()
    }

    /// End a session where it stands.  `how`: the word it is counted over by.
    #[pyo3(signature = (id, how="aborted"))]
    fn abort(&mut self, id: u64, how: &str) {
        self.inner.abort(id, how)
    }

    /// Date a stream of a session that is open: `clock` is (start_ns, rate, lead_ns), as `open` takes them.
    fn clock(&mut self, id: u64, stream: &str, clock: &Bound<'_, PyAny>) -> PyResult<()> {
        let s = self.stream(id, stream)?;
        let dated =
            clock_from_py(clock)?.ok_or_else(|| PyValueError::new_err("a clock, not None"))?;
        match dated {
            Dated::Clock(clock) => self.inner.clock(id, s, clock),
            Dated::Paced { rate, lead_ns } => self.inner.pace(id, s, rate, lead_ns),
        }
        .map_err(PyValueError::new_err)
    }

    fn truncate(&mut self, id: u64, stream: &str, pos: u64) -> PyResult<()> {
        let s = self.stream(id, stream)?;
        self.inner
            .truncate(id, s, pos)
            .map_err(PyValueError::new_err)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn schedule(&mut self, py: Python<'_>, now_ns: u64) -> PyResult<Vec<Py<Batch>>> {
        self.inner
            .schedule(now_ns)
            .iter()
            .map(|l| {
                let steps = l
                    .steps
                    .iter()
                    .map(|r| step_to_py(py, r))
                    .collect::<PyResult<_>>()?;
                Py::new(
                    py,
                    Batch {
                        id: l.id,
                        stepper: l.stepper,
                        steps,
                        tokens: l.resource.tokens,
                        due_ns: l.due_ns,
                    },
                )
            })
            .collect()
    }

    /// `outputs[i]` is an int (sampled token), None, a list of
    /// (payload, len) for produced elements, (int, list) for a token
    /// with elements for the node's second output, or a list of ints for a
    /// position that carries several (its first is the node's token).  A third place, (int, list, True),
    /// says the elements are the last of their stretch: the second output closes behind them.  None from a
    /// node that reads a stream and was asked for a token is its stop: it has nothing more to say of what it
    /// read.
    fn complete(&mut self, batch: u64, outputs: &Bound<'_, PyAny>, elapsed_s: f64) -> PyResult<()> {
        let mut outs = Vec::new();
        for o in outputs.try_iter()? {
            let o = o?;
            let out = if o.is_none() {
                StepOutput::nothing()
            } else if let Ok(t) = o.extract::<i32>() {
                StepOutput::token(t)
            } else if let Some(codes) = o.extract::<Vec<i32>>().ok().filter(|c| !c.is_empty()) {
                // An empty list is no elements, not an empty position.
                StepOutput::position(codes)
            } else if let Ok((t, extras)) = o.extract::<(i32, Bound<'_, PyAny>)>() {
                StepOutput::token_and(t, elements_from_py(&extras)?)
            } else if let Ok((t, extras, last)) = o.extract::<(i32, Bound<'_, PyAny>, bool)>() {
                StepOutput {
                    last,
                    ..StepOutput::token_and(t, elements_from_py(&extras)?)
                }
            } else if let Ok((ts, extras)) = o.extract::<(Vec<i32>, Bound<'_, PyAny>)>() {
                // Several steps' tokens, in a tuple: a bare list of ints is one position.
                StepOutput::tokens(ts, elements_from_py(&extras)?)
            } else {
                StepOutput::elements(elements_from_py(&o)?)
            };
            outs.push(out);
        }
        self.inner
            .complete(batch, outs, elapsed_s)
            .map_err(PyValueError::new_err)
    }

    /// Batch `batch` started to run at `started_ns` (monotonic ns, the clock `schedule` is given): what it
    /// waited since it was made is part of what a held batch leaves itself.
    fn started(&mut self, batch: u64, started_ns: u64) {
        self.inner.started(batch, started_ns)
    }

    /// When the batch the last `schedule` held back is due to go (monotonic ns), if it held one.
    fn wake_ns(&self) -> Option<u64> {
        self.inner.wake()
    }

    fn fail_batch(&mut self, batch: u64, reason: &str) -> PyResult<()> {
        self.inner
            .fail_batch(batch, reason)
            .map_err(PyValueError::new_err)
    }

    /// Events since the last call:
    ///   ("output", session, stream, pos, len, payload)
    ///   ("paused", session, stream)
    ///   ("cut", session, stream, pos)
    ///   ("finished", session)
    ///   ("failed", session, reason)
    /// They are handed over at `now_ns`: an output that comes after its stream's clock says is counted late.
    #[pyo3(signature = (now_ns=0))]
    fn events(&mut self, py: Python<'_>, now_ns: u64) -> PyResult<Vec<Py<PyAny>>> {
        self.inner
            .drain_events(now_ns)
            .iter()
            .map(|e| {
                let t = match e {
                    Event::Output {
                        session,
                        stream,
                        element,
                    } => self.output.bind(py).call1((
                        "output",
                        *session,
                        stream.as_str(),
                        element.pos,
                        element.len,
                        payload_to_py(py, &element.payload)?,
                    ))?,
                    Event::Paused { session, stream } => {
                        self.paused
                            .bind(py)
                            .call1(("paused", *session, stream.as_str()))?
                    }
                    Event::Cut {
                        session,
                        stream,
                        pos,
                    } => self
                        .cut
                        .bind(py)
                        .call1(("cut", *session, stream.as_str(), *pos))?,
                    Event::Finished { session } => {
                        self.finished.bind(py).call1(("finished", *session))?
                    }
                    Event::Failed { session, reason } => {
                        self.failed
                            .bind(py)
                            .call1(("failed", *session, reason.as_str()))?
                    }
                };
                Ok(t.unbind())
            })
            .collect()
    }

    /// Count from here: what came before (a server warming itself) is not what it served.
    fn recount(&mut self) {
        self.inner.recount()
    }

    /// What the scheduler holds now and what it has seen since it began (count.rs), read in one call, as plain
    /// data: the sessions open and the room the door has left; sessions opened, refused by reason, closed by
    /// how; by stream the client reads, elements handed over, those late, and histograms of how late and of
    /// how long a session's first took; by stepper, histograms of its batches' seconds and rows; and each
    /// pool's bytes with those nothing holds.  A histogram is {"bounds", "counts", "sum"}, a count a bound and
    /// one more for what is over them all.
    fn counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let c = &self.inner.counts;
        let d = PyDict::new(py);
        d.set_item("sessions", self.inner.len())?;
        d.set_item("room", self.inner.room())?;
        d.set_item("opened", c.opened)?;
        let refused = PyDict::new(py);
        for why in Refusal::ALL {
            let n = c.refused.get(why.as_str()).copied().unwrap_or(0);
            refused.set_item(why.as_str(), n)?;
        }
        d.set_item("refused", refused)?;
        d.set_item("closed", c.closed.clone())?;
        d.set_item("preemptions", c.preemptions)?;
        let streams = PyDict::new(py);
        for (name, s) in &c.streams {
            let stream = PyDict::new(py);
            stream.set_item("positions", s.positions)?;
            stream.set_item("late", s.late)?;
            stream.set_item("lateness", histogram_to_py(py, &s.lateness)?)?;
            stream.set_item("first", histogram_to_py(py, &s.first)?)?;
            streams.set_item(name, stream)?;
        }
        d.set_item("streams", streams)?;
        let steppers = PyDict::new(py);
        for (name, s) in self.inner.steppers().zip(&c.steppers) {
            let stepper = PyDict::new(py);
            stepper.set_item("seconds", histogram_to_py(py, &s.seconds)?)?;
            stepper.set_item("rows", histogram_to_py(py, &s.rows)?)?;
            steppers.set_item(name, stepper)?;
        }
        d.set_item("steppers", steppers)?;
        let chunk = self.inner.arena.chunk_bytes();
        let pools: Vec<(usize, usize)> = self
            .inner
            .arena
            .pools()
            .map(|(chunks, free)| (chunks * chunk, free * chunk))
            .collect();
        d.set_item("pools", pools)?;
        Ok(d)
    }
}

fn histogram_to_py<'py>(py: Python<'py>, h: &Histogram) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("bounds", h.bounds.to_vec())?;
    d.set_item("counts", h.counts.clone())?;
    d.set_item("sum", h.sum)?;
    Ok(d)
}

/// Refuse, with why, knobs the scheduler would refuse to run a stepper by (`knobs_of`).
#[pyfunction]
fn check_knobs(knobs: &Bound<'_, PyAny>) -> PyResult<()> {
    knobs_of(knobs).map(|_| ()).map_err(PyValueError::new_err)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(check_knobs, m)?)?;
    m.add_class::<PyScheduler>()?;
    m.add_class::<Batch>()?;
    m.add_class::<Step>()?;
    m.add("Refused", m.py().get_type::<Refused>())?;
    Ok(())
}
