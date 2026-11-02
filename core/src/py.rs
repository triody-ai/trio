//! Python bindings.  One object, `Scheduler`, owns the arena, the streams
//! and the requests; Python drives it with `tick` and `complete`.
//!
//! Values cross the boundary as plain Python data: launches and rows are
//! small frozen objects, payloads are tuples:
//!   ("tokens", [int]) | ("pages", class, [int]) | ("bytes", bytes)

use std::collections::HashMap;

use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};

use crate::cost::Resource;
use crate::page::Arena;
use crate::plan::{Edge, Kind, Node, Plan};
use crate::sched::{Event, RowKind, RowOutput, SamplingParams, Scheduler, StepperSpec};
use crate::stream::{Clock, Element, Payload};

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
    let t = obj.downcast::<PyTuple>()?;
    let tag: String = t.get_item(0)?.extract()?;
    match tag.as_str() {
        "tokens" => Ok(Payload::Tokens(t.get_item(1)?.extract()?)),
        "pages" => Ok(Payload::Pages {
            class: t.get_item(1)?.extract()?,
            pages: t.get_item(2)?.extract()?,
        }),
        "bytes" => Ok(Payload::Bytes(
            t.get_item(1)?.downcast::<PyBytes>()?.as_bytes().to_vec(),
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
        let e = e.downcast::<PyTuple>()?;
        elems.push((payload_from_py(&e.get_item(0)?)?, e.get_item(1)?.extract()?));
    }
    Ok(elems)
}

fn clock_from_py(obj: &Bound<'_, PyAny>) -> PyResult<Option<Clock>> {
    if obj.is_none() {
        return Ok(None);
    }
    let (start_ns, rate, lead_ns): (u64, f64, u64) = obj.extract()?;
    Ok(Some(Clock {
        start_ns,
        rate,
        lead_ns,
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

fn plan_from_py(d: &Bound<'_, PyDict>) -> PyResult<Plan> {
    let mut plan = Plan::default();
    for n in d
        .get_item("nodes")?
        .ok_or_else(|| PyKeyError::new_err("nodes"))?
        .try_iter()?
    {
        let n = n?;
        let n = n.downcast::<PyDict>()?;
        let kind = n
            .get_item("kind")?
            .ok_or_else(|| PyKeyError::new_err("kind"))?;
        let kind = kind.downcast::<PyTuple>()?;
        let tag: String = kind.get_item(0)?.extract()?;
        let kind = match tag.as_str() {
            "ar" => Kind::Ar,
            "fed" => Kind::Fed,
            "source" => Kind::Source,
            "map" => Kind::Map {
                stride: kind.get_item(1)?.extract()?,
                lookback: kind.get_item(2)?.extract()?,
                first: match kind.len() {
                    4 => kind.get_item(3)?.extract()?,
                    _ => 0,
                },
            },
            "diffusion" => Kind::Diffusion {
                steps: kind.get_item(1)?.extract()?,
            },
            other => return Err(PyValueError::new_err(format!("unknown node kind {other}"))),
        };
        plan.nodes.push(Node {
            name: n
                .get_item("name")?
                .ok_or_else(|| PyKeyError::new_err("name"))?
                .extract()?,
            stepper: n
                .get_item("stepper")?
                .ok_or_else(|| PyKeyError::new_err("stepper"))?
                .extract()?,
            kind,
            device: n.get_item("device")?.map_or(Ok(0), |v| v.extract())?,
            ports: n.get_item("ports")?.map_or(Ok(1), |v| v.extract())?,
        });
    }
    if let Some(edges) = d.get_item("edges")? {
        for e in edges.try_iter()? {
            let e = e?;
            let e = e.downcast::<PyDict>()?;
            plan.edges.push(Edge {
                from: e
                    .get_item("from")?
                    .ok_or_else(|| PyKeyError::new_err("from"))?
                    .extract()?,
                from_port: e.get_item("from_port")?.map_or(Ok(0), |v| v.extract())?,
                to: e
                    .get_item("to")?
                    .ok_or_else(|| PyKeyError::new_err("to"))?
                    .extract()?,
                window: e.get_item("window")?.map_or(Ok(1 << 20), |v| v.extract())?,
            });
        }
    }
    if let Some(outs) = d.get_item("outputs")? {
        plan.outputs = outs.extract()?;
    }
    plan.validate().map_err(PyValueError::new_err)?;
    Ok(plan)
}

/// One row of a launch.  Only the fields of its `kind` are set.
#[pyclass(frozen, get_all, module = "omni._core")]
pub struct Row {
    pub request: u64,
    pub node: usize,
    /// "ar" | "map" | "diffusion"
    pub kind: String,
    // ar
    pub tokens: Vec<i32>,
    pub start: u64,
    pub pages: Vec<u32>,
    pub state: Vec<u32>,
    /// Fed nodes: one embedding page per position of this step.
    pub embeds: Vec<u32>,
    pub sample: bool,
    pub sampling: Option<Py<PyAny>>,
    pub generated: u32,
    pub warmup: u64,
    /// Pages for what this step emits on port 1 (nodes with one).
    pub emit: Vec<u32>,
    /// Every token before `start`, for the repetition penalty or a fed prompt's positions.
    pub context: Vec<i32>,
    // map: elements are (pos, len, payload)
    pub elements: Vec<(u64, u64, Py<PyAny>)>,
    pub from_pos: u64,
    pub to_pos: u64,
    pub fresh: u64,
    pub last: bool,
    // diffusion
    pub step: u32,
    pub steps: u32,
    pub cond: Option<Py<PyAny>>,
}

#[pyclass(frozen, get_all, module = "omni._core")]
pub struct Launch {
    pub id: u64,
    pub stepper: usize,
    pub rows: Vec<Py<Row>>,
    pub tokens: u64,
}

fn row_to_py(py: Python<'_>, r: &crate::sched::Row) -> PyResult<Py<Row>> {
    let mut row = Row {
        request: r.request,
        node: r.node,
        kind: String::new(),
        tokens: Vec::new(),
        start: 0,
        pages: Vec::new(),
        state: Vec::new(),
        embeds: Vec::new(),
        sample: false,
        sampling: None,
        generated: 0,
        warmup: 0,
        emit: Vec::new(),
        context: Vec::new(),
        elements: Vec::new(),
        from_pos: 0,
        to_pos: 0,
        fresh: 0,
        last: false,
        step: 0,
        steps: 0,
        cond: None,
    };
    match &r.kind {
        RowKind::Ar {
            tokens,
            start,
            pages,
            state,
            embeds,
            sample,
            sampling,
            generated,
            warmup,
            emit,
            steps,
            context,
            cond,
        } => {
            row.steps = *steps;
            row.generated = *generated;
            row.warmup = *warmup;
            row.emit = emit.clone();
            row.kind = "ar".into();
            row.tokens = tokens.clone();
            row.start = *start;
            row.pages = pages.clone();
            row.state = state.clone();
            row.embeds = embeds.clone();
            row.cond = cond.as_ref().map(|c| payload_to_py(py, c)).transpose()?;
            row.sample = *sample;
            row.sampling = Some(sampling_to_py(py, sampling)?);
            row.context = context.clone();
        }
        RowKind::Map {
            elements,
            from,
            to,
            fresh,
            last,
            emit,
            cond,
        } => {
            row.kind = "map".into();
            row.fresh = *fresh;
            row.emit = emit.clone();
            row.cond = cond.as_ref().map(|c| payload_to_py(py, c)).transpose()?;
            row.elements = elements
                .iter()
                .map(|e: &Element| Ok((e.pos, e.len, payload_to_py(py, &e.payload)?)))
                .collect::<PyResult<_>>()?;
            row.from_pos = *from;
            row.to_pos = *to;
            row.last = *last;
        }
        RowKind::Diffusion {
            step,
            steps,
            pages,
            cond,
        } => {
            row.kind = "diffusion".into();
            row.step = *step;
            row.steps = *steps;
            row.pages = pages.clone();
            row.cond = cond.as_ref().map(|c| payload_to_py(py, c)).transpose()?;
        }
    }
    Py::new(py, row)
}

#[pyclass(module = "omni._core")]
pub struct PyScheduler {
    inner: Scheduler,
}

#[pymethods]
impl PyScheduler {
    #[new]
    fn new(arena_bytes: usize, chunk_bytes: usize) -> PyScheduler {
        PyScheduler {
            inner: Scheduler::new(Arena::new(arena_bytes, chunk_bytes)),
        }
    }

    // ----- memory -----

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

    // ----- steppers -----

    #[pyo3(signature = (name, max_tokens, max_rows, kv=None, state_bytes_per_token=0, state_pages=None, reservation=None, emit=None, emit_extra=2, decode_steps=1))]
    #[allow(clippy::too_many_arguments)]
    fn register(
        &mut self,
        name: &str,
        max_tokens: u32,
        max_rows: u32,
        kv: Option<(usize, u32)>,
        state_bytes_per_token: u64,
        state_pages: Option<(usize, u32)>,
        reservation: Option<(f64, f64)>,
        emit: Option<usize>,
        emit_extra: u32,
        decode_steps: u32,
    ) -> usize {
        self.inner.register(StepperSpec {
            name: name.to_string(),
            kv,
            state_bytes_per_token,
            state_pages,
            max_tokens,
            max_rows,
            reservation,
            emit,
            emit_extra,
            decode_steps,
        })
    }

    fn stepper(&self, name: &str) -> Option<usize> {
        self.inner.stepper(name)
    }

    fn predict(
        &self,
        stepper: usize,
        tokens: u64,
        tokens_ctx: u64,
        state_bytes: u64,
    ) -> Option<f64> {
        self.inner.cost(stepper).predict(Resource {
            tokens,
            tokens_ctx,
            state_bytes,
        })
    }

    // ----- requests -----

    #[pyo3(signature = (id, plan, prompts, sampling=None, clocks=None, conds=None, now_ns=0, inputs=None))]
    #[allow(clippy::too_many_arguments)]
    fn submit(
        &mut self,
        id: u64,
        plan: &Bound<'_, PyDict>,
        prompts: &Bound<'_, PyDict>,
        sampling: Option<&Bound<'_, PyDict>>,
        clocks: Option<&Bound<'_, PyDict>>,
        conds: Option<&Bound<'_, PyDict>>,
        now_ns: u64,
        inputs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let plan = plan_from_py(plan)?;
        let mut p = HashMap::new();
        for (k, v) in prompts.iter() {
            p.insert(k.extract::<usize>()?, payload_from_py(&v)?);
        }
        // Source nodes: the elements (payload, positions) their stream holds.
        let mut given = HashMap::new();
        if let Some(inputs) = inputs {
            for (k, v) in inputs.iter() {
                given.insert(k.extract::<usize>()?, elements_from_py(&v)?);
            }
        }
        let mut s = HashMap::new();
        if let Some(sampling) = sampling {
            for (k, v) in sampling.iter() {
                s.insert(
                    k.extract::<usize>()?,
                    sampling_from_py(v.downcast::<PyDict>()?)?,
                );
            }
        }
        let mut c = HashMap::new();
        if let Some(clocks) = clocks {
            for (k, v) in clocks.iter() {
                if let Some(clock) = clock_from_py(&v)? {
                    c.insert(k.extract::<usize>()?, clock);
                }
            }
        }
        let mut k = HashMap::new();
        if let Some(conds) = conds {
            for (key, v) in conds.iter() {
                k.insert(key.extract::<usize>()?, payload_from_py(&v)?);
            }
        }
        self.inner
            .submit(id, plan, p, s, c, k, now_ns, given)
            .map_err(PyValueError::new_err)
    }

    fn append(&mut self, id: u64, node: usize, tokens: Vec<i32>) -> PyResult<()> {
        self.inner
            .append(id, node, &tokens)
            .map_err(PyValueError::new_err)
    }

    fn close(&mut self, id: u64, node: usize) -> PyResult<()> {
        self.inner.close(id, node).map_err(PyValueError::new_err)
    }

    fn abort(&mut self, id: u64) {
        self.inner.abort(id)
    }

    fn truncate(&mut self, id: u64, node: usize, pos: u64) -> PyResult<()> {
        self.inner
            .truncate(id, node, pos)
            .map_err(PyValueError::new_err)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    // ----- the loop -----

    fn tick(&mut self, py: Python<'_>, now_ns: u64) -> PyResult<Vec<Py<Launch>>> {
        self.inner
            .tick(now_ns)
            .iter()
            .map(|l| {
                let rows = l
                    .rows
                    .iter()
                    .map(|r| row_to_py(py, r))
                    .collect::<PyResult<_>>()?;
                Py::new(
                    py,
                    Launch {
                        id: l.id,
                        stepper: l.stepper,
                        rows,
                        tokens: l.resource.tokens,
                    },
                )
            })
            .collect()
    }

    /// `outputs[i]` is an int (sampled token), None, a list of
    /// (payload, len) for produced elements, (int, list) for a token
    /// with elements for the node's second port, or a list of ints for a
    /// frame (its first is the node's token).
    fn complete(
        &mut self,
        launch: u64,
        outputs: &Bound<'_, PyAny>,
        elapsed_s: f64,
    ) -> PyResult<()> {
        let mut outs = Vec::new();
        for o in outputs.try_iter()? {
            let o = o?;
            let out = if o.is_none() {
                RowOutput::Nothing
            } else if let Ok(t) = o.extract::<i32>() {
                RowOutput::Token(t)
            } else if let Some(codes) = o.extract::<Vec<i32>>().ok().filter(|c| !c.is_empty()) {
                // An empty list is no elements, not an empty frame.
                RowOutput::Frame(codes)
            } else if let Ok((t, extras)) = o.extract::<(i32, Bound<'_, PyAny>)>() {
                RowOutput::TokenAnd(t, elements_from_py(&extras)?)
            } else if let Ok((ts, extras)) = o.extract::<(Vec<i32>, Bound<'_, PyAny>)>() {
                // Several steps' tokens, in a tuple: a bare list of ints is a frame.
                RowOutput::Tokens(ts, elements_from_py(&extras)?)
            } else {
                RowOutput::Elements(elements_from_py(&o)?)
            };
            outs.push(out);
        }
        self.inner
            .complete(launch, outs, elapsed_s)
            .map_err(PyValueError::new_err)
    }

    fn fail_launch(&mut self, launch: u64, reason: &str) -> PyResult<()> {
        self.inner
            .fail_launch(launch, reason)
            .map_err(PyValueError::new_err)
    }

    /// Events since the last call:
    ///   ("output", request, node, pos, len, payload)
    ///   ("finished", request)
    ///   ("failed", request, reason)
    fn events(&mut self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        self.inner
            .drain_events()
            .iter()
            .map(|e| {
                let t = match e {
                    Event::Output {
                        request,
                        node,
                        element,
                    } => PyTuple::new(
                        py,
                        [
                            "output".into_pyobject(py)?.into_any(),
                            request.into_pyobject(py)?.into_any(),
                            node.into_pyobject(py)?.into_any(),
                            element.pos.into_pyobject(py)?.into_any(),
                            element.len.into_pyobject(py)?.into_any(),
                            payload_to_py(py, &element.payload)?.into_bound(py),
                        ],
                    )?,
                    Event::Finished { request } => PyTuple::new(
                        py,
                        [
                            "finished".into_pyobject(py)?.into_any(),
                            request.into_pyobject(py)?.into_any(),
                        ],
                    )?,
                    Event::Failed { request, reason } => PyTuple::new(
                        py,
                        [
                            "failed".into_pyobject(py)?.into_any(),
                            request.into_pyobject(py)?.into_any(),
                            reason.as_str().into_pyobject(py)?.into_any(),
                        ],
                    )?,
                };
                Ok(t.into_any().unbind())
            })
            .collect()
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyScheduler>()?;
    m.add_class::<Launch>()?;
    m.add_class::<Row>()?;
    Ok(())
}
