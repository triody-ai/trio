# Chapter 3 A Session's Journey (Code Walkthrough)

The last chapter followed a spoken answer through cesium in seven stops. This one reads the code along the same path: for each stop, the entry function and the few lines that matter, with the hand-offs between stops made clear. What the scheduler does inside, ordering and packing, is left for Chapter 4; here we look only at its way in and its way out.

After reading, we walk the whole path for real on a CPU with a small random Qwen3-Omni: a real HTTP server, a real door, a real scheduler, only the model is tiny.

## 1 Learning objectives

After this chapter you will be able to:

1. Trace, starting from `api.chat`, how a request is translated into a session.
2. Read how a `Session` is made, and explain why a refusal can become a clean 503.
3. Find the three hand-offs between the engine thread, the worker threads and the scheduler: `_launch`, `_run` and `_report`.
4. Read how `complete` writes a step's output back to the streams, makes events and starts the next round.
5. Run a spoken answer through on a CPU, and read the order of every batch and every SSE chunk.

## 2 Finding the code

| Stop | File | Entry |
|---|---|---|
| 1 HTTP | `python/cesium/api.py` | `chat`, `_request` |
| | `python/cesium/assembly.py` | `Served.chat`, `_qwen3_omni_request` |
| 2 Door | `python/cesium/server.py` | `Session.__init__` |
| | `python/cesium/engine.py` | `Engine.open` |
| | `core/src/sched/door.rs` | `Scheduler::open`, `admit` |
| | `python/cesium/front.py` | `_refused` |
| 3 Schedule | `python/cesium/engine.py` | `Engine.run`, `Engine.step`, `_launch` |
| | `core/src/sched/tick.rs` | `Scheduler::schedule`, `pack` |
| 4 Run | `python/cesium/engine.py` | `Worker._loop`, `Engine._run` |
| 5 Complete | `python/cesium/engine.py` | `Engine._report` |
| | `core/src/sched/complete.rs` | `complete`, `apply`, `emit` |
| | `core/src/sched/node.rs` | `NodeState::apply` |
| 6 Deliver | `python/cesium/server.py` | `_events_from_engine`, `_deliver`, `Session.__anext__` |
| | `python/cesium/api.py` | `_run`, `stream` inside `chat` |
| 7 End | `python/cesium/server.py` | `Session.close` |

The sizes of the files on this path:

| File | Lines |
|---|---:|
| `python/cesium/api.py` | 582 |
| `python/cesium/assembly.py` | 432 |
| `python/cesium/server.py` | 434 |
| `python/cesium/front.py` | 363 |
| `python/cesium/engine.py` | 594 |
| `python/cesium/events.py` | 61 |
| `core/src/sched/door.rs` | 530 |
| `core/src/sched/tick.rs` | 393 |
| `core/src/sched/complete.rs` | 238 |
| `core/src/sched/node.rs` | 370 |

`python/cesium/worker.py` (320 lines) is the other kind of worker, a process per device, which only MiniMax-H3 spread over several devices uses; a spoken answer does not pass through it.

## 3 Stop 1: `api.chat`, `_request` and `Served.chat`

```python
# python/cesium/api.py (excerpt)
async def chat(server: Server, request: Request):
    if server.served.text_pipeline is None:
        return no_text()
    body = await front.body(request)
    voice = fmt = None
    try:
        # Decoding and resampling media is work: off the event loop, so other streams keep flowing.
        messages, media = await asyncio.to_thread(_media, server, body.get("messages"))
    except ValueError as e:
        return refuse(str(e))
    if "audio" in (body.get("modalities") or []):
        ...  # does the model speak, is the format one it writes, is the voice one it has; the model's system prompt if none
        voice = next((n for n in server.served.voices if n.lower() == want.lower()), None)
    text = server.served.tok.chat(messages, add_generation_prompt=True)
    prompt = server.served.tok.encode(text)
    try:
        submission = _request(server, prompt, body, voice, media)
    except ValueError as e:
        return refuse(str(e))
    opened = Session(server, *submission)
    ...
```

The HTTP layer does three things: it checks the request, applies the template and tokenizes, and calls `_request`. Everything a server knows of its model is in `server.served`, the `Served` that the catalog row's function in `assembly.py` made of the checkpoint. `_request` is two lines, and hands the rest to it:

```python
# python/cesium/api.py (excerpt)
def _request(server: Server, prompt: list[int], body: dict, voice: str | None, media: list = ()) -> tuple:
    """What one chat or completion opens to the engine; raises ValueError before anything is sent."""
    asked = bool(body.get("max_tokens") or body.get("max_completion_tokens"))
    return server.served.chat(prompt, _sampling(body, server.served.eos), voice, media, asked)
```

`Served.chat` chooses the pipeline, checks the context, and gives a spoken answer to the pipeline's own function:

```python
# python/cesium/assembly.py (excerpt)
    def chat(
        self, prompt: list[int], sampling: dict, voice: str | None = None, media: list = (), asked: bool = True
    ) -> tuple:
        """What one chat or completion opens to the engine: pipeline, prompts, sampling, clocks, conds, inputs.
        ..."""
        inputs, grids = None, []
        if media:
            pipeline_ = self.media_pipelines[voice is not None]
            prompt, inputs, grids = self.open(pipeline_, prompt, media)
        else:
            pipeline_ = self.text_pipeline if voice is None else self.omni_pipeline
        limit = self.lm.cfg.max_position
        ...
        if len(prompt) + sampling["max_new"] > limit:
            raise TooLong(
                f"prompt ({len(prompt)}) plus max_tokens ({sampling['max_new']}) exceeds the context of {limit}"
            )
        if voice is not None:
            return self.omni_request(pipeline_, prompt, sampling, voice, inputs, grids)
        lm = pipeline_.writer(pipeline_.outputs[0]).name
        conds = {lm: ("tokens", grids)} if grids else None
        return pipeline_, {lm: ("tokens", prompt)}, {lm: sampling}, None, conds, inputs
```

`omni_request` is installed by the function that assembles the pipeline, `qwen3_omni` in `assembly.py`, as `partial(_qwen3_omni_request, served)`; neither `api.py` nor `Served.chat` knows Qwen3-Omni. Qwen3-Omni's version:

```python
# python/cesium/assembly.py (excerpt)
def _qwen3_omni_request(served, pipeline_, prompt, sampling, voice, inputs, grids) -> tuple:
    """Qwen3-Omni: the talker hears the user turns (each from its <|im_start|> to the next) and then the
    answer; its prompt is those positions and the nine the thinker adds around the first token."""
    start, user = served.turns
    marks = [i for i, t in enumerate(prompt) if t == start] + [len(prompt)]
    spans = [x for a, b in zip(marks, marks[1:]) if a + 1 < len(prompt) and prompt[a + 1] == user for x in (a, b)]
    heard = sum(b - a for a, b in zip(spans[::2], spans[1::2])) + 9
    ...  # the talker's own context must have room for it
    t, k, w = served.lm.manifest.name, served.talker.manifest.name, served.wav.manifest.name
    return (
        served.omni_pipeline,  # pipeline
        {t: ("tokens", prompt), k: ("tokens", [-1] * heard)},  # prompts, by node
        {t: {**sampling, "max_new": max(2, sampling["max_new"])}, k: talker},  # sampling, by node
        {f"{w}.audio": served.playback()},  # clocks, by stream
        {t: ("tokens", [*prompt[-3:], *spans]), k: ("tokens", [served.talker.speakers[voice.lower()]])},  # conds
        None,  # inputs
    )
```

This is where the last chapter's six-row table comes from. `spans` is the start and end of every user turn in the prompt, and `heard` is how many positions the talker hears: the user turns, plus the 9 vectors the thinker adds at the start of the answer. The talker's prompt is `heard` copies of `-1`. The thinker's cond tells it which positions' hidden states to write to `thinker.hidden`; the talker's cond is the code token of the voice.

## 4 Stop 2: the door

### 4.1 `Session`: open first, then answer

```python
# python/cesium/server.py (excerpt)
class Session:
    """A session as the server holds it: opened at the door, read as its events come, let go of with its reader.

    Making one opens it, and the door may refuse it (`Refused`): then nothing was started and nothing is held,
    which is why a session is opened before its answer is begun, while a refusal can still be the answer.
    ..."""

    def __init__(
        self,
        server: Server,
        pipeline_: pipelines.Pipeline,
        prompts: dict,
        sampling: dict | None = None,
        clocks: dict | None = None,
        conds: dict | None = None,
        inputs: dict | None = None,
        lag: int = 0,
    ):
        self.server, self.pipeline, self.prompts, self.sampling = server, pipeline_, prompts, sampling or {}
        self.events: asyncio.Queue = asyncio.Queue()
        ...
        self.clocks: dict[str, Clock] = dict(clocks or {})
        self.began, self.positions, self.late = time.monotonic(), 0, 0
        self.request = front.request.get()  # the request it was opened for, by name
        server.loop = asyncio.get_running_loop()  # where the engine's events are delivered
        # Opened and held in one turn of the loop: its first event is delivered on a later one, and finds it.
        self.id = server.engine.open(pipeline_, prompts, sampling, clocks, conds=conds, inputs=inputs)
        server.held[self.id] = self
        self.open = True
```

When `engine.open` raises `Refused`, the `Session` has not been entered in `server.held`, and not a byte has gone to the client. The exception travels up to Starlette, where the handler `front.py` registers (`exception_handlers={Refused: _refused, ...}`) catches it:

```python
# python/cesium/front.py (excerpt)
async def _refused(_: Request, refused: Refused) -> JSONResponse:
    # 503, as vLLM and SGLang answer a full queue: the client, or the balancer before it, tries another server.
    return JSONResponse({"error": refusal(refused.args[0])}, status_code=503)
```

`refusal` looks the reason up in `REFUSALS`, one sentence for each of the door's words: `closing`, `broken`, `sessions`, `memory`, `late`.

The comment "Opened and held in one turn of the loop" is about timing: `open` and the entry in `server.held` happen in the same run of the event loop, and the first event the engine thread makes cannot be delivered until a later run of the loop, by which time `server.held` has the session. No event is lost.

### 4.2 `Engine.open` and `Scheduler::open`

```python
# python/cesium/engine.py (excerpt)
    def open(self, pipeline, prompts, sampling=None, clocks=None, on_event=None, conds=None, inputs=None) -> int:
        clocks = {s: c.ns() for s, c in (clocks or {}).items()}
        with self.wake:
            if self.broken:
                raise Refused("broken")
            self.core.open(
                self.next_id,
                pipeline.to_dict(),
                prompts,
                sampling or {},
                clocks,
                conds or {},
                time.monotonic_ns(),
                inputs or {},
            )
            session = self.next_id
            self.next_id += 1
            if on_event is not None:
                self.callbacks[session] = on_event
            self.wake.notify()
        return session
```

`self.wake` is a condition variable whose lock is the lock that guards the scheduler. `open` calls Rust with the lock held, and before returning it `notify`s, so the waiting engine thread wakes and starts scheduling the new session.

```rust
// core/src/sched/door.rs (excerpt)
    pub fn open(&mut self, id: SessionId, pipeline: Pipeline, prompts: ..., sampling: ..., clocks: ...,
                conds: ..., now_ns: u64, inputs: ...) -> Result<(), NotOpened> {
        if self.sessions.contains_key(&id) {
            return Err(format!("session {id} already exists").into());
        }
        let session = self.build(pipeline, prompts, sampling, clocks, conds, now_ns, inputs)?;
        if let Err(why) = self.admit(&session) {
            self.counts.refused(why.as_str());
            return Err(NotOpened::Refused(why));
        }
        self.counts.opened += 1;
        self.sessions.insert(id, session);
        self.next_seq += 1;
        self.order.push_back(id);
        Ok(())
    }

    fn admit(&self, session: &Session) -> Result<(), Refusal> {
        if self.shut {
            return Err(Refusal::Closing);
        }
        if self.room() == Some(0) {
            return Err(Refusal::Sessions);
        }
        if fed(session) {
            // A session the world still feeds: the pages it may still take must be there now (Memory),
            // and a round with it in must be predicted to fit the world's beat (Late); Chapter 6
            ...
        }
        Ok(())
    }
```

A failed `build` is the other kind of `NotOpened`, and becomes a `ValueError` in Python; a failed `admit` becomes `Refused`. The difference matters: the first is the request's fault, and another server would do no better, so it is a 400; the second is this server's state at this moment, and another server, or this one a little later, will do, so it is a 503. `room()` is the fewest of what the server was told to hold (`hold`, from `--sessions`) and the slots its steppers have (`Manifest.slots`), less the sessions open. `order` records the order sessions came in, which breaks ties between equal deadlines.

## 5 Stop 3: the way into scheduling

The engine thread's loop is short:

```python
# python/cesium/engine.py (excerpt)
    def run(self, stop: threading.Event) -> None:
        try:
            with _unstopped():
                while not stop.is_set():
                    if self.step():
                        continue
                    ...  # with no session open, sweep what the sessions left behind (gc.collect)
                    with self.wake:
                        # Workers tick when they land, and only an event (a session, input, a landing, a held
                        # batch coming due) makes work.
                        self.wake.wait(timeout=self._nap() if idle or self.workers else min(0.001, self._nap()))
        except BaseException as e:
            log.exception("engine loop died")
            self._break(f"the engine's loop died: {type(e).__name__}: {e}")
            raise

    def _launch(self) -> list:
        """With the lock held: what the scheduler would run now, handed to the workers when there are workers; and
        what a tick itself decided (a node over once its input closed, a session starved), to its callbacks."""
        batches = self.core.schedule(time.monotonic_ns())
        self._dispatch(self.core.events())
        if self.workers:
            self.flying += len(batches)
            for batch in batches:
                self.workers[batch.stepper].put(batch)
        return batches
```

`step` calls `_launch` with the lock held: it asks the scheduler what to run now, hands out the events the round itself made (a session failing because it can never get its prompt, say), and puts each batch on its worker's queue. With workers, the engine thread runs no batch itself: it puts them on the queues and waits. How long it waits is `_nap`'s: until the moment a batch the scheduler is holding is due, or at most 50 ms. `_unstopped` keeps the garbage collector from stopping every thread under a step while the engine runs; with no session open, the loop collects what the sessions left behind. A loop that dies marks the engine `broken`, and from then on `open` refuses.

`schedule` is in Rust:

```rust
// core/src/sched/tick.rs (excerpt)
    pub fn schedule(&mut self, now_ns: u64) -> Vec<Batch> {
        // A node whose input closed and that can never get its prompt: its session fails
        for (id, why) in starved {
            self.fail(id, why);
        }
        // A node whose input closed after it said its piece has nothing to read and nothing to say: of the
        // stretch, or for good.  What that closes may leave the node behind it the same, so until none is.
        loop {
            ...
            for (id, n, what) in settled {
                match what {
                    Settled::Stretch => self.rest(id, n),
                    Settled::Node => self.finish(id, n),
                }
            }
        }
        // A node that reads a stream and has said its last piece: take the next element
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
```

`pack` is called once per stepper and gives at most one batch. It opens with `if self.steppers[stepper].busy { return None; }`: a stepper that already has a batch running is skipped this round. The rest of `pack` is the subject of Chapter 4.

## 6 Stop 4: the worker

```python
# python/cesium/engine.py (excerpt)
class Worker:
    """A thread with a CUDA stream on every device: the batches of the steppers it serves run there, in order.

    The steppers of a device share its worker, so a page freed under a step in flight is not reused before
    the step is done; a stepper whose steps hold no pages may have a worker of its own (`Manifest.own_worker`).
    """

    def __init__(self, engine: Engine, name: str):
        self.engine = engine
        self.cuda_streams = [torch.cuda.Stream(d) for d in engine.devices if d.type == "cuda"]
        self.batches: queue.SimpleQueue = queue.SimpleQueue()
        threading.Thread(target=self._loop, name=f"cesium-{name}", daemon=True).start()

    def put(self, batch) -> None:
        self.batches.put(batch)

    def _loop(self) -> None:
        with contextlib.ExitStack() as current:
            for s in self.cuda_streams:
                current.enter_context(torch.cuda.stream(s))
                # The thread's first touch of the device sets its context up: tens of milliseconds, paid here
                # and not on the first batch of the run.
                torch.zeros(1, device=s.device)
                torch.cuda.synchronize(s.device)
            try:
                while True:
                    self.engine._run(self.batches.get(), self.cuda_streams)
            except BaseException as e:
                ...  # a worker that dies breaks the engine (`_break`): the batch it held never lands
```

A worker is a thread, a queue, and a CUDA stream on every device. `Engine.add` decides which worker a stepper uses when it registers it: one that declares `own_worker` gets a new worker of its own, any other uses the worker of its device. `add` also holds a check:

```python
# python/cesium/engine.py (excerpt)
            if m.own_worker:
                if m.kv_page_bytes or m.state_pages or m.emit:
                    raise ValueError(f"{m.name} holds arena pages in its steps and cannot run on a worker of its own")
                self.workers[sid] = Worker(self, m.name)
```

The safety condition of the last chapter is this one `raise`.

`_run` runs one batch:

```python
# python/cesium/engine.py (excerpt)
    def _run(self, batch, cuda_streams: list | None = None) -> None:
        """Run one batch and report it; on a worker's thread, on its CUDA streams, and then tick for what it freed."""
        stepper = self.steppers[batch.stepper]
        self._drop_ended(batch.stepper)
        t0 = time.perf_counter()
        try:
            with _on(self.where[batch.stepper]):
                outputs = stepper.step(batch.steps)
            self._sync(cuda_streams)
        except Exception as e:  # a model bug must not take the engine down
            log.exception("%s failed on %d steps", stepper.manifest.name, len(batch.steps))
            outputs = e
        self._report(batch, outputs, time.perf_counter() - t0, worker=cuda_streams is not None)
```

Three details. `_drop_ended` first lets the stepper drop the sessions that are over (on this thread, so it never runs under a `step`). `_sync` waits only for this worker's own streams, and the other workers run on. An exception from the model does not stop the engine: it is reported as this batch's result, the sessions in the batch fail, and the others are untouched.

The timing includes the sync, so `elapsed` is the time the batch really took on the GPU, and that is what the cost model learns.

## 7 Stop 5: completion

```python
# python/cesium/engine.py (excerpt)
    def _report(self, batch, outputs, elapsed: float, worker: bool = True) -> None:
        """What a batch made, or the exception it raised, to the scheduler; and, from a worker, the next tick."""
        name, sessions = self.steppers[batch.stepper].manifest.name, [r.session for r in batch.steps]
        ...
        for heard in self.on_batch:
            heard(name, sessions, elapsed)
        with self.wake:
            if isinstance(outputs, Exception):
                self.core.fail_batch(batch.id, f"{type(outputs).__name__}: {outputs}")
            else:
                self.core.complete(batch.id, outputs, elapsed)
            # Under the lock, so two threads' events reach a session in the order the core made them.
            self._dispatch(self.core.events())
            if worker:
                self.flying -= 1
                self._launch()
                if not self.flying:
                    self.wake.notify()
```

These are the most important lines of the engine. The listeners of `on_batch` hear of the batch first, outside the lock (this chapter's `journey.py` is one). Then the worker, holding the lock, hands the result to the scheduler, dispatches the events, and **calls `_launch` itself**: the work just set free is sent out to its workers within the same hold of the lock. The thinker's worker finishing a step may, on its way, hand the talker's next step to the worker of `cuda:1`.

`complete` is in Rust:

```rust
// core/src/sched/complete.rs (excerpt)
    pub fn complete(&mut self, batch: u64, outputs: Vec<StepOutput>, elapsed_s: f64) -> Result<(), String> {
        let l = self.batches.remove(&batch).ok_or("unknown batch")?;
        self.steppers[l.stepper].busy = false;
        ...
        let ran = &mut self.steppers[l.stepper];
        match &ran.spec.chunks {
            // A batch of chunks ran as a program: what it took is kept for that program
            Some(programs) if l.steps.first().is_some_and(|step| step.kind.chunk()) => { ... }
            _ => {
                let ran_as = ran.as_run(l.resource);
                ran.cost.update(ran_as, elapsed_s)
            }
        }
        ...
        for (step, out) in l.steps.into_iter().zip(outputs) {
            let lives = |s: &Session| s.lives[step.node] == step.life;
            if !self.sessions.get(&step.session).is_some_and(lives) {
                // Aborted while in flight, or its node taken back or stopped: nothing of its output has a home.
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
```

It clears `busy` first, lets the cost model learn the batch's time, then applies the outputs step by step. A step whose session is gone, or whose node has been rolled back since (`lives`), has nothing to apply its output to, and the pages it emitted go back. `apply` hands the output to the node, and `NodeState::apply` in `node.rs` passes it to the node's own way of advancing (`Autoregressive::apply`, `Window::apply`, `Denoise::apply`), which pushes tokens, pages or bytes onto the output streams. `apply` then moves the cursor on the input stream, gives back the pages of the elements dropped, and finally calls `emit`:

```rust
// core/src/sched/complete.rs (excerpt)
    pub(super) fn emit(&mut self, id: SessionId) {
        let session = self.sessions.get_mut(&id).unwrap();
        let mut dropped = Vec::new();
        for (i, &o) in session.pipeline.outputs.iter().enumerate() {
            ...
            let client = session.pipeline.readers(o).count();  // the client is the stream's last reader
            let s = &mut session.streams[o];
            let elems: Vec<ElementOut> = s.read(client).map(...).collect();
            if let Some(last) = elems.last() {
                let end = last.pos + last.len;
                dropped.extend(s.advance(client, end, 0));
            }
            for element in elems {
                self.events.push(Made {
                    due: s.clock.map(|c| c.time_ns(element.pos)),
                    opened: (element.pos == 0).then_some(session.arrival),
                    event: Event::Output { session: id, stream: ..., element },
                });
            }
            ...  // a stretch the client now has whole, while its writer goes on: Event::Paused (a call's turn)
        }
        let finished = session.nodes.iter().all(NodeState::done);
        self.release_elements(dropped);
        if finished {
            // every node is over: the session leaves the table, its pages go back, Finished is emitted
        }
    }
```

The client is a reader in the pipeline too, after every node. `emit` turns the new elements on each stream the client reads into events, and the client's cursor moves with them. Every event carries its clock time (`due`). When the events are taken (`events(now_ns)`, which `Journal.events` calls with the time they are handed over), the scheduler compares that time with `due` and counts a late one in `count.rs`. The event of the first position also carries the moment the session opened, which is where the first-audio latency is measured from.

## 8 Stop 6: events back to the client

```python
# python/cesium/server.py (excerpt)
    def _events_from_engine(self, events: list[tuple]) -> None:
        """Engine thread: one wake-up of the loop per tick, not one per token."""
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._deliver, events)

    def _deliver(self, events: list[tuple]) -> None:
        for e in events:
            session = self.held.get(e.session)
            if session is not None:
                session.hear(e)
```

`Server.start` sets `engine.on_events = self._events_from_engine`. It is called on whichever thread holds the lock, the engine thread or a worker, and does one thing: hand the whole round's events to the event loop. `_deliver` runs on the event loop thread and gives the events to their `Session`s, which put them on their queues.

`api._run` reads the queue and turns the events into text and sound:

```python
# python/cesium/api.py (excerpt)
async def _run(server: Server, request: Request, session: Session, body: dict):
    """Drive one generation; yields (delta_text, finish_reason | None, tokens so far, pcm | None).
    ..."""
    text = session.pipeline.outputs[0].name
    sampling = session.sampling[_lm(session.pipeline)]
    speaking = len(session.pipeline.outputs) > 1  # the client reads a second stream: the answer's voice
    c = Completion(server, _stops(body))
    text_done = False
    how = "aborted"  # unless the answer ends of itself, short of the session: the client went
    try:
        async for e in session:
            if e.kind == "output" and e.stream != text:
                yield "", None, c.tokens, e.data  # sound: PCM bytes
                if await request.is_disconnected():
                    return
            elif e.kind == "output":
                token = e.data[0]
                if token in sampling["eos"]:
                    text_done = True
                    yield c.flush(), "stop", c.tokens, None
                    ...  # a spoken answer goes on: its sound is still coming
                    continue
                delta = c.push(token)  # incremental decoding: one token is not always a whole character
                ...
                if delta:
                    yield delta, None, c.tokens, None
                if await request.is_disconnected():
                    return
            elif e.kind == "finished":
                ...
            else:
                raise RuntimeError(e.reason)
    finally:
        session.close(how)  # an answer that stops short of the session (a stop string, a client gone) ends it
```

`e.stream` and `e.data` are names: an event is a tuple whose places are named (`Output` in `events.py`). `async for e in session` is `Session.__anext__`, which also counts the positions read and the ones read after their clock time.

The `stream` inside `chat` wraps them as SSE:

```python
# python/cesium/api.py (excerpt)
        async def stream():
            yield _sse(chunk({"role": "assistant", "content": ""}, None))
            finish = "stop"
            async for delta, f, _, pcm in _run(server, request, opened, body):
                if delta:
                    yield _sse(
                        chunk(
                            {"content": delta} if voice is None else {"audio": {"id": aid, "transcript": delta}},
                            None,
                            "text",
                        )
                    )
                if pcm is not None:
                    # A streamed wav chunk is a file of its own, so a player (or a benchmark) can take each as it comes.
                    header = wav_header(server.served.sample_rate, data_bytes=len(pcm)) if fmt == "wav" else b""
                    yield _sse(chunk({"audio": {"id": aid, "data": encode(pcm, header)}}, None, "audio"))
                finish = f or finish
            yield _sse(chunk({}, finish))
            yield b"data: [DONE]\n\n"
```

## 9 Stop 7: `Session.close`

```python
# python/cesium/server.py (excerpt)
    def close(self, how: str = "aborted") -> None:
        if self.open:
            self.open = False
            self.server.held.pop(self.id, None)
            if not self.over:
                self.server.engine.abort(self.id, how)
                self.events.put_nowait(Closed("closed", self.id, how))
            sessions.info(
                json.dumps(
                    {
                        "session": self.id,
                        "request": self.request,
                        "pipeline": self.server.pipeline,
                        "seconds": round(time.monotonic() - self.began, 3),
                        "positions": self.positions,
                        "late": self.late,
                        "slipped": self.slipped,
                        "ended": self.over or how,
                    }
                )
            )

    __del__ = close
```

When a session ends of itself, `self.over` is already `"finished"`: there is nothing in the engine to abort, and only the log line is left. When the client disconnects, the `finally` of `_run` calls `close("aborted")`, and the engine aborts the session and gives its pages back. The last line, `__del__ = close`: when nothing refers to this `Session` any more, Python collects it, and collecting it lets go of it the same way.

## 10 Run it: a spoken answer all the way through

[`code/journey.py`](../code/journey.py) starts a real `Server` on the small random Qwen3-Omni of cesium's tests (`tests/support/qwen3_omni.py`), mounts the real `create_app`, and sends a streamed chat request that asks for speech through Starlette's test client. It listens on the engine's `on_batch` to record every batch, and records when every SSE chunk arrives. Run it from the root of the repository (it needs the source, because `tests/` is not in the wheel):

```bash
python docs/zero-to-cesium/code/journey.py
```

The output (transformers' warnings left out; the times differ from machine to machine, and from run to run on a busy one):

```text
thinker   autoregressive                                      -> thinker.text, thinker.hidden
talker    autoregressive                   <- thinker.hidden  -> talker.codes
code2wav  stride 25, lookback 25, first 1  <- talker.codes    -> code2wav.audio
outputs   thinker.text, code2wav.audio

    6.2 ms  sse    {'role': 'assistant', 'content': ''}
   13.0 ms  batch  thinker   sessions=[3] 9.1 ms
   14.1 ms  sse    text 't158'
   17.1 ms  batch  thinker   sessions=[3] 4.0 ms
   18.2 ms  sse    text ' t189'
   24.7 ms  batch  talker    sessions=[3] 7.5 ms
   27.2 ms  batch  thinker   sessions=[3] 2.4 ms
   28.2 ms  sse    text ' t123'
   33.7 ms  batch  talker    sessions=[3] 6.5 ms
   38.9 ms  batch  code2wav  sessions=[3] 5.2 ms
   40.1 ms  sse    audio 10 samples
   42.7 ms  batch  thinker   sessions=[3] 3.7 ms
   43.5 ms  sse    text ' t123'
   49.1 ms  batch  talker    sessions=[3] 6.3 ms
   55.8 ms  batch  code2wav  sessions=[3] 6.7 ms
   61.0 ms  sse    audio 16 samples
   67.4 ms  batch  thinker   sessions=[3] 11.4 ms
   69.1 ms  sse    text ' t123'
   84.6 ms  batch  talker    sessions=[3] 17.1 ms
   97.7 ms  batch  talker    sessions=[3] 13.0 ms
  104.5 ms  batch  code2wav  sessions=[3] 6.7 ms
  107.2 ms  sse    audio 32 samples
  114.2 ms  batch  talker    sessions=[3] 9.6 ms
  121.7 ms  batch  talker    sessions=[3] 7.4 ms
  127.8 ms  batch  talker    sessions=[3] 6.0 ms
  132.9 ms  batch  code2wav  sessions=[3] 5.0 ms
  134.3 ms  sse    audio 48 samples
  134.7 ms  sse    {}
```

The session is number 3, because the server warmed itself with two sessions when it started (`server.warm`). The weights are random, so the text is meaningless tokens and the sound is noise; but every line is a real component doing its real work:

- **The SSE starts with an empty opening**: by then the session is open and the door has let it in.
- **The thinker runs two steps first**: the first is the prompt, the second is the first decode. Each step is followed at once by a text chunk: the text is streamed.
- **The talker starts only after the thinker's second step**: its prompt is placeholders waiting for `thinker.hidden`, and it waits until the thinker has written the hidden states of the user turn and the vectors at the start of the answer.
- **code2wav decodes as soon as it has codes**: the first piece of sound (10 samples; the small model's frames are short) reaches the client at 40.1 ms. The pieces after it grow longer: that is the `first=1` window doubling.
- **After the thinker is done** (its 5th token), the talker goes on to say its last frames, code2wav decodes the last piece, the session ends, and the last chunk is `{}` with its `finish_reason`.

On a CPU there are no workers, and the engine thread runs every batch in turn, so here the batches come one after another. On GPUs the thinker and the talker are each on their device's worker and code2wav on its own, and their batches overlap.

## 11 mini-cesium: the same path, in virtual time

mini-cesium has no HTTP and no threads. It keeps only the loop between the scheduler and the engine, and replaces real time with a heap ordered by time:

```python
# docs/zero-to-cesium/code/mini_cesium.py (excerpt)
class Engine:
    def at(self, t: float, fn) -> None:
        """At virtual time t, do fn(engine): open a session, give a frame of microphone, report a batch done..."""
        heapq.heappush(self._timeline, (t, next(self._order), fn))

    def run(self, until: float = 600.0) -> None:
        while True:
            while self._timeline and self._timeline[0][0] <= self.now:
                heapq.heappop(self._timeline)[2](self)
            for b in sorted(self.sched.schedule(self.now), key=lambda b: b.due):
                self._launch(b)
            nxt = min(self._timeline[0][0] if self._timeline else INF, self.sched.wake or INF)
            if nxt == INF or nxt > until:
                return  # no input to come, no batch running, no batch held
            self.now = max(self.now, nxt)

    def _launch(self, b: Batch) -> None:
        stepper = self.steppers[b.stepper]
        worker = b.stepper if stepper.manifest.own_worker else "device"
        start = max(self.now, self.free.get(worker, 0.0))
        outputs = stepper.step(b.steps)
        took = stepper.seconds(len(b.steps), sum(max(len(s.tokens), 1) for s in b.steps))
        self.free[worker] = start + took
        self.batches += 1
        self.at(start + took, lambda e: e.sched.complete(b, outputs, took, e.now))
```

It matches the real engine one to one:

| Real cesium | mini-cesium |
|---|---|
| `Session.__init__` → `engine.open` → `Scheduler::open` | `engine.at(t, lambda e: e.sched.open(...))` |
| `Engine._launch` → `core.schedule` | `self.sched.schedule(self.now)` in `run` |
| A worker's queue and CUDA streams | `self.free[worker]`: when each worker is free again |
| `stepper.step` and its timing in `_run` | `stepper.step` plus `stepper.seconds` |
| `_report` → `core.complete` → `_launch` | A completion on the heap; after `complete`, `run` schedules again at once |
| `Session.hear` and SSE | The list `sched.events` |
| `_nap`: wait until a held batch is due | `self.sched.wake` counts in the next moment |

`complete` does the same three things: learn the time, write the outputs to the streams, record the new positions on the streams the client reads as events:

```python
# docs/zero-to-cesium/code/mini_cesium.py (excerpt)
    def complete(self, batch: Batch, outputs: list, seconds: float, now: float) -> None:
        self.busy[batch.stepper] = False
        tokens = sum(max(len(st.tokens), 1) for st in batch.steps)
        self.cost[batch.stepper].update(len(batch.steps), tokens, seconds)
        for step, out in zip(batch.steps, outputs):
            s = self.sessions.get(step.session)
            if s is None:
                continue  # aborted while it ran
            ...

    def _say(self, s: Session, stream: str, x, now: float) -> None:
        out = s.streams[stream]
        pos = out.push(x)
        if stream in s.pipeline.outputs:  # the client is the stream's last reader: hand it over, its cursor follows
            self.events.append((s.id, stream, pos, x, now))
            out.cursors[-1] = out.head
```

A spoken answer in mini-cesium (run from `docs/zero-to-cesium/code/`):

```python
from mini_cesium import Arena, Engine, Scheduler, Thinker, Talker, Vocoder, spoken, Clock, PLAYBACK_S, FRAME

e = Engine(Scheduler(Arena(4096)))
for s in (Thinker(), Talker(), Vocoder()):
    e.add(s)
e.at(
    0.0,
    lambda e: e.sched.open(
        0,
        spoken(),
        {"thinker": [1, 2, 3]},
        {"thinker": {"max_new": 20}},
        {"vocoder.audio": Clock(PLAYBACK_S, 1 / FRAME, lead=FRAME / 4)},
        e.now,
    ),
)
e.run()
for sid, stream, pos, x, t in e.sched.events[:6]:
    print(f"{t * 1e3:6.1f} ms  {stream:14} pos {pos}")
```

```text
  13.3 ms  thinker.text   pos 0
  26.4 ms  thinker.text   pos 1
  46.0 ms  thinker.text   pos 2
  65.6 ms  thinker.text   pos 3
  85.2 ms  thinker.text   pos 4
  96.2 ms  vocoder.audio  pos 0
```

The time is virtual, given by the fake models' cost functions, so every run is the same. The text comes first; the talker says one frame of codes for every token it reads, the vocoder decodes a step once it has 4 frames, and the first frame of audio comes out at 96 ms, well ahead of the playback time at 300 ms. Chapter 7 puts this together with EDF, holding a batch and the door, and runs the full experiments.

## 12 Compared: vLLM-Omni's way in and way out

| Hand-off | vLLM-Omni | cesium |
|---|---|---|
| A request enters the engine | `AsyncOmniEngine` → Orchestrator → stage 0's `StageEngineCoreClient`, over ZMQ to an EngineCore process | `Session` → `Engine.open`, a call into Rust with the lock held |
| Refusal when full | A full-duplex session over capacity gets a retryable error (`resource_exhausted`) | The door: `closing`, `sessions`, `broken`; for a session the world feeds also `memory`, `late`; always a 503 |
| A downstream stage starts | `_prewarm_async_chunk_stages` submits placeholder requests ahead, `WAITING_FOR_CHUNK` | The node exists from the moment the session opens, and can run once its input stream has positions |
| After a step | Each EngineCore's busy loop takes the next batch; outputs go downstream through connectors and to the client through the Orchestrator | The worker `complete`s with the lock held, dispatches the events and `_launch`es the next round at once |
| Ordering outputs | The Orchestrator orders outputs across stages | Each stream's positions are the order |

## 13 Summary and exercises

### 13.1 Summary

`api.chat` checks the request and tokenizes it; `_request` hands it to `Served.chat` in `assembly.py`, which checks the context and lets the pipeline's own function (`_qwen3_omni_request`) translate it into a pipeline, prompts, sampling, clocks and conds. `Session` opens the session as it is made; `Scheduler::open` first `build`s, then `admit`s; an error from `build` is a 400, and a refusal from `admit` becomes a 503 through `front._refused`. The engine thread's `_launch` calls `schedule` with the lock held and puts each stepper's batch on its worker's queue. The worker `_run`s it on its own CUDA streams, timing it with the sync included. `_report` calls `complete` with the lock held: the cost model learns the time, the outputs are written back to the streams, the new elements on the streams the client reads become events with their clock times, and the worker `_launch`es the next round itself. The events go back to the event loop with one `call_soon_threadsafe` per round, `_run` turns them into text and PCM, and `stream` wraps them as SSE. `Session.close` leaves one line in the log, and aborts the session when the client disconnects. The small Qwen3-Omni on a CPU shows the whole of it: the text first, the talker waiting for hidden states, the pieces of sound growing from short to long.

### 13.2 Exercises

1. `api.py` does not know Qwen3-Omni. How does it get the talker's prompt and the voice?
2. In `Session.__init__`, why must `engine.open` and `server.held[self.id] = self` happen in the same run of the event loop?
3. Why does the timing in `Engine._run` include `_sync`? Without it, what would the cost model learn?
4. Why does `_report` call `_dispatch` with the lock held? Which are the "two threads" of its comment?
5. In the output of `journey.py`, why does the first talker batch come after the thinker's second step and not after its first?
6. Change `max_tokens` in `journey.py` to 1. What do you expect the output to look like? Run it and check.
7. vLLM-Omni's Orchestrator has to order outputs across stages. Why does cesium need no such component?

## References

- [cesium `python/cesium/engine.py`](https://github.com/justkyriecai/cesium/blob/main/python/cesium/engine.py)
- [cesium `python/cesium/assembly.py`](https://github.com/justkyriecai/cesium/blob/main/python/cesium/assembly.py)
- [cesium `core/src/sched/door.rs`, `tick.rs`, `complete.rs`, `node.rs`](https://github.com/justkyriecai/cesium/tree/main/core/src/sched)
- [cesium `tests/serving/test_server_qwen3_omni.py`: spoken answers on the small Qwen3-Omni](https://github.com/justkyriecai/cesium/blob/main/tests/serving/test_server_qwen3_omni.py)
- [vLLM-Omni `vllm_omni/engine/orchestrator.py`](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/engine/orchestrator.py)
- [Starlette: StreamingResponse and the test client](https://www.starlette.io/responses/#streamingresponse)
