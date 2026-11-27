# 第 3 章 一个会话的旅程（代码走读）

上一章按七站讲了一个会说话的回答怎样走完 cesium。这一章沿着同一条路读代码：每一站给出入口函数和关键的几行，把站与站之间的交接点讲清楚。调度器内部的排序和装 batch 留给第 4 章，这里只看它的入口和出口。

读完以后，我们在 CPU 上用一个随机初始化的小 Qwen3-Omni 把整条路真的走一遍：真实的 HTTP 服务器、真实的门、真实的调度器，只是模型很小。

## 1 本章学习目标

完成本章学习后，你将能够：

1. 从 `api.chat` 出发，追踪一个请求被翻译成会话的全过程。
2. 读懂 `Session` 的构造，说明拒绝为什么能变成一个干净的 503。
3. 找到引擎线程、worker 线程和调度器之间的三个交接点：`_launch`、`_run`、`_report`。
4. 读懂 `complete` 怎样把一步的输出写回流、产生事件，并触发下一轮。
5. 在 CPU 上跑通一个会说话的回答，读懂每个 batch 和每个 SSE chunk 的先后。

## 2 定位源码

| 站 | 文件 | 入口 |
|---|---|---|
| 1 HTTP | `python/cesium/api.py` | `chat`、`_request` |
| | `python/cesium/assembly.py` | `_qwen3_omni_request` |
| 2 门 | `python/cesium/server.py` | `Session.__init__` |
| | `python/cesium/engine.py` | `Engine.open` |
| | `core/src/sched/door.rs` | `Scheduler::open`、`admit` |
| | `python/cesium/front.py` | `_refused` |
| 3 调度 | `python/cesium/engine.py` | `Engine.step`、`_launch` |
| | `core/src/sched/tick.rs` | `Scheduler::schedule`、`pack` |
| 4 运行 | `python/cesium/engine.py` | `Worker._loop`、`Engine._run` |
| 5 完成 | `python/cesium/engine.py` | `Engine._report` |
| | `core/src/sched/complete.rs` | `complete`、`apply`、`emit` |
| 6 交付 | `python/cesium/server.py` | `_events_from_engine`、`_deliver`、`Session.__anext__` |
| | `python/cesium/api.py` | `_run`、`chat` 里的 `stream` |
| 7 结束 | `python/cesium/server.py` | `Session.close` |

## 3 第一站：`api.chat` 与 `_request`

```python
# python/cesium/api.py（节选）
async def chat(server: Server, request: Request):
    body = await request.json()
    # 解码、重采样客户端送来的音频和图片：放到线程里做，别的流不受影响
    messages, media = await asyncio.to_thread(_media, server, body.get("messages"))
    if "audio" in (body.get("modalities") or []):
        ...  # 检查模型会不会说话、格式、音色；没有 system 提示就加上模型默认的
        voice = next((n for n in server.voices if n.lower() == want.lower()), None)
    text = server.tok.chat(messages, add_generation_prompt=True)
    prompt = server.tok.encode(text)
    try:
        submission = _request(server, prompt, body, voice, media)
    except ValueError as e:
        return refuse(str(e))
    opened = Session(server, *submission)
    ...
```

HTTP 层只做三件事：检查请求、套模板分词、调用 `_request`。`_request` 处理采样参数和上下文长度，然后把会说话的请求交给流水线自己的组装函数：

```python
# python/cesium/api.py（节选）
def _request(server, prompt, body, voice, media=()) -> tuple:
    """What one chat or completion opens to the engine; raises ValueError before anything is sent."""
    sampling = _sampling(body, server.eos)
    ...
    if len(prompt) + sampling["max_new"] > limit:
        raise TooLong(f"prompt ({len(prompt)}) plus max_tokens ({sampling['max_new']}) exceeds the context of {limit}")
    if voice is not None:
        return server.omni_request(pipeline_, prompt, sampling, voice, inputs, grids)
    lm = _lm(pipeline_)
    return pipeline_, {lm: ("tokens", prompt)}, {lm: sampling}, None, ..., inputs
```

`server.omni_request` 是在 `assembly.py` 里按流水线装上去的，`api.py` 不认识 Qwen3-Omni。Qwen3-Omni 的版本：

```python
# python/cesium/assembly.py（节选）
def _qwen3_omni_request(server, pipeline_, prompt, sampling, voice, inputs, grids) -> tuple:
    """Qwen3-Omni: the talker hears the user turns (each from its <|im_start|> to the next) and then the
    answer; its prompt is those positions and the nine the thinker adds around the first token."""
    start, user = server.turns
    marks = [i for i, t in enumerate(prompt) if t == start] + [len(prompt)]
    spans = [x for a, b in zip(marks, marks[1:]) if a + 1 < len(prompt) and prompt[a + 1] == user for x in (a, b)]
    heard = sum(b - a for a, b in zip(spans[::2], spans[1::2])) + 9
    ...
    t, k, w = server.lm.manifest.name, server.talker.manifest.name, server.wav.manifest.name
    return (
        server.omni_pipeline,  # 流水线
        {t: ("tokens", prompt), k: ("tokens", [-1] * heard)},  # 提示词，按节点
        {t: {**sampling, "max_new": max(2, sampling["max_new"])}, k: talker},  # 采样参数，按节点
        {f"{w}.audio": server.playback()},  # 时钟，按流
        {t: ("tokens", [*prompt[-3:], *spans]), k: ("tokens", [server.talker.speakers[voice.lower()]])},  # 条件
        None,  # 输入
    )
```

这就是上一章那张六行表的出处。`spans` 是用户每一轮对话在 prompt 里的起止位置，`heard` 是 talker 要听的位置数：用户的几轮，加上 thinker 在回答开头加的 9 个向量。talker 的提示词就是 `heard` 个 `-1`。thinker 的条件告诉它哪些位置的隐状态要写进 `thinker.hidden`；talker 的条件是音色对应的编码 token。

## 4 第二站：门

### 4.1 `Session`：先打开，再回答

```python
# python/cesium/server.py（节选）
class Session:
    """A session as the server holds it: opened at the door, read as its events come, let go of with its reader.

    Making one opens it, and the door may refuse it (`Refused`): then nothing was started and nothing is held,
    which is why a session is opened before its answer is begun, while a refusal can still be the answer."""

    def __init__(self, server, pipeline_, prompts, sampling=None, clocks=None, conds=None, inputs=None, lag=0):
        self.server, self.pipeline, self.prompts, self.sampling = server, pipeline_, prompts, sampling or {}
        self.events: asyncio.Queue = asyncio.Queue()
        self.clocks: dict[str, Clock] = dict(clocks or {})
        self.began, self.positions, self.late = time.monotonic(), 0, 0
        server.loop = asyncio.get_running_loop()  # where the engine's events are delivered
        # Opened and held in one turn of the loop: its first event is delivered on a later one, and finds it.
        self.id = server.engine.open(pipeline_, prompts, sampling, clocks, conds=conds, inputs=inputs)
        server.held[self.id] = self
        self.open = True
```

`engine.open` 抛出 `Refused` 时，`Session` 还没登记到 `server.held`，也没有任何字节发给客户端。异常一路传到 Starlette，被 `front.py` 注册的处理器接住：

```python
# python/cesium/front.py（节选）
async def _refused(_: Request, refused: Refused) -> JSONResponse:
    # 503, as vLLM and SGLang answer a full queue: the client, or the balancer before it, tries another server.
    return JSONResponse({"error": refusal(refused.args[0])}, status_code=503)
```

注释里那句「Opened and held in one turn of the loop」说的是一个时序细节：`open` 和登记在事件循环的同一次执行里完成，引擎线程产生的第一个事件要等到事件循环的下一次执行才会被投递，那时 `server.held` 里已经有这个会话了，事件不会丢。

### 4.2 `Engine.open` 与 `Scheduler::open`

```python
# python/cesium/engine.py（节选）
    def open(self, pipeline, prompts, sampling=None, clocks=None, on_event=None, conds=None, inputs=None) -> int:
        clocks = {s: c.ns() for s, c in (clocks or {}).items()}
        with self.wake:
            if self.broken:
                raise Refused("broken")
            self.core.open(self.next_id, pipeline.to_dict(), prompts, sampling or {}, clocks,
                           conds or {}, time.monotonic_ns(), inputs or {})
            session = self.next_id
            self.next_id += 1
            ...
            self.wake.notify()
        return session
```

`self.wake` 是一个条件变量，它的锁就是保护调度器的那把锁。`open` 持锁调用 Rust，返回前 `notify` 一下，正在等待的引擎线程醒来，开始调度这个新会话。

```rust
// core/src/sched/door.rs（节选）
    pub fn open(&mut self, id: SessionId, pipeline: Pipeline, prompts: ..., sampling: ..., clocks: ...,
                conds: ..., now_ns: u64, inputs: ...) -> Result<(), NotOpened> {
        let session = self.build(pipeline, prompts, sampling, clocks, conds, now_ns, inputs)?;
        if let Err(why) = self.admit(&session) {
            self.counts.refused[why as usize] += 1;
            return Err(NotOpened::Refused(why));
        }
        self.counts.opened += 1;
        self.sessions.insert(id, session);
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
            // 世界还在喂的会话：它将来要的页现在必须够，加上它以后一轮必须来得及（第 6 章）
            ...
        }
        Ok(())
    }
```

`build` 失败是 `NotOpened` 的另一种，Python 那边变成 `ValueError`；`admit` 失败变成 `Refused`。两种错误的区分很重要：前者是请求的问题，换一台服务器也没用，是 400；后者是这台服务器此刻的问题，换一台或者等一会儿就好，是 503。`order` 记下会话进门的先后，截止时间相同时按它排。

## 5 第三站：调度的入口

引擎线程的循环很短：

```python
# python/cesium/engine.py（节选）
    def run(self, stop: threading.Event) -> None:
        while not stop.is_set():
            if self.step():
                continue
            with self.wake:
                self.wake.wait(timeout=self._nap() if len(self.core) == 0 or self.workers else min(0.001, self._nap()))

    def _launch(self) -> list:
        """With the lock held: what the scheduler would run now, handed to the workers when there are workers."""
        batches = self.core.schedule(time.monotonic_ns())
        self._dispatch(self.core.events())
        if self.workers:
            self.flying += len(batches)
            for batch in batches:
                self.workers[batch.stepper].put(batch)
        return batches
```

`step` 持锁调用 `_launch`：问调度器现在该跑什么，把调度本身产生的事件（比如某个会话因为等不到提示词而失败）分发出去，再把 batch 放进对应 worker 的队列。有 worker 时，引擎线程自己不跑 batch，放完就去等；等的时间由 `_nap` 决定：如果调度器攒着一个 batch，就等到它该发的时刻，否则最多等 50 毫秒。

`schedule` 在 Rust 里：

```rust
// core/src/sched/tick.rs（节选）
    pub fn schedule(&mut self, now_ns: u64) -> Vec<Batch> {
        // 输入关了却等不到提示词的节点：会话失败
        for (id, why) in starved { self.fail(id, why); }
        // 输入关了、话也说完了的节点：结束
        for (id, n) in settled { self.finish(id, n); }
        // 读流的节点说完了上一段：取下一个元素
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

每个 stepper 调一次 `pack`，最多得到一个 batch。`pack` 开头一句 `if self.steppers[stepper].busy { return None; }`：这个 stepper 已经有 batch 在跑，这一轮就跳过它。`pack` 的其余部分是第 4 章的主角。

## 6 第四站：worker

```python
# python/cesium/engine.py（节选）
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

    def _loop(self) -> None:
        with contextlib.ExitStack() as current:
            for s in self.cuda_streams:
                current.enter_context(torch.cuda.stream(s))
                torch.zeros(1, device=s.device)  # 线程第一次碰设备要建上下文：在这里付掉，不算在第一个 batch 上
                torch.cuda.synchronize(s.device)
            while True:
                self.engine._run(self.batches.get(), self.cuda_streams)
```

一个 worker 是一个线程、一个队列，和每张卡上一条 CUDA stream。`Engine.add` 注册 stepper 时决定它用哪个 worker：声明了 `own_worker` 的，单独起一个；否则用它所在那张卡的 worker。`add` 里还有一道检查：

```python
# python/cesium/engine.py（节选）
            if m.own_worker:
                if m.kv_page_bytes or m.state_pages or m.emit:
                    raise ValueError(f"{m.name} holds arena pages in its steps and cannot run on a worker of its own")
                self.workers[sid] = Worker(self, m.name)
```

上一章说的安全条件，在这里变成了一行 `raise`。

`_run` 跑一个 batch：

```python
# python/cesium/engine.py（节选）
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

三个细节：`_drop_ended` 先让 stepper 丢掉已经结束的会话（在这个线程上做，所以不会和 `step` 撞在一起）；`_sync` 只等这个 worker 自己的 stream，别的 worker 照跑；模型抛出的异常不会让引擎停下，它作为这个 batch 的结果报回去，batch 里的会话失败，别的会话不受影响。

计时包括了同步，所以 `elapsed` 是这个 batch 在 GPU 上真正花的时间，代价模型学的就是它。

## 7 第五站：完成

```python
# python/cesium/engine.py（节选）
    def _report(self, batch, outputs, elapsed: float, worker: bool = True) -> None:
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

这是整个引擎里最关键的十几行。worker 持锁把结果交给调度器，分发事件，然后**自己调用 `_launch`**：刚才释放出来的工作，在同一次持锁里就被排了出去，交给相应的 worker。thinker 的 worker 跑完一步，可能顺手就把 talker 的下一步交给了 `cuda:1` 的 worker。

`complete` 在 Rust 里：

```rust
// core/src/sched/complete.rs（节选）
    pub fn complete(&mut self, batch: u64, outputs: Vec<StepOutput>, elapsed_s: f64) -> Result<(), String> {
        let l = self.batches.remove(&batch).ok_or("unknown batch")?;
        self.steppers[l.stepper].busy = false;
        let ran = &mut self.steppers[l.stepper];
        // ……按程序跑的 chunk batch 记在它的程序上；其余的交给代价模型
        let ran_as = ran.as_run(l.resource);
        ran.cost.update(ran_as, elapsed_s);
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
```

先清掉 `busy`，再让代价模型学这个 batch 的耗时，然后逐步应用输出。`apply` 把输出交给节点自己的那一种前进方式（`Autoregressive::apply`、`Window::apply`、`Denoise::apply`），它们把 token、页或字节推进输出流；再推进输入流上的游标，归还丢弃的元素的页；最后调用 `emit`：

```rust
// core/src/sched/complete.rs（节选）
    fn emit(&mut self, id: SessionId) {
        let session = self.sessions.get_mut(&id).unwrap();
        for &o in &session.pipeline.outputs {
            let client = session.pipeline.readers(o).count();   // 客户端是这条流的最后一个读者
            let s = &mut session.streams[o];
            let elems: Vec<ElementOut> = s.read(client).map(...).collect();
            if let Some(last) = elems.last() {
                dropped.extend(s.advance(client, last.pos + last.len, 0));
            }
            for element in elems {
                self.events.push(Made {
                    due: s.clock.map(|c| c.time_ns(element.pos)),
                    opened: (element.pos == 0).then_some(session.arrival),
                    event: Event::Output { session: id, stream: ..., element },
                });
            }
        }
        if session.nodes.iter().all(NodeState::done) {
            // 所有节点都结束了：会话从表里删掉，发出 Finished
        }
    }
```

客户端在流水线里也是一个读者，排在所有节点之后。`emit` 把客户端读的每条流上的新元素变成事件，客户端的游标跟着前进。每个事件带着它的时钟时间（`due`）；事件被读走时，调度器拿它和当时的时间比，把迟到计进 `count.rs` 的计数里。第一个位置的事件还带着会话打开的时刻，首音延迟就是从这里算出来的。

## 8 第六站：事件回到客户端

```python
# python/cesium/server.py（节选）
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

`_events_from_engine` 在持锁的 worker 线程上被调用，它只做一件事：把这一轮的事件整包交给事件循环。`_deliver` 在事件循环线程上把事件分给各个 `Session`，放进它们的队列。

`api._run` 读这个队列，把事件变成文字和声音：

```python
# python/cesium/api.py（节选）
async def _run(server, request, session, body):
    """Drive one generation; yields (delta_text, finish_reason | None, tokens so far, pcm | None)."""
    text = session.pipeline.outputs[0].name
    c = Completion(server, _stops(body))
    how = "aborted"
    try:
        async for e in session:
            if e.kind == "output" and e.stream != text:
                yield "", None, c.tokens, e.data  # 声音：PCM 字节
                if await request.is_disconnected():
                    return
            elif e.kind == "output":
                token = e.data[0]
                ...
                delta = c.push(token)  # 增量解码：一个 token 不一定是一个完整的字
                if delta:
                    yield delta, None, c.tokens, None
            elif e.kind == "finished":
                ...
    finally:
        session.close(how)
```

`chat` 里的 `stream` 再把它们包成 SSE：

```python
# python/cesium/api.py（节选）
        async def stream():
            yield _sse(chunk({"role": "assistant", "content": ""}, None))
            async for delta, f, _, pcm in _run(server, request, opened, body):
                if delta:
                    yield _sse(chunk({"audio": {"id": aid, "transcript": delta}}, None, "text"))
                if pcm is not None:
                    header = wav_header(server.sample_rate, data_bytes=len(pcm)) if fmt == "wav" else b""
                    yield _sse(chunk({"audio": {"id": aid, "data": encode(pcm, header)}}, None, "audio"))
            yield _sse(chunk({}, finish))
            yield b"data: [DONE]\n\n"
```

## 9 第七站：`Session.close`

```python
# python/cesium/server.py（节选）
    def close(self, how: str = "aborted") -> None:
        if self.open:
            self.open = False
            self.server.held.pop(self.id, None)
            if not self.over:
                self.server.engine.abort(self.id, how)
                self.events.put_nowait(Closed("closed", self.id, how))
            sessions.info(json.dumps({"session": self.id, "request": self.request, "pipeline": self.server.pipeline,
                                      "seconds": ..., "positions": self.positions, "late": self.late,
                                      "slipped": self.slipped, "ended": self.over or how}))
            self.server.rest()

    __del__ = close
```

正常结束时 `self.over` 已经是 `"finished"`，不需要中止引擎里的会话，只留一行日志。客户端断开时 `_run` 的 `finally` 调用 `close("aborted")`，引擎中止会话、归还它的页。最后一行 `__del__ = close`：没有人再引用这个 `Session` 时，Python 回收它，回收时同样会放开它。

## 10 跑一跑：一个会说话的回答走完全程

[`code/journey.py`](../code/journey.py) 用 cesium 测试里那个随机初始化的小 Qwen3-Omni（`tests/support/qwen3_omni.py`）起一个真实的 `Server`，挂上真实的 `create_app`，用 Starlette 的测试客户端发一个流式的、要语音的 chat 请求。它在引擎的 `on_batch` 上挂了一个监听，记下每个 batch；同时记下每个 SSE chunk 到达的时刻。在仓库根目录下运行（需要源码，因为 `tests/` 不在 wheel 里）：

```bash
python docs/zero-to-cesium/code/journey.py
```

输出（省略了 transformers 的警告；时间在不同机器上会不同）：

```text
thinker   autoregressive                                      -> thinker.text, thinker.hidden
talker    autoregressive                   <- thinker.hidden  -> talker.codes
code2wav  stride 25, lookback 25, first 1  <- talker.codes    -> code2wav.audio
outputs   thinker.text, code2wav.audio

    1.6 ms  sse    {'role': 'assistant', 'content': ''}
    2.9 ms  batch  thinker   sessions=[3] 1.8 ms
    3.3 ms  sse    text 't158'
    4.1 ms  batch  thinker   sessions=[3] 1.1 ms
    4.3 ms  sse    text ' t189'
    6.4 ms  batch  talker    sessions=[3] 2.4 ms
    7.2 ms  batch  thinker   sessions=[3] 0.7 ms
    7.4 ms  sse    text ' t123'
    9.0 ms  batch  talker    sessions=[3] 1.8 ms
   10.3 ms  batch  code2wav  sessions=[3] 1.3 ms
   10.5 ms  sse    audio 10 samples
   11.3 ms  batch  thinker   sessions=[3] 1.0 ms
   11.6 ms  sse    text ' t123'
   13.1 ms  batch  talker    sessions=[3] 1.8 ms
   14.5 ms  batch  code2wav  sessions=[3] 1.3 ms
   14.8 ms  sse    audio 16 samples
   15.6 ms  batch  thinker   sessions=[3] 1.2 ms
   15.9 ms  sse    text ' t123'
   17.7 ms  batch  talker    sessions=[3] 2.0 ms
   19.4 ms  batch  talker    sessions=[3] 1.6 ms
   21.0 ms  batch  code2wav  sessions=[3] 1.6 ms
   21.3 ms  sse    audio 32 samples
   23.0 ms  batch  talker    sessions=[3] 2.0 ms
   24.6 ms  batch  talker    sessions=[3] 1.6 ms
   26.3 ms  batch  talker    sessions=[3] 1.6 ms
   27.9 ms  batch  code2wav  sessions=[3] 1.6 ms
   28.1 ms  sse    audio 48 samples
   28.5 ms  sse    {}
```

会话编号是 3，因为服务器启动时用两个会话预热过（`server.warm`）。模型的权重是随机的，所以文字是没有意义的 token，声音是噪声；但每一行都是真实的组件在做真实的事：

- **SSE 先发了一个空的开头**，这时会话已经打开，门已经放行。
- **thinker 先跑两步**：第一步是 prompt，第二步是第一个 decode。每一步之后马上有一个文字 chunk，文字是流式的。
- **talker 在 thinker 第二步之后才开始**：它的提示词是等 `thinker.hidden` 的占位符，要等 thinker 把用户那几轮的隐状态和回答开头的几个向量都写出来。
- **code2wav 拿到编码就解**：第一段声音（10 个采样点，小模型的帧很短）在 10.5 毫秒到达客户端。此后的段落越来越长，这是 `first=1` 的窗口在翻倍。
- **thinker 说完以后**（第 5 个 token），talker 还在继续说完它的最后几帧，code2wav 解完最后一段，会话结束，最后一个 chunk 是 `{}` 加上 `finish_reason`。

在 CPU 上没有 worker，所有 batch 由引擎线程依次跑，所以这里的 batch 一个接一个。在 GPU 上，thinker 和 talker 各在自己卡的 worker 上，code2wav 在自己的 worker 上，三者的 batch 会重叠。

## 11 mini-cesium：同一条路，虚拟的时间

mini-cesium 没有 HTTP、没有线程，只保留调度器和引擎之间的那个循环，用一个按时间排序的堆代替真实的时间：

```python
# docs/zero-to-cesium/code/mini_cesium.py（节选）
class Engine:
    def at(self, t: float, fn) -> None:
        """在虚拟时刻 t 做 fn(engine)：开一个会话、给一帧麦克风、报告一个 batch 跑完了……"""
        heapq.heappush(self._timeline, (t, next(self._order), fn))

    def run(self, until: float = 600.0) -> None:
        while True:
            while self._timeline and self._timeline[0][0] <= self.now:
                heapq.heappop(self._timeline)[2](self)
            for b in sorted(self.sched.schedule(self.now), key=lambda b: b.due):
                self._launch(b)
            nxt = min(self._timeline[0][0] if self._timeline else INF, self.sched.wake or INF)
            if nxt == INF or nxt > until:
                return
            self.now = max(self.now, nxt)

    def _launch(self, b: Batch) -> None:
        stepper = self.steppers[b.stepper]
        worker = b.stepper if stepper.manifest.own_worker else "device"
        start = max(self.now, self.free.get(worker, 0.0))
        outputs = stepper.step(b.steps)
        took = stepper.seconds(len(b.steps), sum(max(len(s.tokens), 1) for s in b.steps))
        self.free[worker] = start + took
        self.at(start + took, lambda e: e.sched.complete(b, outputs, took, e.now))
```

和真实引擎一一对应：

| 真实的 cesium | mini-cesium |
|---|---|
| `Session.__init__` → `engine.open` → `Scheduler::open` | `engine.at(t, lambda e: e.sched.open(...))` |
| `Engine._launch` → `core.schedule` | `run` 里的 `self.sched.schedule(self.now)` |
| worker 队列和 CUDA stream | `self.free[worker]`：每个 worker 什么时候空出来 |
| `_run` 里的 `stepper.step` 和计时 | `stepper.step` 加上 `stepper.seconds` |
| `_report` → `core.complete` → `_launch` | 堆里的一个完成事件；`complete` 之后 `run` 立刻再 `schedule` |
| `Session.hear` 和 SSE | `sched.events` 列表 |
| `_nap`：等到攒着的 batch 该发的时刻 | `self.sched.wake` 参与计算下一个时刻 |

`complete` 也是同样的三件事：学习耗时、把输出写进流、把客户端读的流上的新位置记成事件：

```python
# docs/zero-to-cesium/code/mini_cesium.py（节选）
    def complete(self, batch: Batch, outputs: list, seconds: float, now: float) -> None:
        self.busy[batch.stepper] = False
        tokens = sum(max(len(st.tokens), 1) for st in batch.steps)
        self.cost[batch.stepper].update(len(batch.steps), tokens, seconds)
        for step, out in zip(batch.steps, outputs):
            s = self.sessions.get(step.session)
            if s is None:
                continue  # 跑的时候被取消了
            ...

    def _say(self, s: Session, stream: str, x, now: float) -> None:
        out = s.streams[stream]
        pos = out.push(x)
        if stream in s.pipeline.outputs:  # 客户端是这条流的最后一个读者：交给它，它的游标跟上
            self.events.append((s.id, stream, pos, x, now))
            out.cursors[-1] = out.head
```

在 mini-cesium 里跑一个会说话的回答（在 `docs/zero-to-cesium/code/` 下运行）：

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

时间是虚拟的，由假模型的代价函数给出，所以每次运行都一样。文字先出；talker 每读一个 token 说一帧编码，vocoder 攒够 4 帧解一步，第一帧音频在 96 毫秒出来，离 300 毫秒的播放时刻还有余量。第 7 章会把它和 EDF、攒批、门组合起来，跑完整的实验。

## 12 对照：vLLM-Omni 的入口和出口

| 交接点 | vLLM-Omni | cesium |
|---|---|---|
| 请求进入引擎 | `AsyncOmniEngine` → Orchestrator → 阶段 0 的 `StageEngineCoreClient`，经 ZMQ 到 EngineCore 进程 | `Session` → `Engine.open`，持锁调用 Rust |
| 满载时拒绝 | 全双工会话超出容量时返回可重试的错误（`resource_exhausted`） | 门：`closing`、`sessions`；对世界在喂的会话还有 `memory`、`late`，一律 503 |
| 下游阶段开始 | `_prewarm_async_chunk_stages` 预先提交占位请求，`WAITING_FOR_CHUNK` | 节点在打开时就在，输入流上有位置就可跑 |
| 一步跑完以后 | 每个 EngineCore 的忙循环取下一批；输出经连接器给下游，经 Orchestrator 给客户端 | worker 持锁 `complete`，分发事件，立刻 `_launch` 下一轮 |
| 输出排序 | Orchestrator 负责跨阶段的输出排序 | 每条流的位置本身就是顺序 |

## 13 总结与测试题

### 13.1 课程总结

`api.chat` 检查请求、分词，由 `_request` 和流水线自己的组装函数（`_qwen3_omni_request`）翻译成流水线、提示词、采样参数、时钟和条件。`Session` 在构造时打开会话，`Scheduler::open` 先 `build` 再 `admit`，`build` 的错误是 400，`admit` 的拒绝经 `front._refused` 变成 503。引擎线程的 `_launch` 持锁调用 `schedule`，把每个 stepper 的 batch 放进 worker 的队列；worker 在自己的 CUDA stream 上 `_run`，计时包括同步；`_report` 持锁调用 `complete`，代价模型学习耗时，输出写回流，客户端读的流上的新元素变成带时钟时间的事件，然后 worker 自己 `_launch` 下一轮。事件每轮一次 `call_soon_threadsafe` 回到事件循环，由 `_run` 变成文字和 PCM，再包成 SSE。`Session.close` 留下一行日志，客户端断开时中止会话。在 CPU 上跑的小 Qwen3-Omni 展示了文字先出、talker 等隐状态、声音段落由短变长的全过程。

### 13.2 测试题

1. `api.py` 不认识 Qwen3-Omni，它是怎样拿到 talker 的提示词和音色的？
2. `Session.__init__` 里，为什么 `engine.open` 和 `server.held[self.id] = self` 必须在事件循环的同一次执行里完成？
3. `Engine._run` 的计时为什么要包括 `_sync`？如果不包括，代价模型会学到什么？
4. `_report` 里为什么要在持锁的状态下调用 `_dispatch`？注释里说的「两个线程」是哪两个？
5. 在 `journey.py` 的输出里，第一个 talker 的 batch 为什么出现在 thinker 第二步之后，而不是第一步之后？
6. 把 `journey.py` 的 `max_tokens` 改成 1，你预期输出会怎样变化？跑一下验证。
7. vLLM-Omni 的 Orchestrator 要负责跨阶段的输出排序，cesium 为什么不需要这样一个组件？

## 参考资料

- [cesium `python/cesium/engine.py`](https://github.com/justkyriecai/cesium/blob/main/python/cesium/engine.py)
- [cesium `core/src/sched/door.rs`、`tick.rs`、`complete.rs`](https://github.com/justkyriecai/cesium/tree/main/core/src/sched)
- [cesium `tests/serving/test_server_qwen3_omni.py`：小 Qwen3-Omni 上的会说话的回答](https://github.com/justkyriecai/cesium/blob/main/tests/serving/test_server_qwen3_omni.py)
- [vLLM-Omni `vllm_omni/engine/orchestrator.py`](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/engine/orchestrator.py)
- [Starlette：StreamingResponse 与测试客户端](https://www.starlette.io/responses/#streamingresponse)
