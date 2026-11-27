# Chapter 3 A Session's Journey

The four data structures of the last chapter stood still. This chapter sets them moving: we follow one request from the moment a client sends it over HTTP to the moment the last piece of sound reaches the client, and look at which components it passes through and what each of them decides.

The request we follow is a spoken answer: a client asks Qwen3-Omni a question and wants the answer as text and as speech, streamed. Of the sessions cesium serves, it takes the longest path, through all three models. A full-duplex call takes a different path, which is Chapter 6's.

## 1 Learning objectives

After this chapter you will be able to:

1. Name the seven stops a spoken answer makes from request to end, and the thread each stop runs on.
2. Explain how a chat request is translated into a pipeline, prompts, sampling parameters and a clock.
3. Explain why a session is opened before its answer begins, and why a refused session leaves nothing behind.
4. Describe how a batch is scheduled, run on a worker and completed, and what "a worker that finishes schedules the next round itself" means.
5. Explain how the engine's events become the SSE a client receives.
6. Count, for the same answer served by vLLM-Omni, how many processes and how many schedulers the request crosses.

## 2 The whole picture

A spoken answer makes seven stops:

| Stop | Where | What it does |
|---|---|---|
| 1 HTTP | `api.py` and `assembly.py`, event loop thread | Parses the request, turns the conversation into tokens, translates it into a session |
| 2 Door | `server.py` → `engine.py` → `sched/door.rs` | Opens the session, or refuses it |
| 3 Schedule | `sched/tick.rs`, engine thread or a worker thread | Packs one batch per stepper |
| 4 Run | `Worker` in `engine.py`, one thread per device | Runs the stepper's `step` on the GPU |
| 5 Complete | `sched/complete.rs` | Writes the outputs back to the streams, learns how long the step took, makes events |
| 6 Deliver | `server.py` → `api.py` | Hands the events back to the event loop, where they become SSE for the client |
| 7 End | `Session.close` in `server.py` | Ends the session, gives everything back, leaves one line in the log |

Stops 3 to 5 repeat many times: every token the thinker makes, every frame of codes the talker makes and every piece of sound code2wav decodes is one more round.

<div align="center">
    <img src="./images/3-1-a-sessions-journey.svg" alt="The seven stops of a spoken answer" width="800">
<p><em>Figure 1. The seven stops of a spoken answer</em></p>
</div>

The server itself is six files, each with one job:

| File | Lines | What it is |
|---|---:|---|
| `front.py` | 363 | What every server has whatever it serves: the refusal's shape, `/health`, `/ready`, `/metrics`, the request's name, the API key, how a server leaves |
| `server.py` | 434 | `Server` (the checkpoint's steppers on one engine) and `Session` (a session as the server holds it) |
| `api.py` | 582 | The OpenAI-compatible API: the routes, and the text the server writes back, including streamed audio |
| `calls.py` | 487 | Full-duplex calls whatever their wire, and the WebSocket handler of `/v1/realtime` |
| `rtc.py` | 403 | WebRTC, the wire a browser calls over (`/v1/realtime/calls`) |
| `assembly.py` | 432 | What a server of each pipeline is made of (`Served`), and how a chat is opened as a session |

`api.py`, `calls.py` and `rtc.py` stand on `server.py`, which imports none of them. A spoken answer passes through `api.py`, `assembly.py`, `server.py` and `front.py`; calls and WebRTC are Chapter 6's.

cesium is **one process**. (There is one exception: MiniMax-H3 spread over several devices runs a worker process per device, `python/cesium/worker.py`; the scheduler stays in the main process, and there is still only one.) The process has three kinds of thread:

- **The event loop thread**: Starlette and asyncio, handling every HTTP and WebSocket connection. It never touches the GPU and makes no scheduling decision.
- **The engine thread**: the loop of `Engine.run`. While no batch is running, it is the one that calls the scheduler.
- **Worker threads**: one per device, each with its own CUDA stream on every device. A stepper that declares `own_worker`, like the vocoder, gets a worker of its own besides. A worker that finishes a batch calls the scheduler once itself.

The scheduler is a single Rust object, and every thread holds the same lock while it calls it. So there is one scheduler, and at any moment it sees the full state of every session.

## 3 Stop 1: translating the request into a session

The client sends an OpenAI-style chat request:

```json
{
  "messages": [{"role": "user", "content": "Tell me a story about a clock"}],
  "modalities": ["text", "audio"],
  "audio": {"voice": "Ethan", "format": "wav"},
  "stream": true
}
```

`chat` in `api.py` first does the HTTP layer's work: it checks that this model can speak, that the voice exists and that the format is one it writes; it applies the model's chat template to the messages and tokenizes the text. If any of this is wrong, it answers 400 at once, and the engine never sees the request.

Then the request is translated into the six things a session needs, which is what the last chapter meant by "a session says what it means by name". The translation is `Served.chat` in `assembly.py`: it checks that the prompt and the answer fit the model's context, and hands a spoken answer to the function the pipeline's catalog row installed, for Qwen3-Omni `_qwen3_omni_request`:

| What | In a Qwen3-Omni answer |
|---|---|
| Pipeline | `qwen3_omni()`: thinker → talker → code2wav |
| Prompts (by node) | thinker: the conversation's tokens; talker: a row of `-1`, each waiting for one page of `thinker.hidden` |
| Sampling (by node) | thinker: temperature, the most tokens it may make; talker: its own sampling |
| Clocks (by stream) | `code2wav.audio`: the player's clock |
| Conds (by node) | talker: the voice; thinker: where the user turns sit in the prompt, which is what the talker has to hear |
| Inputs (by stream) | Only when the request carries audio or images |

The talker's prompt is all placeholders, and this is worth noticing. The talker has to "hear" what the user said, and what it hears is the thinker's hidden states as the thinker reads the user turns. The thinker has not computed them yet, so the talker's prompt holds only `-1`; once the thinker has read its prompt and written the hidden states page by page into `thinker.hidden`, the talker can start. The dependency between the two models is said entirely by a stream.

There is one clock, on `code2wav.audio`:

```python
# python/cesium/assembly.py (excerpt)
#: When a spoken answer's playback is taken to start, after its session; every sample is due
#: then plus its place in the speech, and the deadline is inherited up the graph.  The scheduler
#: then serves first the stream about to run dry, and a new session's first words.
PLAYBACK_S = 0.3


    def playback(self) -> Clock:
        """The clock of speech asked for now: it starts playing PLAYBACK_S from now."""
        return Clock(start=time.monotonic() + PLAYBACK_S, rate=self.sample_rate, lead=0.05)
```

It says: the first sample of this speech starts playing 0.3 seconds from now, after that 24,000 samples play every second, and each sample should be ready 50 milliseconds before its time. From this moment every audio position of the session has a deadline, and that deadline is inherited along the pipeline by code2wav, the talker and the thinker (Chapter 4).

The 0.3 seconds is an assumption cesium makes on the client's behalf: the player starts playing as soon as it has the first piece of sound. The smaller `PLAYBACK_S`, the sooner the first sound is wanted. It also sets the scheduler's priorities: the sessions whose sound is about to run dry, and the new ones that have not made a sound yet, go first.

## 4 Stop 2: the door

The six things are handed to a `Session`:

```python
opened = Session(server, *submission)
```

`Session` is how the server holds a session: making one calls `engine.open`, which opens the session; from then on it reads the session's events, and at the end it lets go of it. The session is opened **before** the answer begins on purpose: if the door refuses it, the client has received nothing yet, so the refusal itself can be the answer, a 503.

`engine.open` turns the pipeline into a dictionary and hands it, with the prompts, sampling and clocks, to the Rust `Scheduler::open`. `open` does two things:

1. **Build** (`build`): it checks the pipeline, turns each node into the node state its stepper's way of advancing calls for (the last chapter's `NodeState`), attaches the clocks and puts in the inputs the client gave. If anything is wrong, the result is a `ValueError`: the session itself is at fault, and the answer is 400.
2. **Admit** (`admit`): whether this session can run beside the ones already open.

A spoken answer has all of its input when it opens (the conversation is the whole input), so the door asks only two questions of it: is the server closing (`closing`), and are as many sessions open as it may hold (`sessions`; the bound is what `cesium serve --sessions` said, or the slots its steppers have, `Manifest.slots`, whichever is fewer). It does not need its memory now: memory is taken when its steps are packed into a batch, and when there is not enough, the session waits or preempts another.

A session **the world is still feeding** is different (a full-duplex call, say, whose microphone keeps sending frames). When a microphone frame arrives is not the server's choice; a frame that comes when there is no memory for it, or no time to compute it, breaks the call. So for such a session the door also asks whether the pages it will need are there now (`memory`), and whether every round will still be on time with it in (`late`). That is Chapter 6.

A refused session leaves nothing behind: not in the engine, not in the scheduler, not in the journal kept for replay. The refusal reaches the HTTP layer as `Refused`, and `front.py` makes it a 503 whose body is an OpenAI-style error object:

```json
{"error": {"message": "the server holds as many sessions as it was told to, and all are taken (cesium serve --sessions)",
           "type": "server_error", "code": "sessions"}}
```

`code` says why it was refused, and a client or a load balancer can use it to retry on another server. An engine that cannot go on (its loop or a worker died) refuses every session too, with `broken`.

## 5 Stop 3: one round of scheduling

Once the session is open, the engine thread is woken and calls `Scheduler::schedule(now)`. That is one **round** (a tick). A round does three things:

1. Clean up: a node whose input has closed and that can never get its prompt fails its session; a node whose input has closed after it said its piece is over (for good, or, in a call, for the stretch it was reading).
2. Feed: an autoregressive node that reads a stream and has finished its last piece takes the next element from its input stream.
3. Pack: for **each stepper**, find every node that can run, order them by the deadline of what each makes next, and pack them into a batch one by one, taking memory as it goes. It stops when the batch is full, memory runs out, or one more step would make the batch late.

Each stepper has at most one batch running at a time (`busy`). At the end of a round the scheduler returns a list of batches, at most one per stepper.

In the first round only the thinker can run: the talker is waiting for `thinker.hidden`, and code2wav for `talker.codes`. So the first round's batch is the thinker reading this session's prompt. When the prompt is long, the scheduler cuts it into chunks of at most `max_num_batched_tokens` and puts them beside other sessions' decodes (chunked prefill).

Ordering and packing are the core of cesium, and Chapter 4 reads them line by line. Here it is enough to know that a round decides **what each stepper computes next**, and that it decides by deadline.

## 6 Stop 4: a step on a worker

The batches the scheduler returns go to their workers:

| Stepper | Its worker on two GPUs |
|---|---|
| thinker | The worker of `cuda:0` |
| talker | The worker of `cuda:1` |
| code2wav | A worker of its own (`own_worker`), also on `cuda:1` |

A worker is a thread with a queue of batches. It takes a batch, calls the stepper's `step` on its own CUDA stream, waits for that stream to finish, and records how many seconds the step took.

The steppers of one device share its worker, and their batches run one after another. This is for safety: when a session is aborted its pages are freed, and if another worker on the same device picked those pages up while a batch still in flight was using them, the result would be wrong. So only a stepper that **holds no arena pages** may have a worker of its own. code2wav is one: its input is code tokens and its output is bytes, and it reads and writes no pages. It runs on its own stream, so a 25-frame window does not hold up the talker's decode on the same device.

On a CPU there are no workers: the engine thread runs every batch itself.

## 7 Stop 5: completion

When `step` returns, the worker hands the outputs and the time to `Scheduler::complete`. This is the only way the scheduler learns what just happened:

- **Learn**: how many rows, tokens and positions of context the batch had, and how many seconds it took; the cost model updates on it (Chapter 4).
- **Write back**: each step's output is written to its stream. A thinker step writes one token to `thinker.text` and one page of hidden state to `thinker.hidden`; a talker step writes one frame of codes to `talker.codes`; a code2wav step writes a piece of PCM bytes to `code2wav.audio`.
- **Advance and give back**: a node that reads a stream moves its cursor on its input stream; the elements no reader needs any more are dropped, and their pages go back to the arena.
- **Make events**: what was newly written on the streams the client reads (`thinker.text` and `code2wav.audio`) becomes `Output` events. When every node is over, a `Finished` follows. (The other events of `events.py` are `Failed`, a session that could not go on, and `Paused`, a stretch of a call's stream that is whole.)

Then the worker does not go back to sleep: it **calls the scheduler once itself, at once**, to send out the work this step set free. The thinker has just written a page of hidden state, so the talker may have a step it can take; the talker has just written a frame of codes, so code2wav may have a window it can decode. No central loop wakes every few milliseconds to look around: the next round is started by the batch that just landed.

## 8 Stop 6: events back to the client

Events are made on a worker thread, and the client's connection lives on the event loop thread. There is exactly one thread crossing between them:

```text
the scheduler's events
  → the engine's on_events (worker thread, lock held)
  → loop.call_soon_threadsafe (once per round, not once per token)
  → Session.hear: into the session's asyncio queue (event loop thread)
  → async for in api._run: the event taken out
  → one SSE chunk
```

All the events of all sessions in a round go in one `call_soon_threadsafe`: if a hundred sessions each make a token, the event loop is woken once.

`_run` tells two kinds of event apart. Tokens on `thinker.text` are decoded incrementally into text and sent as the speech's transcript (`transcript`); bytes on `code2wav.audio` are PCM, and with format `wav` each piece gets a wav header of its own, then is sent base64-encoded. Every chunk carries a `modality` field saying whether it holds text or sound, as vLLM-Omni's server has it, so its benchmark client can measure cesium as it is.

As `Session` hands over each output event it also compares the position's clock time with now, and counts the event if it is late. When the session ends, that count goes into the log.

## 9 Stop 7: the end

The thinker samples its end token, its node is over, and `thinker.text` closes. The talker reads the last of the thinker's hidden states, says its last frame, and is over, and `talker.codes` closes. code2wav reads a closed stream, decodes the frames left, and is over. With all three nodes over, the scheduler emits `Finished`, deletes the session from its table and gives every page back to the arena.

`Session` reads `Finished`, lets go of the session and leaves one line in the log (the values here are illustrative):

```json
{"session": 3, "request": "...", "pipeline": "qwen3-omni", "seconds": 2.481,
 "positions": 61, "late": 0, "slipped": 0, "ended": "finished"}
```

A client that disconnects halfway takes another path: `_run` notices the connection is gone, and `Session.close("aborted")` calls `engine.abort`, which has the scheduler free all the session's pages. If one of its steps is still running on a worker, that step's output comes back with no home and is dropped, and the pages it was to write are given back too. Each stepper is told `end(session)` before its next batch, and drops what it kept for the session.

`Session` has one more safety net: the server holds its sessions only through weak references, so when nobody reads a session any more it is collected, and being collected lets go of it too. A session nobody listens to does not keep the GPU busy.

## 10 Time along the way

On a timeline, the answer goes roughly like this:

1. At 0 ms the request arrives, the session opens, and the playback clock is set to start 300 ms later.
2. The thinker reads the prompt. The longer the prompt, the longer this step.
3. The thinker writes its first token and its first page of hidden state. The first text chunk goes out.
4. The talker reads the hidden states it needs, reads its own prompt, and starts making codes a frame at a time.
5. code2wav takes the first frame of codes and decodes the first piece of sound with a short `first=1` window. The first audio chunk goes out: this is the **first audio**.
6. From then on the three models take turns: the text runs ahead, the sound follows, and every piece of sound has to arrive before the player reaches it.

Run once on a CPU with a small random model (the "run it" section of this chapter's code walkthrough), the whole answer takes about a tenth of a second, and you can see the text come first, the sound after it, and the pieces of sound grow from short to long. Serving the real Qwen3-Omni on two H100s with 16 answers coming in at once, cesium's first audio is at 0.14 seconds, inside the 0.3-second playback clock.

## 11 Compared: the same answer in vLLM-Omni and SGLang-Omni

In vLLM-Omni the same answer crosses more boundaries:

1. The API server hands the request to `AsyncOmniEngine`, whose Orchestrator routes it between the stages.
2. The Orchestrator submits the request to the thinker stage. The thinker is an EngineCore **process** of its own, reached over ZMQ, running a subclass of vLLM's scheduler.
3. With `async_chunk` on, the Orchestrator submits a placeholder request to the talker and code2wav stages as soon as the request arrives, in state `WAITING_FOR_CHUNK`, outside their schedulers.
4. Every decode step of the thinker sends its hidden state through a connector to the talker stage; the default connector on one machine goes through shared memory, so the data moves from device memory to host memory and back.
5. Only when the talker stage's scheduler sees a chunk arrive does it put the request in its queue; when the talker has a block of codes, it sends it through a connector to the code2wav stage.
6. The three stages' outputs are put in order by the Orchestrator and go back to the API server.

SGLang-Omni has a similar shape: a Coordinator routes, and Qwen3-Omni's speech pipeline defaults to 7 stages, each a process with a scheduler of its own; stages on the same machine pass tensors directly over CUDA IPC, without going through host memory.

Both stream between stages, so an answer does not wait for one model to finish before the next starts. What differs is where decisions are made. In vLLM-Omni an answer goes through three schedulers, each seeing only its own stage's queue, coupled only by whether a chunk has arrived. In cesium every step of the three models is decided by the same scheduler, which, while choosing what the thinker computes next, can see which session's sound is about to run dry on the code2wav side.

| | vLLM-Omni | SGLang-Omni | cesium |
|---|---|---|---|
| Processes | API, Orchestrator, an EngineCore per stage | Coordinator, a process per stage (can be merged) | One |
| Schedulers | One per stage | One per stage | One |
| Data between models | Connectors (shared memory by default on one machine) | Routed by placement, CUDA IPC on one machine | Page numbers in a stream, one arena |
| When downstream starts | A chunk arrives and the placeholder request is scheduled | Partial start (`enable_partial_start`) | Its input stream has the positions it needs |
| Deadlines | None | Output paced to wall-clock time (`max_output_lead_ms`); scheduling is not by deadline | Given by clocks, inherited along the pipeline |

## 12 Summary and exercises

### 12.1 Summary

A spoken answer makes seven stops. The HTTP layer turns the conversation into tokens, and `Served.chat` translates it into a pipeline, prompts, sampling, clocks and conds. `Session` opens the session before the answer begins, and the door either lets it in or refuses it with a 503, leaving nothing behind. In every round the scheduler packs one batch per stepper by deadline. A worker runs `step` on its own CUDA stream. `complete` learns the time, writes back to the streams, gives pages back and makes events, and then the worker starts the next round at once. Events cross back to the event loop once per round and become SSE. When every node is over the session ends and leaves one line in the log. The talker's prompt is placeholders waiting for the thinker's hidden states, and the player's clock is set when the request arrives, so from then on every audio position has a deadline. Compared with staged engines, every step of a cesium answer is decided in one process by one scheduler.

### 12.2 Exercises

1. Why does `Session` open the session before the answer begins? What would happen if the server first answered 200 and only then found the session refused?
2. How do the door's checks differ for a spoken answer and for a full-duplex call? Why?
3. Why is the talker's prompt all `-1`? When can it take its first step?
4. Why may code2wav have a worker of its own while the talker may not?
5. What does "a worker that finishes a batch calls the scheduler itself" gain over "a central loop schedules every millisecond"?
6. A hundred sessions each make a token in the same round. How many times is the event loop woken? Why is it built this way?
7. In vLLM-Omni, how many schedulers does a spoken answer pass through? Does the scheduler of the code2wav stage know the answer's playback clock?

## References

- [cesium `python/cesium/api.py`, `assembly.py`, `server.py`, `engine.py`](https://github.com/justkyriecai/cesium/tree/main/python/cesium)
- [cesium `docs/serving/production.md`: what a server owes the outside](https://github.com/justkyriecai/cesium/blob/main/docs/serving/production.md)
- [vLLM-Omni `docs/design/feature/async_chunk.md`: streaming between stages](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/async_chunk.md)
- [SGLang-Omni `docs/developer_reference/pipeline.md`: the Coordinator and stages](https://github.com/sgl-project/sglang-omni/blob/main/docs/developer_reference/pipeline.md)
- [OpenAI Chat Completions API: audio output](https://platform.openai.com/docs/guides/audio)
