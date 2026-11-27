# Chapter 1 cesium: what a real-time inference engine looks like

The last section of Part I ended on one sentence: the output is a stream with a clock, every position has a deadline, arriving early is worth nothing and arriving late has a cost. Speech, video and robots all fit that sentence, and more than one model often takes part in making the same stream.

This chapter first looks at how the previous generation of engines serves such models: each model becomes a stage, each stage gets an engine, and the engines are chained together. This works, and it has been taken far, but it has a few problems that tuning cannot remove. Then it looks at cesium's answer: start from the sentence "the real world is streams with clocks" and derive four data structures and one scheduler from it. Last it gives a map of the cesium repository and the route through Part II. This chapter is concepts only, with no code walkthrough; from Chapter 2 on, each chapter explains a concept, reads the code, and then writes it into our own mini-cesium.

## 1 Learning objectives

After this chapter you will be able to:

1. Describe how vLLM-Omni and SGLang-Omni serve a multi-model session by splitting it into stages.
2. Name the three structural problems of the stage architecture, and explain why tuning cannot solve them.
3. Name cesium's four data structures, and how each follows from "the real world is streams with clocks".
4. State the one thing cesium's scheduler does, and what it sees that a stage scheduler does not.
5. Find in the cesium repository the source of each data structure and of each part of the scheduler.

## 2 How the previous generation serves a model that talks

### 2.1 A stage per model

Take Qwen3-Omni. It is three models: the thinker writes text, the talker reads the thinker's hidden states and speaks speech codes, and code2wav turns the codes into sound (Part I, Chapter 3). vLLM and SGLang were designed for one autoregressive model, and the most natural way to extend them is to start one engine per model, put a coordinator in front, and pass data between the engines through connectors.

**vLLM-Omni** makes this systematic. It splits a model into **stages**; each stage declares its execution type (autoregressive, generation or diffusion) and its upstream stages, and together they form a directed acyclic graph. Qwen3-Omni is three stages: thinker, talker and code2wav. Each replica of a language model stage is a separate vLLM EngineCore process running a subclass of the vLLM scheduler. An Orchestrator routes requests between stages, cancels them and orders their outputs; it makes no scheduling decisions on the GPU. Data between stages passes through connectors, which on one machine use shared memory by default. Each stage's deployment config says which GPU it goes on, how many sequences it runs at most and how much memory it takes: the official two-GPU deployment puts the thinker on the first GPU and the talker and code2wav on the second, taking 0.6 and 0.1 of that GPU's memory.

**SGLang-Omni** is a separate repository with a similar but finer structure: Qwen3-Omni's speech pipeline has 7 stages (preprocessing, image encoder, audio encoder, thinker, decode, talker, code2wav), by default one operating system process per stage. A Coordinator routes, each stage has its own scheduler, and memory is given by a fraction per stage; stages on the same machine pass tensors directly over CUDA IPC.

Neither one simply runs one stage to the end and hands over to the next. vLLM-Omni's `async_chunk` pushes the thinker's hidden state to the talker for every token it generates, and the talker pushes a chunk of codes to code2wav as soon as it has one (in the official deployment the first chunk is 4 frames, later ones 25); downstream requests are created when the upstream request arrives and wait for data. SGLang-Omni does the same with `stream_to` and `enable_partial_start`. On the real-time side, SGLang-Omni has session-graph edges with a capacity and an overflow policy, `max_output_lead_ms` to throttle output against wall-clock time, and a media clock shared along a cascade. Both have full duplex and barge-in, and both refuse new sessions when full.

The authors of both projects have described their designs: the vLLM-Omni team's [project talk](https://youtu.be/sgwNfsNnR9I) at the first vLLM Hong Kong meetup, and the SGLang team's blog posts [Unified Runtime for Full-Duplex Interactive Intelligence with SGLang Omni](https://www.sglang.io/blog/omni-interactive-runtime) and [SGLang Omni: Serving Multi-Stage Omni Models with Heterogeneous Stage Scheduling](https://www.sglang.io/blog/spg-topology). They are easier to place after this chapter: you can see where they and cesium part ways.

So what the previous generation lacks is not features. It lacks a place: no component sees the whole session and decides from it what the GPU computes next.

### 2.2 Three problems tuning cannot remove

The stage architecture's problems fall into three:

**Nobody sees the whole session.** Each stage schedules only itself. The thinker's scheduler does not know which session on the talker's side is about to run out of audio; code2wav's scheduler does not know which session on the thinker's side has just started and has not made its first sound. Stages are coupled only through "has the data arrived", and no scheduler plans for the moment the user hears something. Under load each stage adds its own layer of queueing, and the delay to the first sound is the sum of all of them.

**Resources are carved up at start.** Each stage's memory is fixed at start. On the second GPU the talker takes 0.6 and code2wav 0.1, and both numbers have to be estimated in advance; at run time, when the talker runs short of KV, it cannot borrow the part code2wav is not using. Several stage processes on the same GPU also share it by time slices: SGLang-Omni's code says that on one GPU the GPU takes turns between stage processes, so in co-located deployments it moves code2wav into the talker's process on a high-priority CUDA stream, so that code2wav does not have to wait for its turn. It is a clever patch, and it shows the problem: who uses the GPU first is decided by the operating system and the driver, not by who is more urgent.

**Optimizations are coupled.** A change often has to go through a stage, a connector and the coordinator at once. The room for optimization is cut into pieces by the architecture's boundaries, and every change is expensive to verify.

There is a less visible problem as well: **how long to wait is a knob, not a conclusion.** Batching means gathering: waiting a little so that more sessions ride in the same batch and a step's fixed cost is paid once (Part I, Chapter 2). But wait how long? In the stage architecture this is a hand-tuned parameter: SGLang-Omni gives full-duplex vocoders a `gather_window_ms` (22.5 ms by default for MiniCPM-o); vLLM-Omni's generation scheduler can set a longest wait and a smallest batch (`_generation_max_wait_s`, `_generation_min_batch_size`), and its autoregressive stages have a prefill admission gate, off by default (`ar_prefill_admission_max_wait_ms` and two more parameters). These parameters are tuned under one load and are wrong under another, because how long a batch can wait depends on how far each session is from its deadline, and a stage's scheduler cannot see deadlines.

As of this writing (vLLM-Omni `777dc7a`, SGLang-Omni `a385eac`), neither codebase was found to order GPU work by deadline, or to have a cost model fitted online. This is the result of searching two snapshots, not a claim about their future.

## 3 cesium's answer: one sentence

cesium does not orchestrate engines. It starts from one sentence: **the real world is streams with clocks**.

The speech to be played, the text a reader is waiting for, the frames a screen shows, the actions a motor carries out are all streams, and every position in a stream has a moment when it is consumed. Four data structures follow from this sentence, and every other name follows from those four:

| Data structure | What it is |
|---|---|
| **Stream** | The world itself: bounded, numbered by position, on a clock. The clock says when each position is consumed; deadlines are read from the clock and inherited upstream through the pipeline |
| **Stepper** | How a model keeps up with the world: one step at a time. An autoregressive decode, a denoising step, an encoder pass, a vocoder window are all one step |
| **Page** | The state a stepper keeps between steps. One arena per device, one allocator over all of them; weights, KV cache, latents and the hidden states passed between models are all pages in it |
| **Pipeline** | Which streams a session joins, and through which steppers. It is plain data: it can be printed and compared |

Above these four data structures there is one scheduler, and it does one thing: **keep every clock on time**.

### 3.1 Streams

A stream is data in position order, written by one node (or given by the client) and read by any number of nodes and clients. It has a buffer limit: when the writer is too far ahead of its slowest reader, it is no longer scheduled. This is the **only flow control** in cesium. A stream closes when nothing more will be written. Truncating a stream rolls its writer and everything downstream back with it: that is how cesium takes back what was generated but not yet played.

A stream can have a **clock**: three numbers `start`, `rate` and `lead`. Position p is consumed at `start + p / rate`, and its deadline is that moment less `lead`. A clock can sit on an output stream (a player) or on an input stream (a microphone).

### 3.2 Steppers

The stepper is the only interface a model implements. It has a `manifest` that says what the stepper needs and how it advances; `bind`, which takes the memory its weights and state need from the arena once, at start; `step`, which advances every step in a batch by one; and `end`, which drops what it kept for a session that is over. There are exactly three ways to advance: **autoregressive, window and denoise**, the three columns of the table in Part I, Chapter 4.

A stepper never decides which steps run or when, and never allocates memory itself. The name comes from the stepper motor: a stepper motor never decides when to turn; it waits for the controller's pulses.

### 3.3 Pages

Each device has one arena, shared by all models. Weights are pinned contiguous blocks; KV, latents, codec state and the hidden states passed between models are pages of various sizes. Pages are reference counted and can be shared; an index by content makes prefix caching a natural by-product; when the arena is full, pages are evicted least recently used first. Memory flows between models instead of being carved up at start. Preemption becomes general for the same reason: all state is pages, so preempting a session is freeing its pages and recomputing them later.

### 3.4 Pipelines

A pipeline is plain data made of nodes and streams. A node says which stepper it uses, which stream it reads and which streams it writes (named `node.output`). It advances over at most one stream; a denoising node may read several, each whole. A stream no node writes is one the client gives. What `cesium explain` prints in Part 0.2 is a pipeline. A pipeline does not repeat how a stepper advances: the stepper says that itself, in its manifest.

### 3.5 One scheduler

Each round, for each stepper: collect every node that can run, sort them by the deadline of their next output, earliest first, with nodes that have no deadline last; then pack them into a batch in that order until the token limit, the time limit, or the point where one more would make the earliest deadline miss. Memory is allocated as the batch is packed. Deadlines come from clocks: the player's clock gives the deadline of each of code2wav's positions; subtract the duration of a code2wav step and you have the deadline of the talker's matching position; subtract the duration of a talker step and you have the thinker's.

This scheduler sees three things a stage scheduler does not: **every node of every session**, **every stream's clock**, and **every step's cost** (a model fitted online). With these three, the questions above have natural answers:

- Who uses the GPU first? The one with the earliest deadline. A thinker step and a code2wav step can be compared directly for urgency.
- How long to wait before sending a batch? While input is still to come from the world (a call's microphone, say), wait until the earliest deadline less the time this batch is predicted to take, with 8 ms to spare; with no input to come, do not wait. This is derived from deadlines and the cost model, not a knob.
- How is memory divided? It is not; all models share one arena.
- Can one more session come in? Ask the door: are its pages there beside what the open sessions may still take, and does a round, with it added, still fit between two beats of the clock (the cost model's prediction)? If not, it is refused.

The figure below is the one in cesium's README: the stage chain on the left, cesium on the right.

<div align="center">
    <img src="./images/1-1-stage-engines-and-cesium.svg" alt="Stage engines and cesium" width="800">
<p><em>Figure 1. Stage engines and cesium</em></p>
</div>

## 4 The results first

An architecture is judged by its numbers in the end. cesium serves Qwen3-Omni-30B-A3B on two H100s against vLLM-Omni 0.32.0's official two-GPU deployment, with the models split the same way on both (the thinker on the first GPU, the talker and code2wav on the second):

| | cesium | vLLM-Omni |
|---|---:|---:|
| First audio, 16 spoken answers at once | **0.14 s** | 1.19 s |
| First audio, 32 answers at once | **0.36 s** | 1.49 s |
| Silence a listener hears, 32 answers at once | **0.03 s** | 0.54 s |
| p99 first audio, vLLM-Omni's own benchmark, 1 stream | **136 ms** | 1478 ms |
| Median first audio, vLLM-Omni's own benchmark, 16 streams | **328 ms** | 894 ms |

These are all single runs, and differences under 10% are noise. The same results also show where vLLM-Omni leads: with long answers at 8 streams and more, it makes more audio per second of wall-clock time. Chapter 8 reads this table row by row: which gaps come from scheduling the whole graph, which from optimizations made one layer at a time, and where cesium is still behind. It also adds a full-duplex model with a camera, MiniCPM-o, measured against SGLang-Omni on the same card.

## 5 What cesium does not do

cesium's DESIGN.md lists a few things it deliberately does not do:

- No stage abstraction. There are models and streams.
- No orchestrator on the token path.
- No model-specific code in the scheduler.
- No tensor compiler. Kernels are a registry, and every faster implementation is checked against a torch reference.

Some things are not done yet: tensor parallelism, multiple machines, speculative decoding, quantization (MiniMax-H3's FP8 and NVFP4 options aside), and video input to the Qwen omni models (MiniCPM-o takes a camera frame a second). cesium does not serve any VLA model yet either.

## 6 A map of the repository

cesium's scheduler and data structures are Rust, exposed to Python through pyo3 as `cesium._core`; the models, kernels, engine loop and HTTP server are Python.

```text
cesium/
├── core/src/                Rust: data structures and scheduler (never touches a device)
│   ├── stream.rs            streams and clocks
│   ├── page.rs              the arena: blocks, slabs, pages, refcounts, the content index
│   ├── pipeline.rs          pipelines: nodes and streams
│   ├── cost.rs              the cost model: additive resource vectors, recursive least squares
│   ├── count.rs             counts: what was handed over, what came late
│   ├── sched/
│   │   ├── mod.rs           shared types: Manifest, Step, Batch, Session, ...
│   │   ├── node.rs          a node of a session, whichever way it advances
│   │   ├── door.rs          the door: open, refuse, append, close
│   │   ├── deadline.rs      deadlines: inherited from clocks
│   │   ├── tick.rs          one round: candidates, ordering, packing, holding
│   │   ├── complete.rs      a batch finished: write back to streams, end sessions
│   │   ├── rewind.rs        preemption and truncation
│   │   ├── autoregressive.rs  one file per way to advance
│   │   ├── window.rs
│   │   └── denoise.rs
│   └── py.rs                the pyo3 boundary
├── python/cesium/
│   ├── stepper.py           the stepper interface: Manifest, Binding, Stepper
│   ├── pipeline.py          Python builders of pipelines
│   ├── engine.py            the engine: one scheduler, a worker per device
│   ├── worker.py            workers as processes, one per device
│   ├── arena.py             arena pages as views of torch tensors
│   ├── batch.py             a batch of steps as a model's input tensors
│   ├── graph.py             capturing and replaying CUDA graphs
│   ├── kernels/             the kernel registry: Triton first, torch references last
│   ├── models/              a file (or a package) per architecture
│   ├── catalog.py           what is served: a row per pipeline
│   ├── assembly.py          how each pipeline is assembled into steppers
│   ├── server.py            the server itself: Server, Session
│   ├── api.py               the OpenAI-compatible HTTP API
│   ├── calls.py             full-duplex calls on /v1/realtime
│   ├── rtc.py               calls from a browser over WebRTC, /v1/realtime/calls
│   ├── front.py             what every server has: refusals, /health, /metrics
│   └── bench/               the ruler: cesium bench
└── tests/                   a directory per layer, each with its own oracle
```

In size, the Rust core is about 6,000 lines without tests, about 4,000 of them the scheduler in `sched/`; the Python engine (`stepper.py`, `pipeline.py`, `engine.py`, `arena.py`, `batch.py`, `graph.py`) is about 1,700 lines together.

What cesium serves today is one table, `catalog.py`, with eight rows: `personaplex` (full-duplex speech), `minicpm-o` (full duplex with a camera, a second at a time), `qwen3-omni` and `qwen-omni` (text and speech out), `llm` (text), `orpheus` (speech from text), `dit` (images) and `h3` (video with sound). `cesium models` prints it.

## 7 The route through Part II

The chapters that follow go in this order. Each has a concept part and a code part; the code part reads the real cesium, then writes the matching piece into our own mini-cesium:

| Chapter | What it covers | What mini-cesium gains |
|---|---|---|
| Chapter 2 Four data structures | Streams and clocks, steppers, pages, pipelines | `Clock`, `Stream`, `Arena`, `Manifest`, `Stepper`, `Pipeline` |
| Chapter 3 A session's journey | From an HTTP request to a piece of sound played | A first-come-first-served scheduler and engine loop that run a first session end to end |
| Chapter 4 Clocks and scheduling | Inheriting deadlines, EDF, holding batches, the cost model | Deadlines, EDF ordering, hold, `CostModel` |
| Chapter 5 Pages and memory | The arena, prefix caching, preemption | Pages added step by step, prefix reuse (`_resume`, `_publish`) |
| Chapter 6 The door, barge-in and full duplex | Admission, truncation, how a call stays on time | The door (`open`, `_round`), truncation (`_rewind`), a full-duplex pipeline |
| Chapter 7 Build it | Put the parts together and run three experiments | The whole [`mini_cesium.py`](../code/mini_cesium.py) |
| Chapter 8 Against the others | The previous generation's problems and cesium's answers | |

mini-cesium uses only the Python standard library; its models are fake and its time is virtual: how long each batch takes is given by the fake model's cost function, so every run gives the same result and finishes in seconds on a laptop. It deliberately keeps the real cesium's names and structure; after Part II you should be able to find each of its parts in the real code.

## 8 Summary and quiz

### 8.1 Summary

The previous generation of engines splits a multi-model session into stages, each with its own engine and scheduler, with connectors passing data between stages and a coordinator routing. vLLM-Omni and SGLang-Omni already stream between stages and have full duplex, barge-in and refusal when full, but the architecture has three problems tuning cannot remove: nobody sees the whole session, resources are carved up at start, and optimizations are coupled; and how long to wait before sending a batch can only be a hand-tuned knob. cesium starts from "the real world is streams with clocks" and derives four data structures, streams, steppers, pages and pipelines, plus one scheduler whose only job is to keep every clock on time. That scheduler sees every node of every session, every stream's clock and every step's cost, so who gets the GPU first, how long to wait, how memory is divided and whether to take a new session all have answers derived from data.

### 8.2 Quiz

1. What does vLLM-Omni's Orchestrator do, and what does it not do?
2. What problem follows from "stages are coupled only through whether the data has arrived"? Give an example between the thinker and code2wav.
3. Why does SGLang-Omni move code2wav into the talker's process, on a high-priority stream? What does that show?
4. Why is "how long to wait before sending a batch" only a knob in the stage architecture? What is it derived from in cesium?
5. Which items of the "requirements of real-time speech" table in Part I, Chapter 3 does each of cesium's four data structures answer?
6. What does the rule "no model-specific code in the scheduler" mean for adding a new model?

## References

- [cesium README and DESIGN.md](https://github.com/justkyriecai/cesium)
- [vLLM-Omni: Fully Disaggregated Serving for Any-to-Any Multimodal Models (Yin et al., 2026)](https://arxiv.org/abs/2602.02204)
- [vLLM-Omni Technical Report (2026)](https://arxiv.org/abs/2610.09307)
- [vLLM-Omni source and the async_chunk design document](https://github.com/vllm-project/vllm-omni)
- [SGLang-Omni source and documentation](https://github.com/sgl-project/sglang-omni)
- [Unified Runtime for Full-Duplex Interactive Intelligence with SGLang Omni (SGLang blog, 2026)](https://www.sglang.io/blog/omni-interactive-runtime)
- [SGLang Omni: Serving Multi-Stage Omni Models with Heterogeneous Stage Scheduling (SGLang blog, 2026)](https://www.sglang.io/blog/spg-topology)
- [vLLM-Omni project talk (first vLLM Hong Kong meetup, 2026, video)](https://youtu.be/sgwNfsNnR9I)
- [cesium bench: Qwen3-Omni against vLLM-Omni, measured](https://github.com/justkyriecai/cesium/tree/main/bench/results/qwen3-omni)
