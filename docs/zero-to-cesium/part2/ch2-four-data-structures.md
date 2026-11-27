# Chapter 2 Four Data Structures

The previous chapter said that cesium derives four data structures from one sentence, "the real world is streams with clocks": the stream, the stepper, the page and the pipeline. This chapter explains them one at a time: what fields each structure has, which operations it supports, and why those are all it needs.

Keep one question in mind while reading: the previous generation of engines has dedicated mechanisms for connecting stages, rolling back on barge-in, prefix caching and partitioning memory by stage. What does each of them become in these four structures? The answer is in Section 6.

## 1 Learning objectives

After this chapter you will be able to:

1. Explain a stream's positions, elements and payloads, and why a bounded buffer is the only flow control it needs.
2. Explain how a stream closes, opens again for a new stretch, ends, and is truncated.
3. Write down the formula of a clock and say which streams a clock can be attached to.
4. Name the three methods of a stepper and its three ways to advance, and read the manifest of a real model.
5. Describe how the arena holds weights, KV cache and the hidden states passed between models at once, and what reference counts and the content index each do.
6. Draw a pipeline as nodes and streams, and explain how a session names its prompts and clocks.
7. Say which data structure barge-in, taking back, back-pressure, prefix caching, preemption and streaming between models each land on.

## 2 Streams

### 2.1 Positions and elements

A stream is data numbered by position. A position is the smallest unit a stream counts in, and the stream decides what it means: in `lm.text` a position is a token; in `talker.codes` it is a frame of speech codes; in `mic` it is a frame of microphone PCM.

What is written into a stream is an **element**. An element covers `len` positions starting at `pos`, and carries a **payload**. There are only three kinds of payload:

| Payload | What it holds | Examples |
|---|---|---|
| `Tokens` | A list of integers | Text tokens, speech codes |
| `Pages` | Some pages of the arena | The hidden states the thinker hands the talker, the embeddings an encoder produces |
| `Bytes` | A run of bytes | The PCM a vocoder produces, the mp4 clips a video decoder produces |

The `Pages` payload deserves a word more. The thinker's hidden states are tensors in device memory; they are large, and copying them to the talker at every step is too expensive. In cesium the thinker writes its hidden states into pages of the arena, and the stream holds only the page numbers; the talker reads the element and uses those pages directly. There is no connector and no copy between the two models: only page numbers pass.

### 2.2 The bounded buffer

A stream is written by one node and can have many readers. It records how far it has been written (`head`) and how far each reader has read (its cursor). The writer may run at most `buffer` positions ahead of the **slowest reader**:

```text
credit = buffer - (head - slowest reader's cursor)
```

`credit` is how many more positions the writer may write. When it is zero, the writer's node is not scheduled until a reader moves forward. This is back-pressure.

In cesium this is **the only flow control**. There is no queue-length parameter, no token bucket between stages, and no message telling the upstream that the downstream is too busy: whether a node can run depends only on whether the streams it writes have room and the streams it reads have new data. `buffer` is part of the pipeline, chosen by whoever writes the pipeline. Orpheus's `lm.text` keeps only 56 positions (8 frames of SNAC codes), so the language model never runs far ahead of the decoder and holds KV cache for nothing.

What a reader has read is not dropped at once. A window node such as a vocoder looks at some positions to the left of its new data at every step (its lookback), so each reader also says how many positions before its cursor it keeps. An element is dropped only when no reader needs it any more; if its payload is pages, those pages go back to the arena at the same time.

<div align="center">
    <img src="./images/2-1-a-stream.svg" alt="A stream's buffer, cursors and credit" width="800">
<p><em>Figure 1. A stream: one writer, two readers, one buffer</em></p>
</div>

### 2.3 Closing, ending and truncation

When nothing more comes, a stream **closes**: it marks where its `head` is. A reader that reaches that position knows the stretch it is reading is over. A window node that reads a closed stream also processes what is left, even if it is less than a window (a last step, `last`); a node that reads a stream ends what it says of that stretch there.

Closing is not for ever. What its writer pushes after a close opens the stream again: a turn of a call is a **stretch** of a stream, from where it opened to where it closed. The stream keeps where it closed each time, so a reader still behind the writer ends its stretch at the right place, and the nodes behind it begin again with the next stretch. A stream has **ended** when it is closed and nothing will open it again: its writer is done, or the client, who gives it, has closed every stream it gives.

A stream can also be closed from the reading end. A caller who speaks over what the model is saying has heard enough: the client closes the stream it reads, and the stretch it was in is over. No node behind it makes more of that stretch, as far up as the node whose stretch it was, which is told so with its next step. This is barge-in, and it takes nothing back.

**Truncation** takes back. It drops everything in a stream from some position on: `head` goes back to that position, and the readers' cursors go back with it. An element that straddles the cut is dropped whole, and where the stream closed after the cut is forgotten. The truncated part can then be written again. The scheduler rolls back the stream's writer and everything downstream with it: truncating Orpheus's `lm.text` rolls the language model back to the cut, and the filter and SNAC that read it roll back too, so what was computed past the cut is discarded and made again. This is how rejected speculation works without special machinery. Truncation has limits: a stream the client gives, a node that writes several streams (such as the thinker, which writes text and hidden states), a node that reads pages (the talker) and a denoising node cannot be truncated, and the scheduler refuses. Chapter 6 shows how barge-in and the rollback travel along the pipeline.

### 2.4 Clocks

A stream can carry a clock, which is three numbers:

| Field | Meaning |
|---|---|
| `start` | The wall-clock time at which position 0 is consumed |
| `rate` | Positions consumed per second |
| `lead` | How long before it is consumed each position should be ready: the scheduler's margin |

Position p is consumed at:

```text
time(p) = start + p / rate
```

Its deadline is `time(p) - lead`.

A clock can be attached to an output stream or to an input stream. A clock on `code2wav.audio` comes from the player: `rate` is audio positions per second, and `start` is when the first sound begins to play. A clock on `mic` comes from the microphone, and it has not started when the call opens: it has a `rate` and a `lead` and no `start`, and the scheduler starts it when the client gives the first frame. What is made of frame k is then due one period after frame k came, so the model has one frame's time to compute its answer to each frame (Chapter 6).

A stream without a clock (such as `lm.text` that only a person reads) has no deadline, and the scheduler puts it after work that has one. A stream's deadline is also passed upstream along the pipeline to the nodes that feed it; that is Chapter 4.

## 3 Steppers

### 3.1 Three methods

In cesium a model is a **stepper**. It implements three methods:

| Method | When it is called | What it does |
|---|---|---|
| `manifest` | Read once, at registration | Says how it advances and what resources it needs |
| `bind` | Called once, at startup | Takes views of the arena for its weights and per-session state |
| `step(steps)` | Called once per batch | Advances every step in the batch by one step and returns each step's output |

There is also an optional `end(session)`: when a session ends, the stepper drops what it kept for it (a slot in a CUDA graph, for example).

A stepper never does two things: **decide which steps to run**, and **allocate device memory itself**. The first is the scheduler's job; for the second, the stepper takes what it needs from the arena once, in `bind`. These two constraints let the scheduler know nothing about models, and keep all device memory in one ledger.

### 3.2 Three ways to advance

A manifest must choose exactly one way to advance:

**Autoregressive** (`autoregressive=True`): one position a step, each sampled token the next step's input. A prompt is one step too, a step that processes many tokens. An autoregressive node that reads a stream (the talker reads the thinker's hidden states, moshi reads the microphone's codes) takes a page from its input stream at every step and computes it together with its own previous token.

**Window** (`stride`, `lookback`, `first`): every step takes up to `stride` new positions of the input stream, together with the `lookback` positions to their left. Vocoders and codecs are windows. `first` makes the first few steps shorter: Qwen3-Omni's code2wav is `stride=25, lookback=25, first=1`, so its first steps decode 1, 1, 2, 4, 8 and 16 frames (each step takes as many frames as have been decoded so far), and every step after that 25 frames. A short first step brings the first sound out early; long steps after it spread each step's fixed cost thin. A window counts from the start of the stretch it is in: when its input opens again, it looks back no further than where the new stretch began, and its first steps are short again.

**Denoising** (`num_inference_steps`): a fixed number of steps over resident state, producing only at the last. DiTs and video models are of this kind. A denoising node that reads a stream starts only after the input stream has closed, and every step sees all of the input.

`Manifest` checks this rule when it is constructed: exactly one of the three ways, or it raises an error. When the engine registers the stepper, the Rust core reads the manifest's fields by name and checks the same rule again. In the scheduler's Rust code each of the three ways is a file (`autoregressive.rs`, `window.rs`, `denoise.rs`): each file defines the state of one kind of node and what that node does when it is opened, scheduled, completed and rolled back. Which way a node advances is known only to `node.rs`: the other parts of the scheduler hold a node and ask it, and cannot tell one way from another. Adding a fourth way to advance means adding a fourth file.

### 3.3 The other fields of a manifest

Besides the way to advance, a manifest uses a few fields to say what the stepper needs and what it promises. Every field has a default that asks for nothing, so a manifest writes only what it needs. The main ones:

| Field | Meaning |
|---|---|
| `kv_page_bytes`, `tokens_per_page` | An autoregressive node's KV cache: bytes per page, and how many positions a page holds |
| `state_pages` | Per-session resident state: bytes per page and pages per session (a denoiser's latents, the recurrent state of linear attention) |
| `emit` | The second output: one page per position, and the bytes of each page (the hidden states the thinker hands the talker) |
| `max_num_batched_tokens`, `max_batch_size` | The most tokens and the most rows one batch may hold |
| `period`, `budget` | A real-time reservation: the seconds between the steps it is promised, and the seconds a batch must fit |
| `decode_steps` | Tokens a decode step may sample in one batch on the device, so the host reads them back once instead of once a token |
| `per_element` | An autoregressive node that reads a stream: tokens it samples per element it reads (1 for a talker), or 0 to sample until a stop token |
| `sliding_window`, `keep_prompt` | An autoregressive node keeps the KV of only its last so many positions, freeing older pages as it goes; with `keep_prompt` it keeps its prompt's pages too |
| `chunk_rows`, `chunk_tokens`, `position_rows` | The fixed sizes this stepper's batches run as (one captured CUDA graph a size); the scheduler counts a batch's cost by these sizes |
| `own_worker` | Runs on a thread and CUDA streams of its own, so a long step does not hold up the decoders on the same device |
| `slots` | Sessions it has room for, where it keeps a session's state in a slot of its own rather than in pages (a codec's streaming state); the door admits no more sessions than that |

`period` is an optional promise. Without it, deadlines are passed upstream by the step time the cost model predicts. None of the models that ship with cesium sets it today; they all use the cost model.

### 3.4 What a step holds

What the scheduler hands `step` is a list, and each item is a **step**: which session, which node, and what this step is to do. The three ways to advance have differently shaped steps:

- An autoregressive step: the tokens to process (-1 where a page of the input goes), the position of the first token, the node's page table from `base` on, whether this step samples and with what parameters, the pages its input gives (`embeds`), and the pages its second output is written into (`emit`). A node that reads a stream is also told whether this step ends the stretch it reads (`last`), and whether whoever reads its second output has closed it since the last step (`cut`).
- A window step: some elements of the input stream, the range `[from, to)`, how many of those positions are new, the pages for what it emits, and whether this is the last step of the stretch.
- A denoising step: which step it is, how many there are in all, the pages of its state, and the whole of its input stream if it reads one.

The page table, the elements and the step counts are all computed by the scheduler and handed over. The stepper only turns them into tensors, runs the model once and hands the results back: an autoregressive step returns a token (with the elements of its second output, if it has one), and a window or denoising step returns some `(payload, length)` pairs.

## 4 Pages

### 4.1 One arena per device

cesium takes one large block of memory on each device, called the **arena**. How much of the device it takes is set by `--gpu-memory-utilization`: by default 0.9 of the first device and 0.6 of the rest when serving. The arena is cut into fixed-size **chunks**. A chunk is the smallest multiple of the largest page any stepper has that is at least 2 MiB, so the largest pages fill a chunk with nothing left over.

A chunk is used in one of two ways:

- **A pinned run**: weights. A model's weights take a contiguous run of chunks and stay there from startup to exit.
- **A slab**: a chunk cut into **pages** of one size, belonging to one **page class**. Each page size is a class: the thinker's KV pages are one class, the talker's KV pages another, and the hidden states the thinker hands the talker a third.

A page class takes no chunks in advance. When a class runs out of pages, it takes a free chunk of the arena and cuts it into pages; once every page in a chunk has come back, the chunk returns to the free chunks and can go to another class. So memory flows between models: on one device, the talker may have more KV at one moment and code2wav more hidden states the next, and no one has to estimate their share in advance.

With several devices, each device is a pool, and one allocator manages all the pools. A class or a run of weights lives in one pool, and chunks never move between pools.

The arena in Rust only keeps accounts: it decides which bytes belong to whom and never touches them. The actual device memory is a `torch.uint8` tensor on the Python side; `arena.py` turns each page class into a view of that tensor, and a stepper takes those views in `bind` and indexes them by page number.

### 4.2 Reference counts and the content index

Every page has a **reference count**. It is 1 when the page is allocated; another session that shares the page adds one (`share`); releasing it subtracts one (`free`), and only at zero does the page go back to the free list.

The arena also has an **index by content**: a hash maps to some pages. When a session's prompt has computed a whole page of KV, the scheduler hashes that page's tokens together with the previous page's hash, and registers the page in the index under it; the index holds a reference of its own. The hashes chain page after page, so an equal hash means every token from the start through that page is equal. The chain starts from the stepper and the node's condition (a voice, for example), so different models and different voices never use each other's pages by mistake. When the next session's prompt starts the same way, it computes the same hashes and shares those pages instead of computing them again. This is prefix caching. It is a by-product of reference counts and the index, not a separate subsystem.

The index entries are ordered by last use. When the arena runs short, it evicts from the least recently used entry, but only pages that nobody but the index holds: a page in use is never evicted.

### 4.3 Why weights are pages too

Weights go into the arena too, so that "is there enough memory" has one answer. In a staged engine, each stage declares at startup how much memory it takes, and splits that between weights and KV inside; the shares of the stages on one device must add up to no more than 1 in advance. In cesium, every model's weights are pinned in the arena first, and what is left is pages that all the models share.

This also makes preemption generic. All of a session's state (KV, latents, hidden states) is pages, so preempting it means freeing all its pages and recomputing later, whatever kind of model it is.

## 5 Pipelines

### 5.1 Nodes and streams

A pipeline is plain data made of nodes and streams. A **node** says three things: which stepper it uses, which stream it reads and which streams it writes.

- A node reads at most one stream, and advances along it. A denoising node is the exception: it may read several streams, each whole, one after another.
- A node writes one or more streams, named `node.output`. The first is its main output (an autoregressive node's tokens); the others are what its stepper produces besides (hidden states, for example).
- A stream has exactly one writer. A stream no node writes is one the client gives, such as `mic`.
- A pipeline also lists which streams the client reads.

In Python a pipeline is built one `add` at a time:

```python
p = Pipeline()
text, hidden = p.add("thinker", outputs=("text", "hidden"))
codes = p.add("talker", hidden, outputs=("codes",))
p.output(text, p.add("code2wav", codes, outputs=("audio",)))
```

This is the Qwen3-Omni pipeline. `cesium explain qwen3-omni` prints it (Part 0.2):

```text
thinker                      -> thinker.text, thinker.hidden
talker    <- thinker.hidden  -> talker.codes
code2wav  <- talker.codes    -> code2wav.audio
outputs   thinker.text, code2wav.audio
```

<div align="center">
    <img src="./images/2-2-qwen3-omni-pipeline.svg" alt="The Qwen3-Omni pipeline: nodes and streams" width="800">
<p><em>Figure 2. The Qwen3-Omni pipeline: nodes and streams</em></p>
</div>

A pipeline holds none of a model's math, and does not repeat how its steppers advance (that is the manifest's job), so it can be printed, compared and checked without loading any weights.

### 5.2 A session speaks by name

When a session opens, it tells the engine which pipeline it uses and a few more things. It names them: some by node, some by stream.

| By node name | By stream name |
|---|---|
| Prompts (`prompts`): each node's input tokens | Clocks (`clocks`): which stream is consumed by which clock |
| Sampling parameters (`sampling`): temperature, the most tokens to generate | Inputs (`inputs`): streams the client gives whole when the session opens |
| Conditions (`conds`): a node's conditions, such as a denoiser's text embeddings | |

A stream the client gives that was not given whole at open stays open: the client `append`s to it as the world goes on, and finally `close`s it. The microphone of a full-duplex call is such a stream, open for as long as the call lasts. What the client appends after a close opens the stream again, until it has closed every stream it gives: a camera turned off and on again.

### 5.3 Some real pipelines

The builders in `python/cesium/pipeline.py` cover every pipeline cesium serves:

| Builder | Nodes | Notes |
|---|---|---|
| `llm` | `lm` | One node; with an encoder, the `media` stream first goes through the encoder and becomes pages of embeddings |
| `orpheus` | `lm → filter → snac` | The language model writes code tokens, which are filtered and handed to SNAC to decode |
| `qwen_omni` | `thinker → talker → token2wav` | Qwen2.5-Omni; with an encoder, clips and images come in on `media` |
| `qwen3_omni` | `thinker → talker → code2wav` | The thinker writes text and hidden states at once |
| `personaplex` | `mic → mimi_enc → moshi → mimi_dec` | The input is a microphone stream that stays open |
| `minicpm_o` | `mic → hear → omni → speech → flow` | Full duplex with a camera: the microphone is heard a second at a time, with the camera frame sent in that second; each turn of speech is a stretch of the three streams behind `omni` |
| `diffusion` | `dit → vae` | A denoising node followed by a decoder |
| `h3` | `encoder → h3 → decoder` | Video; several draws are several transformer and decoder nodes reading the same streams |

Very different models use the same nodes and streams. Adding a model means writing a stepper and a builder, a row in `catalog.py`, and the function in `assembly.py` that the row names.

## 6 What the four data structures give

Back to the question at the start of this chapter. Each mechanism that the previous generation of engines implements on its own lands, in cesium, on some operation of some data structure:

| Mechanism | In cesium it is |
|---|---|
| Streaming between models | A stream: the upstream writes a position and the downstream can read it |
| Back-pressure | A stream's `buffer`: the writer stays at most that far ahead of the slowest reader |
| Passing hidden states between models | Elements with a `Pages` payload: page numbers pass, nothing is copied |
| Turns of a call | Stretches of a stream: it closes, and opens again with what comes next |
| Barge-in | The client closes a stream it reads: nothing more of the stretch is made |
| Taking back (rejected speculation) | Truncation: the stream goes back, and its writer and the downstream roll back with it |
| Full duplex | An input stream the client gives that stays open |
| Real time | A clock: every position's deadline |
| Prefix caching | Pages' reference counts plus the content index |
| Preemption | Free all of a session's pages and recompute later |
| Memory allocation | One arena per device, shared by all models |
| A new model | A stepper plus a pipeline |

With these, the scheduler needs to know nothing about any model: all it sees are streams, pages and nodes waiting for positions.

## 7 Comparison: the same things in the previous generation of engines

| | vLLM / vLLM-Omni | SGLang / SGLang-Omni | cesium |
|---|---|---|---|
| A request's progress | A `Request`'s `num_computed_tokens` catching up with `num_tokens` | `Req` and its prefix in the radix tree | Node states, moving forward along the positions of streams |
| KV cache | Fixed-size blocks in a `BlockPool`, indexed by each request's block table | A token-granular pool, with prefixes managed by the radix tree | One of the page classes in the arena, in the same allocator as weights and hidden states |
| Memory partitioning | One `gpu_memory_utilization` per stage | One `gpu_memory_fraction` per stage | One arena per device |
| Data between models | A connector's `put` / `get`, through shared memory by default on one machine | Routed by placement: a reference in the same process, CUDA IPC on the same device, Mooncake across machines | An element in a stream, whose payload is page numbers |
| Topology | Stages and their upstreams in the deployment YAML | A pydantic `PipelineConfig` and each stage's `next` and `stream_to` | `Pipeline`: nodes and streams |
| Real time | Sessions, back-pressure and leases in the full-duplex framework | Bounded edges of the session graph, output throttling by `max_output_lead_ms`, a shared media clock | A stream's clock |

Both already have bounded edges, streaming between models and the notion of a session; cesium is not the first to think of these. The difference is that in the previous generation of engines they are spread across connectors, coordinators and each stage's scheduler, each configured on its own; in cesium they are a few operations on four data structures, and the scheduler sees all of them in one place.

## 8 Summary and quiz

### 8.1 Summary

A stream is data numbered by position, made of elements whose payloads are tokens, pages or bytes; its writer runs at most `buffer` positions ahead of the slowest reader, and that is the only flow control. A stream closes when nothing more comes and opens again with what comes next, so a turn is a stretch of it; it has ended when nothing will open it again. Closing a stream it reads is how a client barges in, and truncation takes back, rolling a stream and everything downstream back together. A clock gives the time each position is consumed by `start + p / rate`, and can be attached to an output stream or an input stream; a clock without a start begins when the world first gives. A stepper has only three methods, `manifest`, `bind` and `step`, and chooses exactly one way to advance: autoregressive, a window or denoising; it never decides what runs, and never allocates its own memory. There is one arena per device: weights are pinned runs of chunks, and all other state is pages cut by class; page classes take chunks as they need them and give them back when they are done, and reference counts and the content index make prefix caching a by-product. A pipeline is plain data made of nodes and streams; a session gives prompts and sampling parameters by node name, and clocks and inputs by stream name. Connectors between stages, rollback, prefix caching, preemption and memory partitioning are all, in cesium, operations on these four structures.

### 8.2 Quiz

1. Why do the hidden states the thinker hands the talker use a `Pages` payload instead of putting the tensors themselves in the stream?
2. A stream has two readers, one at position 10 and one at position 4; `buffer` is 8, and the writer has written up to position 12. How many more positions can the writer write?
3. A window node has `stride=25, lookback=25, first=1`. How many new positions does each of its first five steps take? Why is it designed this way?
4. Why can't a stepper allocate its own memory? If it could, what would the scheduler lose?
5. Two sessions' prompts share their first 40 tokens, and `tokens_per_page=16`. How many pages of KV can the second session share? Why not all 40 tokens?
6. Write the Orpheus pipeline (language model, filter, SNAC) with `Pipeline.add`, and explain what happens if the `buffer` of `lm.text` is set too large.
7. A caller speaks over the model. Why does cesium handle this by closing a stream rather than by truncating one?

## References

- [cesium `docs/DESIGN.md`: the reasoning behind the four data structures](https://github.com/justkyriecai/cesium/blob/main/docs/DESIGN.md)
- [cesium `docs/NAMING.md`: the vocabulary](https://github.com/justkyriecai/cesium/blob/main/docs/NAMING.md)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention (Kwon et al., 2023)](https://arxiv.org/abs/2309.06180)
- [SGLang: Efficient Execution of Structured Language Model Programs (Zheng et al., 2024)](https://arxiv.org/abs/2312.07104)
- [vLLM V1: A Major Upgrade to vLLM's Core Architecture (vLLM blog, 2025)](https://vllm.ai/blog/2025-01-27-v1-alpha-release)
