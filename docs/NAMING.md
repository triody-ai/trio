# Naming

This page is cesium's vocabulary: where the names come from, which ones are
borrowed from vLLM, and what each one means.

## Where the names come from

cesium's design starts from one sentence:

> The real world is streams with clocks.

There are two root words, **stream** and **clock**. Every other name is
either something done to a stream (open, append, close, truncate, read) or
a quantity of a clock (time, rate, lead, deadline). If a name cannot be
explained in those terms, the concept it names should not exist, and the
fix is to delete the concept, not to rename it.

## Words borrowed from vLLM

Where cesium does what vLLM does, it uses vLLM's word, so that someone who
has read vLLM can read cesium without a glossary. Examples:
`max_num_batched_tokens`, `sliding_window`, prefix caching, chunked
prefill, placeholder, `schedule`, worker.

Where cesium does something vLLM does not, it uses its own word, and the
word marks the difference:

| cesium | is not | because |
|---|---|---|
| session | a request | its inputs keep arriving after it opens |
| stream | a connector | it carries data between nodes and to and from the client, and it has a clock |
| stepper | a model runner | it never decides what to run |
| clock | (no counterpart) | vLLM has no notion of when an output is due |

A borrowed word must mean exactly what it means in vLLM. If it would bring
in a concept cesium does not have, cesium does not borrow it and names the
thing for what it is here: `max_batch_size`, not a number of sequences;
`tokens_per_page`, not a block size.

## Words a user meets

In the order a user meets them:

- **Session**: one call, one conversation or one video. It opens, stays
  open as long as its inputs keep coming, and closes. A session is not a
  request, because its inputs keep arriving after it opens.
- **Stream**: data coming in or going out, as positions in order, each on
  a clock that says when it is due. The client gives some streams (`mic`,
  `media`); steppers write the others (`thinker.text`, `code2wav.audio`).
- **Pipeline**: the steppers a session runs through and the streams
  between them. It is plain data, and `cesium explain` prints it.

## Words a contributor meets

- **Stepper**: a model, bound once, that advances a batch of steps by one
  step. Like a stepper motor, it never decides when to move; the scheduler
  pulses it. Its **manifest** says how it advances and what it needs.
- **Page**: the state a stepper keeps between steps, held in one
  **arena** per device. Weights, KV, latents and hidden states are all
  pages.
- **Batch**: what one `schedule` hands a stepper: the steps of many
  sessions, run together. A **step** is one session's part of a batch: its
  tokens, its pages, and whether it samples.
- **Worker**: the thread (or, with `processes`, the process) that runs a
  device's batches in order.

The scheduler has one job: to keep every clock on time.

## Glossary

| Word | Meaning |
|---|---|
| session | A pipeline opened for a client. `engine.open(pipeline, ...)` returns its id. It ends when every node in it is done, when it fails, or when it is aborted. |
| stream | Positions in order, written by one node (or given by the client) and read by any number of readers. A node's stream is named `node.output`, for example `thinker.text` or `code2wav.audio`. |
| buffer | How far a stream's writer may run ahead of its slowest reader. It is the only flow control. |
| open | Start a session with its pipeline, prompts, sampling, clocks, and whatever input the client has at the start. |
| append | Add more positions to a stream the client gives, as input arrives. Appending to a closed stream reopens it (for example, a camera turned back on), until the client has closed every stream it gives; then those streams have ended. |
| close | Mark that nothing more is coming on a stream. A node closes its own stream the same way, one turn at a time. The client can also close a stream it reads when it has heard enough: nothing more of the current stretch is made. This is barge-in. |
| stretch | One run of a stream from where it opened to where it closed: a turn of a call. |
| truncate | Drop a stream from a position onward. Its writer and every node downstream roll back with it and make the dropped part again. This is how rejected speculation is undone. |
| clock | A stream's `start`, `rate` and `lead`. Position p is due at `start + p / rate`. A clock with no start follows the world's pace: the scheduler starts it when the client first gives input. |
| deadline | When the scheduler must have a position ready: its due time minus the clock's lead, propagated upstream by subtracting each reader's period. |
| schedule | One round of the scheduler: it decides what runs now, as batches, earliest deadline first. |
| held | A batch in which every step has slack is held back for frames the world has not yet given, so that they run in the same batch. Finishing earlier than the clock needs gains nothing. |
| period, budget | A stepper's reservation, if it makes one: the seconds between the steps it is promised, and the seconds a batch must fit in. |
| prompt, placeholder | What a stepper is given before it samples. A `-1` in a prompt is a placeholder, filled from the stream the stepper reads (for example an encoder's pages). |
| node | A stepper's place in a pipeline: the streams it reads and writes. It has its stepper's name unless it is given one (needed when a pipeline uses a stepper twice). A session's prompts, sampling and conditions are given per node. |
| autoregressive | A stepper that advances one position per step; each sampled token is the next step's input. |
| stride, lookback, first | A window stepper: each step takes `stride` new positions with `lookback` positions before them. Steps start at `first` positions and grow to `stride`. |
| num_inference_steps | A denoising stepper: it runs that many steps over resident state, then produces one output. |
| door | Where the scheduler admits or refuses a session when it opens (`core/src/sched/door.rs`). |
| refusal | The reason the door gives for not admitting a session (`closing`, `sessions`, `memory`, `late`). |
| `cuda_streams` | A worker's CUDA streams. These are the only other things in cesium called streams. |

The other manifest fields (how much a batch may hold, the size of a page,
what a step emits, how many slots a stepper keeps) are documented in
`python/cesium/stepper.py`, each with its meaning. The table above lists
the words, not every field.

How a stepper advances is declared once, in its manifest; a pipeline only
names steppers. A session refers to everything by name: prompts, sampling
and conditions by node; clocks and inputs by stream.

## Examples

A stepper declares how it advances:

```python
class Code2Wav(Stepper):
    def __init__(self, model, chunk=25, context=25, first=1):
        self.manifest = Manifest(name="code2wav", stride=chunk, lookback=context, first=first, own_worker=True)


class Thinker(Stepper):
    manifest = Manifest(name="thinker", autoregressive=True, kv_page_bytes=..., tokens_per_page=16, emit=...)


class Dit(Stepper):
    manifest = Manifest(name="dit", num_inference_steps=50, state_pages=...)
```

A pipeline connects streams through steppers:

```python
def qwen3_omni(thinker="thinker", talker="talker", wav="code2wav") -> Pipeline:
    p = Pipeline()
    text, hidden = p.add(thinker, outputs=("text", "hidden"))
    codes = p.add(talker, hidden, outputs=("codes",))
    p.output(text, p.add(wav, codes, outputs=("audio",)))
    return p
```

A session is opened with everything named:

```python
session = engine.open(
    pipeline,
    prompts={"thinker": ("tokens", ids)},
    sampling={"thinker": {"temperature": 0.0}, "talker": {"temperature": 0.9}},
    clocks={"code2wav.audio": Clock(start=time.monotonic() + 0.3, rate=24_000, lead=0.05)},
)
```

```python
engine.close(call, "flow.pcm")  # the caller has heard enough: nothing more of the turn is made
engine.truncate(session, "lm.text", at=pos)  # undo from pos and make it again: the codec behind it rolls back too
```

A pipeline prints as nodes and streams (`Engine.explain`; `cesium explain`
prints the wiring without loading a model):

```
thinker   autoregressive                                      -> thinker.text, thinker.hidden
talker    autoregressive                   <- thinker.hidden  -> talker.codes
code2wav  stride 25, lookback 25, first 1  <- talker.codes    -> code2wav.audio
outputs   thinker.text, code2wav.audio
```

## Not yet supported

Each of these is a missing capability, not a missing name. Each waits for
a model that needs it:

- **A node that advances over several inputs at once**, with a rule for
  merging them. A denoising node can already read several inputs, each in
  full, one after another.
- **Advancing as independent fields.** The Python `Manifest` already uses
  separate fields. The core keeps an enum of the three ways to advance
  until a chunked video generator needs a combination that is not one of
  them.
- **Pipelines that grow.**
