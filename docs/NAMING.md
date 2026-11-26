# Naming

## The sentence

> The real world is streams with clocks.

Every name in cesium follows from that sentence. There are two root words,
**stream** and **clock**. Every other name is something done to a stream
(open, append, close, truncate, read) or a quantity of a clock (time,
rate, lead, deadline). A name that cannot be said in those words names a
concept that should not exist, and the fix is to delete it, not to
rename it.

## Borrowed words

Where cesium does what vLLM does, it says what vLLM says
(`max_num_batched_tokens`, `sliding_window`, prefix caching, chunked
prefill, placeholder, `schedule`, worker), so that someone who has read
vLLM reads cesium without a glossary. Where cesium does something vLLM does
not, it has a word of its own, and the word is the difference: a
**session** is not a request, a **stream** is not a connector, a
**stepper** is not a model runner, a **clock** has no counterpart. A
borrowed word must mean here exactly what it means there; one that would
bring in a concept cesium does not have (a sequence, a block) is not
borrowed, and the thing is named for what it is here (`max_batch_size`,
`tokens_per_page`).

## What a user sees

Three words, in the order a user meets them:

- **Session**: one call, one conversation, one video. It opens, it stays
  open as long as the world does, and it closes. A session is not a
  request: its inputs keep coming after it opens.
- **Stream**: what comes in and what goes out, positions in order, each
  on a clock that says when it is due. Given by the client (`mic`,
  `media`) or written by a stepper (`thinker.text`, `code2wav.audio`).
- **Pipeline**: the steppers a session runs through, and the streams
  between them. Data, printed by `cesium explain`.

## What a contributor sees

- **Stepper**: a model, bound once, that advances a batch of steps by one
  step. Like a stepper motor, it never decides when to move; the scheduler
  pulses it. Its **manifest** says how it advances and what it needs.
- **Page**: the state a stepper keeps between steps, in one **arena** per
  device. Weights, KV, latents and hidden states are all pages.
- **Batch**: what one `schedule` hands a stepper: many sessions' steps, run
  as one. A **step** is one session's part of it: its tokens, its pages,
  whether it samples.
- **Worker**: the thread (or, with `processes`, the process) that runs a
  device's batches in order.

The scheduler does one thing: it keeps every clock on time.

## The vocabulary

| Word | Means |
|---|---|
| session | A pipeline opened for a client: `engine.open(pipeline, ...)` returns its id. It ends when its outputs close, or is aborted. |
| stream | Positions in order, written by one stepper (or given by the client), read by any. A stepper's stream is called `stepper.output`: `thinker.text`, `code2wav.audio`. |
| buffer | How far a stream's writer may run ahead of its slowest reader. The only flow control. |
| open | A session opens: its pipeline, prompts, sampling, clocks and what the client gives at once. |
| append, close | More of a stream the client gives, as the world comes in; and that nothing more comes. What is appended after opens the stream again (a camera turned back on), until the client has closed every stream it gives: then they have ended. A node closes its own stream the same way, a turn at a time. And the client closes a stream it reads when it has heard enough: nothing more of the stretch is made. Barge-in. |
| truncate | Drop a stream from a position on; its writer and everything downstream roll back with it, to make it again. Rejected speculation. |
| clock | A stream's: `start`, `rate`, `lead`. Position p is due at its time, `start + p / rate`. One with no start keeps the world's pace: the scheduler starts it when the client first gives. |
| deadline | The scheduler's reading of a clock: the time, less the lead, inherited upstream through each reader's period. |
| schedule | One round of the scheduler: what runs now, as batches, earliest deadline first. |
| hold | A batch whose every step has slack waits for the frames the world is still to give, so that they ride in one batch. Sooner than the clock is worth nothing. |
| period, budget | A stepper's reservation: the seconds between the steps it is promised, and the seconds a batch must fit. |
| prompt, placeholder | What a stepper is given before it samples; a `-1` in it is a placeholder, filled from the stream the stepper reads (an encoder's pages). |
| node | Inside the core only: a stepper's place in a pipeline, the streams it reads and writes. A user names the stepper. |
| autoregressive | A stepper that advances one position a step, each sampled token the next one's input. |
| stride, lookback, first | A window stepper: every step takes `stride` new positions with `lookback` before them, starting at `first` and growing to `stride`. |
| num_inference_steps | A denoiser: that many steps over resident state, then one output. |
| max_num_batched_tokens, max_batch_size | What one batch may hold: tokens, and steps. |
| kv_page_bytes, tokens_per_page | A page of KV: its size, and the positions it holds. |
| sliding_window | The positions of KV an autoregressive stepper keeps; the pages before them go back as it goes. |
| own_worker | A stepper that runs on a worker of its own, beside its device's others. |
| chunk_rows, chunk_tokens | A stepper that runs chunks of prompts apart from single positions, as programs of fixed sizes: how many rows a batch of chunks may have, and the sizes in tokens. The scheduler never makes one batch of both kinds, and bounds a batch of chunks by what its program was seen to take. |
| position_rows | A stepper that runs a batch of single positions as a program of fixed rows: the sizes. A batch runs as the smallest that holds it, and the scheduler counts it as that many rows. |
| `cuda_streams` | A worker's CUDA streams. The only other streams in cesium. |

How a stepper advances is its own to say, once, in its manifest; a
pipeline only names steppers. A session names what it means: prompts,
sampling and conds by stepper; clocks and inputs by stream.

## What it reads like

A stepper says how it advances:

```python
class Code2Wav(Stepper):
    def __init__(self, model, chunk=25, context=25, first=1):
        self.manifest = Manifest(name="code2wav", stride=chunk, lookback=context, first=first, own_worker=True)


class Talker(Stepper):
    manifest = Manifest(name="talker", autoregressive=True, kv_page_bytes=..., tokens_per_page=16, emit=...)


class Dit(Stepper):
    manifest = Manifest(name="dit", num_inference_steps=50, state_pages=...)
```

A pipeline joins streams through steppers:

```python
def qwen3_omni(thinker="thinker", talker="talker", wav="code2wav") -> Pipeline:
    p = Pipeline()
    text, hidden = p.add(thinker, outputs=("text", "hidden"))
    codes = p.add(talker, hidden, outputs=("codes",))
    p.output(text, p.add(wav, codes, outputs=("audio",)))
    return p
```

A session is opened by name:

```python
session = engine.open(
    pipeline,
    prompts={"thinker": ("tokens", ids)},
    sampling={"thinker": {"temperature": 0.0}, "talker": {"temperature": 0.9}},
    clocks={"code2wav.audio": Clock(start=time.monotonic() + 0.3, rate=24_000, lead=0.05)},
)
```

```python
engine.close(call, "flow.pcm")  # a caller has heard enough: nothing more of the turn is made
engine.truncate(session, "lm.text", at=pos)  # taken back, to be said again: the codec behind it rolls back too
```

And a pipeline prints as what it is (`Engine.explain`; `cesium explain`
prints the wiring without a model loaded):

```
thinker   autoregressive                                      -> thinker.text, thinker.hidden
talker    autoregressive                   <- thinker.hidden  -> talker.codes
code2wav  stride 25, lookback 25, first 1  <- talker.codes    -> code2wav.audio
outputs   thinker.text, code2wav.audio
```

## What waits

Each of these is a capability, not a name, and waits for the model that
needs it:

- **Several inputs per node**, with a merge rule.
- **Arrival clocks**, where a deadline follows an input (a lead that is
  negative, or a budget of its own name).
- **Advance as free fields.** The Python face is fields already; the core
  keeps an enum of the three modes until a chunked video generator needs
  a combination that is not one of them.
- **Pipelines that grow.**
