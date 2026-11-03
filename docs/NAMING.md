# Naming

## The sentence

> The real world is streams with clocks.

Every name in omni follows from that sentence. There are two root words,
**stream** and **clock**. Every other name is something done to a stream
(open, append, close, truncate, read) or a quantity of a clock (time,
rate, lead, deadline). A name that cannot be said in those words names a
concept that should not exist, and the fix is to delete it, not to
rename it.

The four data structures, in this order:

- **Stream**: the world itself. Bounded, position-stamped, with a clock.
- **Stepper**: how a model keeps up with the world, one step at a time.
  Like a stepper motor, it never decides when to move; the scheduler
  pulses it.
- **Page**: the state a stepper keeps between steps.
- **Plan**: which streams a request joins, and through which steppers.

The scheduler does one thing: it keeps every clock on time.

## The vocabulary

| Word | Means |
|---|---|
| stream | Positions in order, written by one node (or given by the client), read by any. A node's stream is called `node.output`: `thinker.text`, `code2wav.audio`. |
| window | How far a stream's writer may run ahead of its slowest reader. The only flow control. |
| close, closed | A stream ends: nothing more is appended. A prompt closes too, and only then does its node sample. |
| append | More of a prompt that streams in: a node submitted without one. |
| truncate | Drop a stream from a position on; its writer and everything downstream roll back with it. |
| clock | A stream's: `start`, `rate`, `lead`. Position p is due at its time, `start + p / rate`. |
| deadline | The scheduler's reading of a clock: the time, less the lead, inherited upstream through each reader's period. |
| period, budget | A stepper's reservation: the seconds between the steps it is promised, and the seconds a launch must fit. |
| node | A stepper's place in a plan: the streams it reads, if any, and the streams it writes. Named for its stepper. |
| input, output | `p.input("media")` is a stream the client gives; `p.output(...)` the streams the client reads. |
| autoregressive | A stepper that advances one position a step, each sampled token the next one's input. A node of one that reads a stream takes a page from it for every -1 of its prompt, then one a step. |
| stride, lookback, first | A window stepper: every step takes `stride` new positions with `lookback` before them, starting at `first` and growing to `stride`. |
| steps | A denoiser: that many steps over resident state, then one output. |
| `cuda_streams` | A lane's CUDA streams. The only other streams in omni. |

How a node advances is its stepper's to say, once, in its manifest; a
plan only names steppers. A request names what it means: prompts,
sampling and conds by node; clocks and inputs by stream.

## What it reads like

A stepper says how it advances:

```python
class Code2Wav(Stepper):
    def __init__(self, model, chunk=25, context=25, first=1):
        self.manifest = Manifest(name="code2wav", stride=chunk, lookback=context, first=first, apart=True)

class Talker(Stepper):
    manifest = Manifest(name="talker", autoregressive=True, kv=..., emit=...)

class Dit(Stepper):
    manifest = Manifest(name="dit", steps=50, state_pages=...)
```

A plan joins streams through steppers:

```python
def qwen3_omni(thinker="thinker", talker="talker", wav="code2wav") -> Plan:
    p = Plan()
    text, hidden = p.add(thinker, outputs=("text", "hidden"))
    codes = p.add(talker, hidden, outputs=("codes",))
    p.output(text, p.add(wav, codes, outputs=("audio",)))
    return p
```

A request is said by name:

```python
rid = engine.submit(
    plan,
    prompts={"thinker": ("tokens", ids)},
    sampling={"thinker": {"temperature": 0.0}, "talker": {"temperature": 0.9}},
    clocks={"code2wav.audio": Clock(start=time.monotonic() + 0.3, rate=24_000, lead=0.05)},
)
engine.truncate(rid, "thinker.text", at=pos)   # barge-in: the talker and code2wav roll back with it
```

And a plan prints as what it is (`Engine.explain`; `omni explain` prints
the wiring without a model loaded):

```
thinker   autoregressive                                      -> thinker.text, thinker.hidden
talker    autoregressive                   <- thinker.hidden  -> talker.codes
code2wav  stride 25, lookback 25, first 1  <- talker.codes    -> code2wav.audio
outputs   thinker.text, code2wav.audio
```

## What waits

Each of these is a capability, not a name, and waits for the model that
needs it:

- **Prompts as input streams.** An autoregressive node's prompt is still
  given whole at submit or appended to the node. When the client can
  append to any input stream, `append` targets a stream and that special
  path goes.
- **Sessions.** `submit` becomes `open` when a request's inputs can stay
  open.
- **Several inputs per node**, with a merge rule.
- **Arrival clocks**, where a deadline follows an input (a lead that is
  negative, or a budget of its own name).
- **Advance as free fields.** The Python face is fields already; the core
  keeps an enum of the three modes until a chunked video generator needs
  a combination that is not one of them.
- **Plans that grow.**
