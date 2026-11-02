# Naming

A plan for naming omni after what it is. Nothing here is built yet; each
step below is one commit that builds and passes on its own.

## The sentence

> The real world is streams with clocks.

Every name in omni should follow from that sentence. There are two root
words, **stream** and **clock**. Every other name is something done to a
stream (open, append, close, truncate, read) or a quantity of a clock
(time, period, lead, deadline). A name that cannot be said in those words
names a concept that should not exist, and the fix is to delete it, not
to rename it.

The four data structures keep their names, in this order:

- **Stream**: the world itself. Bounded, position-stamped, with a clock.
- **Stepper**: how a model keeps up with the world, one step at a time.
  Like a stepper motor, it never decides when to move; the scheduler
  pulses it.
- **Page**: the state a stepper keeps between steps.
- **Plan**: which streams a request joins, and through which steppers.

The scheduler does one thing: it keeps every clock on time.

## What is wrong today

The four names are right. What makes omni hard to read is what surrounds
them:

1. **A plan says how a stepper advances, and so does the stepper.**
   `plan.qwen_omni(chunk=self.wav.chunk, context=self.wav.context,
   first=self.wav.lead)` copies the vocoder's own numbers into the plan,
   and `plan.diffusion("dit", steps)` repeats `Dit(steps=...)`. Two
   sources of one fact; if they disagree the audio is wrong and nothing
   says so.
2. **`fed` is not a kind.** A fed node is an autoregressive node with an
   input stream. The plan can see that; it does not need to be told.
3. **Ports are numbers and requests are indices.** `from_port=1`,
   `{0: ("tokens", prompt)}`, `clocks={w: (start, rate, lead)}` keyed by
   node index. None of it reads without the plan open beside it.
4. **An edge is a stream under another name**, and a source is a node
   that runs nothing. Both exist only because streams are not first-class
   in the plan.
5. **Words that collide.** `Stream` is also a CUDA stream (`Lane.streams`).
   `lead` is both a clock's margin and token2wav's first window.
   `finish`/`eos` and `feed` say in three words what a stream says in
   one: close, append.

## The vocabulary

| Today | Becomes | Why |
|---|---|---|
| `Stream::finish()`, `eos()` | `close()`, `closed()` | Streams open and close. |
| `Scheduler::feed(id, node, tokens, close)`, `Engine.feed` | `append(...)` and `close(...)` | Two verbs, each one thing. |
| `Clock::deadline_ns(pos)` | `Clock::time_ns(pos)`; deadline = time − lead | A clock tells time; the deadline is the scheduler's reading of it. |
| `Clock.lead_ns` | unchanged | Keeps `budget` for one meaning only (below). |
| `reservation=(period, budget)` | `period=`, `budget=` | Two quantities, named. |
| `Manifest.kind = "ar" / "fed" / "map" / "diffusion"` | `autoregressive=True` / `stride=, lookback=, first=` / `steps=` | The stepper says how it advances, once. |
| plan `Kind` on every node | deleted | Read from the stepper. |
| `fed` | deleted | An autoregressive node with an input stream. |
| `Edge`, `connect`, `connect_port`, `from_port` | deleted; a node names the stream it reads | An edge is a stream. |
| `Kind::Source`, `("source",)` | `p.input("media")`: a stream the client gives | Input is not a node. |
| port 0, port 1 | named outputs: `text`, `hidden`, `codes`, `audio` | Say what is in them. |
| `{0: ...}` keyed by node index | keyed by name: `"thinker"`, `"code2wav.audio"` | |
| `Lane.streams` (CUDA) | `Lane.cuda_streams` | One `Stream` in the codebase. |
| token2wav `lead` | the stepper's `first` | One `lead` in the codebase. |

What does not change: `Stepper`, `step`, `bind`, `Row`, `Launch`, `tick`,
`window`, `stride`, `lookback`, `truncate`, `Page`, `Arena`, `Plan`,
`Lane`, and the HTTP API. These are already right, or they are the
vocabulary of inference that readers bring with them.

## What it reads like

A stepper says how it advances:

```python
class Code2Wav(Stepper):
    manifest = Manifest(name="code2wav", stride=25, lookback=25, first=1, apart=True)

class Talker(Stepper):
    manifest = Manifest(name="talker", autoregressive=True, kv=..., emit=...)

class Dit(Stepper):
    manifest = Manifest(name="dit", steps=50, state_pages=...)
```

A plan joins streams through steppers:

```python
def qwen3_omni(thinker="thinker", talker="talker", code2wav="code2wav") -> Plan:
    p = Plan()
    text, hidden = p.add(thinker, outputs=("text", "hidden"))
    codes = p.add(talker, hidden, outputs=("codes",))
    audio = p.add(code2wav, codes, outputs=("audio",))
    p.output(text, audio)
    return p
```

The plan names steppers, it does not hold them: `omni explain` prints a
plan without loading a model, and a plan stays data that can be printed,
diffed and rewritten by passes.

A request is said by name:

```python
rid = engine.submit(
    plan,
    prompts={"thinker": ("tokens", ids)},
    sampling={"thinker": {"temperature": 0.0}, "talker": {"temperature": 0.9}},
    clocks={"code2wav.audio": Clock(start=now + 0.3, rate=24_000, lead=0.05)},
)
engine.truncate(rid, "thinker.text", at=pos)   # barge-in: the talker and code2wav roll back with it
```

And a plan prints as what it is:

```
thinker   autoregressive                  -> thinker.text, thinker.hidden
talker    autoregressive  <- thinker.hidden  -> talker.codes
code2wav  stride 25, lookback 25, first 1  <- talker.codes   -> code2wav.audio
outputs   thinker.text, code2wav.audio
```

(`Plan.explain` alone prints the wiring; how each stepper advances comes
from its manifest, so `Engine.explain(plan)` prints both.)

## The commits

Python first, Rust after. Each Python step translates to the format the
core takes today, so the user-facing change lands, and is checked, before
the core moves under it.

1. **docs: a plan for naming after streams with clocks.** This file.

2. **core: streams close, clocks tell time, prompts are appended.**
   `stream.rs`: `finish` → `close`, `eos` → `closed`, `deadline_ns` →
   `time_ns` with the deadline computed in `sched.rs`. `sched.rs` and
   `py.rs`: `feed` → `append` plus `close`. `engine.py`: `append`,
   `close`; `feed` stays one release as a deprecated alias.
   *Check:* the Rust stream and scheduler tests, renamed and unchanged in
   what they assert.

3. **engine: lanes hold cuda streams.** `engine.py`, `graph.py`:
   `streams` → `cuda_streams` wherever it means CUDA. No behaviour.

4. **stepper: a manifest says how its stepper advances.**
   `stepper.py`: `kind` gives way to `autoregressive`, `stride`,
   `lookback`, `first`, `steps`; exactly one mode, checked at
   construction. `kind=` stays one release, mapped with a
   DeprecationWarning. Every model in `models/` declares its mode; the
   vocoders take their `first` from what is now `lead` in token2wav.
   `Engine.submit` fills each plan node's core kind from its stepper's
   manifest, so `plan.py` builders stop taking `chunk`, `context`,
   `first` and `steps`, and the server and CLI stop passing them.
   *Check:* CPU suite; GPU suite on Modal (token-exact models, CUDA
   graphs) since the vocoder windows now come from the stepper.

5. **plan: nodes read named streams.** `plan.py`: `add(stepper, *inputs,
   outputs=...)` returns streams, `input(name)` and `output(*streams)`;
   `Edge`, `connect` and source kinds leave the Python API (`add(name,
   stepper, kind)` and `connect` stay one release, deprecated).
   `Plan.to_dict` still writes the nodes, edges and ports the core takes.
   `engine.py`, `server.py`, `cli.py`, `bench/`, `scripts/`, tests:
   prompts, sampling, conds, inputs and clocks keyed by name; `truncate`
   takes a stream. `explain` prints the form above.
   *Check:* CPU suite, including server tests (the HTTP API must not
   change by a byte).

6. **core: the stepper says how it advances.** `StepperSpec` gains an
   `advance` field (`Autoregressive`, `Window { stride, lookback, first
   }`, `Denoise { steps }`); `plan::Node` loses `kind`; a fed node is an
   autoregressive node with an input. `submit` resolves each node's
   stepper to its id once, so the tick no longer hashes stepper names
   (`stepper_by_name[...]` is looked up in `pack` and `deadline` for
   every node of every request today). Mode checks that need the stepper
   (a window node needs an input) move from `Plan::validate` to `submit`.
   *Check:* `cargo test`; the scheduler tests construct steppers with
   their mode instead of plans with kinds. CPU suite, GPU suite.

7. **core: a plan is nodes and streams.** `plan.rs`: `Plan { nodes,
   streams }`, a stream with a name, the node and output that produce it
   (or none: the client gives it), its window and whether the client
   reads it; a node lists the streams it reads. `Edge`, `connect_port`,
   `from_port`, `sources()` and `Kind::Source` go. `sched.rs` indexes a
   request's streams by stream, not by node and port. `Plan.to_dict`
   writes this form directly and the translation from step 5 goes.
   *Check:* `cargo test`; CPU suite; GPU suite; one first-audio run
   (`modal run scripts/modal_gpu.py --speech`) against the number before
   this series, where differences under 10% are noise.

8. **docs: the vocabulary.** README, DESIGN.md, CLAUDE.md, CHANGELOG
   (with the table above for anyone upgrading), version 0.6.0. This file
   keeps the sentence and the vocabulary; the commit list goes.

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

## Done when

- None of `plan::Kind`, `Edge`, `from_port`, `Scheduler::feed`,
  `Stream::finish`, `deadline_ns`, `"fed"` or `"source"` is left in
  `core/src` or `python/omni`, except the deprecated aliases, each marked
  for removal in 0.7.
- No model or modality name appears in `core/src/sched.rs`.
- `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D
  warnings`, `cargo test`, `pytest -m "not gpu and not model"` and
  `modal run scripts/modal_gpu.py` pass at every commit that touches
  their layer.
- Every model is token-exact against transformers as before, and the
  HTTP API is unchanged.
