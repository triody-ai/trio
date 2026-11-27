# Design

This page explains why cesium is built the way it is. The README says what
cesium does; this page says why it has four data structures and one
scheduler, and which checks keep the code that way.

## Principles

cesium follows six principles. Each one is enforced in the cheapest place
that can enforce it: first by the code itself, so that a violation does not
compile; then by a static check; then by a test; and only last by a
reviewer. A principle that only a sentence enforces depends on someone
remembering it.

| Principle | What it means | How it is enforced |
|---|---|---|
| **The real world is streams with clocks.** | The four data structures come from this sentence, and every name in the code comes from them. A concept that cannot be described in these terms should be removed. | Review. [NAMING.md](NAMING.md) is the vocabulary. |
| **On time, or refused.** | Finishing earlier than the clock needs gains nothing. Finishing later is a failure. A session that would make the open sessions late is not admitted. | The door (`core/src/sched/door.rs`) admits or refuses each session. Late positions are counted where they are handed over and exposed at `/metrics`. `cesium bench` measures it on a card, and the runs kept in `bench/journals/` are replayed by the tests through the current scheduler. |
| **One scheduler, which knows no model.** | The scheduler sees streams, pages and nodes waiting for positions. If a model needs something the scheduler cannot express, the data structures change, not the scheduler. | The core is Rust and receives only manifests and pipelines, nothing about a model. How a node advances is private to `sched/node.rs`, so scheduler code that branched on it would not compile. Whether a new manifest field is a general capability or one model's special case is decided in review. |
| **Components do not reach into each other.** | The scheduler, the kernels, the models, the engine and the servers each import only the components below them. One can be made faster or replaced without reading the others. | `.github/scripts/components.py` lists the components in order and what each may import. A check reads every import and rejects any the table does not allow. It runs on every commit. |
| **Each component has its own oracle.** | A kernel is tested against its torch reference, a model against transformers, diffusers or the vendor's loop, and a server against what the engine returns for the same request. Each thing is tested once, in its own layer. | The layout of `tests/`, checked by `.github/scripts/check_tests.py`. |
| **A change costs what it touches.** | A change must pass the tests of the components it touches and of the components that import them. For most changes that takes seconds. Adding models does not make a pull request slower to check. | `scripts/check` and CI both select tests from the same table. The full suite runs every night. |

## The problem

Most serving engines were built for one autoregressive model, and their
core data structures assume it: a session is a token sequence with a KV
block table, the scheduler batches one model, and a worker process owns
one model.

Omni models break that assumption. In a speech model, encoders feed a
thinker, the thinker feeds a talker, and the talker feeds a vocoder. In an
image model, a text encoder feeds a diffusion transformer, which feeds a
VAE. The usual workaround runs one engine per network with an
orchestrator in front. That has three costs:

- no component sees the whole graph, so no one can schedule it as a whole;
- memory is partitioned per network at startup;
- every intermediate result is copied across a process boundary.

A better orchestrator does not remove these costs. cesium instead uses
data structures that describe the whole graph.

## Four data structures

Real-time inputs and outputs are streams with clocks: speech that must
play on time, text that a reader is waiting for, frames that a screen
shows. cesium has four data structures built on that idea: stream,
stepper, page and pipeline. [NAMING.md](NAMING.md) defines the words used
for them.

### Stream

A stream is a bounded sequence of positions, each with a timestamp, and
optionally a clock. One node writes it, or the client gives it. Any number
of nodes and the client can read it.

**Flow control.** The stream's buffer is the only flow control. A writer
can run ahead of its slowest reader by at most the buffer's size; when it
reaches that limit, the scheduler stops scheduling the writer. Lookback
(how many positions a reader keeps before its cursor) is how long data is
retained.

**Close and reopen.** A stream closes when nothing more is coming. When
its writer writes again, the stream reopens. A turn of a call is one
*stretch* of a stream: from where it opened to where it closed. When a
stretch ends, every node behind it ends its own stretch there and starts
again with the next one:

- a window node flushes what it has;
- a node that reads one element at a time returns to its prompt and
  frees the pages of what it said since.

The client is told when a stretch it reads is complete (the `Paused`
event). A stream has *ended* when it is closed and nothing will reopen
it: its writer is done, or, for a stream the client gives, the client has
closed every stream it gives.

**Barge-in.** A stream can be closed from the reading end too. When a
caller talks over the model, the client closes the stream it reads. The
current stretch ends: no node behind it makes more of it, up to the node
that owns the stretch. That node is told with its next step (`step.cut`)
and ends its turn as if it had ended it itself. Barge-in does not undo
anything that was already made.

**Truncation.** Truncation does undo. Truncating a stream at a position
rolls its writer back to that position, together with every node
downstream, and they make the dropped part again. For an autoregressive
node this means keeping fewer tokens and re-running the last kept token to
get its logits. Rejected speculation works the same way, with no extra
machinery. Only a node that can make the dropped part again can be rolled
back, so the scheduler refuses to truncate:

| Truncation is refused for | Why |
|---|---|
| a stream the client gives | there is no writer to roll back |
| a node that writes more than one stream | its outputs would have to be rolled back together |
| a node that reads pages | the pages it read have been consumed |
| a denoising node | it does not make its output position by position |

**Clocks.** A clock has three values: `start`, `rate` and `lead`.
Position `p` of the stream is due at `start + p / rate`. The position's
deadline is that time minus `lead`. Deadlines propagate upstream through
the graph: each reader subtracts its period. That way, the LLM feeding a
vocoder knows when each token is needed.

A clock can exist before it has a start. A stream the world gives, such
as a call's microphone, has a rate and a lead but no start until its
first frame arrives. The scheduler starts the clock then, so that the
output for a position is due one period after the position arrived. When
a session falls a full beat behind, the scheduler moves its clocks later by
whole periods. Sessions with the same rate are kept on the same beat, so
that their steps are due together and run in one batch, however each
session was given its input.

### Stepper

A stepper is how a model keeps up with the world: a function that
advances a batch of steps by one step over resident state. An
autoregressive decode step, a denoising step, an encoder pass and a
vocoder window are all steps. The scheduler batches steps across sessions
whatever the network is, because batching steps is the only thing it
does. Like a stepper motor, a stepper never decides when to move; the
scheduler pulses it.

The contract has three parts:

| Method | What it does |
|---|---|
| `manifest` | Says what the stepper needs and how it advances. |
| `bind` | Takes the stepper's memory from the arena, once. |
| `step` | Advances a batch. |

A manifest declares exactly one of three ways to advance:

| Way | One step |
|---|---|
| autoregressive | one position; each sampled token is the next step's input |
| window | `stride` new positions, with `lookback` positions before them; the first step is `first` long |
| denoising | one of `num_inference_steps` steps over resident state |

The manifest says this once, and a pipeline never repeats it.

A stepper never chooses which steps to run, and it takes all its memory
from the arena. A step arrives with its KV pages, its resident state, and
the pages for what it emits (an autoregressive node's on its second
output, a window's on its first). The scheduler takes back any of those
pages the step did not fill. Allocating memory is admission, and
admission is the scheduler's job. The one exception is declared in the
manifest: a stepper that keeps a session's state in a slot of its own
(such as a codec's streaming state) declares how many `slots` it has, and
the door counts them.

Prefill is not a special case. It is a step over n tokens, and chunked
prefill is the scheduler choosing n.

### Page

A page holds the state a stepper keeps between steps. There is one arena
per device; each arena is a pool of a single allocator.

- Weights are pinned runs of chunks.
- KV, latents and codec state are pages of slab classes carved from
  chunks.
- A page is addressed as (chunk, slot), so models with different page
  sizes share one arena.
- A class lives in one pool. A stepper reads another device's pages by
  their class: the talker gathers the thinker's vectors where the thinker
  wrote them.
- Reference counts allow sharing. A content index gives prefix caching,
  with LRU eviction when the arena is full.

Because all state is pages, memory moves between models as they need it
instead of being split up at startup. Preemption needs nothing
model-specific: the victim's pages are freed, and the session is
recomputed later, with the content index recovering most of it.

### Pipeline

A pipeline says which steppers a session runs through and which streams
connect them. It is plain data made of nodes and streams, so it can be
printed (`cesium explain`) and compared.

- A node names its stepper, the stream it reads (if any), and the streams
  it writes. A node's streams are named `node.output`.
- A stream no node writes is one the client gives.
- A node advances over at most one stream. A denoising node may read
  several, each in full, one after another (for example a prompt's hidden
  states, then its conditions).
- The pipeline names steppers but does not hold them. How a node advances
  is read from its stepper's manifest when a session is opened.

**Media.** A session's media are a stream like any other. The client gives
the clips and images in prompt order on `media`. The encoder is a window
node over that stream and emits one page per token. The thinker is an
autoregressive node that reads those pages wherever its prompt has a `-1`.
The scheduler hands the encoder its pages with each step and takes back
what the step did not fill; it knows nothing about clips or images. Where
an image's tokens sit among the thinker's positions is the thinker's
concern: a prompt chunk that reads pages carries the tokens before it, and
a batch can give RoPE positions separately from KV slots.

**Several outputs.** A node can write more than one stream. The first is
its main output; the others carry extra data its stepper produces. The
thinker of an omni model writes `thinker.text` and `thinker.hidden`, one
page per position, and the talker reads `thinker.hidden`. The talker's
prompt is assembled once the thinker's prompt positions have arrived;
after that, each step takes the next page, or pads once the thinker is
done. The scheduler has no notion of thinkers or talkers. It sees streams,
pages and a node waiting for positions.

A session refers to everything by name: prompts, sampling and conditions
by node; clocks and the client's inputs by stream.

## Scheduling

On every tick, for each stepper, the scheduler:

1. collects the runnable nodes;
2. orders them by the deadline of what they produce next, earliest first,
   with undated work last;
3. packs steps until the token budget, the time budget or the earliest
   deadline would be exceeded.

Memory is allocated as steps are packed. If a running session cannot grow,
the scheduler preempts the most recently admitted session instead of
stalling.

New work whose input is already complete can wait, so it is admitted and
waits for memory and time. New work that the world is still feeding, such
as a live call, cannot wait for either. The door admits it only if its
pages are available and one round of every stepper still fits in a beat
with it added. Otherwise the door refuses it and gives the reason.

### Cost model

Each row of a step contributes a small resource vector: rows, tokens,
tokens × context, and bytes of state read. A batch's cost is a function of
the sum of its rows' vectors. That function is fitted online by recursive
least squares, with every executed step as a sample. Because cost is
additive, packing a batch is a linear scan instead of a search.

The fit forgets old samples, so it follows a machine whose speed changes.
It forgets only in the directions it is shown: a server that runs the same
batch for an hour keeps what it knew about every other batch.

### Prompts as fixed programs

The fit is an estimate, and it is accurate for batches it has seen many
times, such as steps of one token per row. It is not used where it cannot
know the answer. A stepper always runs a batch to the end, so a step that
can wait (a prompt, which has no deadline) must finish before the next
step the world is about to give has to start. That needs a bound, not an
estimate.

A stepper that runs prompt chunks as programs of fixed sizes (one captured
CUDA graph per size) declares those sizes in its manifest (`chunk_rows`,
`chunk_tokens`). The scheduler then:

- never mixes prompt chunks and single positions in one batch;
- records how long each program was observed to take;
- gives a prompt that has to yield the largest program that will finish
  in time, filled to its tokens.

As a result, when a new call joins while others are talking, its prompt is
processed between their frames.

### Single positions as fixed programs

Steps of one token per row also run as programs: a captured graph for each
of a few batch sizes. A batch runs as the smallest graph that holds it.
Its time is therefore linear in the graph's rows and a staircase in the
batch's own rows. For PersonaPlex on an H200 at short context, a batch of
64 calls takes 18 ms and a batch of 65 takes 23 ms, because 65 rows run as
the 96-row graph. A stepper declares its sizes (`position_rows`), and the
cost model is fitted on the rows that actually ran.

### Reservations

A stepper may reserve a `period` and a `budget`. When it does, deadline
propagation uses the period instead of the measured step time. This is how
real-time systems break the circular dependency between "how long will
this step take" and "what is in the batch". When it does not, the
scheduler uses the cost model's prediction for a step that includes every
live session. No model served today reserves one; the fitted cost has been
enough.

### Slots

A stepper that keeps a session's state in slots of its own rather than in
pages (such as a codec's streaming state) declares how many slots it has.
The door admits no more sessions than the stepper with the fewest slots
can hold. One session too many is refused at the door, instead of failing
at the first step that finds no free slot.

## Process model

cesium runs one scheduler, however many devices there are.

**Workers.** Each device's steppers run in order on a worker, so a page is
never reused while a step that holds it is in flight. A stepper whose steps
hold no pages may have a worker of its own (`own_worker`). A worker that
finishes a step calls the scheduler itself, so devices keep each other
busy without a coordinating thread in between. Python runs the math
(model code and kernels) and nothing else; what runs next is decided in
Rust.

**Threads or processes.** A worker is either a thread of the engine's
process or, with `Engine(processes=True)`, a worker process per device.

| | Threads (default) | Worker processes |
|---|---|---|
| Address space | shared | one process per device; the scheduler's process never touches a device |
| Handing a tensor between models | a page reference on the same device; one copy, made by the consumer, across devices | a page is read only in the process of its device |

The scheduler is the same in both modes, because it never touches bytes:
the arena keeps the accounts and the worker holds the memory. What is sent
to a worker is a batch, a few hundred bytes describing the steps; what
comes back is tokens and page numbers. A stepper is constructed where it
is described and bound where it runs. While binding it may ask the
scheduler for memory; during a step it asks for nothing.

**Device groups.** A stepper may run on a group of devices, for example
`engine.add(h3, device=(0, 1, 2, 3))`. This requires worker processes
(`Engine(processes=True)`) and a manifest that says how a step splits
(`Manifest.parallel`). The scheduler does not see the group: it makes one
batch per step, as for any stepper. The engine sends that batch to every
device in the group. On each device the stepper runs as one rank's share
of the step and exchanges what the other ranks need through collectives.
The leader (the first device) holds the node's pages and reports the
result. A group of one device is the ordinary case, so the same code runs
on one device.

Every batch reaches the workers in one order, the engine's. So the devices
of a group enter their collectives in the same order, and none waits on
another forever. Within a step a group runs in lockstep; between steps it
belongs to the scheduler again, and the next step may be for another
session.

**Next.** Pages shared across worker processes (each device's arena
exported once over CUDA IPC) are planned. After that, worker processes
become the default, and threads remain for a single device.

### Garbage collection

While an engine runs, Python's garbage collector is held off. A
collection of the oldest generation stops every thread: it took 25 to
50 ms, about once every 30 seconds, under whatever step was running.
`Engine.run` therefore:

- freezes what is already loaded (weights, graphs) out of the collector's
  view;
- collects nothing while a session is open;
- sweeps the cycles sessions left behind when no session is open;
- shortens the interpreter's switch interval to 0.5 ms, because the
  engine's thread shares the interpreter with whatever feeds it (such as a
  server's event loop).

The engine does this whoever runs it, and restores the previous settings
when it stops.

## What is deliberately not here

- No stage abstraction. There are models and streams.
- No orchestrator on the token path.
- No model-specific code in the scheduler.
- No tensor compiler. Kernels are a registry, and each fast implementation
  is checked against a torch reference.
