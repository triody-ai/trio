# Design

This is the reasoning behind trio's shape. The README says what it is;
this says why, and what holds the code to it.

## What trio holds to

Seven things. Each is held where it is cheapest to hold: by the code
itself where a mistake can be made impossible to write, by a check that
needs nothing run, by a test, and only then by a sentence and a reader.
A principle with nothing but a sentence behind it is one somebody has to
remember.

| | What it means here | What holds the code to it |
|---|---|---|
| **The real world is streams with clocks.** | Four data structures follow from that sentence, and every name from them. A concept that cannot be said in those words should not exist. | Review: this one is judgment. [NAMING.md](NAMING.md) is the vocabulary. |
| **On time, or refused.** | Faster than the clock is worth nothing; late is a failure; a session that would make the others late is not let in. | The door (`core/src/sched/door.rs`). What was late is counted where it is handed over (`/metrics`). `trio bench`, and the runs kept in `bench/journals/`, replayed by the tests through the scheduler as it is. |
| **One scheduler, which knows no model.** | It sees streams, pages and nodes waiting for positions. A model that needs something it cannot say changes the data structures, not the scheduler. | The core is Rust and is handed manifests and pipelines, nothing of a model. The way a node advances is private to `sched/node.rs`: a part of the scheduler that branched on it would not compile. Whether a new manifest field is a capability or one model's special case is review. |
| **Components do not reach into one another.** | The scheduler, the kernels, the models, the engine and the servers each import only what is beneath them, so one can be made faster, or replaced, without the others being read. | One table, `.github/scripts/components.py`: the components in order and what each may import. A check reads every import and refuses one the table does not name; it runs on every commit. |
| **Each component has its own oracle.** | A kernel is held to its torch reference, a model to transformers, diffusers or the vendor's loop, a server to what the engine gives for the same request. A thing is tested once, where it lives. | The layout of `tests/`, checked (`.github/scripts/check_tests.py`). |
| **The core holds no knob; a model's knobs are its recipe's.** | What the scheduler, the door and the servers decide by is derived from what a model declares or measured on the machine as it runs. What is left to choose (when a batch goes, how much it leaves itself, how many calls the door holds, how fast the cost model forgets) is a knob of one stepper, and its value is data: one recipe for each model and card, made by load-testing that model on that card (`trio tune`, to come) and served as it is, fixed (`trio serve`). Tuning one model on one card cannot move another model, or the same model on another card. | `Knobs` has no default: a stepper is registered with its own, and the scheduler reads a stepper's knobs for that stepper alone. `core/src/sched/isolation_tests.rs` turns every knob of one model and finds the other's every batch and token unmoved, to the nanosecond. A recipe is one file, whole, reading no other (`tests/engine/test_recipe.py`). The register (`plan/CONSTANTS.md`) names every number on the decision path and where it comes from; `tests/ci/test_constants.py` fails on one it does not name, and on a number in the core it does not call derived. |
| **A change costs what it touches.** | What a change has to pass is the tests of the components it is in and of those that import them: seconds for most. The number of models does not change what a pull request costs. | `scripts/check`, and CI, both reading the same table. Everything runs at night. |

## The problem

Serving engines were built for one autoregressive model. Their core data
structures say so: a session is a token sequence with a KV block table, a
scheduler batches one model, a worker process owns one model. Every
"omni" model breaks that assumption: encoders feed a thinker, a thinker
feeds a talker, a talker feeds a vocoder; a text encoder feeds a diffusion
transformer feeds a VAE. Bolting engines together, one per network, with an
orchestrator in front, leaves nobody who sees the whole graph, partitions
memory per network, and copies every intermediate through a process
boundary.

The fix is not a better orchestrator. It is data structures that describe
the graph.

## Four data structures

The real world is streams with clocks: speech that must play on time,
text a reader waits for, frames a screen shows. The four data structures
follow from that sentence, and every other name follows from them
([NAMING.md](NAMING.md)).

### Stream

The world itself: bounded, position-stamped, with a clock. A stream is
written by one node, or given by the client, and read by any number of
nodes and the client. The buffer is the only flow control: a writer whose
slowest reader lags stops being scheduled. Lookback is retention. A
stream closes when nothing more comes, and what its writer says next
opens it again: a turn of a call is a stretch of a stream, from where it
opened to where it closed. Every node behind a stretch ends its own there
(a window flushes, a node that reads an element at a time goes back to
its prompt and gives up the pages of what it said since) and begins again
with the next, and the client is told a stretch it reads is whole
(`Paused`). A stream has ended when it is closed and nothing will open it
again: its writer is done, or the client, who gave it, has closed every
stream it gives.

A stream closes from either end. Whoever reads one may have heard
enough: a caller speaks over what a model is saying. The client closes
the stream it reads, and the stretch it was in is over: no node behind
it makes more of it, as far up as the node whose stretch it was, which
is told with its next step and ends its turn as it would have ended one
itself. What that node made for the stretch in a step already under way
when the stretch closed has nowhere to go, and is dropped. The client is
told at which position of the node's first stream it was told (`Cut`):
what it says from there on, it says knowing. That is barge-in, and it
takes nothing back.

Truncation takes back: at a position it rolls the writer back (for an AR
node: fewer tokens, its last kept token re-run for logits) and
everything downstream with it, to be made again, which is how rejected
speculation works without special machinery. What can be rolled back is
what can be made again: a node whose streams advance together, cut at the
same position, that still has what it read and what its next step attends
to. A node that keeps a window of context goes back only as far as its
window still reaches. A denoising node cannot be.

A clock need not have started. A stream the world gives tells its time
only when the world starts giving it (a call's microphone, at its first
frame): its clock has a rate and a lead and no start, and the scheduler
starts it when the first position is given, with what is made of a
position due a period after the position came. A session the world has
fallen a beat behind takes its clocks with it, by whole periods; and the
sessions of a rate keep one beat, so that their steps are due together
and ride in one batch, however each was given.

A clock tells time: position p of its stream is due at `start + p /
rate`. The deadline is the scheduler's reading of it, that time less the
clock's lead, and it inherits upstream through the graph, minus each
reader's period, so the LLM feeding a vocoder knows when each token is
needed.

### Stepper

How a model keeps up with the world, one step at a time: a function that
advances a batch of steps by one step over resident state. AR decode, a
denoising step, an encoder pass, a vocoder window. One scheduler batches
steps across sessions whatever the network is, because batching is the
only thing it does. Like a stepper motor, a stepper never decides when to
move; the scheduler pulses it.

The contract is small on purpose: `manifest` (what the stepper needs, and
how it advances), `bind` (take memory once), `step` (advance a batch). A
manifest says one of three ways to advance: autoregressive (one position
a step, each sampled token the next one's input), a window (`stride` new
positions a step with `lookback` before them, the first step `first`
long), or `num_inference_steps` of denoising over resident state. It says
so once; a pipeline never repeats it. A stepper never decides which steps
to run, and takes its memory from the arena: a step arrives with its KV
pages, its resident state and the pages for what the step emits (an
autoregressive node's on its second output, a window's on its first), and
the scheduler takes back whatever the step did not fill. Memory is
admission, and admission is the scheduler's. The one exception says so in
the manifest: a stepper that keeps a session's state in a slot of its own
(a codec's streaming state) declares how many `slots` it has, and the
door counts them.

Prefill is not special: it is a step over n tokens. Chunking is the
scheduler's choice of n, not a model feature.

### Page

The state a stepper keeps between steps. One arena per device, each a
pool of one allocator. Weights are pinned runs of chunks; KV, latents and
codec state are pages of slab classes carved from chunks. A page is
addressed as (chunk, slot) so any model's page size fits one arena; a
class lives in one pool, and a stepper reads another device's pages by
their class (the talker gathers the thinker's vectors where the thinker
wrote them). Reference counts give sharing; a content index gives prefix
caching for free, with LRU eviction when the arena is full.

Memory flows between models instead of being carved up at startup.
Preemption is generic: state is pages, so a victim is just freed and
recomputed later, with the content index getting most of it back.

### Pipeline

Which streams a session joins, and through which steppers. A pipeline is
nodes and streams, and plain data: it can be printed (`explain`) and
compared. A node names its stepper, the stream
it reads, if any, and the streams it writes, called `node.output`; a
stream no node writes is one the client gives. A node advances over at
most one stream; a denoising node may read several, each whole, one after
another (a prompt's hidden states, then its conditions). An
autoregressive node may instead read its input for what conditions it
(`reads_newest`): each step takes the newest element there is and waits
for none after the first, so a video's prompt changed as it plays
conditions its next block. A dated step after the first waits until it
has to start, as long as the world may still change what conditions it:
the blocks of a video are made as late as they can be, so what plays is
what was asked last, and not what was asked when the block was made
ahead. The pipeline names steppers,

another (a prompt's hidden states, then its conditions), and a window one
more beside the stream it advances over, whose elements wait for no
stride: each is the next step's, whole (what a call is told, read
between two of its seconds). The pipeline names steppers,
it does not hold them, so how a node advances is read from its stepper
when a session is opened.

A session's media are a stream like the rest: the client gives the clips
and images in prompt order on `media`, an encoder is a window over it
that emits one page per token, and the thinker is an autoregressive node
that reads those pages where its prompt says -1. The scheduler hands the
encoder its pages with the step and takes back what a step did not fill;
nothing about clips or images is in it. Where an image's tokens sit in
the thinker's positions is the thinker's business: a prompt chunk that
reads pages carries the tokens before it, and the batch can give RoPE
positions apart from KV slots.

A node can write more than one stream. The first is what it is for; the
others carry what its stepper adds. The thinker of an omni model writes
`thinker.text` and `thinker.hidden`, one page per position, which the
talker reads: its prompt is assembled once the thinker's prompt positions
have arrived, and every later step takes the next page, or pads once the
thinker is done. Nothing about thinkers or talkers is in the scheduler;
it sees streams, pages and a node that waits for positions.

A session says what it means by name: prompts, sampling and conds by
node; clocks and the client's inputs by stream.

## Scheduling

Every tick, per stepper: collect runnable nodes, order by the deadline of
what they produce next (earliest first, undated last), pack steps until the
token budget, the time budget or the earliest deadline would be violated.
Memory is taken as steps are packed; a running session that cannot grow
preempts the most recently admitted one rather than stalling. New work
whose input is whole simply waits. New work the world is still feeding
cannot wait, for memory or for time: it is let in at the door only if its
pages are there and a round of every stepper still fits in a beat with it,
and is refused otherwise, with the reason. A beat is how often the world
gives a step's worth (a call's microphone) or asks for one (a video's
blocks, played at their rate).

The cost of a step is additive in a small per-step resource vector
(rows, tokens, tokens × context, state bytes). The function of the sum is
fit online by recursive least squares; every executed step is a sample.
That additivity is what makes packing a scan instead of a search. The fit
forgets, to follow a machine that changes, and only along what it is
shown: a server in a steady state runs the same batch for an hour, and
what it knew of every other batch it keeps.

A fit is an estimate, and good for the batches it has seen many of: steps
of a token a row. It is not asked what it cannot know. A stepper runs a
batch to its end, so a step that can wait (a prompt, which has no
deadline) must be over before the step the world is about to give has to
start, and that needs a bound, not an estimate. A stepper that runs
chunks of prompts as programs of fixed sizes (a captured graph a size)
says so in its manifest (`chunk_rows`, `chunk_tokens`). The scheduler
then never makes one batch of chunks and positions, writes down what each
program was seen to take, and gives a prompt that has to give way the
largest program that will be over in time, filled to its tokens. A call
that picks up while others are talking has its prompt read between their
frames. A stepper that runs a prompt in one batch with positions gives
its chunk the time the batch's other steps and those about to come leave,
as the fit foresees it with the stepper's guard over that, and no more;
the rest goes in what later batches leave. That bound is only as good as
the fit, which has seen batches with chunks in them as they ran: a
question asked of a call, answered on thousands of positions of what it
recalls, is read over a few beats and makes no call late.

Steps of a token a row are programs too, a captured graph for each of a
few sizes of batch, and a batch runs as the smallest that holds it. Its
time is a line in the rows of that graph and a staircase in its own: 64
calls of PersonaPlex are 18 ms on an H200 and 65 are 23. A stepper says
the sizes (`position_rows`), and the fit is of the rows that ran.

A stepper may reserve a period and a budget. Where it does, deadline
inheritance uses the period, not the measured time, which is how
real-time systems break the circularity between "how long will this
take" and "what is in the batch". Where it does not, the scheduler uses
what the cost model predicts for a step with every live session in it.
No model served today reserves one: the fit has been enough.

A stepper that keeps a session's state in a slot of its own and not in
pages (a codec's streaming state) says how many slots it has. The door
holds no more sessions than the fewest of its steppers have, so one more
is refused there and not failed at the step that finds no slot.

## Process model

One scheduler, whatever the devices. Each device's steppers take turns
on a worker, the batch due first first, so a page is never reused under a
step in flight and a later stage is not made to wait behind an earlier
one's work for later output; a stepper
whose steps hold no pages may have a worker of its own. A worker that finishes
a step ticks the scheduler itself, so the devices keep each other busy
without a thread in between. Python runs the math (model code, kernels)
and nothing else; what runs next is decided in Rust.

A worker is a thread of the engine's process, or a worker process of its
own (`Engine(processes=True)`). With threads, everything shares one
address space: handing a tensor from the LLM to the codec is a page
reference; across devices it is one copy, made by the consumer. With
workers, each device has a process, and the scheduler's process never
touches a device. This changes nothing in the scheduler, because it
never touched bytes: the arena keeps the accounts and the worker holds
the memory. What crosses to a worker is a batch, a few hundred bytes of
steps; what comes back is tokens and page numbers. A stepper is built
where it is described and bound where it runs; while it binds it may ask
the scheduler for memory, and during a step it asks for nothing.

A stepper may run on a group of devices: `engine.add(h3, device=(0, 1, 2,
3))`. The scheduler does not see the group. It makes one batch a step,
as for any stepper; the engine sends that batch to each device of the
group, where the stepper runs as one rank's program, its share of the
step, exchanging what the others need through collectives; the leader
holds the node's pages and reports. A group of one is the identity, so
the same code runs on one device. Every batch reaches the workers in
one order, the engine's, so a group's devices enter their collectives in
the same order and none waits on another forever. Within a step a group
is in lockstep; between steps it is the scheduler's again, and the next
step may be another session's.

A page is read in the process of its device. Pages across worker
processes (each device's arena exported once, CUDA IPC) are next; then
workers become the default and threads stay for one device.

While an engine runs, the collector does not. A collection of the oldest
generation stops every thread for tens of milliseconds, under whatever
step is running; what is loaded is kept out of its sight, nothing is
collected while a session is open, and what the sessions left is swept
when none is. It is the engine's doing, whoever runs it, and undone when
it stops.

## What is deliberately not here

- No stage abstraction. There are models and streams.
- No orchestrator on the token path.
- No model-specific code in the scheduler.
- No tensor compiler. Kernels are a registry; faster implementations are
  checked against torch references.
