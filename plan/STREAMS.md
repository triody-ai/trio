# Streams with clocks

What the four data structures become when the input is the world and not
a prompt. A design note: DESIGN.md says what cesium is; this says where its
data structures go next and why. 0.6 named everything after streams and
clocks ([NAMING.md](../docs/NAMING.md)); what is left here is not built yet.

## The bet

The real world is multimodal, and it arrives in time. A camera has a
frame rate, a microphone a sample rate, a robot a control period, a
listener a playback clock. What makes multimodal serving hard is not the
number of modalities but that they are coupled in time: understanding has
to keep up with the picture, speech has to keep up with the listener, an
action has to land before the next control tick.

So the claim is: every modality is a stream with a clock, every network
is a stepper, and one scheduler keeps every clock on time. Spoken answers
were the first case proved. They will not be the last.

## What already fits

- **Stepper.** The contract (`manifest`, `bind`, `step`) does not change.
  A vision tower, a video denoiser and an action head are steppers like
  the thinker.
- **Page.** Video latents, encoded frames and action chunks are pages of
  their own slab classes. Nothing in the arena knows what a page holds.
- **Positions are one-dimensional.** A stream orders its elements in
  time; a frame's height and width are payload, and where its tokens sit
  in a model's rotary positions is the stepper's business, as it is for
  Qwen-Omni's images today.
- **Payloads.** Tokens, pages and bytes cover every modality seen so far.
- **The scheduler.** Earliest deadline first, the additive cost model,
  memory as admission and preemption as freeing pages all stay. The cost
  vector may grow a dimension (pixels for a denoiser); it is additive
  already.

## What 0.6 did

- **A pipeline is nodes and streams.** Source nodes, edges and ports are
  gone: a stream no node writes is one the client gives (`p.input`), and
  a node writes named streams, `node.output`.
- **Streams close.** A prompt is appended and closed (`Engine.append`,
  `Engine.close`), and only then does its node sample.
- **How a node advances is its stepper's to say**, once, in its manifest:
  autoregressive, a window (`stride`, `lookback`, `first`) or `steps` of
  denoising. The five node kinds of 0.5 were three modes and two things
  that were streams.
- **A clock tells time; the deadline is the scheduler's reading of it.**

## What changes

Five things, all in Stream and Pipeline. Each is a change to data, so that
the scheduler gains no branch for any modality.

### 1. A clock becomes a time per position and a budget

Today a stream's `Clock { start_ns, rate, lead_ns }` says that position
`p` is due at `start + p / rate`, and the deadline is that time less the
lead: when the sink plays it. Deadlines then flow upstream, each reader's
period subtracted on the way (`Scheduler::deadline`). That is one kind of
deadline, the listener's. The world brings two more:

- **Freshness.** A frame that arrived at `t` should be understood by
  `t + budget`, or the answer is about the past.
- **Control.** An action for tick `k` is due before tick `k` starts, and
  a late action is a wrong one.

All three are one shape: a stream maps a position to a time, and a
deadline is that time plus a budget. A playback clock is the linear case
(time from start and rate, a negative budget of `lead`). An input stream
takes its times from arrival: an element carries the wall clock it came
in at. A control stream is linear at the control rate.

Deadlines then flow both ways. Upstream from sinks, as now. Downstream
from stamped inputs: the steps that consume an element arriving at `t`
with budget `b` are due by `t + b`. A node's deadline is the earliest of
the two. It is still one number per candidate, and the scheduler orders
by it as before.

*Built, without the stamp* ([DUPLEX.md](DUPLEX.md)): a microphone is
real time, so its position `p` is due at `start + p / rate` like any
other, and a given stream takes the same `Clock`. What changed is the
direction: `Scheduler::due` walks down through readers and up through
writers, and the earlier wins.

### 2. Input streams stay open

A stream the client gives (`p.input("media")`) is filled at open and
closed from the start; only an autoregressive node's prompt takes more
later (`Engine.append`, tokens only). A camera does not hand over its
frames at open.

An input stream becomes one the client appends to until it closes:
elements of pages or bytes, each stamped with its arrival. The encoder
that turns frames into tokens is a window over it, as for clips today.
The streamed prompt of an autoregressive node may then be the same thing,
an input stream the client appends to, which removes the one input path
that is special now: `append` targets a stream, not a node, and `open`
becomes `open`.

*Built* ([DUPLEX.md](DUPLEX.md)): a given stream `open` was given
nothing on stays open, and `Engine.append(rid, stream, elements)` and
`Engine.close(rid, stream)` are the client's; the streamed prompt is
gone, a prompt is whole at open. An autoregressive node reading the
stream takes an element whole and samples until a stop token
(`Manifest.per_element`), the talker's page a step being the case of
one token a position.

### 3. A node may read several streams

A node advances over one stream at most. Qwen-Omni gets by because every clip
and image is known at open: one input stream holds them in prompt
order. Live audio and video arrive side by side, each at its own rate,
and the thinker has to take them in time order. Qwen-Omni's own layout
already says how: audio-in-video interleaved by chunks of two seconds.

A node reads several streams with a merge rule, as data on the node:
`concat` (today's behaviour: one stream, then the next) or `time` with a
window (each stream's elements up to the window's end, in a fixed order,
then the next window). A merge window is ready when every open stream
covers it or has closed. Each stream keeps its own buffer for flow
control, and deadlines flow back through every one of them the same way.

`concat` has a first user where it is simplest: a denoising node, which
waits for what it reads to close and sees all of it every step, reads
any number of streams, one after another (`Node::inputs`). MiniMax-H3's
transformer reads the prompt's hidden states and then the rows its
keyframes and references were encoded into. `time` waits for live input.

### 4. Advance becomes free fields

`Advance` is `Autoregressive | Window | Denoise`. `Denoise` iterates over
resident state and emits once per session, so it cannot say what video
models now do: denoise a chunk of frames in k steps, then the next chunk
conditioned on the ones before. Adding a fourth mode for it would be the
special case DESIGN.md forbids. The modes are points in a space of three
fields:

| | input | steps per output | own output fed back |
|---|---|---|---|
| autoregressive | a prompt, or pages of a stream | 1 | yes |
| window | `stride` with `lookback` | 1 | no |
| `steps` | none | k | no |
| chunked video generation | none, or a conditioning stream | k | yes |
| a diffusion head per token | pages of a stream | k | yes |

The scheduler reads the fields, never the mode's name. The manifest is
fields already (`autoregressive`, `stride`, `steps`); the core keeps the
enum until a chunked video generator needs a combination that is not one
of the three.

### 5. A pipeline may grow

An any-to-any model decides mid-answer to draw a picture or to start
speaking. A pipeline is data, so growing it is one operation: append nodes
to a running session, reading streams it already has, and recompute
deadlines. This waits until a model needs it.

## Across machines

Production is many machines, so the same structures have to reach across
them without a second set of concepts.

- **A page's address gains a machine.** Within a device a handoff is a
  page reference; across devices it is one copy made by the reader;
  across machines it is the same copy over RDMA.
- **A stream's transport is not its meaning.** Positions, buffers,
  truncation and clocks mean the same thing when writer and reader are on
  different machines.
- **Two time scales, two layers.** A control plane places nodes and
  admits sessions over seconds, with the whole cluster's pipelines and costs
  in view. Each machine runs its own scheduler every tick. What crosses
  between machines is deadlines: the only part of the global picture a
  local decision needs is when each position is due, and that is already
  a number on a stream.
- **A lost machine is preemption.** State is pages and streams are
  positions, so the sessions on a lost machine are what preemption
  already handles: replayed elsewhere from their readers' cursors, with
  the content index getting most of the prefix back.

What does not carry over: memory flows between models within a machine
only. Across machines the arena is partitioned like everyone else's;
what remains is scheduling by deadline and the failure semantics.

## Order

Each change waits for a real model that needs it, so the first user of a
structure is also its test.

1. **Live audio and video in** (Qwen2.5-Omni and Qwen3-Omni video input)
   forces 1, 2 and 3: arrival times, open input streams, merged reads.
2. **A chunked video generator** forces 4.
3. **An any-to-any model** forces 5.

Across machines runs alongside, starting with two: the thinker on one,
the talker and the vocoder on the other, then a machine pulled out
mid-answer.

## The test

After each step, no modality appears in `core/src/sched.rs`. If one has
to, the data structures are wrong, and they change instead.
