# Streams with clocks

How the four data structures change when the input is live (a camera, a
microphone, a control loop) and not a prompt. This is a design note:
[DESIGN.md](../docs/DESIGN.md) says what cesium is, and this note says
where its data structures go next and why. 0.6 renamed everything after
streams and clocks ([NAMING.md](../docs/NAMING.md)). Each change below is
marked with what of it is built.

## The idea

Real-world input is multimodal and arrives over time. A camera has a
frame rate, a microphone a sample rate, a robot a control period, a
listener a playback clock. Multimodal serving is hard not because there
are many modalities but because they are coupled in time: understanding
has to keep up with the picture, speech has to keep up with the
listener, and an action has to land before the next control tick.

The claim: every modality is a stream with a clock, every network is a
stepper, and one scheduler keeps every clock on time. Spoken answers were
the first case to show it, and full-duplex calls (PersonaPlex, MiniCPM-o)
the second.

## What already fits

- **Stepper.** The contract (`manifest`, `bind`, `step`) does not change.
  A vision tower, a video denoiser and an action head are steppers like
  the thinker.
- **Page.** Video latents, encoded frames and action chunks are pages in
  slab classes of their own. Nothing in the arena knows what a page
  holds.
- **Positions are one-dimensional.** A stream orders its elements in
  time. A frame's height and width are payload. Where its tokens sit in a
  model's rotary positions is the stepper's concern, as it is for
  Qwen-Omni's images today.
- **Payloads.** Tokens, pages and bytes cover every modality seen so far.
- **The scheduler.** Earliest deadline first, the additive cost model,
  memory as admission, and preemption as freeing pages all stay. The cost
  vector may gain a dimension (pixels for a denoiser); it is already
  additive.

## What 0.6 changed

- **A pipeline is nodes and streams.** Source nodes, edges and ports are
  gone. A stream no node writes is one the client gives (`p.input`), and
  a node writes named streams, `node.output`.
- **Streams close.** A prompt is appended and closed (`Engine.append`,
  `Engine.close`), and only then does its node sample.
- **A node's stepper says how the node advances**, once, in its manifest:
  autoregressive, a window (`stride`, `lookback`, `first`) or
  `num_inference_steps` of denoising. The five node kinds of 0.5 were
  really three modes plus two things that were streams.
- **A clock tells time; the deadline is the scheduler's reading of it.**

## Built since 0.6, outside the five changes

- **A stream can close and open again** (MiniCPM-o, [MINICPM-O.md](MINICPM-O.md)).
  A close ends one stretch of the stream, not the stream. Readers finish
  the stretch by the usual rules (a window flushes its tail, an
  autoregressive node that reads the stream returns its KV to the prompt),
  and when positions arrive again they start over as if just opened. A
  turn of a conversation is one stretch.
- **A prompt can be kept beside a sliding window** (`Manifest.keep_prompt`).
  A call that outlasts its window still has its system prompt.

## What changes

Five changes, all in Stream and Pipeline. Each is a change to data, so
the scheduler gains no branch for any modality.

### 1. A clock becomes a time per position and a budget

Today a stream's `Clock { start_ns, rate, lead_ns }` says position `p` is
due at `start + p / rate`, and the deadline is that time minus the lead:
when the sink plays it. Deadlines then flow upstream, with each reader's
period subtracted on the way (`Scheduler::deadline`). That is one kind of
deadline, the listener's. Live input brings two more:

- **Freshness.** A frame that arrived at `t` should be understood by
  `t + budget`, or the answer is about the past.
- **Control.** An action for tick `k` is due before tick `k` starts. A
  late action is a wrong one.

All three have one shape: a stream maps a position to a time, and a
deadline is that time plus a budget. A playback clock is the linear case
(time from start and rate, with a negative budget of `lead`). An input
stream takes its times from arrival: each element carries the wall-clock
time it arrived. A control stream is linear at the control rate.

Deadlines then flow both ways: upstream from sinks, as now, and
downstream from stamped inputs. The steps that consume an element that
arrived at `t` with budget `b` are due by `t + b`. A node's deadline is
the earlier of the two. It is still one number per candidate, and the
scheduler orders by it as before.

*Built, without the arrival stamp* ([DUPLEX.md](DUPLEX.md)). A
microphone runs in real time, so its position `p` is due at
`start + p / rate` like any other, and a stream the client gives takes
the same `Clock`. What changed is the direction: `Scheduler::due` walks
down through readers and up through writers, and the earlier deadline
wins. A clock may also have no start (`Clock(None, rate, lead)`): the
scheduler starts it when the client first appends, moves it when a
session falls a beat behind, and keeps the sessions of one rate on one
beat (`Scheduler::pace`).

### 2. Input streams stay open

Before this change, a stream the client gives (`p.input("media")`) was
filled at open and closed from the start. Only an autoregressive node's
prompt could take more later (`Engine.append`, tokens only). A camera
does not hand over its frames at open.

The change: an input stream is one the client appends to until it
closes, with elements of pages or bytes, each stamped with its arrival.
The encoder that turns frames into tokens is a window over it, as it is
for clips today. The streamed prompt of an autoregressive node can then
be the same thing, an input stream the client appends to. That removes
the one special input path: `append` targets a stream, not a node.

*Built* ([DUPLEX.md](DUPLEX.md)). A given stream that `open` received
nothing for stays open, and `Engine.append(session, stream, elements)`
and `Engine.close(session, stream)` are the client's calls. The streamed
prompt is gone: a prompt is whole at open. An autoregressive node that
reads the stream takes one element at a time and samples until a stop
token (`Manifest.per_element`). The talker's one page per step is the
case of one token per position. The arrival stamp is not built (see 1).

### 3. A node may read several streams

A node advances over at most one stream. Qwen-Omni manages because every
clip and image is known at open: one input stream holds them in prompt
order. Live audio and video arrive side by side, each at its own rate,
and the thinker has to take them in time order. Qwen-Omni's own layout
already says how: audio-in-video interleaved in chunks of two seconds.

The change: a node reads several streams with a merge rule, stored as
data on the node. `concat` (one stream, then the next) or `time` with a
window (each stream's elements up to the window's end, in a fixed order,
then the next window). A merge window is ready when every open stream
covers it or has closed. Each stream keeps its own buffer for flow
control, and deadlines flow back through each one the same way.

*`concat` is built* where it is simplest. A denoising node waits for its
inputs to close and sees all of them every step, so it may read any
number of streams, one after another (`Node.inputs` in
`core/src/pipeline.rs`). MiniMax-H3's transformer reads the prompt's
hidden states and then the rows its keyframes and references were
encoded into.

*`time` is not built.* The door refuses several inputs on any node that
does not denoise (`core/src/sched/door.rs`). MiniCPM-o did not need it:
the server attaches the latest camera frame to the microphone's element
for that second, so the backbone reads one stream
([MINICPM-O.md](MINICPM-O.md)). Live video for Qwen-Omni is the first
model that needs `time`.

### 4. Advance becomes independent fields

`Advance` is `Autoregressive | Window | Denoise`. `Denoise` iterates over
resident state and emits once per session, so it cannot express what
video models now do: denoise a chunk of frames in k steps, then the next
chunk conditioned on the ones before. Adding a fourth mode for it would
be the special case DESIGN.md forbids. The modes are points in a space
of three fields:

| | input | steps per output | own output fed back |
|---|---|---|---|
| autoregressive | a prompt, or pages of a stream | 1 | yes |
| window | `stride` with `lookback` | 1 | no |
| denoise (`num_inference_steps`) | none | k | no |
| chunked video generation | none, or a conditioning stream | k | yes |
| a diffusion head per token | pages of a stream | k | yes |

The scheduler would read the fields, never the mode's name. The Python
manifest is already fields (`autoregressive`, `stride`,
`num_inference_steps`). The core keeps the enum until a chunked video
generator needs a combination that is not one of the three. Not built.

### 5. A pipeline may grow

An any-to-any model decides in the middle of an answer to draw a picture
or start speaking. A pipeline is data, so growing it is one operation:
append nodes to a running session, reading streams it already has, and
recompute deadlines. This waits until a model needs it. Not built.

## Across machines

Production runs on many machines, so the same structures have to reach
across them without a second set of concepts.

- **A page's address gains a machine.** Within a device, a handoff is a
  page reference. Across devices it is one copy made by the reader.
  Across machines it is the same copy over RDMA.
- **A stream's transport is separate from its meaning.** Positions,
  buffers, truncation and clocks mean the same thing when writer and
  reader are on different machines.
- **Two time scales, two layers.** A control plane places nodes and
  admits sessions on a scale of seconds, with the whole cluster's
  pipelines and costs in view. Each machine runs its own scheduler every
  tick. What passes between machines is deadlines: the only part of the
  global picture a local decision needs is when each position is due,
  and that is already a number on a stream.
- **A lost machine is a preemption.** State is pages and streams are
  positions, so the sessions on a lost machine are handled the way
  preemption already handles them: replayed elsewhere from their readers'
  cursors, with the content index recovering most of the prefix.

What does not carry over: memory flows between models only within a
machine. Across machines the arena is partitioned, as in other engines.
What remains is scheduling by deadline and the failure semantics.

None of this is built.

## Order

Each change waits for a real model that needs it, so the first user of a
structure is also its test.

1. **Live microphone** (PersonaPlex, then MiniCPM-o) needed 1 and 2. Both
   are built, without the arrival stamp.
2. **Live video in** (Qwen2.5-Omni and Qwen3-Omni) needs 3's `time` merge
   and the arrival stamp of 1.
3. **A chunked video generator** needs 4.
4. **An any-to-any model** needs 5.

Work across machines runs alongside, starting with two machines: the
thinker on one, the talker and the vocoder on the other. Then a machine
removed in the middle of an answer.

## The check

After each change, no modality is named in `core/src/sched/`. If one has
to be, the data structures are wrong, and they change instead.
