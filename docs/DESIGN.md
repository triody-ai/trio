# Design

This is the reasoning behind omni's shape. The README says what it is;
this says why.

## The problem

Serving engines were built for one autoregressive model. Their core data
structures say so: a request is a token sequence with a KV block table, a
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

### Step

Every network is a stepper: a function that advances a batch of rows by
one step over resident state. AR decode, a denoising step, an encoder
pass, a codec frame. One scheduler batches steps across requests whatever
the network is, because batching is the only thing it does.

The contract is small on purpose: `manifest` (what the stepper needs),
`bind` (take memory once), `step` (advance a batch). A stepper never
decides which rows to run, and never allocates device memory of its own:
a row arrives with its KV pages, its resident state and the pages for
what the step emits on a second port, and the scheduler takes back
whatever the step did not fill. Memory is admission, and admission is
the scheduler's.

Prefill is not special: it is a step over n tokens. Chunking is the
scheduler's choice of n, not a model feature.

### Page

One arena per device, each a pool of one allocator. Weights are pinned
runs of chunks; KV, latents and codec state are pages of slab classes
carved from chunks. A page is addressed as (chunk, slot) so any model's
page size fits one arena; a class lives in one pool, and a stepper reads
another device's pages by their class (the talker gathers the thinker's
vectors where the thinker wrote them).
Reference counts give copy-on-write and sharing; a content index gives
prefix caching for free, with LRU eviction when the arena is full.

Memory flows between models instead of being carved up at startup.
Preemption is generic: state is pages, so a victim is just freed and
recomputed later, with the content index getting most of it back.

### Stream

Nodes are joined by bounded, position-stamped channels. The window is the
only flow control: a producer whose consumer lags stops being scheduled.
Lookback is retention. Truncation at a position rolls the producer back
(for an AR node: fewer tokens, its last kept token re-run for logits)
and propagates to consumers, which is how barge-in and rejected
speculation work without special machinery.

A stream with a clock has deadlines: position p is due at
`start + p / rate`. Those deadlines inherit upstream through the graph,
minus each consumer's period, so the LLM feeding a vocoder knows when
each token is needed.

### Plan

A request is a DAG of nodes and edges. It is plain data: it can be
printed (`explain`), compared, and rewritten by passes. Node kinds say how
steps consume input: `ar` (prompt then its own output), `fed` (an
autoregressive node whose prompt and decode inputs are pages from an
upstream stream, one per position), `map` (stride and lookback),
`diffusion` (a fixed number of steps over resident state), `source` (what
the request brought: given at submit, finished from the start).

A request's media are nodes like the rest: a source holds the clips and
images in prompt order, an encoder is a map node over it that emits one
page per token, and the thinker is a fed node whose prompt says where
those pages go. The scheduler hands the encoder its pages with the row
and takes back what a step did not fill; nothing about clips or images
is in it. Where an image's tokens sit in the thinker's positions is the
thinker's business: a prompt chunk of a fed node carries the tokens
before it, and the batch can give RoPE positions apart from KV slots.

A node can have more than one output port. Port 0 is what it is for; the
others carry what its stepper adds. The thinker of an omni model emits
text on port 0 and one page per position on port 1, the hidden state the
talker consumes. The talker is a fed node on that port: its prompt is
assembled once the thinker's prompt positions have arrived, and every
later step takes the next page, or pads once the thinker is done. Nothing
about thinkers or talkers is in the scheduler; it sees ports, pages and a
node that waits for positions.

## Scheduling

Every tick, per stepper: collect runnable nodes, order by the deadline of
what they produce next (earliest first, undated last), pack rows until the
token budget, the time budget or the earliest deadline would be violated.
Memory is taken as rows are packed; a running request that cannot grow
preempts the most recently admitted one rather than stalling, while new
work simply waits.

The cost of a step is additive in a small per-row resource vector
(tokens, tokens × context, state bytes). The function of the sum is fit
online by recursive least squares; every executed step is a sample. That
additivity is what makes packing a scan instead of a search.

Reservations give a stepper a period and a budget. Deadline inheritance
uses the period, not the measured time, which is how real-time systems
break the circularity between "how long will this take" and "what is in
the batch".

## Process model

One engine process, one scheduler, whatever the devices. Everything on a
device shares one address space: handing a tensor from the LLM to the
codec is a page reference; across devices it is one copy, made by the
consumer. Each device's steppers run in order on a lane (a thread with a
CUDA stream on every device), so a page is never reused under a step in
flight; a stepper whose rows hold no pages may have a lane of its own. A
lane that finishes a step ticks the scheduler itself, so the devices keep
each other busy without a thread in between. Python runs the math (model
code, kernels) and nothing else; what runs next is decided in Rust.

## What is deliberately not here

- No stage abstraction. There are models and streams.
- No orchestrator on the token path.
- No model-specific code in the scheduler.
- No tensor compiler. Kernels are a registry; faster implementations are
  checked against torch references.
