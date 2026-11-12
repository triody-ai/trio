# Roadmap

What comes after 0.6. The direction is in [STREAMS.md](STREAMS.md):
every modality is a stream with a clock, and the engine runs across
machines. Each item names the model that forces it, so that the first
user of a structure is also its test.

## Live audio and video in

The world does not arrive at open. Qwen2.5-Omni and Qwen3-Omni take
video with its sound; serving that live is the first step and forces
three changes to the data structures (STREAMS.md 1–3):

- Arrival times and a budget: input elements carry their arrival, and
  deadlines flow downstream from them as well as upstream from clocks.
- Open input streams: the client appends frames and audio until it
  closes.
- Merged reads: the thinker reads audio and video by time, in Qwen-Omni's
  chunks of two seconds.

What the models need on top of that: frames through the vision tower with
a time axis per frame (`position_id_per_seconds`), and audio-in-video
interleaved as transformers' get_rope_index lays it out.

## Across machines

Production is many machines. Two layers, one set of concepts: a control
plane that places nodes and admits sessions over seconds, and each
machine's scheduler every tick, with deadlines on streams as what crosses
between them. A page's address gains a machine; a stream's transport
becomes RDMA where its writer and reader are apart.

- First: the thinker on one machine, the talker and the vocoder on
  another, Qwen3-Omni end to end.
- Then: a machine pulled out mid-answer. Its sessions are preempted and
  replayed elsewhere from their readers' cursors.
- Before either: the HTTP server and the tokenizer in a process of their
  own. The engine's workers and the event loop share one interpreter lock
  today. What it costs can be read off a running server now: a session's
  line counts what reached its reader late, `/metrics` what the engine
  made late, and the difference is the lock's ([PRODUCTION.md](PRODUCTION.md)).

## Long calls

PersonaPlex keeps 2048 frames of a call, 2.7 minutes, and a call's
memory is bounded by that. Its persona is not: past the window the
system prompt, the voice and the role, has slid out with everything
else. The reference keeps it (NVIDIA/personaplex 16419a2, 2026-11-05):
the prompt's KV is pinned in front of the window, and its keys are
rotated every step by how far the window has slid, so that the prompt
always sits just before the oldest frame kept.

- The prompt's pages are shared between calls of one persona here, and
  each call has slid by its own amount: the rotation cannot be written
  into the pages. It is a shift a row in the attention kernel.
- "Endless and stable" is the reference's README and no measurement,
  and the model was trained on sequences no longer than its window. A
  call of half an hour needs a reading of its own first (does the role
  hold, does the voice), or there is nothing to say the change is right.
- `Manifest.sliding_window` then keeps a prefix as well as a window,
  which is what DUPLEX.md's lookback said from the start.

## Goodput at a latency target

First audio is won (bench/results/qwen3-omni). What decides adoption is
how many streams a GPU holds at the same target: p99 first audio and
silence under fixed bounds, streams per GPU as the number. Against
vLLM-Omni and SGLang-Omni, each tuned to its best, on one machine and
then on several. Deadlines are what should win it: slack is a reason to
batch larger.

At sixteen long answers the thinker's MoE reads nearly every expert a
step at about half an H100's bandwidth: a decode MoE kernel nearer the
bandwidth, and several steps a batch for the talker too, are what is
left of RTF there.

## Video out

A generator that denoises a chunk of frames, then the next conditioned on
the ones before, cannot be said with today's three ways to advance. It
forces advance as three free fields (STREAMS.md 4): input, steps per
output, whether the node's own output is fed back.

## Overlapped scheduling

A tick is: schedule, batch, wait, report, and the wait serializes the
CPU behind the GPU. Since 0.5 a decode step may sample several tokens a
batch, each sampled token the next one's input on the device, which
takes the host off all but one step in k. The rest of it: pack the next
batch while the current one runs (the scheduler only needs to know that
a session continues, not which token it sampled), and the same for steps
that read pages, such as the Qwen3-Omni talker, whose next text vectors
are usually there already.

## Qwen-Omni, the rest of it

- The encoder batches nothing: one tower pass per clip or image.  Rows
  with several images could share a pass through the processor's packed
  layout (cu_seqlens), as could clips through feature_lens.
- The vocoder is a third of a token2wav chunk (0.19 of 0.59 s on an
  A6000): BigVGAN in fp32 over 336 frames. Its middle-chunk shape is
  fixed too, so it can be captured; its convs are the cost, though.
- The talker's 4 ms step is 2.3 ms of GPU for a 24-layer, 896-wide
  decoder: kernel count, not math. Fused decode kernels (norm + residual,
  RoPE + KV write) would halve it, for every model.
- Repetition state as a page: the penalty gathers each step's whole
  context every step; a per-session count page in the arena makes it one
  gather, and lets sampling join the decode graph.
- A growing stride for token2wav: a short first chunk for the first
  audio, long ones after it, since every chunk recomputes 84 codes of
  context (1.7x the DiT work at 120 codes, 1.35x at 240). The window's
  stride is one number in token2wav's manifest today.
- code2wav on the thinker's GPU (`Server(placement=[0, 1, 0])`) stalled
  ten of sixteen long answers for half an hour once; it stays with the
  talker until that is understood.

## Any-to-any

A model that decides mid-answer to draw or to speak needs a pipeline that
grows: nodes appended to a running session (STREAMS.md 5).

## Tensor parallel

Steppers declare sharding at layer boundaries; a pass splits the pipeline's
nodes across devices and inserts collectives. One scheduler decision per
tick, broadcast to the group.

## Speculative decoding

A pass that replaces `AR → sample` with `draft × k → AR(k) → verify`;
rejection is the truncate primitive the scheduler already has. Qwen3.5
ships an MTP head that is the natural first draft.

## Prefix caching for hybrid models

Cached KV cannot rebuild a recurrent state, so hybrid steppers skip the
index today. Snapshotting the state at block boundaries into the index
makes the cache work for them too.

## Vision for the text models

Qwen3.5's vision encoder is a window stepper with its own layout of
positions (interleaved mrope); the mechanism is the cesium encoder's.
