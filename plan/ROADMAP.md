# Roadmap

What comes after 0.9. The overall direction is in [STREAMS.md](STREAMS.md):
every modality is a stream with a clock, and the engine runs across
machines. Each item names the model that needs it, so that the first user
of a new structure is also its test.

## Live audio and video in

Live input means data that keeps arriving after a session opens.

Built so far:

- PersonaPlex (0.8) and MiniCPM-o take a live microphone. The client
  appends to an input stream until it closes (`Engine.append`,
  `Engine.close`), and a microphone's clock starts when the client first
  gives (`Clock(None, rate, lead)`). These are STREAMS.md items 1 and 2.
- MiniCPM-o takes a live camera. The server attaches the latest camera
  frame to the microphone's element for that second, so the camera is not
  a stream of its own and the backbone reads one stream
  (`Manifest.emit_beside`; [MINICPM-O.md](MINICPM-O.md)).

Not built: live video for Qwen2.5-Omni and Qwen3-Omni. Both models take
video with its sound, and neither serves video input today (Qwen2.5-Omni
refuses a video part with a 400; Qwen3-Omni serves text in only). Serving
it live needs one more change to the data structures, merged reads
(STREAMS.md 3, `time`): the thinker reads audio and video by time, in
Qwen-Omni's two-second chunks. Today only a denoising node may read
several streams (`door.rs`).

On top of that, the models need frames through the vision tower with a
time axis per frame (`position_id_per_seconds`), and audio-in-video
interleaved the way transformers' `get_rope_index` lays it out.

## Across machines

Production runs on many machines. The plan is two layers that share one
set of concepts. A control plane places nodes and admits sessions, on a
scale of seconds. Each machine's scheduler runs every tick. What passes
between the two layers is the deadlines on streams. A page's address
gains a machine, and a stream's transport becomes RDMA where its writer
and reader are on different machines.

- First: the thinker on one machine, the talker and the vocoder on
  another, Qwen3-Omni end to end.
- Then: a machine removed in the middle of an answer. Its sessions are
  preempted and replayed elsewhere from their readers' cursors.
- Before either: the HTTP server and the tokenizer in a process of their
  own. Today the engine's workers and the event loop share one
  interpreter lock. A running server already shows what that costs: a
  session's log line counts what reached its reader late, `/metrics`
  counts what the engine handed over late, and the difference is the
  lock's ([PRODUCTION.md](PRODUCTION.md)). `Engine(processes=True)`
  already moves each device's steppers into a worker process; this item
  is the other half, moving the HTTP side out.

## Long calls

PersonaPlex keeps the last 2048 frames of a call (2.7 minutes), which
bounds a call's memory. It does not keep its persona: once the window has
moved past the system prompt, the voice and the role are gone with the
rest. NVIDIA's reference keeps the prompt (NVIDIA/personaplex 16419a2,
2026-11-05): the prompt's KV is pinned in front of the window, and its
keys are rotated every step by how far the window has moved, so that the
prompt always sits just before the oldest frame kept.

Built: a manifest can keep its prompt beside the window
(`Manifest.keep_prompt`, with `sliding_window`). The prompt's pages stay
at the front of the node's page table after the window has moved past
them, and the door reserves memory for both. MiniCPM-o uses it. Its keys
are not rotated: a page keeps the keys it was made with.

Not built for PersonaPlex:

- Here the prompt's pages are shared between calls with the same
  persona, and each call has moved its window by a different amount, so
  the rotation cannot be written into the pages. It would be a per-row
  shift in the attention kernel.
- "Endless and stable" is a claim in the reference's README, not a
  measurement, and the model was trained on sequences no longer than its
  window. A half-hour call needs its own reading first (does the role
  hold, does the voice hold). Without it there is no way to tell whether
  the change is right.

## Goodput at a latency target

cesium already has the lower first-audio latency (`bench/results/qwen3-omni`).
What decides adoption is how many streams a GPU holds at the same latency
target: p99 first audio and silence under fixed bounds, with streams per
GPU as the number reported. The comparison is against vLLM-Omni and
SGLang-Omni, each tuned to its best, first on one machine and then on
several. Deadlines are what should win it: a session with slack is a
reason to run a larger batch.

At sixteen long answers, the thinker's MoE reads nearly every expert each
step, at about half an H100's memory bandwidth. What is left to improve
in RTF there is a decode MoE kernel that gets closer to the bandwidth,
and several steps per batch for the talker too.

## Video out

A generator that denoises a chunk of frames, then the next chunk
conditioned on the ones before, cannot be expressed with today's three
ways to advance. It needs advance to become three independent fields
(STREAMS.md 4): the input, the steps per output, and whether the node's
own output is fed back.

## Overlapped scheduling

A tick is: schedule, build the batch, wait for the GPU, report. The wait
makes the CPU work wait behind the GPU. Since 0.5 a decode step may
sample several tokens per batch (`Manifest.decode_steps`), each sampled
token the next one's input on the device, which takes the host out of
all but one step in k. What remains:

- Build the next batch while the current one runs. The scheduler only
  needs to know that a session continues, not which token it sampled.
- Do the same for steps that read pages, such as the Qwen3-Omni talker,
  whose next text vectors are usually already there.

## Qwen-Omni: remaining work

- The encoder batches nothing: one tower pass per clip or image. Rows
  with several images could share a pass through the processor's packed
  layout (`cu_seqlens`), and clips could do the same through
  `feature_lens`.
- The vocoder is a third of a token2wav chunk (0.19 s of 0.59 s on an
  A6000): BigVGAN in fp32 over 336 frames. Its middle-chunk shape is also
  fixed, so it can be captured as a graph, though its convolutions are
  the real cost.
- The talker's 4 ms step is 2.3 ms of GPU time for a 24-layer, 896-wide
  decoder. The cost is the number of kernels, not the math. Fused decode
  kernels (norm + residual, RoPE + KV write) would halve it, for every
  model.
- Repetition state as a page. The repetition penalty gathers the whole
  context every step. A per-session count page in the arena would make it
  one gather, and would let sampling join the decode graph.
- code2wav on the thinker's GPU (`Server(placement=[0, 1, 0])`) once
  stalled ten of sixteen long answers for half an hour. It stays with the
  talker until that is understood.

## Any-to-any

A model that decides in the middle of an answer to draw or to speak needs
a pipeline that grows: nodes appended to a running session (STREAMS.md 5).

## Tensor parallel

Steppers declare sharding at layer boundaries; a pass splits the
pipeline's nodes across devices and inserts collectives. One scheduler
decision per tick, broadcast to the group. Today only MiniMax-H3 splits
a step over a group of devices (`Manifest.parallel`: its transformer by
sequence, Ulysses-style); no text model does.

## Speculative decoding

A pass that replaces `AR → sample` with `draft × k → AR(k) → verify`.
Rejecting draft tokens uses truncate, which the scheduler already has.
Qwen3.5 ships an MTP head that is the natural first draft model (cesium
does not load it today).

## Prefix caching for hybrid models

Cached KV cannot rebuild a recurrent state, so hybrid steppers skip the
content index today. Snapshotting the state into the index at block
boundaries would make prefix caching work for them too.

## Vision for the text models

Qwen3.5 is served text only; its vision encoder is not loaded. It would
be a window stepper with its own layout of positions (interleaved
mrope), the same mechanism as cesium's Qwen-Omni encoder.
