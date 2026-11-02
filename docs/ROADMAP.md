# Roadmap

What comes after 0.1, roughly in order of leverage.

## Overlapped scheduling

A tick is: schedule, launch, wait, report, and the wait serializes the
CPU behind the GPU. Since 0.5 a decode row may take several steps a
launch, each sampled token the next one's input on the device, which
takes the host off all but one step in k. The rest of it: pack the next
launch while the current one runs (the scheduler only needs to know that
a request continues, not which token it sampled), and the same for rows
that read pages, such as the Qwen3-Omni talker, whose next text vectors
are usually there already.

## Qwen-Omni, the rest of it

Thinker → talker → token2wav runs; text, clips and pictures in, text and
speech out. What is left:

- Video: frames through the vision tower with a time axis per frame
  (`position_id_per_seconds`), and audio-in-video interleaved by chunks
  of two seconds, as transformers' get_rope_index lays them out.
- The encoder batches nothing: one tower pass per clip or image.  Rows
  with several images could share a pass through the processor's packed
  layout (cu_seqlens), as could clips through feature_lens.
- The vocoder is a third of a token2wav chunk (0.19 of 0.59 s on an
  A6000): BigVGAN in fp32 over 336 frames. Its middle-chunk shape is
  fixed too, so it can be captured; its convs are the cost, though.
- The talker's 4 ms step is 2.3 ms of GPU for a 24-layer, 896-wide
  decoder: kernel count, not math. Fused decode kernels (norm + residual,
  RoPE + KV write) would halve it, for every model.
- Repetition state as a page: the penalty gathers each row's whole
  context every step; a per-request count page in the arena makes it one
  gather, and lets sampling join the decode graph.
- A growing stride for token2wav: a short first chunk for the first
  audio, long ones after it, since every chunk recomputes 84 codes of
  context (1.7x the DiT work at 120 codes, 1.35x at 240). The window's
  stride is one number in token2wav's manifest today.

Qwen3-Omni runs since 0.5, on one GPU or two. At sixteen long answers the
thinker's MoE reads nearly every expert a step at about half an H100's
bandwidth: a decode MoE kernel nearer the bandwidth is the next step
there.

## Tensor parallel

Steppers declare sharding at layer boundaries; a pass splits the plan's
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
positions (interleaved mrope); the mechanism is the omni encoder's.
