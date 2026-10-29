# Roadmap

What comes after 0.1, roughly in order of leverage.

## Overlapped scheduling

Today a tick is: schedule, launch, wait, report. The wait serializes the
CPU behind the GPU. The next tick's rows can be packed while the current
step runs because the scheduler only needs to know that a request
continues, not which token it sampled; the sampled token stays on the
device and feeds the next step from there. This is the single largest
decode-throughput item left.

## Qwen-Omni, the rest of it

Thinker → talker → token2wav runs (text in, text and speech out). What
is left:

- Audio and vision encoders as map steppers producing embedding pages
  for the thinker's prompt (multimodal prefill), with TM-RoPE positions.
- CUDA graphs for token2wav. A chunk's DiT sampling is 40 launch-bound
  forwards of a 22-layer transformer over a few hundred positions
  (0.9 s on an A6000 whatever the chunk size up to 120 codes); the
  chunk shapes are fixed, so the whole ODE loop can be captured.

Qwen3-Omni adds MoE layers to the thinker and talker, which needs a
fused MoE kernel first.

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

## Vision inputs

Qwen3.5's vision encoder is a map stepper; its output pages become part
of the thinker's prompt. Same mechanism as the omni encoders.
