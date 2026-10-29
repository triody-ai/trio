# Roadmap

What comes after 0.1, roughly in order of leverage.

## Overlapped scheduling

Today a tick is: schedule, launch, wait, report. The wait serializes the
CPU behind the GPU. The next tick's rows can be packed while the current
step runs because the scheduler only needs to know that a request
continues, not which token it sampled; the sampled token stays on the
device and feeds the next step from there. This is the single largest
decode-throughput item left.

## Qwen-Omni

Thinker → talker → token2wav is the plan the engine was built for. The
pieces that do not exist yet:

- An AR node fed by an upstream stream of hidden states (pages) rather
  than tokens: the talker's prompt is the thinker's projected hidden
  states, and each decode step adds one more as the thinker streams.
  This is a payload kind on the AR node's input edge, not a new node.
- Audio and vision encoders as map steppers producing embedding pages
  for the thinker's prompt (multimodal prefill), with TM-RoPE positions.
- token2wav as a map stepper with lookback over the whole code history
  (the flow-matching DiT attends globally), chunked for streaming.

Qwen2.5-Omni-3B fits one 24 GB device; Qwen3-Omni adds MoE layers to
the thinker and talker, which needs a fused MoE kernel first.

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
