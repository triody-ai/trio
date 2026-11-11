# Qwen3-Omni-30B-A3B-Instruct: cesium against vLLM-Omni on two H100s

Both engines on 2× H100 80GB HBM3 (Modal), the same split: the thinker on
cuda:0, the talker and code2wav on cuda:1. vLLM-Omni 0.32.0 runs its
default deploy, `qwen3_omni_moe.yaml` ("verified on 2x H100", CUDA graphs,
async chunks of 4 then 25 frames). cesium runs
`cesium serve … --pipeline qwen3-omni --device cuda:0,cuda:1`.
`H100x2.json` holds every number below.

Two clients, both against each server:

- **ours** (`bench/pipelines.py cesium`): two real prompts (a two-sentence answer,
  a short story), each sent N times at once (so 2N answers in flight; the tables' "streams" is N),
  greedy text, Ethan's voice.
  First audio, real-time factor (generation time / audio length) and
  *silence*: what a listener who starts playing at the first chunk hears
  as gaps.
- **theirs** (`vllm bench serve --omni`, its random workload): 2500
  random tokens in, 900 out with the end ignored, text and audio.

## Ours (short real prompts)

| streams | first audio cesium / vLLM-Omni | RTF cesium / vLLM-Omni | silence cesium / vLLM-Omni |
|---|---|---|---|
| 1 | **0.10** / 0.16 s | 0.12 / **0.11** | **0.00** / 0.04 s |
| 4 | **0.13** / 1.00 s | **0.15** / 0.16 | **0.00** / 0.03 s |
| 8 | **0.14** / 1.19 s | **0.18** / 0.20 | **0.00** / 0.18 s |
| 16 | **0.36** / 1.49 s | **0.27** / 0.30 | **0.03** / 0.54 s |

## Theirs (2500 tokens in, 900 out)

| streams | TTFP mean | median | p99 | RTF | audio per wall second |
|---|---|---|---|---|---|
| 1 | **133** / 523 ms | **132** / 194 | **136** / 1478 | **0.116** / 0.119 | 7.9 / **8.5** |
| 4 | **244** / 733 ms | **169** / 731 | **457** / 1254 | **0.146** / 0.148 | 22.0 / **23.8** |
| 8 | **369** / 795 ms | **199** / 1097 | **737** / 1246 | 0.182 / **0.177** | 32.9 / **40.5** |
| 16 | **523** / 813 ms | **328** / 894 | **1230** / 1241 | 0.249 / **0.229** | 53.8 / **60.3** |

cesium / vLLM-Omni in every cell.  Their workload's random answers differ in length run to run (this run
made 1247 seconds of audio at four streams, vLLM-Omni's 1505), so differences under about 20% at four
streams and up are noise, and audio per wall second follows how long the answers happened to be.

## What it says

Every first-audio figure goes to cesium, on both clients and at every level: one scheduler over the three
models, deadlines from each answer's playback clock, and stages joined by streams (the talker prefills as
the thinker's vectors arrive, code2wav's first chunk is one frame).  With real prompts first audio grows
from 0.10 s to 0.36 s between two and thirty-two answers at once, against 0.16 s to 1.49 s, and a listener hears
almost no gap, where vLLM-Omni leaves 0.54 s at thirty-two.  With 2500-token prompts (N streams) the mean is 1.6x to
3.9x lower, the median 1.5x to 4.3x, the p99 10.9x at one stream and level at sixteen.  Generation keeps
up: cesium's RTF is the lower from eight answers up on real prompts and at one and four streams on long
ones, within 3% at eight and 9% at sixteen.

How it got there, largest first: the thinker built the talker's prompt a vector per token in Python
(one gather now; the long-prompt tail went from 3-5 s to 1.3 s); prompt batches replay from CUDA graphs;
decode attention splits a row's keys over sixteen programs (a long answer's frame from 11.6 ms to 9.3);
a decode batch of the thinker takes four tokens on the device before the host reads them; the code
predictor's layer is nine batches where it was nineteen; attention takes 64 keys a step; the MoE tile is
chosen by size.

## Next

- At sixteen long answers the GPUs are the limit: the thinker's MoE reads nearly every expert a step at
  about half the H100's bandwidth, and the talker's step is 16 ms.  A decode MoE kernel nearer the
  bandwidth, and several steps a batch for the talker too, are what is left of RTF there.
- The HTTP server and tokenizer in a process of their own: the engine's workers and the event loop
  share one interpreter lock.
- code2wav on the thinker's GPU (`Server(placement=[0, 1, 0])`) stalled ten of sixteen long answers for
  half an hour once; it stays with the talker until that is understood.
