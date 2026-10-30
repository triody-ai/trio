# Qwen3-Omni-30B-A3B-Instruct: omni against vLLM-Omni on two H100s

Both engines on 2× H100 80GB HBM3 (Modal), the same split: the thinker on
cuda:0, the talker and code2wav on cuda:1. vLLM-Omni 0.32.0 runs its
default deploy, `qwen3_omni_moe.yaml` ("verified on 2x H100", CUDA graphs,
async chunks of 4 then 25 frames). omni runs
`omni serve … --pipeline qwen3-omni --device cuda:0,cuda:1`.
`H100x2.json` holds every number below.

Two clients, both against each server:

- **ours** (`bench/pipelines.py omni`): two real prompts (a two-sentence answer,
  a short story), each sent N times at once, greedy text, Ethan's voice.
  First audio, real-time factor (generation time / audio length) and
  *silence*: what a listener who starts playing at the first chunk hears
  as gaps.
- **theirs** (`vllm bench serve --omni`, its random workload): 2500
  random tokens in, 900 out with the end ignored, text and audio.

## Ours (short real prompts)

| streams | first audio omni / vLLM-Omni | RTF omni / vLLM-Omni | silence omni / vLLM-Omni |
|---|---|---|---|
| 1 | **0.09** / 0.16 s | 0.14 / **0.11** | **0.00** / 0.04 s |
| 4 | **0.13** / 1.00 s | 0.17 / **0.16** | **0.00** / 0.03 s |
| 8 | **0.14** / 1.19 s | 0.20 / 0.20 | **0.00** / 0.18 s |
| 16 | **0.25** / 1.49 s | **0.27** / 0.30 | **0.01** / 0.54 s |

## Theirs (2500 tokens in, 900 out)

| streams | TTFP mean | median | p99 | RTF | audio per wall second |
|---|---|---|---|---|---|
| 1 | **215** / 523 ms | 214 / **194** | **221** / 1478 | 0.16 / **0.12** | 6.1 / **8.5** |
| 4 | **435** / 733 ms | **251** / 731 | **756** / 1254 | 0.20 / **0.15** | 16.3 / **23.8** |
| 8 | **656** / 795 ms | **444** / 1097 | 1365 / **1246** | 0.24 / **0.18** | 22.2 / **40.5** |
| 16 | 953 / **813** ms | **376** / 894 | 2562 / **1241** | 0.30 / **0.23** | 40.2 / **60.3** |

omni / vLLM-Omni in every cell.  A repeat of omni's run (`omni-repeat` in the JSON, the same kernels
and the thinker writing straight into the talker's arena) lands within run-to-run spread: theirs at
4, 8, 16 streams gave means of 567, 730, 1155 ms, medians 608, 580, 702, p99 730, 1475, 2996, RTF 0.22,
0.25, 0.33.  Their workload's random answers differ in length run to run (1861 against 1505 seconds of
audio at four streams), so differences under about 20% at four streams and up are noise.

## What it says

Where the engine's structure decides, omni leads by a wide margin: one
scheduler over the three models, deadlines from each answer's playback
clock, and stages joined by streams (the talker prefills as the thinker's
vectors arrive, code2wav's first chunk is one frame). First audio grows
from 0.09 s to 0.25 s between one and sixteen answers, against 0.16 s to
1.49 s; with long prompts the median is ahead at every level from four,
by 2.4x at sixteen. A listener hears no gap at any level, where vLLM-Omni
leaves 0.54 s at sixteen. The RTF is level or better from eight answers up
on real prompts.

Where kernels and prefill throughput decide, vLLM-Omni still leads, by
less. Long prompts arriving sixteen at once are admitted in waves (omni's
p99 at sixteen is 2.6 s against 1.2 s), and audio throughput there is 40
seconds a second against 60. Prefill was the larger part of that and is
now 35% faster for one 2500-token prompt (attention 3.2x, the MoE layer
15 to 31%, every launch up to 8192 tokens replayed); the talker's step at
sixteen rows (22 ms: forward 7 to 9.5, code predictor 6, input assembly
3.5 to 4.5) is the rest.

## Next

- The talker's step at many rows: its inputs assembled on its own GPU
  (the thinker writing its vectors into the talker's arena), the code
  predictor's fifteen passes fused further.
- Admission under a burst of long prompts.  Sixteen 2500-token prompts at once are admitted in waves of
  three, 0.5 s apart, and a wave is the thinker's launch: about 490 ms in the server for three prompts
  against 208 ms for the same launch alone.  The difference is in the step around the replay (the
  talker's prompt is built a vector at a time) and is the next thing to profile.  A launch limit of
  16384 tokens instead of 8192 made waves bigger and slower, not the tail shorter.
- The talker's step at sixteen rows is 16 ms since the thinker writes into the talker's arena (input
  assembly 4.0 ms to 0.75); the code predictor is 6 of it.  torch.compile over it saves under a
  millisecond a frame for three minutes of compiling at start, so it stays on the fused kernels.
- The HTTP server and tokenizer in a process of their own: the engine's
  lanes and the event loop share one interpreter lock.
- code2wav on the thinker's GPU (`Server(placement=[0, 1, 0])`) stalled ten of sixteen long answers for
  half an hour once; it stays with the talker until that is understood.
