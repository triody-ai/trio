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
| 1 | **0.10** / 0.16 s | 0.14 / **0.11** | **0.00** / 0.04 s |
| 4 | **0.14** / 1.00 s | 0.17 / 0.16 | **0.00** / 0.03 s |
| 8 | **0.15** / 1.19 s | 0.21 / 0.20 | **0.00** / 0.18 s |
| 16 | **0.28** / 1.49 s | **0.27** / 0.30 | **0.00** / 0.54 s |

## Theirs (2500 tokens in, 900 out)

| streams | TTFP mean | median | p99 | RTF | audio per wall second |
|---|---|---|---|---|---|
| 1 | **284** / 523 ms | 284 / **194** | **287** / 1478 | 0.18 / **0.12** | 5.6 / **8.5** |
| 4 | **613** / 733 ms | **435** / 731 | **997** / 1254 | 0.22 / **0.15** | 14.2 / **23.8** |
| 8 | 960 / **795** ms | **644** / 1097 | 2016 / **1246** | 0.27 / **0.18** | 18.9 / **40.5** |
| 16 | 1809 / **813** ms | 1231 / **894** | 5013 / **1241** | 0.37 / **0.23** | 35.7 / **60.3** |

omni / vLLM-Omni in every cell.

## What it says

Where the engine's structure decides, omni leads by a wide margin: one
scheduler over the three models, deadlines from each answer's playback
clock, and stages joined by streams (the talker prefills as the thinker's
vectors arrive, code2wav's first chunk is one frame). First audio grows
from 0.10 s to 0.28 s between one and sixteen answers, against 0.16 s to
1.49 s. A listener hears no gap at any level, where vLLM-Omni leaves 0.54 s
at sixteen. The RTF is the same or better from four answers up.

Where kernels and prefill throughput decide, vLLM-Omni leads. Long
prompts arriving together are the case: omni prefills a launch of three
2500-token prompts at 9 to 11 thousand tokens a second, eagerly (past the
largest graph bucket) and with attention and MoE kernels that lose
efficiency at that size. Requests are admitted in waves a second apart,
which is the mean and p99 at eight and sixteen. vLLM-Omni prefills about
40 thousand a second. At sixteen streams the talker step is 22 ms, of which
the talker's forward is 7 to 9.5, the code predictor 6, the assembly of its
inputs (the gather from the thinker's GPU) 3.5 to 4.5.

## Next

- Prefill of long prompts in batches: graph buckets past 4096 tokens,
  prefill chunks sized against the decoders' deadlines, attention and MoE
  kernels tuned for large M.
- The talker's inputs on its own GPU: the thinker writing its vectors to
  the talker's arena instead of the talker gathering across GPUs.
- The HTTP server and tokenizer in a process of their own: the engine's
  lanes and the event loop share one interpreter lock (a trace showed
  requests reaching the engine 200 ms late under a burst).
