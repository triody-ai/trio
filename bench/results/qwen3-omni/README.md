# Qwen3-Omni-30B-A3B-Instruct: cesium against vLLM-Omni on two H100s

Both engines ran on 2× H100 80GB HBM3 (Modal) with the same split: the
thinker on cuda:0, the talker and code2wav on cuda:1. vLLM-Omni 0.32.0 ran
its default deploy, `qwen3_omni_moe.yaml` ("verified on 2x H100", CUDA
graphs, async chunks of 4 then 25 frames). cesium ran
`cesium serve … --pipeline qwen3-omni --device cuda:0,cuda:1`. The runs are
from 2026-10-30, made with `scripts/modal_cesium_compare.py`.

| File | What it holds |
|---|---|
| `H100x2.json` | every number on this page |
| `NVIDIA-H100-80GB-HBM3.json` | an earlier round of cesium alone on the same two cards |
| `H200.json` | an earlier round on one H200, both engines |

The later comparison on the ruler's clock (how many sessions each engine
keeps on time) is in
[../ruler/README.md](../ruler/README.md#qwen3-omni-30b-cesium-and-vllm-omni-two-h100s-2026-11-10).

Two clients ran against each server:

- **Ours**: the client before the ruler (`bench/pipelines.py`, since
  replaced by `cesium.bench.client`). Two real prompts (a two-sentence
  answer and a short story), each sent N times at once, so 2N answers are in
  flight; the tables' "streams" is N. Greedy text, Ethan's voice. It reads
  first audio, real-time factor (generation time / audio length) and
  *silence*: the gaps a listener hears who starts playing at the first chunk.
- **Theirs**: `vllm bench serve --omni` with its random workload: 2500
  random tokens in, 900 out with the end ignored, text and audio.

## Our client (short real prompts)

Means over the 2N answers, cesium / vLLM-Omni:

| Streams | First audio | RTF | Silence |
|---|---|---|---|
| 1 | **0.10** / 0.16 s | 0.12 / **0.11** | **0.00** / 0.04 s |
| 4 | **0.13** / 1.00 s | **0.15** / 0.16 | **0.00** / 0.03 s |
| 8 | **0.14** / 1.19 s | **0.18** / 0.20 | **0.00** / 0.18 s |
| 16 | **0.36** / 1.49 s | **0.27** / 0.30 | **0.03** / 0.54 s |

## vLLM-Omni's client (2500 tokens in, 900 out)

cesium / vLLM-Omni in every cell. TTFP is the time to the first audio
packet.

| Streams | TTFP mean | TTFP median | TTFP p99 | RTF mean | Audio seconds per wall second |
|---|---|---|---|---|---|
| 1 | **133** / 523 ms | **132** / 194 ms | **136** / 1478 ms | **0.116** / 0.119 | 7.9 / **8.5** |
| 4 | **244** / 733 ms | **169** / 731 ms | **457** / 1254 ms | **0.146** / 0.148 | 22.0 / **23.8** |
| 8 | **369** / 795 ms | **199** / 1097 ms | **737** / 1246 ms | 0.182 / **0.177** | 32.9 / **40.5** |
| 16 | **523** / 813 ms | **328** / 894 ms | **1230** / 1241 ms | 0.249 / **0.229** | 53.8 / **60.3** |

The random answers differ in length from run to run: at four streams this
run made 1247 s of audio on cesium and 1505 s on vLLM-Omni. So differences
under about 20% at four streams and up are noise, and audio per wall second
depends on how long the answers happened to be.

## Summary

cesium has the lower first audio on both clients at every level. With real
prompts its first audio grows from 0.10 s to 0.36 s between 2 and 32 answers
at once, against 0.16 s to 1.49 s for vLLM-Omni, and a listener hears almost
no gap (0.03 s at 32 answers, against 0.54 s). With 2500-token prompts the
TTFP mean is 1.6x to 3.9x lower, the median 1.5x to 5.5x lower, and the p99
10.9x lower at one stream and level at sixteen.

Generation keeps up. cesium's RTF is the lower of the two from 8 answers up
on real prompts, and at one and four streams on long prompts; it is within
3% at eight streams and 9% at sixteen.

Why first audio is lower: one scheduler runs the three models, deadlines come
from each answer's playback clock, and the stages are joined by streams (the
talker prefills as the thinker's vectors arrive, and code2wav's first chunk
is one frame).

The changes that got there, largest first:

1. The thinker built the talker's prompt one vector per token in Python; it
   is now one gather. The long-prompt tail went from 3 to 5 s to 1.3 s.
2. Prompt batches replay from CUDA graphs.
3. Decode attention splits a row's keys over sixteen programs: a long
   answer's frame went from 11.6 ms to 9.3 ms.
4. A thinker decode batch takes four tokens on the device before the host
   reads them.
5. The code predictor's layer is nine batches instead of nineteen.
6. Attention takes 64 keys per step.
7. The MoE tile is chosen by size.

## Next

- At sixteen long answers the GPUs are the limit. The thinker's MoE reads
  nearly every expert each step at about half the H100's bandwidth, and the
  talker's step is 16 ms. A decode MoE kernel closer to the bandwidth, and
  several steps per batch for the talker too, are what is left of RTF there.
- The HTTP server and tokenizer in a process of their own: the engine's
  workers and the event loop share one interpreter lock.
- code2wav on the thinker's GPU (`Server(placement=[0, 1, 0])`) once stalled
  ten of sixteen long answers for half an hour. It stays with the talker
  until that is understood.
