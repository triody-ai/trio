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
| 4 | **0.12** / 1.00 s | 0.18 / **0.16** | **0.00** / 0.03 s |
| 8 | **0.14** / 1.19 s | 0.21 / **0.20** | **0.00** / 0.18 s |
| 16 | **0.24** / 1.49 s | **0.28** / 0.30 | **0.01** / 0.54 s |

## Theirs (2500 tokens in, 900 out)

| streams | TTFP mean | median | p99 | RTF | audio per wall second |
|---|---|---|---|---|---|
| 1 | **134** / 523 ms | **133** / 194 | **138** / 1478 | 0.15 / **0.12** | 6.3 / **8.5** |
| 4 | **247** / 733 ms | **194** / 731 | **450** / 1254 | 0.20 / **0.15** | 15.4 / **23.8** |
| 8 | **386** / 795 ms | **256** / 1097 | **763** / 1246 | 0.23 / **0.18** | 24.3 / **40.5** |
| 16 | **537** / 813 ms | **333** / 894 | 1315 / **1241** | 0.31 / **0.23** | 39.4 / **60.3** |

omni / vLLM-Omni in every cell.  Their workload's random answers differ in length run to run (an
earlier omni run made 1505 seconds of audio at four streams, this one 1858), so differences under
about 20% at four streams and up are noise; the 16-stream p99 (6% apart) is a tie.

## What it says

Every first-audio figure goes to omni, on both clients, at every level but one tie: one scheduler over
the three models, deadlines from each answer's playback clock, and stages joined by streams (the
talker prefills as the thinker's vectors arrive, code2wav's first chunk is one frame). With real
prompts first audio grows from 0.09 s to 0.24 s between one and sixteen answers, against 0.16 s to
1.49 s, and a listener hears no gap at any level, where vLLM-Omni leaves 0.54 s at sixteen.  With
2500-token prompts the mean is 1.5x to 3.9x lower and the median 1.5x to 3.8x.

What took the long-prompt tail from 3-5 s to 1.3 s was not a kernel but the path around them: the
thinker built the talker's prompt a vector per token in Python (thousands of tensor operations per
request, under the interpreter lock); now it is one gather from one table.  Prefill graphs, a
rewritten attention kernel (3.2x on a 2500-token prompt) and measured MoE tiles (15 to 31%) did the
rest.

vLLM-Omni still generates audio faster per stream (RTF) and has more audio throughput under long
answers: the talker's step at sixteen rows is 16 ms, the code predictor 6 of it, which is fifteen
sequential passes of a five-layer model a frame.

## Next

- The talker's frame: the code predictor's fifteen passes are the floor of a frame (3.8 ms fully
  compiled at one row); fewer launches per pass, or predicting more than one codebook a pass, is
  where RTF is.
- The HTTP server and tokenizer in a process of their own: the engine's lanes and the event loop
  share one interpreter lock.
- code2wav on the thinker's GPU (`Server(placement=[0, 1, 0])`) stalled ten of sixteen long answers for
  half an hour once; it stays with the talker until that is understood.
