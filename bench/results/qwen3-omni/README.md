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
| 1 | **0.09** / 0.16 s | 0.12 / **0.11** | **0.00** / 0.04 s |
| 4 | **0.13** / 1.00 s | 0.16 / 0.16 | **0.00** / 0.03 s |
| 8 | **0.14** / 1.19 s | **0.19** / 0.20 | **0.00** / 0.18 s |
| 16 | **0.25** / 1.49 s | **0.25** / 0.30 | **0.01** / 0.54 s |

## Theirs (2500 tokens in, 900 out)

| streams | TTFP mean | median | p99 | RTF | audio per wall second |
|---|---|---|---|---|---|
| 1 | **134** / 523 ms | **134** / 194 | **137** / 1478 | 0.15 / **0.12** | 6.3 / **8.5** |
| 4 | **245** / 733 ms | **194** / 731 | **453** / 1254 | 0.18 / **0.15** | 18.2 / **23.8** |
| 8 | **392** / 795 ms | **234** / 1097 | **792** / 1246 | 0.24 / **0.18** | 24.3 / **40.5** |
| 16 | **549** / 813 ms | **350** / 894 | 1288 / 1241 | 0.30 / **0.23** | 42.1 / **60.3** |

omni / vLLM-Omni in every cell.  Their workload's random answers differ in length run to run, so
differences under about 20% at four streams and up are noise; the 16-stream p99 (4% apart) is a tie.

## What it says

Every first-audio figure goes to omni, on both clients, at every level but one tie: one scheduler over
the three models, deadlines from each answer's playback clock, and stages joined by streams (the
talker prefills as the thinker's vectors arrive, code2wav's first chunk is one frame).  With real
prompts first audio grows from 0.09 s to 0.25 s between one and sixteen answers, against 0.16 s to
1.49 s, and a listener hears no gap at any level, where vLLM-Omni leaves 0.54 s at sixteen.  With
2500-token prompts the mean is 1.5x to 3.9x lower, the median 1.4x to 4.7x, the p99 1.6x to 10.8x
up to eight streams.  On real prompts omni also generates faster from eight answers up (RTF 0.25
against 0.30 at sixteen).

The largest single step was not a kernel but the path around them: the thinker built the talker's
prompt a vector per token in Python (thousands of tensor operations per request, under the
interpreter lock); one gather from one table took the long-prompt tail from 3-5 s to 1.3 s.  Prefill
graphs, a rewritten attention kernel (3.2x on a 2500-token prompt), measured MoE tiles (15 to 31%)
and a code predictor layer of nine launches instead of nineteen (its frame 3.8 to 4.0 ms) did the
rest.

vLLM-Omni still generates long answers faster.  Nine hundred tokens of text pace the talker (a frame
reads a text token), so there the thinker's decode sets the RTF, and of its 12.4 ms step the GPU is
busy 7.6: the rest is the host deciding the next token before the next step can start.

## Next

- The decode loop on the device: the sampled token stays there and feeds the next step, so the host
  leaves the critical path (ROADMAP's first item).  This is what is left of RTF on long answers.
- The HTTP server and tokenizer in a process of their own: the engine's lanes and the event loop
  share one interpreter lock.
- code2wav on the thinker's GPU (`Server(placement=[0, 1, 0])`) stalled ten of sixteen long answers for
  half an hour once; it stays with the talker until that is understood.
