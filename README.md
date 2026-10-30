# omni

An inference engine for models that are graphs.

A modern "model" is rarely one network. A speech model is an LLM feeding a
codec decoder. An omni model is encoders feeding a thinker feeding a talker
feeding a vocoder. Image and video models are a text encoder, a diffusion
transformer and a VAE. Serving engines built for one autoregressive LLM
bolt these together with one engine instance per network and an
orchestrator in front; nothing in that stack sees the whole graph, memory is
partitioned per network, and every hop crosses a process.

omni starts from the graph. Four data structures, nothing else:

| | |
|---|---|
| **Step** | Every network is a stepper: AR decode, a denoising step, an encoder pass, a vocoder chunk. One scheduler batches steps across requests, whatever the network. |
| **Page** | One arena per device, one allocator over them all. Weights, KV cache, latents and recurrent state are pages in it, with reference counts, copy-on-write and a content index. Memory flows between models instead of being carved up. |
| **Stream** | Nodes are joined by bounded, position-stamped channels. Backpressure is the window; barge-in is truncation; deadlines come from the sink's clock and inherit upstream. |
| **Plan** | A request is a DAG of steppers and streams. It is data: printable, diffable, transformed by passes. |

The scheduler, allocator and streams are Rust (`core/`). Models, kernels and
the server are Python (`python/omni/`). Python runs the math; it never
decides what runs next. [docs/DESIGN.md](docs/DESIGN.md) has the reasoning.

## What works

| | Models | Verified |
|---|---|---|
| Text | Llama 1/2/3, Mistral, Qwen2/2.5, Qwen3 | token-exact against transformers (CPU and CUDA graphs); served on an A40 |
| Text, hybrid linear attention | Qwen3.5, Qwen3.8 (text only) | token-exact against transformers on a tiny model; Qwen3.5-9B matches transformers layer by layer on an A40; Qwen3.8-27B answers correctly on an A100-80GB (8.8 tok/s, eager) |
| Speech | Orpheus 3B → SNAC, streaming PCM with deadlines | real audio out of an A40: first chunk after 0.33 s, 1.3× real time (eager 3B decode on an A40; an H100 is ~3× faster) |
| Images | DiT-XL/2 (class-conditional) → SD VAE | against diffusers; 256×256 images out of an A40, 50 steps in 0.8 s |
| Omni, MoE, two GPUs | Qwen3-Omni-30B-A3B (MoE thinker → talker with its code predictor → code2wav): text in, text and speech out | greedy text, codes and audio match transformers on a tiny model, on one GPU and on two; on two H100s against vLLM-Omni's official two-GPU deploy, first audio is sooner at every load on both clients (below) |
| Omni | Qwen2.5-Omni (audio and vision towers → thinker → talker → token2wav): text, speech and pictures in, text and speech out | greedy text, codes and audio match transformers on a tiny model, with a clip, a picture, or both in the prompt; Qwen2.5-Omni-3B on an RTX A6000 answers in text and speech, first words at 0.1 s, first audio at 2.0–2.3 s, 0.5× real time; the audio transcribes back to the text; given a 12 s recording of its own voice, it transcribes that back; shown a drawing, it says what is in it |

## Numbers

Qwen3-Omni-30B-A3B-Instruct on two H100s against vLLM-Omni 0.32.0's
default deploy (`qwen3_omni_moe.yaml`, "verified on 2x H100": the
thinker on one GPU, the talker and code2wav on the other, CUDA graphs);
omni splits them the same way. Two clients against each server: ours,
two real prompts sent N times at once, and `vllm bench serve --omni` on
vLLM-Omni's random workload, 2500 tokens in and 900 out
(`scripts/modal_omni_compare.py`):

| streams | first audio | silence heard | first audio, long prompts, mean | p99 | real-time factor | real-time factor, long |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | **0.10** / 0.16 s | **0.00** / 0.04 s | **133** / 523 ms | **136** / 1478 ms | 0.12 / **0.11** | **0.116** / 0.119 |
| 4 | **0.13** / 1.00 s | **0.00** / 0.03 s | **244** / 733 ms | **457** / 1254 ms | **0.15** / 0.16 | **0.146** / 0.148 |
| 8 | **0.14** / 1.19 s | **0.00** / 0.18 s | **369** / 795 ms | **737** / 1246 ms | **0.18** / 0.20 | 0.182 / **0.177** |
| 16 | **0.36** / 1.49 s | **0.03** / 0.54 s | **523** / 813 ms | **1230** / 1241 ms | **0.27** / 0.30 | 0.249 / **0.229** |

omni / vLLM-Omni. One scheduler over the three models, with deadlines
from each answer's playback clock and stages joined by streams, keeps
first audio nearly flat as load grows where a pipeline of stages queues
at each; vLLM-Omni still generates long answers a little faster at
sixteen streams. [bench/results/qwen3-omni](bench/results/qwen3-omni/)
has the medians, the throughput, the spread between runs and the
analysis.

Qwen2.5-1.5B-Instruct on one A40, 128-word prompts, 128 output tokens,
greedy, streamed over HTTP (`bench/load.py`):

| concurrency | omni tok/s | vLLM 0.32 tok/s | omni TPOT p50 / p99 | vLLM TPOT p50 / p99 |
|---:|---:|---:|---:|---:|
| 1 | 128 | 135 | 7.3 / 7.3 ms | 6.9 / 7.0 ms |
| 8 | 791 | 852 | 8.1 / 8.2 ms | 7.3 / 7.5 ms |
| 32 | 1904 | 1993 | 9.3 / 10.2 ms | 8.7 / 12.0 ms |
| 64 | 2500 | 2704 | 10.1 / 13.7 ms | 10.1 / 19.7 ms |

Within 5–8% of vLLM on throughput for a first release, with a tighter
tail at 64 streams; the gap is the synchronous tick (see
[docs/ROADMAP.md](docs/ROADMAP.md)). Offline, without HTTP
(`bench/engine_bench.py`), the same model decodes 256 rows in 16.5 ms per
step: 8.5k output tokens per second. Raw numbers are in `bench/results/`.

Qwen2.5-Omni-3B on one RTX A6000 against vLLM-Omni 0.32.0, same prompts,
same client, greedy thinker, the model's system prompt sent to both
(`scripts/pod_omni_compare.sh`; two prompts, each twice):

| | first words | first audio | real-time factor |
|---|---:|---:|---:|
| vLLM-Omni, as shipped (every stage eager) | 0.10 s | 21.5 s / 50.7 s | 1.22–1.24 |
| vLLM-Omni, CUDA graphs on for thinker and talker | 0.07 s | 9.2 s / 19.8 s | 0.48 |
| omni | 0.06 s | 1.7 s / 2.3 s | 0.48–0.51 |

The two engines finish at the same real-time factor. vLLM-Omni's
Qwen2.5-Omni path synthesizes the whole utterance once the talker is
done, so its first audio is its last; omni's token2wav is a map node over
the code stream, 2.4 s of speech at a time with the context the DiT can
see, so the listener hears the answer four to nine times sooner. (The
first-audio pairs are a two-sentence answer and a one-minute story; each
engine's greedy text differs a little, the factor normalizes that.)

Per step on that card: thinker 11 ms, talker 4.0 ms through CUDA graphs
(12.3 ms eager), token2wav 0.59 s per chunk of 120 codes (DiT 0.48 s
through a captured forward with per-block attention, vocoder 0.19 s).
Raw numbers are in `bench/results/omni-compare/`.

Clips and pictures in: a chat message may carry WAV clips as OpenAI's
`input_audio` parts and images as `image_url` data URLs. They are the
elements of one source node of the request's plan, in prompt order; the
encoder, both of the thinker's towers, is a map stepper over them that
makes a clip's log-mel frames or an image's patches on the device and
fills one page per token (25 a second of audio, one per 28×28 pixels);
the thinker's prompt is a fed prompt that takes those pages where the
template put the audio or image token, and lays an image's tokens out
on a plane of TM-RoPE positions as transformers does. The encoder's
output never crosses the host, and the scheduler sees only pages, so it
learned nothing about either. Qwen2.5-Omni-3B on an A10,
asked to repeat a sentence and then given its own 12 s recording back
(`modal run scripts/modal_gpu.py --hear --model Qwen/Qwen2.5-Omni-3B`),
transcribes it (320 prompt tokens, 0.85 s to the whole answer; one of
two runs heard "chips" for "ships") and, asked what was said with a
spoken answer, starts speaking after 1.8 s and says 12.3 s in 7.8 s.
Shown a 448×448 drawing (`--see`), it answers that there is a red circle
at the top left and a blue square at the bottom right on white (294
prompt tokens, 1.9 s to the whole answer); describing it aloud, its
first audio comes after 2.7 s.

Engine features: continuous batching across steppers, chunked prefill,
block-level prefix caching, LIFO preemption with cache recovery, EDF
scheduling from stream deadlines, an online cost model, CUDA graphs for
decode and prefill, several decode steps a launch, Triton paged attention
(split-KV for decode), a fused MoE kernel, models placed across GPUs,
repetition penalty, stop strings, SSE streaming.

Not yet: tensor parallelism, multi-node, speculative decoding, quantization,
video input.

## Use

```bash
pip install maturin && maturin develop --release          # or: pip install .

omni generate Qwen/Qwen2.5-0.5B-Instruct --prompt "What is a page table?" --chat
omni serve Qwen/Qwen2.5-1.5B-Instruct                      # /v1/chat/completions, /v1/completions
omni serve canopylabs/orpheus-3b-0.1-ft --pipeline orpheus # + /v1/audio/speech (wav or pcm, streamed)
omni serve Qwen/Qwen2.5-Omni-3B --pipeline qwen-omni       # chat with "modalities": ["text", "audio"] answers in text and speech;
                                                           # input_audio (WAV) and image_url (data URL) parts in a message are heard and seen
omni serve Qwen/Qwen3-Omni-30B-A3B-Instruct --pipeline qwen3-omni --device cuda:0,cuda:1
                                                           # the thinker on one GPU, the talker and code2wav on the other
omni serve path/to/dit-xl-2-256 --pipeline dit             # /v1/images/generations (prompt = ImageNet class)
```

`scripts/convert_dit.py` turns `facebook/DiT-XL-2-256` into the safetensors
layout the dit pipeline loads.

```python
from omni import plan
from omni.engine import Engine
from omni.models import decoder

engine = Engine("cuda")
engine.add(decoder("Qwen/Qwen2.5-0.5B-Instruct"))
engine.submit(plan.llm("lm"), {0: ("tokens", prompt_ids)}, {0: {"max_new": 64, "temperature": 0.0}}, on_event=print)
while engine.step():
    pass
```

## Develop

```bash
cargo test                                    # the core
maturin develop --release && pytest           # engine, models, server (CPU)
modal run scripts/modal_gpu.py                # GPU kernels and graphs
modal run scripts/modal_bench.py --engine omni|vllm
```

Rust 1.80+, Python 3.10+, Apache-2.0.
