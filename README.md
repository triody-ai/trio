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
| **Page** | One arena per device. Weights, KV cache, latents and recurrent state are pages in it, with reference counts, copy-on-write and a content index. Memory flows between models instead of being carved up. |
| **Stream** | Nodes are joined by bounded, position-stamped channels. Backpressure is the window; barge-in is truncation; deadlines come from the sink's clock and inherit upstream. |
| **Plan** | A request is a DAG of steppers and streams. It is data: printable, diffable, transformed by passes. |

The scheduler, allocator and streams are Rust (`core/`). Models, kernels and
the server are Python (`python/omni/`). Python runs the math; it never
decides what runs next. [docs/DESIGN.md](docs/DESIGN.md) has the reasoning.

## What works

| | Models | Verified |
|---|---|---|
| Text | Llama 1/2/3, Mistral, Qwen2/2.5, Qwen3 | token-exact against transformers (CPU and CUDA graphs); served on an A40 |
| Text, hybrid linear attention | Qwen3.5, Qwen3.8 (text only) | token-exact against transformers on a tiny model; Qwen3.5-9B matches transformers layer by layer on CUDA |
| Speech | Orpheus 3B → SNAC, streaming PCM with deadlines | real audio out of an A40: first chunk after 0.33 s, 1.3× real time (eager 3B decode on an A40; an H100 is ~3× faster) |
| Images | DiT-XL/2 (class-conditional) → SD VAE | against diffusers; 256×256 images out of an A40, 50 steps in 0.8 s |

Qwen3.8-27B uses the same code as Qwen3.5-9B but needs an 80 GB device
and has not been run yet.

## Numbers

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

Engine features: continuous batching across steppers, chunked prefill,
block-level prefix caching, LIFO preemption with cache recovery, EDF
scheduling from stream deadlines, an online cost model, CUDA graphs for
decode, Triton paged attention, repetition penalty, stop strings, SSE
streaming.

Not yet: tensor parallelism, multi-node, speculative decoding, quantization,
Qwen-Omni (thinker/talker/wav), vision inputs.

## Use

```bash
pip install maturin && maturin develop --release          # or: pip install .

omni generate Qwen/Qwen2.5-0.5B-Instruct --prompt "What is a page table?" --chat
omni serve Qwen/Qwen2.5-1.5B-Instruct                      # /v1/chat/completions, /v1/completions
omni serve canopylabs/orpheus-3b-0.1-ft --pipeline orpheus # + /v1/audio/speech (wav or pcm, streamed)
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
