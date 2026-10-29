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
| **Page** | One arena per device. Weights, KV cache, latents and codec state are pages in it, with reference counts, copy-on-write and a content index. Memory flows between models instead of being carved up. |
| **Stream** | Nodes are joined by bounded, position-stamped channels. Backpressure is the window; barge-in is truncation; deadlines come from the sink's clock and inherit upstream. |
| **Plan** | A request is a DAG of steppers and streams. It is data: printable, diffable, transformed by passes. |

The scheduler, allocator and streams are Rust (`core/`). Models, kernels and
the server are Python (`python/omni/`). Python runs the math; it never
decides what runs next.

## Status

Pre-release. What exists and what is verified:

| Area | State |
|---|---|
| Arena, streams, plans, scheduler | implemented, unit tested |
| Autoregressive LLMs (Llama, Qwen2, Qwen3) | in progress |
| OpenAI-compatible server | in progress |
| Speech pipeline (LLM → codec, streaming audio) | planned |
| Diffusion (DiT) | planned |
| Qwen3.5 / Qwen3.8 (hybrid linear attention, vision) | planned |
| Qwen-Omni (thinker → talker → wav) | planned |
| Tensor parallel, multi-node | planned |

## Build

```bash
python -m venv .venv && . .venv/bin/activate
pip install maturin
maturin develop --release
pytest
```

Rust 1.80+ and Python 3.10+.

## License

Apache-2.0.
