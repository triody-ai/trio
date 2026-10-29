# Changelog

## 0.1.0

First release.

Core (Rust): arena allocator with slab classes, pinned runs, reference
counts, copy-on-write and an LRU content index; bounded position-stamped
streams with lookback, truncation and clocks; plans with AR, map and
diffusion nodes; an online cost model; a per-device scheduler with EDF
ordering from inherited deadlines, chunked prefill, block-level prefix
caching, LIFO preemption, truncation and failure isolation.

Engine (Python): one device, one arena, many steppers; CUDA graphs for
decode; Triton paged attention, KV writes, RMSNorm, RoPE and SiLU-mul with
torch references; a kernel registry per device.

Models: Llama 1/2/3, Mistral, Qwen2/2.5, Qwen3; Qwen3.5 and Qwen3.8 text
(Gated DeltaNet hybrid); Orpheus → SNAC speech; DiT-XL/2 → SD VAE images.

Server: /v1/chat/completions, /v1/completions (SSE), /v1/audio/speech
(streamed WAV or PCM with deadlines), /v1/images/generations.
