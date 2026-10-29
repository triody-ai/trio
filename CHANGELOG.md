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

Verified on an A40: Llama-family decode through CUDA graphs is
token-exact against transformers; Qwen2.5-1.5B serves within 5–8% of
vLLM 0.32's throughput at 1–64 streams; Qwen3.5-9B matches transformers
layer by layer; Qwen3.8-27B answers correctly on an A100-80GB; Orpheus
streams audio with a 0.33 s first chunk; DiT-XL/2 renders 256×256 images
in 0.8 s.
