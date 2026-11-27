# Text models

This page covers a language model on its own: chat and completions over
OpenAI's API. A session is one request, from the prompt to the last token.

cesium serves Llama 1/2/3, Mistral, Qwen2/2.5, Qwen3, Qwen3-MoE, and
Qwen3.5 and Qwen3.8 (hybrid linear attention). Each architecture is
token-exact against transformers on a tiny model built in the tests.
Decode runs from CUDA graphs, prefill is chunked, and prompts that share a
prefix share its KV pages.

| | |
|---|---|
| Pipeline | `llm` |
| Checkpoint | `Qwen/Qwen2.5-0.5B-Instruct`, or any checkpoint of the architectures above |
| Endpoints | `/v1/chat/completions`, `/v1/completions` |
| Extra | none |
| Measured on | one L4, one A40, one A100 80 GB |

## What you need

- **A GPU for a real model.** A CPU or Apple silicon is enough for a small
  model; cesium falls back to them when there is no CUDA. Measured so far:
  Qwen2.5-0.5B on an L4, Qwen2.5-1.5B on an A40, Qwen3.8-27B on an A100
  80 GB.
- **No extra.** `pip install cesium-engine` is enough.

## Serve it

```bash
cesium serve Qwen/Qwen2.5-0.5B-Instruct
```

Any checkpoint whose `config.json` names one of the architectures above is
served the same way, from Hugging Face or from a directory:

```bash
cesium serve ./my-finetune
```

## Use it

**In the browser.** The [playground](../get_started/playground.md) opens a
conversation with the model.

**With curl.**

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
```

**From Python.** `examples/chat.py` streams an answer with OpenAI's client,
pointed at the server as in the
[quickstart](../get_started/quickstart.md#2-use-it):

```bash
python examples/chat.py "In two sentences, what is a page table?" --url http://localhost:8000
```

To generate once from the command line, without a server:

```bash
cesium generate Qwen/Qwen2.5-0.5B-Instruct --chat --prompt "Hello!"
```

## Request parameters

The fields are those of
[`/v1/chat/completions`](../serving/api.md#v1chatcompletions) and
[`/v1/completions`](../serving/api.md#v1completions); nothing differs for a
text model. `modalities` and `audio` ask for speech, which a text model
refuses. Two details that page does not cover:

- Chat messages go through the checkpoint's chat template.
- `ignore_eos` keeps generating past the end token.

## How many sessions

**One L4, Qwen2.5-0.5B-Instruct, the `chat` workload** (first token within
1 s, then 20 tokens a second), single run:

| Sessions on time | Time to first token, p50 / p99 | Time per token | Throughput |
|---|---|---|---|
| **186** | 729 / 777 ms | 55 ms | 3074 tokens/s |

One session alone gets its first token in 13 ms
([bench/results/ruler](https://github.com/justkyriecai/cesium/tree/main/bench/results/ruler)).

**One A40, Qwen2.5-1.5B-Instruct, against vLLM 0.32** (prompts of 128
words, 128 tokens out): cesium's throughput is
4.5 to 7.5% below vLLM's at 1 to 64 streams
(`bench/results/cesium-NVIDIA-A40-Qwen2.5-1.5B-Instruct.json`,
`bench/results/vllm-NVIDIA-A40-Qwen2.5-1.5B-Instruct.json`).

| Streams | cesium | vLLM 0.32 |
|---|---|---|
| 1 | 128 tokens/s | 135 tokens/s |
| 8 | 791 tokens/s | 852 tokens/s |
| 32 | 1904 tokens/s | 1993 tokens/s |
| 64 | 2500 tokens/s | 2704 tokens/s |

To measure your own machine and model:

```bash
cesium bench llm --url http://localhost:8000   # a server already running, any engine's
cesium bench llm                               # a server of its own, of Qwen/Qwen2.5-0.5B-Instruct
cesium bench llm Qwen/Qwen2.5-1.5B-Instruct    # or of a model you choose
```

The [quickstart](../get_started/quickstart.md#3-measure-it) explains what
it reports, and why a server of its own needs the card to itself.

## Limits

- A `max_tokens` that does not fit in the context after the prompt is
  refused with a 400 before anything runs. A request that sets none gets
  256 tokens, or as many as fit in the context.
- No tool calling, no structured output, no logprobs.
- No tensor parallelism: one copy of the model on one device. No
  quantization, no speculative decoding.
- Chat messages carry text only. Audio clips and pictures need
  [Qwen2.5-Omni](qwen-omni.md).
