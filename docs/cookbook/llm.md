# Text models

A language model alone: chat and completions over OpenAI's API. cesium
serves Llama 1/2/3, Mistral, Qwen2/2.5, Qwen3, Qwen3-MoE, and Qwen3.5 and
Qwen3.8 (hybrid linear attention). Each is token-exact against
transformers on a tiny model built in the tests. Decode runs from CUDA
graphs, prefill is chunked, and prompts that share a prefix share its KV
pages.

## What you need

- **Anything.** A GPU for a real model; a CPU or Apple silicon is enough
  for a small one, and cesium falls back to them when there is no CUDA.
  What was measured: Qwen2.5-0.5B on an L4, Qwen2.5-1.5B on an A40,
  Qwen3.8-27B on an A100 80 GB.
- Nothing beyond `pip install cesium-engine`.

## Serve it

```bash
cesium serve Qwen/Qwen2.5-0.5B-Instruct
```

Any checkpoint whose `config.json` names one of the architectures above is
served this way, from Hugging Face or from a directory:

```bash
cesium serve ./my-finetune
```

## Use it

**In the browser.** Start the [playground](../get_started/playground.md)
(`python playground/app.py`) and open `http://localhost:7860`. Ask.

**With curl.**

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
```

**From Python.** `examples/chat.py` streams an answer:

```bash
python examples/chat.py --url http://localhost:8000
```

Or with OpenAI's client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
stream = client.chat.completions.create(
    model=client.models.list().data[0].id,  # a server serves one model: ask it which
    messages=[{"role": "user", "content": "In two sentences, what is a page table?"}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

Once, from the command line, without a server:

```bash
cesium generate Qwen/Qwen2.5-0.5B-Instruct --chat --prompt "Hello!"
```

## Request parameters

For `/v1/chat/completions` and `/v1/completions`:

| Field | Default | |
|---|---|---|
| `messages` | | Chat: OpenAI's messages, through the checkpoint's chat template. |
| `prompt` | | Completions: a string, or a list of token ids. |
| `stream` | `false` | Server-sent events, a chunk a piece of text. |
| `max_tokens` | 256, or what the context has room for | Also `max_completion_tokens`. |
| `temperature` | 1.0 | 0 is greedy. |
| `top_p` | 1.0 | |
| `top_k` | off | |
| `stop` | none | A string or a list of them. |
| `ignore_eos` | `false` | Keep generating past the end token. |

The `model` field is not read: a server serves one model.

## How many sessions

One L4, Qwen2.5-0.5B-Instruct, the `chat` workload (first token within
1 s, then 20 tokens a second): **186 sessions on time**. At 186, time to
first token is 729 ms (777 ms p99), 55 ms a token, 3074 tokens a second.
One session alone has its first token in 13 ms
([bench/results/ruler](https://github.com/justkyriecai/cesium/tree/main/bench/results/ruler)).

One A40, Qwen2.5-1.5B: within 5 to 8% of vLLM 0.32's throughput at 1 to
64 streams.

To measure your own machine and model:

```bash
cesium bench llm                               # Qwen/Qwen2.5-0.5B-Instruct
cesium bench llm Qwen/Qwen2.5-1.5B-Instruct    # a model of your choosing
cesium bench llm --url http://localhost:8000   # a server already running, any engine's
```

## Limits

- A `max_tokens` that the context has no room for after the prompt is
  refused with a 400 before anything runs. A request that names none gets
  256 tokens, or as many as the context has room for.
- No tool calling, no structured output, no logprobs.
- No tensor parallelism: one copy of the model on one device. No
  quantization, no speculative decoding.
- Chat messages carry text only. Clips and pictures need
  [Qwen2.5-Omni](qwen-omni.md).
