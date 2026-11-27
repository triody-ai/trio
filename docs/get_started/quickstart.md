# Quickstart

A model served and answering, in five minutes.

## 1. Serve a model

```bash
cesium serve Qwen/Qwen2.5-0.5B-Instruct
```

The argument is a Hugging Face repository or a directory. Nothing else is
needed: cesium reads what the checkpoint is and serves it the way that kind
of model is served, on the GPUs the machine has (or its CPU, if it has
none; a model this small answers there too).

It downloads the weights, loads them, warms up, and says:

```text
  cesium 0.9.0 · Qwen/Qwen2.5-0.5B-Instruct
  Text: chat and completions · ready in 14 s · arena 20.3 GiB

  serves   http://localhost:8000/v1/chat/completions, http://localhost:8000/v1/completions
  try      curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
  play     python playground/app.py --api-base http://localhost:8000
  measure  cesium bench llm Qwen/Qwen2.5-0.5B-Instruct --url http://localhost:8000
  docs     https://justkyriecai.github.io/cesium/cookbook/llm/
```

## 2. Use it

**In a browser.** The server has no page of its own. The
[playground](playground.md) is a program beside it, in the repository and
not in the wheel. In a clone, in another terminal:

```bash
python playground/app.py --api-base http://localhost:8000
```

Open <http://localhost:7860>. The page becomes
[what the model is](playground.md#what-the-page-is).

**With curl.** The line after `try` is a first request; paste it.

**With OpenAI's client.** The server speaks OpenAI's API, so the client you
already have works (`pip install openai`). Point it at the server:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
model = client.models.list().data[0].id
stream = client.chat.completions.create(
    model=model, messages=[{"role": "user", "content": "Why is the sky blue?"}], stream=True
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

The repository's [`examples/`](https://github.com/justkyriecai/cesium/tree/main/examples)
has one short program for each kind of model: `chat.py`, `spoken_chat.py`,
`speech.py`, `image.py`, `video.py`, `realtime.py`.

## 3. Measure it

How many sessions does this machine keep on time? Ask it:

```bash
cesium bench llm Qwen/Qwen2.5-0.5B-Instruct --url http://localhost:8000
```

It drives the server with more and more sessions at once and reports the
most it kept on time, and TTFT, TPOT and RTF read from the same records.
Without `--url` it starts a server of its own, as `cesium serve` would, and
then also says where the time before the first position went and what a
batch of each stepper costs. On a GPU, stop the server you have first: the
second would find the card's memory taken.
[Fitting your machine](../serving/deploy.md) has the flags.

## 4. Serve what you came for

The same command serves everything else. Each has a page in the cookbook,
with what it needs and what was measured. Most need a library beside
`cesium-engine` ([Installation](installation.md#pip) lists them), and the
page says which:

| You want | Serve | Page |
|---|---|---|
| A voice that listens while it talks | `cesium serve nvidia/personaplex-7b-v1` | [PersonaPlex](../cookbook/personaplex.md) |
| One that also sees, through a camera | `cesium serve openbmb/MiniCPM-o-4_5` | [MiniCPM-o](../cookbook/minicpm-o.md) |
| A model that answers aloud | `cesium serve Qwen/Qwen3-Omni-30B-A3B-Instruct` | [Qwen3-Omni](../cookbook/qwen3-omni.md) |
| One that takes clips and pictures, too | `cesium serve Qwen/Qwen2.5-Omni-3B` | [Qwen2.5-Omni](../cookbook/qwen-omni.md) |
| Text | `cesium serve <any supported LLM>` | [Text models](../cookbook/llm.md) |
| Text to speech | `cesium serve unsloth/orpheus-3b-0.1-ft` | [Orpheus](../cookbook/orpheus.md) |
| Images, from an ImageNet class | `cesium serve ./dit-xl-2-256`, a directory `cesium convert-dit` wrote | [DiT](../cookbook/dit.md) |
| Video with sound | `cesium serve MiniMaxAI/MiniMax-H3` | [MiniMax-H3](../cookbook/h3.md) |

To fit a model to a particular machine (which GPUs, how much of each, how
many calls at once), see [Fitting your machine](../serving/deploy.md).
