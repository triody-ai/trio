# Quickstart

This page serves a small text model, sends it requests, and measures it.
It takes about five minutes and works on a machine with or without a GPU.

## 1. Serve a model

```bash
cesium serve Qwen/Qwen2.5-0.5B-Instruct
```

The argument is a Hugging Face repository or a local directory. No other
configuration is needed: cesium reads from the checkpoint what kind of
model it is, picks the pipeline that serves it, and runs it on the
machine's GPUs, or on its CPU if it has none. A model this small also
answers on a CPU.

The server downloads the weights, loads them, warms up, and prints:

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

**From a browser.** The server has no web page of its own. The
[playground](playground.md) is a separate program that runs beside it; it
is in the repository, not in the wheel. In a clone of the repository, in
another terminal:

```bash
python playground/app.py --api-base http://localhost:8000
```

Open <http://localhost:7860>. The page adapts to the model the server
runs ([what the page shows](playground.md#what-the-page-is)).

**With curl.** Paste the command on the `try` line.

**With OpenAI's client.** The server implements OpenAI's API, so an
existing OpenAI client works (`pip install openai`). Point it at the
server:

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

`cesium bench` measures how many sessions the machine keeps on time:

```bash
cesium bench llm Qwen/Qwen2.5-0.5B-Instruct --url http://localhost:8000
```

It sends the server more and more sessions at once and reports the
largest number it kept on time, with TTFT, TPOT and RTF from the same
records. Without `--url` it starts its own server, the same way
`cesium serve` does, and also reports where the time before the first
position went and what a batch of each stepper costs. On a GPU, stop the
server you already have first, or the second one will find the card's
memory taken. [Fitting your machine](../serving/deploy.md) lists the
flags.

## 4. Serve other models

The same command serves every other model. Each has a cookbook page with
what it needs and what was measured on it. Most need an extra library
installed beside `cesium-engine`
([Installation](installation.md#pip) lists them), and the page says
which:

| You want | Serve | Page |
|---|---|---|
| A voice that listens while it talks | `cesium serve nvidia/personaplex-7b-v1` | [PersonaPlex](../cookbook/personaplex.md) |
| One that also sees, through a camera | `cesium serve openbmb/MiniCPM-o-4_5` | [MiniCPM-o](../cookbook/minicpm-o.md) |
| A model that answers aloud | `cesium serve Qwen/Qwen3-Omni-30B-A3B-Instruct` | [Qwen3-Omni](../cookbook/qwen3-omni.md) |
| One that also takes audio clips and pictures | `cesium serve Qwen/Qwen2.5-Omni-3B` | [Qwen2.5-Omni](../cookbook/qwen-omni.md) |
| Text | `cesium serve <any supported LLM>` | [Text models](../cookbook/llm.md) |
| Text to speech | `cesium serve unsloth/orpheus-3b-0.1-ft` | [Orpheus](../cookbook/orpheus.md) |
| Images, from an ImageNet class | `cesium serve ./dit-xl-2-256`, a directory written by `cesium convert-dit` | [DiT](../cookbook/dit.md) |
| Video with sound | `cesium serve MiniMaxAI/MiniMax-H3` | [MiniMax-H3](../cookbook/h3.md) |

To fit a model to a particular machine (which GPUs, how much memory on
each, how many calls at once), see
[Fitting your machine](../serving/deploy.md).
