# Qwen2.5-Omni

Qwen2.5-Omni hears, sees and speaks. It has four parts: an encoder reads
audio clips and pictures, the thinker writes the answer, the talker turns
the answer into speech codes, and token2wav turns the codes into sound.
cesium runs all four as one pipeline under one scheduler. Every audio
sample has a deadline, set by when a listener will play it.

A session is one chat request: text, speech and pictures in; text and
speech out.

| | |
|---|---|
| Pipeline | `qwen-omni` |
| Checkpoint | `Qwen/Qwen2.5-Omni-3B` |
| Endpoint | `/v1/chat/completions` |
| Extra | `omni` (transformers) |
| Measured on | one A10G, one L4 |

## What you need

- **A GPU.** Qwen2.5-Omni-3B was run on an A10G (describing a picture
  aloud, first audio after 2.7 s) and on an L4. Neither card delivers a
  spoken answer on the `spoken-chat` clock, which wants audio from 2 s
  after the question: on the L4 the first audio came at 3.1 s
  ([bench/results/ruler](https://github.com/justkyriecai/cesium/tree/main/bench/results/ruler)).
  Text is on time on both. Larger cards were not measured with this
  model.
- **The `omni` extra.** token2wav, the encoder and the feature extractor
  that reads a clip are built from `transformers` classes:

    ```bash
    pip install 'cesium-engine[omni]'
    ```

## Serve it

```bash
cesium serve Qwen/Qwen2.5-Omni-3B
```

It uses one GPU.

## Use it

**In the browser.** In the [playground](../get_started/playground.md),
pick a voice or "Text only", attach a WAV or a picture if you like, and
ask.

**With curl.** A spoken answer:

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "In two sentences, what is a page table?"}],
       "modalities": ["text", "audio"], "audio": {"format": "wav"}}'
```

A picture and a question about it, with the picture as a data URL:

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": [
         {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$(base64 < drawing.png | tr -d '\n')"'"}},
         {"type": "text", "text": "What is in this picture?"}]}]}'
```

**From Python.** `examples/spoken_chat.py` streams a spoken answer and
writes the WAV; `examples/chat.py` streams text:

```bash
python examples/spoken_chat.py --url http://localhost:8000
```

An audio clip in, with OpenAI's client:

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
clip = base64.b64encode(open("question.wav", "rb").read()).decode()
answer = client.chat.completions.create(
    model="Qwen/Qwen2.5-Omni-3B",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "input_audio", "input_audio": {"data": clip, "format": "wav"}},
                {"type": "text", "text": "Answer what the speaker asks."},
            ],
        }
    ],
)
print(answer.choices[0].message.content)
```

## Request parameters

All the fields of
[`/v1/chat/completions`](../serving/api.md#v1chatcompletions) apply. This
is the model that the [content parts](../serving/api.md#parts-qwen25-omni)
are for: a clip or a picture beside the text. The sampling fields apply to
the thinker.

For a spoken answer with no system message, the server adds the system
prompt the model was trained to speak under.

## How many sessions

**None on one L4**, with the `spoken-chat` workload (audio from 2 s after
the question, then no gap). Single run:

| Reading | Value |
|---|---|
| First audio of one spoken answer | 3.1 s (1.1 s late) |
| Real-time factor once audio starts | 0.67 |
| Text: first word / time per token | 49 ms / 35 ms |

On an A10G, before token2wav batched across requests, one answer's first
audio came at 4.5 s
([bench/results/cesium-voices](https://github.com/justkyriecai/cesium/tree/main/bench/results/cesium-voices)).

Measure the card you have:

```bash
cesium bench qwen-omni --url http://localhost:8000   # against a server already running
cesium bench qwen-omni                               # or a server of its own: stop yours first
```

## Limits

- No video input: a video part is refused with a 400.
- Pictures and clips come inside the request, as a data URL or base64.
  The server does not fetch URLs.
- Clips are WAV. A clip longer than the encoder takes, or too short to
  hear, is refused.
- Stop strings cannot cut speech.
- A `max_tokens` that does not fit in the thinker's context after the
  prompt is refused, and the prompt must also leave room in the talker's
  context.
- The encoder does not batch: it runs once per clip or picture.
