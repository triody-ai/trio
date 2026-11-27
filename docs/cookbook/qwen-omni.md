# Qwen2.5-Omni

Qwen2.5-Omni hears, sees and speaks. An encoder reads audio clips and
pictures, the thinker writes the answer, the talker turns it into speech
codes and token2wav into sound. cesium runs all four as one graph under
one scheduler, with the deadline of every sample set by when a listener
will play it.

Text, speech and pictures in; text and speech out.

## What you need

- **A GPU.** Qwen2.5-Omni-3B was run on an A10G (a picture described
  aloud, first audio after 2.7 s) and on an L4. Neither holds a spoken
  answer on the ruler's clock, which wants audio from 2 s after the
  question: on the L4 the first audio came at 3.1 s
  ([bench/results/ruler](https://github.com/justkyriecai/cesium/tree/main/bench/results/ruler)).
  Text is on time on both. Larger cards were not measured with this
  model.
- **`transformers`, beside `cesium-engine`.** token2wav, the encoder and
  the feature extractor that reads a clip are built from its classes, and
  no extra brings it yet:

    ```bash
    pip install cesium-engine transformers
    ```

## Serve it

```bash
cesium serve Qwen/Qwen2.5-Omni-3B
```

It takes one GPU.

## Use it

**In the browser.** In the [playground](../get_started/playground.md), pick a
voice or "Text only", attach a WAV or a picture if you like, and ask.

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

A clip in, with OpenAI's client:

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

| Field | Default | |
|---|---|---|
| `messages` | | OpenAI's chat messages. A message's `content` may be a list of parts. |
| part `input_audio` | | `{"data": <base64 WAV>, "format": "wav"}`. No longer than the encoder takes. |
| part `image_url` | | `{"url": "data:image/...;base64,..."}`. A data URL; the server fetches nothing. |
| `modalities` | text | `["text", "audio"]` for a spoken answer. |
| `audio.voice` | the checkpoint's first | `GET /v1/models` lists them. |
| `audio.format` | `wav` | `wav` or `pcm16`: 24 kHz, mono, 16-bit. |
| `stream` | `false` | Server-sent events: text and audio as they are made. |

`max_tokens`, `temperature`, `top_p`, `top_k`, `stop` and `ignore_eos` are
as for the [text models](llm.md#request-parameters), and are the thinker's.
`stop` is for text answers only.

For a spoken answer with no system message, the server puts in the system
prompt the model was trained to speak under.

## How many sessions

On one L4, with the `spoken-chat` workload (audio from 2 s, never dry):
none. One spoken answer's first audio is at 3.1 s; once it starts, the
audio comes at a real-time factor of 0.67, and the text is on time (49 ms
to the first word, 35 ms a token). On an A10G, before token2wav batched
across requests, one answer's first audio was at 4.5 s
([bench/results/cesium-voices](https://github.com/justkyriecai/cesium/tree/main/bench/results/cesium-voices)).

So measure the card you have:

```bash
cesium bench qwen-omni --url http://localhost:8000   # against a server already running
cesium bench qwen-omni                               # or one of its own: stop yours first
```

## Limits

- No video input: a video part is refused with a 400.
- Pictures and clips come inside the request, as a data URL or base64.
  The server does not fetch URLs.
- Clips are WAV. One longer than the encoder takes, or too short to hear,
  is refused.
- Stop strings cannot cut speech.
- A `max_tokens` the thinker's context has no room for after the prompt
  is refused, and the prompt must leave the talker room in its own.
- The encoder batches nothing: one tower pass a clip or picture.
