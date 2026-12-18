# Qwen2.5-Omni

Qwen2.5-Omni hears, sees and speaks. An encoder reads audio clips and
pictures, the thinker writes the answer, the talker turns it into speech
codes and token2wav into sound. trio runs all four as one graph under
one scheduler, with the deadline of every sample set by when a listener
will play it.

Text, speech and pictures in; text and speech out.

## What you need

- **A GPU.** Qwen2.5-Omni-3B was run on an A10G (a picture described
  aloud, first audio after 2.7 s) and on an L4. Neither holds a spoken
  answer on the ruler's clock, which wants audio from 2 s after the
  question: on the L4 the first audio came at 3.1 s
  ([bench/results/ruler](https://github.com/justkyriecai/trio/tree/main/bench/results/ruler)).
  Text is on time on both. Larger cards were not measured with this
  model.
- **The `omni` extra.** token2wav, the encoder and the feature extractor
  that reads a clip are built from `transformers`' classes:

    ```bash
    pip install 'trio-engine[omni]'
    ```

## Serve it

```bash
trio serve Qwen/Qwen2.5-Omni-3B
```

It takes one GPU.

## Live input with text output

For a single-device service that takes native audio and images and only
returns text, rebuild the extension from this checkout and start with

```bash
TRIO_QWEN_THINKER_ONLY=1 trio serve Qwen/Qwen2.5-Omni-7B --pipeline qwen-omni --device cuda
```

This loads the thinker and both encoders and skips the speech decoder.
Connect to `/v1/duplex` over WebSocket. A minimal start message is

```json
{"type":"start","retain":true,"pause_on_eos":true,"stream_audio":true,"max_tokens":512,"messages":[{"role":"user","content":[{"type":"audio"}]}]}
```

After `audio.open`, send binary mono PCM16LE at 16 kHz. Each
`{"type":"audio.flush"}` encodes at least 640 ms of fresh audio without
starting generation. Up to twelve `audio.image` events can add a frame
during that upload, each with an `image_url` object holding a data URL
and an optional `max_patches` of 64. Send `{"type":"audio.commit"}` to
start generation and read `delta` events until `paused`.

An `append` uses raw content parts, with the first `input_id` set to 1.
After an end-of-turn pause, the sampled end token is already in the KV
cache. Give the next turn its template delimiters explicitly.

```json
{"type":"append","input_id":1,"stream_audio":true,"content":[{"type":"text","text":"\n<|im_start|>user\n"},{"type":"audio"},{"type":"text","text":"<|im_end|>\n<|im_start|>assistant\n"}]}
```

Each flushed audio segment goes through the native encoder independently.
The thinker keeps the resulting embeddings in context along with all
earlier frames and sampled tokens. Its image positions use each retained
frame's own merged grid. The context and output budgets span the entire
session. Send `{"type":"finish","input_id":1}` after the second pause.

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

Those of [`/v1/chat/completions`](../serving/api.md#v1chatcompletions), all of them:
this is the model the [parts](../serving/api.md#parts-qwen25-omni) are for, a clip or
a picture beside the text. The sampling fields are the thinker's.

For a spoken answer with no system message, the server puts in the system
prompt the model was trained to speak under.

## How many sessions

On one L4, with the `spoken-chat` workload (audio from 2 s, never dry):
none. One spoken answer's first audio is at 3.1 s; once it starts, the
audio comes at a real-time factor of 0.67, and the text is on time (49 ms
to the first word, 35 ms a token). On an A10G, before token2wav batched
across requests, one answer's first audio was at 4.5 s
([bench/results/trio-voices](https://github.com/justkyriecai/trio/tree/main/bench/results/trio-voices)).

So measure the card you have:

```bash
trio bench qwen-omni --url http://localhost:8000   # against a server already running
trio bench qwen-omni                               # or one of its own: stop yours first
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
