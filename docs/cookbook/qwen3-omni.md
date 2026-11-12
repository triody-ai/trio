# Qwen3-Omni

Qwen3-Omni-30B-A3B is a thinker, a talker and a vocoder: the thinker (a
mixture of experts) writes the answer, the talker turns it into speech
codes as it is written, and code2wav turns the codes into sound. cesium
runs the three as one graph under one scheduler. Every sample of the
answer has a deadline, the moment a listener will play it, and the
deadline is inherited up the graph.

Text in; text and speech out. Audio, pictures and video in are not served
for this model yet.

## What you need

- **Two GPUs, or one large one.** The measured deploy is two H100 80 GB:
  the thinker on the first, the talker and code2wav on the second
  ([bench/results/qwen3-omni](https://github.com/justkyriecai/cesium/tree/main/bench/results/qwen3-omni)).
  It also runs on one card; the one-card run that is kept was on an H200.
  Smaller cards were not measured.
- Nothing beyond `pip install cesium-engine`.

## Serve it

```bash
cesium serve Qwen/Qwen3-Omni-30B-A3B-Instruct
```

On a machine with two GPUs or more, cesium takes the first two: the
thinker on `cuda:0`, the talker and code2wav on `cuda:1`. On a machine
with one, everything is on it. To say it yourself:

```bash
cesium serve Qwen/Qwen3-Omni-30B-A3B-Instruct --device cuda:0,cuda:1
cesium serve Qwen/Qwen3-Omni-30B-A3B-Instruct --device cuda:0 --gpu-memory-utilization 0.92
```

`--gpu-memory-utilization` takes a value a device, `0.9,0.6` by default:
the thinker's card gives its arena 0.9 of its memory, the other 0.6.
[Fitting a machine](../serving/deploy.md) has the rest.

## Use it

**In the browser.** Start the [playground](../get_started/playground.md)
(`python playground/app.py`) and open `http://localhost:7860`. Pick a
voice (or "Text only"), and ask. The text comes as it is written and the
speech as it is made.

**With curl.** Text alone is OpenAI's chat API:

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "In two sentences, what is a page table?"}]}'
```

A spoken answer is asked for with `modalities`:

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "In two sentences, what is a page table?"}],
       "modalities": ["text", "audio"], "audio": {"voice": "Ethan", "format": "wav"}}'
```

The answer's `message.audio.data` is the WAV in base64 and
`message.audio.transcript` its text.

**From Python.** `examples/chat.py` streams a text answer;
`examples/spoken_chat.py` streams a spoken one and writes the WAV:

```bash
python examples/spoken_chat.py --url http://localhost:8000
```

With OpenAI's client, streamed. A chunk carries a piece of the transcript
or a piece of the audio:

```python
import base64, wave
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
stream = client.chat.completions.create(
    model="Qwen/Qwen3-Omni-30B-A3B-Instruct",
    messages=[{"role": "user", "content": "In two sentences, what is a page table?"}],
    modalities=["text", "audio"],
    audio={"voice": "Ethan", "format": "pcm16"},
    stream=True,
)
with wave.open("answer.wav", "wb") as wav:
    wav.setparams((1, 2, 24000, 0, "NONE", "NONE"))  # mono PCM16 at 24 kHz
    for chunk in stream:
        audio = chunk.choices[0].delta.audio
        if audio is None:
            continue
        print(audio.transcript or "", end="", flush=True)
        if audio.data:
            wav.writeframes(base64.b64decode(audio.data))
```

## Request parameters

| Field | Default | |
|---|---|---|
| `messages` | | OpenAI's chat messages. Text only. |
| `modalities` | text | `["text", "audio"]` for a spoken answer. |
| `audio.voice` | `Ethan` | One of the checkpoint's voices; `GET /v1/models` lists them. Case does not matter. |
| `audio.format` | `wav` | `wav` or `pcm16`. The audio is 24 kHz, mono, 16-bit. |
| `stream` | `false` | Server-sent events: text and audio as they are made. |
| `max_tokens` | 256, or what the context has room for | Also `max_completion_tokens`. |
| `temperature`, `top_p`, `top_k` | 1.0, 1.0, off | The thinker's sampling. The talker keeps its own. |
| `stop` | none | Stop strings, for text answers only. |
| `ignore_eos` | `false` | |

## How many sessions

Two H100 80 GB, against vLLM-Omni 0.32.0 in its official two-GPU deploy,
two real prompts each sent N times at once (so 2N spoken answers in
flight):

| N | First audio | Real-time factor | Silence a listener hears |
|---|---|---|---|
| 1 | 0.10 s | 0.12 | 0.00 s |
| 4 | 0.13 s | 0.15 | 0.00 s |
| 8 | 0.14 s | 0.18 | 0.00 s |
| 16 | 0.36 s | 0.27 | 0.03 s |

With the ruler's `spoken-chat` workload (audio from 2 s after the
question, and never dry), cesium held 64 sessions on time in three runs of
three; three runs at 96 sessions kept 96, 48 and 62
([bench/results/ruler](https://github.com/justkyriecai/cesium/tree/main/bench/results/ruler)).
These are single runs; differences under about 10% are noise.

To measure your own machine:

```bash
cesium bench qwen3-omni
cesium bench qwen3-omni --url http://localhost:8000   # against a server already running
```

## Limits

- No audio, picture or video input for this model. A request with an
  `input_audio`, `image_url` or video part is refused with a 400.
- Stop strings cannot cut speech: a request with both `stop` and audio is
  refused.
- A `max_tokens` the thinker's context has no room for after the prompt
  is refused, and the user turns must leave the talker room in its own;
  a request that does not is refused before anything runs.
- On long answers at eight streams and more, vLLM-Omni makes more audio a
  wall second (60.3 s against 53.8 at sixteen streams of 900 tokens).
- code2wav stays on the talker's card. Placed beside the thinker it
  stalled once, and that is not understood yet.
