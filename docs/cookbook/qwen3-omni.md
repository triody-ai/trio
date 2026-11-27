# Qwen3-Omni

Qwen3-Omni-30B-A3B has three parts: the thinker (a mixture of experts)
writes the answer, the talker turns it into speech codes while it is being
written, and code2wav turns the codes into sound. cesium runs the three as
one pipeline under one scheduler. Every audio sample of the answer has a
deadline, the moment a listener will play it, and that deadline is passed
back up to the talker and the thinker.

A session is one chat request: text in; text and speech out. Audio,
pictures and video as input are not served for this model yet.

| | |
|---|---|
| Pipeline | `qwen3-omni` |
| Checkpoint | `Qwen/Qwen3-Omni-30B-A3B-Instruct` |
| Endpoint | `/v1/chat/completions` |
| Extra | `omni` (transformers) |
| Measured on | two H100 80 GB; one H200 |

## What you need

- **Two GPUs, or one large one.** The measured setup is two H100 80 GB:
  the thinker on the first, the talker and code2wav on the second
  ([bench/results/qwen3-omni](https://github.com/justkyriecai/cesium/tree/main/bench/results/qwen3-omni)).
  It also runs on one card; the one-card run that was kept used an H200.
  Smaller cards were not measured.
- **The `omni` extra.** code2wav is built from the `transformers` class,
  and the tokenizer is read through it:

    ```bash
    pip install 'cesium-engine[omni]'
    ```

## Serve it

```bash
cesium serve Qwen/Qwen3-Omni-30B-A3B-Instruct
```

On a machine with two or more GPUs, cesium takes the first two: the
thinker on `cuda:0`, the talker and code2wav on `cuda:1`. On a machine
with one GPU, everything runs on it. To choose yourself:

```bash
cesium serve Qwen/Qwen3-Omni-30B-A3B-Instruct --device cuda:0,cuda:1
cesium serve Qwen/Qwen3-Omni-30B-A3B-Instruct --device cuda:0 --gpu-memory-utilization 0.92
```

`--gpu-memory-utilization` takes one value per device, `0.9,0.6` by
default: the thinker's card gives 0.9 of its memory to its arena, the
other card 0.6. [Fitting a machine](../serving/deploy.md) covers the rest.

## Use it

**In the browser.** In the [playground](../get_started/playground.md),
pick a voice (or "Text only") and ask. The text arrives as it is written
and the speech as it is made.

**With curl.** A text answer uses the same chat request as the
[text models](llm.md#use-it). Ask for a spoken answer with `modalities`:

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "In two sentences, what is a page table?"}],
       "modalities": ["text", "audio"], "audio": {"voice": "Ethan", "format": "wav"}}'
```

In the answer, `message.audio.data` is the WAV in base64 and
`message.audio.transcript` is its text.

**From Python.** `examples/chat.py` streams a text answer;
`examples/spoken_chat.py` streams a spoken one and writes the WAV:

```bash
python examples/spoken_chat.py --url http://localhost:8000
```

With OpenAI's client, streamed. Each chunk carries a piece of the
transcript or a piece of the audio:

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

The fields are those of
[`/v1/chat/completions`](../serving/api.md#v1chatcompletions), with these
differences:

| Field | Default | |
|---|---|---|
| `messages` | | Text only: a clip, a picture or a video part is refused. |
| `audio.voice` | `Ethan` | The server lists `Ethan` first, whatever the checkpoint's order. Case does not matter. |

The sampling fields apply to the thinker. The talker keeps its own
sampling settings.

## How many sessions

**Two H100 80 GB, against vLLM-Omni 0.32.0 in its official two-GPU
setup.** Two real prompts (a two-sentence answer and a short story), each
sent N times at once, so 2N spoken answers are in flight. "Silence" is the
total gap a listener hears after playback starts. Single runs
([bench/results/qwen3-omni](https://github.com/justkyriecai/cesium/tree/main/bench/results/qwen3-omni)):

| N | First audio, cesium / vLLM-Omni | Real-time factor, cesium / vLLM-Omni | Silence, cesium / vLLM-Omni |
|---|---|---|---|
| 1 | 0.10 / 0.16 s | 0.12 / 0.11 | 0.00 / 0.04 s |
| 4 | 0.13 / 1.00 s | 0.15 / 0.16 | 0.00 / 0.03 s |
| 8 | 0.14 / 1.19 s | 0.18 / 0.20 | 0.00 / 0.18 s |
| 16 | 0.36 / 1.49 s | 0.27 / 0.30 | 0.03 / 0.54 s |

**The `spoken-chat` workload** (audio from 2 s after the question, then no
gap), same two cards: cesium kept 64 sessions on time in three runs of
three. Three runs at 96 sessions kept 96, 48 and 62
([bench/results/ruler](https://github.com/justkyriecai/cesium/tree/main/bench/results/ruler)).
Each is a single run; differences under about 10% are noise.

To measure your own machine:

```bash
cesium bench qwen3-omni --url http://localhost:8000   # against a server already running
cesium bench qwen3-omni                               # or a server of its own: stop yours first
```

## Limits

- No audio, picture or video input for this model. A request with an
  `input_audio`, `image_url` or video part is refused with a 400.
- Stop strings cannot cut speech: a request with both `stop` and audio is
  refused.
- A `max_tokens` that does not fit in the thinker's context after the
  prompt is refused. The user turns must also leave room in the talker's
  context; a request that does not is refused before anything runs.
- On long answers at eight streams and more, vLLM-Omni makes more audio
  per wall-clock second: 60.3 s against cesium's 53.8 s at sixteen
  streams of 900 tokens.
- code2wav stays on the talker's card. Placed beside the thinker it
  stalled once, and the cause is not yet understood.
