# Orpheus

Orpheus 3B is a Llama that writes audio tokens, and SNAC is the codec that
turns those tokens into sound. cesium runs them as one pipeline: the
language model, a filter that keeps only the audio tokens, and SNAC as a
window over them.

A session is one spoken answer to a text. The speech streams while it is
made, and every sample has a deadline counted from the moment playback
starts.

| | |
|---|---|
| Pipeline | `orpheus` |
| Checkpoint | `unsloth/orpheus-3b-0.1-ft` |
| Endpoints | `/v1/audio/speech`, `/v1/chat/completions` |
| Extra | `tts` (snac) |
| Measured on | one A40 |

## What you need

- **A GPU.** On an A40 the first chunk of audio arrives after 0.33 s.
  Other cards were not measured.
- **The `tts` extra**, for SNAC:

    ```bash
    pip install 'cesium-engine[tts]'
    ```

## Serve it

```bash
cesium serve unsloth/orpheus-3b-0.1-ft
```

An Orpheus checkpoint looks like any Llama, so cesium recognizes it by the
word `orpheus` in its name. A fine-tune under another name needs
`--pipeline`:

```bash
cesium serve ./my-voice --pipeline orpheus
```

## Use it

**In the browser.** In the [playground](../get_started/playground.md),
type the text to say, and hear it while it is made.

**With curl.**

```bash
curl http://localhost:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "Hello there.", "voice": "tara"}' -o hello.wav
```

**From Python.** `examples/speech.py` writes the speech to a WAV as it
arrives:

```bash
python examples/speech.py "Hello there." --voice tara --out hello.wav --url http://localhost:8000
```

With OpenAI's client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
with client.audio.speech.with_streaming_response.create(
    model="unsloth/orpheus-3b-0.1-ft",
    voice="tara",
    input="Hello there.",
    response_format="wav",
) as speech:
    speech.stream_to_file("hello.wav")
```

The same server also answers `/v1/chat/completions` and `/v1/completions`
with the language model's raw text. For Orpheus that text is audio tokens,
which is useful for debugging, not for chat.

## Request parameters

The fields are those of [`/v1/audio/speech`](../serving/api.md#v1audiospeech):
`input`, `voice`, `response_format`, and the sampling fields `temperature`,
`top_p` and `repetition_penalty`. Orpheus is the only model served on that
endpoint, so the defaults listed there are Orpheus's. One detail that page
does not cover: an answer is at most 1200 tokens of the language model.

## How many sessions

No capacity has been recorded for Orpheus. The `speech` workload asks for
audio within a second of the request, with no gap after that. Measure your
card with it:

```bash
cesium bench orpheus --url http://localhost:8000   # against a server already running
cesium bench orpheus                               # or a server of its own: stop yours first
```

## Limits

- The voice is a name written into the prompt (`tara` by default). A name
  the checkpoint does not know is not refused; the model says whatever it
  says.
- `/v1/models` lists no voices for Orpheus.
- No voice cloning, no speed control.
