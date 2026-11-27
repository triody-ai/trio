# Orpheus

Orpheus 3B is a Llama that writes audio tokens, and SNAC is the codec that
turns them into sound. cesium runs them as one graph: the language model,
a filter that keeps the audio tokens, and SNAC as a window over them. The
speech is streamed as it is made, and every sample has a deadline from the
moment playback starts.

## What you need

- **A GPU.** On an A40 the first chunk of audio comes after 0.33 s. Other
  cards were not measured.
- **The `tts` extra**, for SNAC:

    ```bash
    pip install 'cesium-engine[tts]'
    ```

## Serve it

```bash
cesium serve unsloth/orpheus-3b-0.1-ft
```

An Orpheus checkpoint looks like any Llama, so cesium knows it by the
`orpheus` in its name. A fine-tune under another name needs to be told:

```bash
cesium serve ./my-voice --pipeline orpheus
```

## Use it

**In the browser.** In the [playground](../get_started/playground.md), type
what to say, and hear it as it is made.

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

Or with OpenAI's client:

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

The same server answers `/v1/chat/completions` and `/v1/completions` with
the language model's text, which for Orpheus is audio tokens: of use for
debugging, not for chat.

## Request parameters

For `/v1/audio/speech`:

| Field | Default | |
|---|---|---|
| `input` | | The text to say. |
| `voice` | `tara` | A name the checkpoint was trained with. It is put before the text as written; nothing checks it. |
| `response_format` | `wav` | `wav` or `pcm`: 24 kHz, mono, 16-bit. A streamed WAV's header says its length is unknown. |
| `temperature` | 0.6 | |
| `top_p` | 0.8 | |
| `repetition_penalty` | 1.3 | |

An answer is at most 1200 tokens of the language model.

## How many sessions

No capacity was recorded for Orpheus. The `speech` workload asks for audio
within a second of the request and never dry after that; measure your
card with it:

```bash
cesium bench orpheus --url http://localhost:8000   # against a server already running
cesium bench orpheus                               # or one of its own: stop yours first
```

## Limits

- The voice is a name in the prompt. A name the checkpoint does not know
  is not refused; the model says what it will.
- `/v1/models` lists no voices for Orpheus.
- No voice cloning, no speed control.
