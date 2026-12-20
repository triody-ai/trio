# Qwen3-Omni thinker

Use the Instruct checkpoint to answer a spoken request about a screen.
The engine loads the audio encoder, visual encoder and sparse language
model. It skips the talker, its text projection and code predictor, and
the waveform decoder. The default [spoken pipeline](qwen3-omni.md)
for this checkpoint stays available.

## Serve

Install the omni extra with a recent Transformers release. The tests
use Transformers 5.24.1. Use a GPU with room for the BF16 weights, KV
cache and graph workspace.

```bash
pip install 'trio-engine[omni]' 'transformers==5.24.1'
trio serve Qwen/Qwen3-Omni-30B-A3B-Instruct --pipeline qwen3-thinker --device cuda:0
```

`GET /v1/models` lists text, audio and image inputs and an empty voice
list. Sending `"modalities": ["audio"]` returns HTTP 400. The pipeline
does not serve video files or an open microphone session. Each chat
request supplies its own observation.

## Ask about a screen

Save a screenshot as `screen.png` and a spoken request as PCM WAV in
`request.wav`. This example prints a proposed action. The client decides
whether the action is valid for the current window before executing it.

```python
import base64
from pathlib import Path

from openai import OpenAI


def data(filename):
    return base64.b64encode(Path(filename).read_bytes()).decode()


client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
parts = [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data("screen.png")}},
    {"type": "input_audio", "input_audio": {"data": data("request.wav"), "format": "wav"}},
]
stream = client.chat.completions.create(
    model="Qwen/Qwen3-Omni-30B-A3B-Instruct",
    messages=[
        {
            "role": "system",
            "content": (
                "Output exactly CLICK X Y using two integers separated by spaces, no commas. "
                "Example: CLICK 100 450. Use 0-1000 coordinates relative to the screenshot. "
                "For unclear targets output WAIT."
            ),
        },
        {"role": "user", "content": parts},
    ],
    max_tokens=16,
    temperature=0,
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
```

For a latency test, start with 16 kHz mono audio and a 640 × 384
image (240 merged patches). Check the target remains legible. A
1280 × 800 image takes 1000 patches. Each second of audio adds 13
positions. Count the instructions, history and media delimiters too.
On CUDA the decoder replays prefill graphs for up to eight rows and
1024 positions total. Larger batches use eager prefill. Warm the
server with a representative request before timing. Measure from
request submission to the first nonempty delta and to the complete
action separately.
