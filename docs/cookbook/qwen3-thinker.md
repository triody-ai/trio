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

## Reuse a stationary screen

On a worker dedicated to one session, set `TRIO_QWEN3_SCREEN_CACHE=1`
before serving. This is off by default. The encoder skips the vision
tower when the resized RGB pixels and dimensions match the preceding
image exactly. Speech is processed on every request. Moving a cursor
can cause a miss, in which case hashing and copying cost extra time.

The cache keeps one digest and one set of visual features, including
DeepStack residuals, until another image replaces them or the worker
exits. It stores no raw pixels. It reserves up to 1024 visual pages
from the engine arena. Larger images evict the entry and bypass reuse.
Hits also need a temporary copy of the features. Keep this disabled on
shared workers. Restart the worker at a session boundary.

From a development checkout with the native extension built, run
`PYTHONPATH=python:tests python bench/qwen3_screen.py`. This CPU check
uses a tiny random model, a 2400-token system prompt, a 1024 × 672
image, fresh 1.5-second audio clips and 512-token prefill chunks.
It compares generated tokens with reuse off and on, and reports median
request times and vision calls for 20 warm requests per case. Measure
the deployed model separately to estimate the GPU speedup.
