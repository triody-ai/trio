# Nemotron 3 Nano Omni

[NVIDIA's 30B A3B FP8 checkpoint](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8)
takes text, RGB images and audio clips. Answers are text. The server accepts
chat completions, including streaming responses, and plain text completions.

## Serve it

Install from this checkout on a single GPU with room for the weights, the
arena and intermediate activations. The configuration below ran on one
H200 with PyTorch 2.15.0, CUDA 13.2 and Transformers 5.3.0. The test
checkpoint revision was `0acd4b1c237eab45d3977b1b46631919e9a75774`.

```bash
pip install '.[nemotron]'
trio serve nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8 \
  --device cuda --gpu-memory-utilization 0.57 --max-num-batched-tokens 512
```

A local snapshot works too. Keep the standalone `chat_template.jinja` next
to the tokenizer. The inline template in this checkpoint cannot render a
list of media parts. The decoder defaults to short answers. Include the
checkpoint's `/think` directive in a user message to request reasoning mode.

## Ask about an image and a recording

Use an inline image data URL and base64 WAV. Either part can be omitted.
The server resamples audio to 16 kHz and accepts up to 30 seconds per clip.

```python
from base64 import b64encode
from pathlib import Path

import httpx


def encoded(path):
    return b64encode(Path(path).read_bytes()).decode("ascii")


parts = [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded("board.png")}},
    {"type": "input_audio", "input_audio": {"format": "wav", "data": encoded("question.wav")}},
    {"type": "text", "text": "Answer the spoken question using the board."},
]
reply = httpx.post(
    "http://localhost:8000/v1/chat/completions",
    json={"messages": [{"role": "user", "content": parts}], "temperature": 0, "max_tokens": 64},
    timeout=120,
)
reply.raise_for_status()
print(reply.json()["choices"][0]["message"]["content"])
```

## How it runs

`trio explain nemotron` shows the encoder feeding a single autoregressive
decoder. Each media vector occupies one page at a placeholder in the prompt.
RADIO-H uses a single grid of up to 256 merged patches, with aspect ratios
between 1:4 and 4:1. Parakeet groups equal-length clips. The decoder uses
paged attention, one resident state page per Mamba-2 layer per session, and
a shared expert alongside the selected routed experts. The FP8 path uses
tensor-wise scales from the checkpoint.

This first implementation prioritizes correctness. It dispatches experts
individually, keeps recurrent state in FP32 and processes audio clips as a
whole. Video, speech output and continuous microphone calls are unsupported.
