# Qwen3.8 with screenshots

Serve a Qwen3.8 or Qwen3.5 hybrid decoder with its vision encoder. A
plain `trio serve` loads just the text model from the same checkpoint.
The vision tower needs Transformers with Qwen3.5 support.

```bash
pip install trio-engine 'transformers==5.24.1'
trio serve Qwen/Qwen3.8-27B --pipeline qwen-vl
```

## Ask about the screen

```python
import base64
from pathlib import Path

import httpx

image = base64.b64encode(Path("screen.png").read_bytes()).decode()
reply = httpx.post(
    "http://localhost:8000/v1/chat/completions",
    timeout=30,
    json={
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
                    {"type": "text", "text": "Where is Search? Reply CLICK x y on a 0–1000 grid or WAIT."},
                ],
            }
        ],
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0,
        "max_tokens": 16,
    },
)
print(reply.raise_for_status().json()["choices"][0]["message"]["content"])
```

Send a data URL. The server accepts text and images and returns text.
It never executes the proposed command. For short commands, disable
thinking in the chat template and send a crop or resize before upload.
At 640 × 384 a screenshot occupies 240 merged patches. At 1280 × 800
it occupies 1000. A smaller picture saves prefill work but may hide a
small control. Convert crop-relative positions back to the screen before
using them.

Use `stream: true` for incremental text. For a working voice client see
[streaming Apple Speech](https://github.com/triody-ai/trio/tree/main/integrations/streaming_asr).
The recognizer keeps raw audio on the Mac. The server sees a transcript
and a screenshot. Revised text invalidates a speculative request.
