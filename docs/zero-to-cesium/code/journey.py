"""A spoken answer through the whole of cesium: the HTTP request, the door, the scheduler, the events, the SSE.
Runs on a CPU.

    python docs/zero-to-cesium/code/journey.py     # from the root of the cesium repository

The model is the tiny random Qwen3-Omni of cesium's tests (tests/support/qwen3_omni.py): built as the real
one is, with random weights, so what it says is noise, but the path it takes is the real one's. It needs the
repository's source (tests/ is not in the wheel) and transformers.
"""

import base64
import json
import sys
import tempfile
import time
from pathlib import Path

import torch
from starlette.testclient import TestClient

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tests" / "serving"))

from test_server_qwen3_omni import make_tokenizer  # noqa: E402  (the tests' tokenizer: its words are t0, t1, ...)

from cesium.api import create_app  # noqa: E402
from cesium.server import Server  # noqa: E402
from support.qwen3_omni import make  # noqa: E402

path = Path(tempfile.mkdtemp())
make(path)
make_tokenizer(path)
server = Server(str(path), device="cpu", memory=64 << 20, dtype=torch.float32, pipeline="qwen3-omni")
server.served.talker.sampling.update(temperature=0.0, max_new=8)
print(server.engine.explain(server.served.omni_pipeline), end="\n\n")

t0 = 0.0
seen: list[str] = []


def heard(name: str, sessions: list[int], seconds: float) -> None:
    """Called by the engine as each batch lands: which stepper, which sessions, how long it took."""
    if t0:
        seen.append(
            f"{1e3 * (time.monotonic() - t0):7.1f} ms  batch  {name:9} sessions={sessions} {1e3 * seconds:.1f} ms"
        )


server.engine.on_batch.append(heard)
server.start()
server.warm(words=20)

ask = {
    "messages": [{"role": "user", "content": "t17 t42 t9"}],
    "max_tokens": 5,
    "temperature": 0,
    "stream": True,
    "modalities": ["text", "audio"],
    "audio": {"voice": "Ethan", "format": "pcm16"},
}
with TestClient(create_app(server)) as client:
    t0 = time.monotonic()
    with client.stream("POST", "/v1/chat/completions", json=ask) as r:
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            delta = json.loads(line[6:])["choices"][0]["delta"]
            audio = delta.get("audio", {})
            if "data" in audio:
                what = f"audio {len(base64.b64decode(audio['data'])) // 2} samples"
            elif "transcript" in audio:
                what = f"text {audio['transcript']!r}"
            else:
                what = f"{delta}"
            seen.append(f"{1e3 * (time.monotonic() - t0):7.1f} ms  sse    {what}")
server.close()
print("\n".join(seen))
