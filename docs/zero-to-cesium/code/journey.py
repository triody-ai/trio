"""一个会说话的回答走完整个 cesium：HTTP 请求、门、调度器、worker、事件、SSE。在 CPU 上跑。

    python docs/zero-to-cesium/code/journey.py     # 在 cesium 仓库的根目录下

模型是 cesium 测试里的那个随机初始化的小 Qwen3-Omni（tests/support/qwen3_omni.py）：结构和真的一样，
权重是随机的，所以说出来的是噪声，但走的路和真的一模一样。需要仓库的源码（tests/ 不在 wheel 里）和 transformers。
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

from test_server_qwen3_omni import make_tokenizer  # noqa: E402  (测试里的分词器：词表就是 t0、t1……)

from cesium.api import create_app  # noqa: E402
from cesium.server import Server  # noqa: E402
from support.qwen3_omni import make  # noqa: E402

path = Path(tempfile.mkdtemp())
make(path)
make_tokenizer(path)
server = Server(str(path), device="cpu", memory=64 << 20, dtype=torch.float32, pipeline="qwen3-omni")
server.talker.sampling.update(temperature=0.0, max_new=8)
print(server.engine.explain(server.omni_pipeline), end="\n\n")

t0 = 0.0
seen: list[str] = []


def heard(name: str, sessions: list[int], seconds: float) -> None:
    """引擎每跑完一个 batch 调一次：哪个 stepper，哪几个会话，花了多久。"""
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
