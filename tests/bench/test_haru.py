import asyncio
import base64
import json

import numpy as np
import pytest

from trio_engine.bench.caller import WIRES


def test_haru_same_prompt_and_discarded_packet_on_both_servers():
    sent = []

    class Socket:
        async def send(self, raw, text):
            assert text
            sent.append(json.loads(raw))

        async def recv(self):
            return {"type": "response.output_audio.delta", "delta": base64.b64encode(bytes(6400)).decode()}

    for name in ("trio-haru", "vllm-omni-haru"):
        w = WIRES[name]
        sent.append(json.loads(w.hello("", "card")[0]))
        asyncio.run(w.prime(Socket(), lambda x: x))
        sent.append(json.loads(w.packets(np.full(3200, 16384, dtype="<i2"), 1)[0]))
    assert sent[:3] == sent[3:]
    assert sent[0]["session"]["instructions"] == "card"
    assert base64.b64decode(sent[1]["audio"]) == bytes(12800)
    assert np.all(np.frombuffer(base64.b64decode(sent[2]["audio"]), "<f4") == 0.5)
    with pytest.raises(ValueError, match="failed"):
        asyncio.run(w.prime(Socket(), lambda _: {"type": "error", "error": {"message": "failed"}}))
