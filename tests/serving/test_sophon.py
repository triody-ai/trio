"""The Sophon weight pack is selected and its OpenAI Realtime gateway is started unchanged."""

import asyncio
import base64
import json
import subprocess

import pytest
import websockets

from trio_engine import sophon
from trio_engine.models import loader


def pack(tmp_path):
    script = tmp_path / "serve.sh"
    script.write_text(
        """#!/bin/sh
python -u - "$@" <<'PY'
import argparse, asyncio, json
import websockets
p = argparse.ArgumentParser(); p.add_argument('--gpu'); p.add_argument('--port', type=int); a = p.parse_args()
async def call(ws):
    event = json.loads(await ws.recv())
    await ws.send(json.dumps({'type': 'session.updated', 'session': event['session']}))
    event = json.loads(await ws.recv())
    assert event['type'] == 'input_audio_buffer.append'
    await ws.send(json.dumps({'type': 'response.audio.delta', 'delta': event['audio']}))
    await ws.send(json.dumps({'type': 'response.audio.done'}))
async def main():
    async with websockets.serve(call, '127.0.0.1', a.port):
        print('ready', flush=True)
        await asyncio.Future()
asyncio.run(main())
PY
"""
    )
    return tmp_path


def test_the_weight_packs_gateway_makes_a_minimal_roundtrip(tmp_path, free_tcp_port):
    root = pack(tmp_path)
    process = subprocess.Popen(sophon.command(str(root), "cuda:3", free_tcp_port), stdout=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline().strip() == "ready"

        async def roundtrip():
            async with websockets.connect(f"ws://127.0.0.1:{free_tcp_port}/v1/realtime") as wire:
                await wire.send(json.dumps({"type": "session.update", "session": {"instructions": "Answer."}}))
                assert json.loads(await wire.recv())["type"] == "session.updated"
                pcm = base64.b64encode(b"\0\0" * 1600).decode()
                await wire.send(json.dumps({"type": "input_audio_buffer.append", "audio": pcm}))
                assert json.loads(await wire.recv()) == {"type": "response.audio.delta", "delta": pcm}
                assert json.loads(await wire.recv())["type"] == "response.audio.done"

        asyncio.run(roundtrip())
    finally:
        process.terminate()
        process.wait()


def test_sophon_refuses_a_non_gpu_or_a_directory_without_the_gateway(tmp_path):
    with pytest.raises(loader.Unavailable, match="one CUDA GPU"):
        sophon.command(str(tmp_path), "cpu", 8000)
    with pytest.raises(loader.Unavailable, match="no serve.sh"):
        sophon.command(str(tmp_path), "cuda", 8000)
