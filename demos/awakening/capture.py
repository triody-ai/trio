"""Run next to a Trio Haru server. One JSON line in and out per group of pairs."""

import argparse
import asyncio
import base64
import io
import json
import sys
from contextlib import AsyncExitStack
from pathlib import Path

import numpy as np
import soundfile
from tokenizers import Tokenizer
from websockets.asyncio.client import connect

RATE = 24000
SAMPLES = 3200
SILENT = {248076, 248071}  # Haru-4B PAD/EOP
OPENING = bytes(SAMPLES * 2)


async def exchange(ws, message, expected):
    await ws.send(json.dumps(message))
    reply = json.loads(await ws.recv())
    if reply["type"] != expected:
        raise RuntimeError(reply.get("error", {}).get("message", "unexpected Haru reply"))
    return reply


async def frame(ws, pcm):
    audio = np.frombuffer(pcm, dtype="<i2").astype("<f4") / 32768
    packet = {"type": "input_audio_buffer.append", "audio": base64.b64encode(audio).decode()}
    reply = await exchange(ws, packet, "response.output_audio.delta")
    data = base64.b64decode(reply["delta"], validate=True)
    if len(data) != 2 * SAMPLES:
        raise ValueError("invalid Haru frame size")
    return data, reply["token"]


def encode(tracks, tokenizer):
    # Keep the frame timestamp and speaker of each contiguous text run.
    turns = []
    channels = []
    for side, track in enumerate(tracks):
        channels.append(np.frombuffer(b"".join(pcm for pcm, _ in track), dtype="<i2"))
        tokens = []
        for index, (_, token) in enumerate([*track, (None, None)]):
            if token is not None and token not in SILENT:
                tokens.append(token)
            elif tokens:
                text = tokenizer.decode(tokens).strip()
                if text:
                    turns.append([index - len(tokens), side, text])
                tokens.clear()
    # Keep the two voices separate, with some crossfeed for headphone users.
    stereo = np.stack(channels, axis=1).astype(np.float32) / 32768
    # Text tokens can arrive at the cutoff before any corresponding speech.
    power = np.mean(stereo.reshape(-1, SAMPLES, 2) ** 2, axis=1)
    active = (power > 0.0001).sum(axis=0).tolist()
    out = io.BytesIO()
    soundfile.write(out, 0.78 * stereo + 0.22 * stereo[:, ::-1], RATE, format="OGG", subtype="VORBIS")
    return {"turns": sorted(turns), "active": active, "ogg": base64.b64encode(out.getvalue()).decode()}


async def conversation(args, cards, tokenizer):
    async with asyncio.timeout(180), AsyncExitStack() as stack:
        sockets = []
        for _ in cards:
            ws = connect(args.url, compression=None, ping_interval=None, close_timeout=3)
            sockets.append(await stack.enter_async_context(ws))
        await asyncio.gather(
            *(
                exchange(ws, {"type": "session.update", "session": {"instructions": card}}, "session.created")
                for ws, card in zip(sockets, cards, strict=True)
            )
        )
        tracks = ([], [])
        left = right = OPENING
        for _ in range(180):
            # Both consume the opposite side's *previous* frame. No turn taking or microphone.
            a, b = await asyncio.gather(frame(sockets[0], right), frame(sockets[1], left))
            left, right = a[0], b[0]
            tracks[0].append(a)
            tracks[1].append(b)
        await asyncio.gather(*(ws.send('{"type":"session.close"}') for ws in sockets))
    return await asyncio.to_thread(encode, tracks, tokenizer)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:9000/v1/realtime")
    parser.add_argument("--tokenizer", type=Path, default=Path("higurashi-ai/Haru-4B/tokenizer.json"))
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    for line in sys.stdin:
        results = await asyncio.gather(*(conversation(args, cards, tokenizer) for cards in json.loads(line)))
        print(json.dumps(results, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
