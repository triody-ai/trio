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
CLIP_FRAMES = 180
EXTRA_FRAMES = 45


def keep_frames(quiet):
    """Cut common pauses from a longer exchange without cutting words or changing speed."""
    # Retain a little room tone on each side of a cut. Use extra material
    # only to compensate for silence, never drop one speaker independently.
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False])).reshape(-1, 2)
    gaps = [(int(a), int(b)) for a, b in edges if a < CLIP_FRAMES + EXTRA_FRAMES]
    keep = np.ones(len(quiet), dtype=bool)
    budget = len(quiet) - CLIP_FRAMES
    # Opening silence has priority, followed by the longest mutual pauses.
    for start, stop in sorted(gaps, key=lambda g: (g[0] != 0, g[0] - g[1])):
        trim = min(budget, stop - start - (2 if start == 0 else 8))
        if trim > 0:
            cut = start if start == 0 else start + (stop - start - trim) // 2
            keep[cut : cut + trim] = False
            budget -= trim
    return np.flatnonzero(keep)[:CLIP_FRAMES]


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
    channels = [np.frombuffer(b"".join(pcm for pcm, _ in track), dtype="<i2") for track in tracks]
    stereo = np.stack(channels, axis=1).astype(np.float32).reshape(-1, SAMPLES, 2) / 32768
    power = np.mean(stereo**2, axis=1)
    silent = np.array([all(token in SILENT for _, token in pair) for pair in zip(*tracks, strict=True)])
    indices = keep_frames(silent & (power.max(axis=1) < 0.000025))
    stereo = stereo[indices].reshape(-1, 2)
    active = power[indices] > 0.0001
    voiced = np.flatnonzero(active.any(axis=1))
    lead = int(voiced[0]) if voiced.size else CLIP_FRAMES
    gap = int(np.diff(np.r_[-1, voiced, CLIP_FRAMES]).max()) - 1

    # Apply the same frame map to captions and both channels.
    turns = []
    for side, original in enumerate(tracks):
        track = [original[i] for i in indices]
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
    active = active.sum(axis=0).tolist()
    out = io.BytesIO()
    soundfile.write(out, 0.78 * stereo + 0.22 * stereo[:, ::-1], RATE, format="OGG", subtype="VORBIS")
    return {
        "turns": sorted(turns),
        "active": active,
        "lead": lead,
        "gap": gap,
        "ogg": base64.b64encode(out.getvalue()).decode(),
    }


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
        for _ in range(CLIP_FRAMES + EXTRA_FRAMES):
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
