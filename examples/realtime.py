"""A full-duplex call from a file: a WAV goes up as a caller would speak it, a frame at a time, and what the
model says meanwhile comes down and is written to --out.  Both flow at once; neither waits for the other.

    pip install 'cesium-engine[duplex]' websockets
    cesium serve nvidia/personaplex-7b-v1
    python examples/realtime.py caller.wav --out reply.wav

To talk to it yourself, start the playground (`python playground/app.py`) and open its page in a browser.  The
WAV is mono PCM16 at the rate the model hears, which the line says when it opens: 24 kHz for PersonaPlex
(`ffmpeg -i in.mp3 -ac 1 -ar 24000 caller.wav`), 16 kHz for MiniCPM-o.
"""

import argparse
import asyncio
import base64
import json
import time
import wave

import websockets

p = argparse.ArgumentParser()
p.add_argument("wav", help="what the caller says: mono PCM16 at the rate the model hears")
p.add_argument("--url", default="http://localhost:8000")
p.add_argument("--voice", help="one of the server's voices (GET /v1/models lists them); its first unless said")
p.add_argument(
    "--instructions",
    default="You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way.",
)
p.add_argument("--out", default="reply.wav")
a = p.parse_args()

with wave.open(a.wav) as f:
    shape, pcm = (f.getnchannels(), f.getsampwidth(), f.getframerate()), f.readframes(f.getnframes())


async def call() -> None:
    global pcm
    async with websockets.connect(a.url.replace("http", "ws", 1) + "/v1/realtime", max_size=None) as ws:
        # The line says what it is first: the rate it hears at and the samples of a frame, and the rate it speaks at.
        line = json.loads(await ws.recv())["session"]
        RATE, FRAME, SAID = line["input_audio"]["rate"], line["input_audio"]["frame"], line["output_audio"]["rate"]
        if shape != (1, 2, RATE):
            raise SystemExit(f"{a.wav} must be mono PCM16 at {RATE} Hz: ffmpeg -i in -ac 1 -ar {RATE} out.wav")
        pcm += bytes(-len(pcm) % (2 * FRAME))  # the last frame, made whole with silence
        session = {"instructions": a.instructions, **({"voice": a.voice} if a.voice else {})}
        await ws.send(json.dumps({"type": "session.update", "session": session}))

        async def speak() -> None:
            start = time.monotonic()
            for k in range(0, len(pcm), 2 * FRAME):  # a frame when a microphone would have it, and no sooner
                await asyncio.sleep(max(0.0, start + k / (2 * RATE) - time.monotonic()))
                frame = base64.b64encode(pcm[k : k + 2 * FRAME]).decode()
                await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": frame}))
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))  # hang up

        speaking = asyncio.ensure_future(speak())
        with wave.open(a.out, "wb") as out:
            out.setparams((1, 2, SAID, 0, "NONE", "NONE"))
            async for message in ws:
                event = json.loads(message)
                if event["type"] == "response.output_audio.delta":
                    out.writeframes(base64.b64decode(event["delta"]))
                elif event["type"] == "response.output_audio_transcript.delta":
                    print(event["delta"], end="", flush=True)
                elif event["type"] in ("response.done", "error"):
                    break
        speaking.cancel()
    print(f"\n{a.out}")


asyncio.run(call())
