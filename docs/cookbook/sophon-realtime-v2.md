# Sophon-Realtime v2

Sophon-Realtime v2 is a 29B full-duplex model with parallel thinking and
speaking streams. Its release is a serving pack rather than one model for one
trio stepper: a vLLM thinker, a vLLM-Omni voice, and a gateway coordinate the
streams. trio therefore selects and starts the pack's official `serve.sh`; it
does not copy the vendor demo, VAD, echo cancellation, or orchestration into
the scheduler.

## Serve it

The full weights need one 80 GB CUDA GPU:

```bash
trio serve adventists-ai/Sophon-Realtime-v2-29B --device cuda:0
```

The first run downloads the complete weight repository because `serve.sh` and
its configuration are part of the checkpoint. Install the dependencies named
by the [weight card](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B)
in its Python 3.12 environment first. Startup takes the time reported by the
vendor gateway and includes its warmup.

If an 80 GB card is unavailable, the only smaller fallback in this pipeline is
the same v2 series:

```bash
trio serve adventists-ai/Sophon-Realtime-v2-29B-4bit --device cuda:0
```

The 4-bit pack targets one 32 GB GPU. v1, Sophon-Realtime-v1, and
4B-Flash-v1 are different models and are not selected by this pipeline.

`serve.sh` owns the listening socket, so `--host` and trio TLS options are not
available. It binds the gateway on all interfaces; terminate TLS in a gateway
in front of it.

## Minimal roundtrip

Connect to `ws://HOST:8000/v1/realtime`, send 16 kHz mono PCM16, and play the
24 kHz mono PCM16 deltas:

```python
import asyncio, base64, json
import websockets


async def call(pcm16):
    heard = []
    async with websockets.connect("ws://127.0.0.1:8000/v1/realtime") as ws:
        await ws.send(json.dumps({"type": "session.update", "session": {"instructions": "Be concise."}}))
        await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm16).decode()}))
        async for raw in ws:
            event = json.loads(raw)
            if event["type"] == "response.audio.delta":
                heard.append(base64.b64decode(event["delta"]))
            elif event["type"] == "response.audio.done":
                return b"".join(heard)


open("answer.pcm", "wb").write(asyncio.run(call(open("question.pcm", "rb").read())))
```

Set `session.extra_body.thought_events` to `true` to also receive the optional
`thought.delta` and `thought.done` events. They are observability events, not
audio.

## Scope

This day-0 path proves checkpoint selection, official gateway startup, and the
Realtime audio roundtrip on a mock gateway in CPU CI. The 29B weights were not
downloaded and no GPU latency or capacity numbers were measured here.
