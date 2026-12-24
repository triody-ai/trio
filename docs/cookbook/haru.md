# Haru-4B

Experimental single-GPU WebSocket server for [Haru-4B](https://huggingface.co/higurashi-ai/Haru-4B).
Use a Linux CUDA host with Python 3.12 and a BF16 GPU. Install Trio with its Rust extension first.
Pin the speech package because the frame graph uses its underlying VibeVoice Triton layers.

```sh
git clone https://github.com/higurashi-ai/Haru /tmp/haru-speech
git -C /tmp/haru-speech checkout 91b2450779f1afdf1a877d7e3ff08c519ab50995
uv pip install /tmp/haru-speech/haru transformers==5.22.0 'websockets>=15' uvloop orjson pybase64
python -m trio_engine.haru --port 9000 --slots 128 --context 1024 \
  --card 'You are Haru, a friendly English speaker.'
```

By default every call uses the shared prefill of `--card`. Send a `session.update` with an empty
`session` object or matching `instructions` and wait for `session.created`. Send a silent opening
`input_audio_buffer.append` to get frame zero.
Each subsequent append supplies 3,200 normalized mono float32 samples at 24 kHz, little endian,
base64 encoded in `audio`. Each `response.output_audio.delta` returns 3,200 PCM16 samples in
`delta` and the sampled text token ID. Send `session.close` or disconnect to release the slot.

The context includes the character prompt and one position per 133.33 ms. Reaching the limit ends
the call with an explicit error. This server has no DRY penalty, arbitrary sampling
options, WebRTC, or context rollover. Sampling uses temperature 0.7, top-k 25 and guidance 1.5.
The first microphone packet is discarded on both engines. Its turnaround counts towards the
five-second ringing limit. The call clock starts once frame zero arrives.

## Optional per-call characters and voices

Start the same command with `--session-prompts` to allow either or both fields in the initial
`session.update`. Without the flag, the server rejects a different character or a voice reference.

| Initial session fields | Character | Voice reference | Prefill |
| --- | --- | --- | --- |
| Neither | Server card | None | Shared |
| Different `instructions` | Caller card | None | Per call |
| `ref_audio` | Server card | Caller clip | Per call |
| Both | Caller card | Caller clip | Per call |

Omitting `instructions` inherits `--card`. An explicit empty string clears it. A matching card
without a reference always takes the shared path. To change either field, close and open a new call.

For example, with a connected Python WebSocket client `ws` and a voice clip you may use,
send the following before the first microphone packet.

```python
import base64
import json
from pathlib import Path

wav = base64.b64encode(Path("voice.wav").read_bytes()).decode("ascii")
session = {
    "instructions": "You are Sora, a patient Japanese tutor.",
    "ref_audio": "data:audio/wav;base64," + wav,
}
await ws.send(json.dumps({"type": "session.update", "session": session}))
reply = json.loads(await ws.recv())
if reply["type"] != "session.created":
    raise RuntimeError(reply)
```

Use a mono or stereo WAV at 8–48 kHz, up to 30 seconds. The whole message including base64
must fit in 4 MiB. Mono PCM16 at 24 kHz fits for the full 30 seconds. The server mixes down
and resamples to 24 kHz, trims silence, and rejects silent clips. It accepts inline data only.
Each 3,200 samples of trimmed audio (rounded up) costs one context position in addition to
the tokenized character. Leave room for the call when setting `--context`.

Custom calls prefill on the same GPU before `session.created`. A separate admission queue
groups up to 16 requests, waiting 12 ms when a group is incomplete. The prompt graph
accepts up to 49 positions including the opening, with at most 24 frames (3.2 seconds)
of trimmed reference audio. Longer prompts that fit the context use Haru's native prefill
one call at a time. The server never truncates them to fit the graph.

The frame and prompt queues share one GPU worker. Only one prefill job can be outstanding,
so a queued frame batch runs before the next prefill. A long native prefill can still delay
frames. Leave the flag off to avoid allocating the prompt graph and its extra state.

On one H200, 256 calls with distinct characters and three-second references passed GoodCall
when started in groups of 16 every 267 ms. All calls overlapped for 12 seconds. The earlier
256-call test with simultaneous starts used the shared character.

## Scheduling and benchmarking

The server hands at most the largest `--buckets` size to the scheduler per pass. When calls
queue up, the next replay can overlap with WebSocket delivery of the previous batch. Each
batch replays a graph
covering audio encoding, Qwen3.5, text sampling, MeanFlow and audio decoding. The session owns a
fixed row. Changing batches never copies a full recurrent state between sessions. The prefix of
the configured card is computed at startup. Only its last position and subsequent positions run
per call. Slots reserve device memory up front, so reduce `--slots`, context and buckets together
on smaller GPUs. During serving, the engine defers cyclic garbage collection until the
last slot returns. The server should run in a dedicated process.

Use `trio-haru` and `vllm-omni-haru` with the same table, 24 kHz mono PCM16 WAV, and
`--persona` matching the card. The benchmark uses the same sampling parameters and disables DRY
on both engines. See `python -m trio_engine.bench.caller --help` and
`python -m trio_engine.bench.goodcall --help`.

The [H200 measurements and replay instructions](https://github.com/triody-ai/trio-engine/tree/main/bench/results/haru-4b)
include the single-frame deadline and the full GoodCall curve.
