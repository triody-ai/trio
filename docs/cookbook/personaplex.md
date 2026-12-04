# PersonaPlex

PersonaPlex-7B is NVIDIA's full-duplex speech model, built on Moshi. It
listens and speaks at once: a frame of microphone goes in every 80 ms and
a frame of speech comes back, whether or not anyone is talking. cesium
serves it as a call on `/v1/realtime`. Every call's frame is taken on one
beat, so the calls of a frame time are one batch through Mimi, the model
and Mimi again.

## What you need

- **A GPU.** Every number below was measured on one H100 80 GB, with bf16
  weights
  ([bench/results/personaplex](https://github.com/justkyriecai/cesium/tree/main/bench/results/personaplex)).
  Smaller cards were not measured.
- **CPU cores beside it.** The kept runs reserved eight. A run on a
  container short of cores had every Mimi batch three times slower.
- **The `duplex` extra.** Mimi, the codec, is kyutai's:

    ```bash
    pip install 'cesium-engine[duplex]'
    ```

- **Access to the weights.** `nvidia/personaplex-7b-v1` is gated. Accept
  its license on its Hugging Face page, then log in on the machine:

    ```bash
    hf auth login        # or: export HF_TOKEN=...
    ```

## Serve it

```bash
cesium serve nvidia/personaplex-7b-v1
```

When the weights are loaded and the kernels warm it says it is ready, as
in the [quickstart](../get_started/quickstart.md#1-serve-a-model). What it
serves is two wires for one call, `ws://localhost:8000/v1/realtime` for a
program and `http://localhost:8000/v1/realtime/calls` for a browser, and
there is no request to paste: a call is not one request.

`--sessions` is how many calls the server takes at once; one more is
refused, and may try another server. A slot for each is set aside at
startup. The default is 64:

```bash
cesium serve nvidia/personaplex-7b-v1 --sessions 32
```

## Use it

**In the browser.** In the [playground](../get_started/playground.md),
pick a voice, say who the model is, and press Call. Talk to it. Interrupt
it. The page calls over WebRTC, or over the WebSocket where it finds no way
to the server over UDP, and says which under the button. From another
machine the page needs `localhost` or HTTPS to be given the microphone, and
the call a TURN relay where UDP does not reach the server:
[A server on another machine](../get_started/playground.md#a-server-on-another-machine).

**From Python.** `examples/realtime.py` sends a WAV file as a caller
would, a frame every 80 ms, and writes what the model says meanwhile. The
WAV is mono PCM16 at 24 kHz (`ffmpeg -i in.mp3 -ac 1 -ar 24000
caller.wav`):

```bash
pip install websockets
python examples/realtime.py caller.wav --out reply.wav --url http://localhost:8000
```

**The protocol**, for a client of your own, is OpenAI's Realtime API: a
browser calls over [WebRTC](../serving/api.md#v1realtimecalls), and a
program near the server over a WebSocket:

```python
import asyncio, base64, json
import websockets


async def call(pcm16: bytes):  # 24 kHz, mono, 16-bit
    async with websockets.connect("ws://localhost:8000/v1/realtime") as ws:
        await ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {"voice": "NATF2", "instructions": "You are a wise and friendly teacher."},
                }
            )
        )

        async def speak():
            frame = 2 * 1920  # 80 ms
            for i in range(0, len(pcm16), frame):
                await ws.send(
                    json.dumps(
                        {"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm16[i : i + frame]).decode()}
                    )
                )
                await asyncio.sleep(0.08)  # as a microphone gives it
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))  # hang up

        asyncio.ensure_future(speak())
        async for message in ws:
            event = json.loads(message)
            if event["type"] == "response.output_audio.delta":
                audio = base64.b64decode(event["delta"])  # PCM16, 24 kHz: play it
            elif event["type"] == "response.output_audio_transcript.delta":
                print(event["delta"], end="", flush=True)
            elif event["type"] in ("response.done", "error"):
                break
```

[The API reference](../serving/api.md#v1realtime) has every event.

## Request parameters

The three fields of `session.update`, which
[What the client sends](../serving/api.md#what-the-client-sends) has, with the audio's
format and how its frames are cut. What is this model's: `voice` is
`NATF2` where the checkpoint ships no voices, `instructions` is the
model's role prompt, and `temperature` is the temperature its text is
sampled at.

## How many sessions

One H100, calls of 30 s, every caller the same clip:

| | Calls | Latency, microphone to speaker | Late frames |
|---|---|---|---|
| The engine, in process | 128 | 46 ms median, 50 ms p99 | 0 of 48 000 |
| Through `cesium serve`, over WebSockets | 64 | 43 ms median, 50 to 53 ms p99 | 0 of 24 000, in both runs |
| Through `cesium serve` | 96 | 54 to 56 ms median, 66 ms p99 | 59 and 192 of 36 000 |
| Through `cesium serve`, calls of 200 s | 48 | 56 ms median, 75 ms p99 | 4 of 120 001 |

A frame is late when its audio comes more than a frame time (80 ms) after
the microphone gave it. The first row is the engine alone; the others are
what a client of the server gets
([bench/results/ruler](https://github.com/justkyriecai/cesium/tree/main/bench/results/ruler)).
Through the server 128 calls of 30 s stay within two frame times but not
within one.

A call's KV grows until 2048 frames (2.7 minutes) and then stops: about
a gigabyte. A call is let in only with all of that there, since a server
does not know how long a call will last, so an H100 takes about 50 calls
of any length, and refuses the next for its memory. The rows above are
calls of half a minute. To hold that many, say how long a call may be:

```bash
cesium serve nvidia/personaplex-7b-v1 --sessions 128 --max-session-seconds 60
```

### Against vLLM-Omni

One H200, calls that come and go at random (Poisson arrivals, calls of 45 s
at the median), every call sending 20 ms of microphone a packet, both
servers driven and read by the same client
([bench/results/goodcall](https://github.com/justkyriecai/cesium/tree/main/bench/results/goodcall)).
vLLM-Omni is #8329's stack, at the best of its chunk sizes at each load.
Each call's p99 latency, from the packet that completes a frame to all of
its answer, averaged over the calls:

| Calls on the line | 1 | 8 | 16 | 24 | 32 | 40 | 48 | 64 | 72 |
|---|---|---|---|---|---|---|---|---|---|
| cesium | **36 ms** | **35 ms** | **38 ms** | **43 ms** | **47 ms** | **52 ms** | **54 ms** | **62 ms** | 5 % refused |
| vLLM-Omni | 107 ms | 157 ms | 188 ms | 293 ms | 584 ms | 594 ms | 15 % broken | | |

- cesium's latency grows by 26 ms from one call to 64; its worst call is
  never past 84 ms. At 72 its door refuses what the card has no memory
  for, and every call it lets in stays whole.
- vLLM-Omni holds more calls only with larger chunks of speech, a frame
  waiting for its chunk: from 32 calls each is near 600 ms.
- With 99 % of calls good and within 150 ms of the model's own 36 ms,
  cesium carries 65.6 Erlangs and vLLM-Omni 8.2.

How many calls a machine keeps on time depends on how long they are. With
its window full a step of 64 calls takes 35 ms on an H200, where in a
call's first half-minute it takes 20. An hour of 64 calls there
(2 880 000 frames): the arena was the same at three minutes and at sixty,
no call was dropped, and the server handed no frame over late. Its
callers, on the same machine, heard a frame 68 ms after the microphone
gave it (the median; 94 ms at the 99th percentile, 113 ms at worst):
within two frame times, and for most calls not always within one. An
hour of 48 calls had none late either, and its callers heard a frame
52 ms after (67 ms at the 99th percentile, 82 ms at worst): 43 of the
48 had every frame of the hour within one frame time.
Measure with calls as long as yours
(`cesium bench personaplex --workload call-hour`), and set `--sessions`
to what that says.

To measure your own machine:

```bash
cesium bench personaplex --url http://localhost:8000  # against a server already running
cesium bench personaplex                              # or one of its own: stop yours first
```

## Limits

- A call the server cannot keep is refused when it picks up (an `error`,
  and the socket closed with 1013), and the calls that are open do not
  hear of it: one more than `--sessions`, one whose memory is not there,
  one with which a frame's batch would no longer fit a frame time. The
  last is the machine out of time, which the server foresees; a step that
  stalls it does not, and between the capacity above and that, frames are
  late. Set `--sessions` to what `cesium bench` measures.
- A call that picks up while others are talking has its prompt read
  between their frames, and they do not hear of it. The caller is told
  the line is up (`session.updated`) when the prompt has been read, a few
  tens of milliseconds on a server with room, and speaks then. On a
  server at the edge of what it holds there is no room between frames:
  the line rings, and after five seconds the call is refused (`late`).
  One more reason to set `--sessions` to what the machine keeps on time,
  not to what it fits. A call with the voice and the instructions of one
  before it finds that call's prompt computed, and reads none of it.
- A call that sends no audio for five minutes is told `idle` and hung up
  on (`--idle-timeout`). One that has stopped reading what the model says
  is hung up on without being told. Either way the socket closes with
  1008 ([A call's errors](../serving/api.md#a-calls-errors)). A call may last as long
  as it likes unless the server sets `--max-session-seconds`.
- The model speaks, and may be spoken over, and that is all it does: the
  line says so when it opens (`session.created`, `capabilities`).
  `response.cancel` is refused, `not_supported`: the model yields on its
  own when it is spoken over; it was trained to. So is a second
  `session.update`: who the model is is said once, when the call begins.
- A call keeps the last 2.7 minutes in mind, and after that the system
  prompt, the voice and the role, is no longer among them. The reference
  now keeps the prompt's KV in front of its window on a long call;
  cesium does not yet, so a persona weakens as a call goes on.
- Mimi runs as kyutai ships it, a slot a call. Its state is in the
  package's objects, not in pages.
- The greedy output agrees with NVIDIA's own loop token for token for the
  first 106 of 150 frames of the test clip, and then the two part, as two
  bf16 implementations do.
