# PersonaPlex

PersonaPlex-7B is NVIDIA's full-duplex speech model, built on Moshi. It
listens and speaks at the same time: every 80 ms a frame of microphone
audio goes in and a frame of speech comes out, whether or not anyone is
talking.

A session is a call on `/v1/realtime`. The server takes every call's frame
on one shared beat, so all the calls of one frame time run as one batch
through Mimi (the codec), the model, and Mimi again.

| | |
|---|---|
| Pipeline | `personaplex` |
| Checkpoint | `nvidia/personaplex-7b-v1` (gated) |
| Endpoints | `/v1/realtime` (WebSocket), `/v1/realtime/calls` (WebRTC) |
| Extra | `duplex` (moshi) |
| Measured on | one H100 80 GB; one H200 for hour-long calls |

## What you need

- **A GPU.** The numbers on this page were measured on one H100 80 GB
  with bf16 weights, except the hour-long runs, which were on an H200
  ([bench/results/personaplex](https://github.com/justkyriecai/cesium/tree/main/bench/results/personaplex),
  [bench/results/ruler](https://github.com/justkyriecai/cesium/tree/main/bench/results/ruler)).
  Smaller cards were not measured.
- **About a gigabyte of GPU memory a call.** A call's KV grows until 2048
  frames (2.7 minutes) and then stops growing, at about a gigabyte.
- **CPU cores beside the GPU.** The kept runs reserved eight. A run on a
  container short of cores had every Mimi batch three times slower.
- **The `duplex` extra.** Mimi is kyutai's package:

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

When the weights are loaded and the kernels are warm, the server prints
that it is ready, as in the
[quickstart](../get_started/quickstart.md#1-serve-a-model). It serves one
call over two transports: `ws://localhost:8000/v1/realtime` for a program
and `http://localhost:8000/v1/realtime/calls` for a browser. There is no
single request to paste, because a call is not one request.

| Flag | Default | |
|---|---|---|
| `--sessions` | 64 | Calls open at once. A slot is set aside for each at startup. One call more is refused, and may try another server. |
| `--max-session-seconds` | none | The longest a call may last. The server tells the call, and hangs up once the model has finished speaking. |
| `--idle-timeout` | 300 | Seconds a call may send no audio before it is hung up on. 0 means no limit. |
| `--ice-server` | a public STUN server | A STUN or TURN server for WebRTC calls. May be given more than once. |

```bash
cesium serve nvidia/personaplex-7b-v1 --sessions 32
```

## Use it

**In the browser.** In the [playground](../get_started/playground.md),
pick a voice, describe who the model is, and press Call. Talk to it, and
interrupt it. The page calls over WebRTC, or over the WebSocket when it
finds no UDP path to the server, and shows which under the button. From
another machine the page needs `localhost` or HTTPS to get the microphone,
and the call needs a TURN relay where UDP does not reach the server:
[A server on another machine](../get_started/playground.md#a-server-on-another-machine).

**From Python.** `examples/realtime.py` sends a WAV file the way a caller
would, a frame every 80 ms, and writes what the model says meanwhile. The
WAV is mono PCM16 at 24 kHz (`ffmpeg -i in.mp3 -ac 1 -ar 24000
caller.wav`):

```bash
pip install websockets
python examples/realtime.py caller.wav --out reply.wav --url http://localhost:8000
```

**The protocol**, for a client of your own, is OpenAI's Realtime API. A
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

[The API reference](../serving/api.md#v1realtime) lists every event.

## Request parameters

The fields of `session.update` are listed in
[What the client sends](../serving/api.md#what-the-client-sends), with the
audio format and how frames are cut. For this model:

| Field | |
|---|---|
| `voice` | The checkpoint's first voice, or `NATF2` if the checkpoint ships none. |
| `instructions` | The model's role prompt. |
| `temperature` | The temperature the model's text is sampled at. |

## How many sessions

**Calls of 30 s, one H100**, every caller sending the same clip. A frame is
late when its audio arrives more than one frame time (80 ms) after the
microphone gave it.

| Setup | Calls | Latency, microphone to speaker | Late frames |
|---|---|---|---|
| The engine, in process | 128 | 46 ms p50, 50 ms p99 | 0 of 48 000 |
| Through `cesium serve`, over WebSockets | 64 | 43 ms p50, 50 to 53 ms p99 | 0 of 24 000, in both runs |
| Through `cesium serve` | 96 | 54 to 56 ms p50, 66 ms p99 | 59 and 192 of 36 000 |
| Through `cesium serve`, calls of 200 s | 48 | 56 ms p50, 75 ms p99 | 4 of 120 001 |

The first row is the engine alone
([bench/results/personaplex](https://github.com/justkyriecai/cesium/tree/main/bench/results/personaplex));
the others are what a client of the server gets
([bench/results/ruler](https://github.com/justkyriecai/cesium/tree/main/bench/results/ruler)).
Through the server, 128 calls of 30 s stay within two frame times
(160 ms) but not within one.

**Memory limits the count for long calls.** The server does not know how
long a call will last, so it admits a call only if the call's full KV
(about a gigabyte) is free. An H100 therefore takes about 50 calls of any
length, and refuses the next one for memory. The rows above are calls of
half a minute. To admit more calls, cap their length:

```bash
cesium serve nvidia/personaplex-7b-v1 --sessions 128 --max-session-seconds 60
```

**Long calls cost more per step.** With a call's context full, a step of
64 calls takes 35 ms on an H200, against 20 ms during a call's first half
minute. Hour-long runs on an H200, single runs:

| Calls | Frames | Late frames handed over by the server | Callers' latency p50 / p99 / max | Calls with every frame within 80 ms |
|---|---|---|---|---|
| 64 | 2 880 000 | 0 | 68 / 94 / 113 ms | 6 of 64 (all within 160 ms) |
| 48 | 2 160 000 | 0 | 52 / 67 / 82 ms | 43 of 48 |

In the 64-call hour, the arena was the same size at three minutes and at
sixty, and no call was dropped. Measure with calls as long as yours
(`cesium bench personaplex --workload call-hour`), and set `--sessions` to
the result.

To measure your own machine:

```bash
cesium bench personaplex --url http://localhost:8000  # against a server already running
cesium bench personaplex                              # or a server of its own: stop yours first
```

## Limits

- **Refused calls.** A call the server cannot keep on time is refused
  when it picks up: it gets an `error`, and the socket closes with 1013.
  The calls already open are not affected. A call is refused when it is
  one more than `--sessions`, when its memory is not free, or when adding
  it would make a frame's batch longer than a frame time. The server
  predicts the last case; it does not predict a step that stalls, so
  between the capacity above and that limit, frames can be late. Set
  `--sessions` to what `cesium bench` measures.
- **Joining while others talk.** A call that picks up while others are
  talking has its prompt read between their frames, without affecting
  them. The caller is told the line is up (`session.updated`) once the
  prompt is read, which takes a few tens of milliseconds on a server with
  room, and should speak then. On a server at the edge of its capacity
  there is no room between frames: the line rings, and after five seconds
  the call is refused (`late`). This is another reason to set
  `--sessions` to what the machine keeps on time, not to what fits in
  memory. A call with the same voice and instructions as an earlier call
  finds that prompt already computed and reads none of it.
- **Hang-ups.** A call that sends no audio for five minutes is told
  `idle` and hung up on (`--idle-timeout`). A call that has stopped
  reading the model's output is hung up on without being told. Either way
  the socket closes with 1008
  ([A call's errors](../serving/api.md#a-calls-errors)). A call may last
  as long as it likes unless the server sets `--max-session-seconds`.
- **What the model does.** It speaks and can be spoken over, nothing
  more; the line says so when it opens (`session.created`,
  `capabilities`). `response.cancel` is refused with `not_supported`: the
  model yields on its own when spoken over, as it was trained to. A second
  `session.update` is also refused: who the model is is set once, when
  the call begins.
- **Long calls lose the persona.** A call keeps the last 2.7 minutes in
  context. After that, the system prompt, the voice and the role are no
  longer in it. The reference implementation now keeps the prompt's KV in
  front of its window on a long call; cesium does not yet, so a persona
  weakens as a call goes on.
- Mimi runs as kyutai ships it, one slot per call. Its state is in the
  package's objects, not in pages.
- With greedy sampling, the output matches NVIDIA's own loop token for
  token for the first 106 of 150 frames of the test clip. After that the
  two diverge, as two bf16 implementations do.
