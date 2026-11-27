# MiniCPM-o

MiniCPM-o 4.5 is OpenBMB's full-duplex model. It works one second at a
time: each second it hears that second of microphone, sees the latest
camera frame, and then either says a second of speech or keeps listening,
on its own decision. If the caller speaks over it, it stops.

A session is a call on `/v1/realtime`. cesium serves the whole model: the
ear (Whisper), the eye (SigLIP), the backbone (Qwen3-8B), the speech
decoder, and the flow and vocoder that turn speech codes into a waveform.
Every call's second goes through each of these in one batch with the
other calls' seconds.

| | |
|---|---|
| Pipeline | `minicpm-o` |
| Checkpoint | `openbmb/MiniCPM-o-4_5` |
| Endpoints | `/v1/realtime` (WebSocket), `/v1/realtime/calls` (WebRTC) |
| Extra | `minicpm-o` (onnxruntime) |
| Measured on | one H200 141 GB |

## What you need

- **A GPU.** Every number on this page was measured on one H200 141 GB,
  with the backbone in bf16
  ([bench/results/minicpm-o](https://github.com/justkyriecai/cesium/tree/main/bench/results/minicpm-o)).
  Smaller cards were not measured.
- **About 1.7 GB of GPU memory a call**, which the server sets aside:

    | Part | Memory a call |
    |---|---|
    | Backbone KV, a context of 8192 positions | 1.2 GB |
    | The ear's KV | 147 MB |
    | The turn the model may be speaking | about a third of a gigabyte |

    The calls measured below kept 3200 positions and used five flow steps:
    730 MB a call.
- **The `minicpm-o` extra.** A voice is read from a recording by two ONNX
  models that ship with the checkpoint:

    ```bash
    pip install 'cesium-engine[minicpm-o]'
    ```

## Serve it

```bash
cesium serve openbmb/MiniCPM-o-4_5
```

`--sessions` is how many calls the server takes at once. As for
[PersonaPlex](personaplex.md#serve-it), a slot is set aside for each call
at startup. The default is 64:

```bash
cesium serve openbmb/MiniCPM-o-4_5 --sessions 96
```

The first voice is read when the server starts. Any other voice is read
the first time a call asks for it, which takes a few seconds, once.

## Use it

**The protocol** is OpenAI's Realtime API, as for
[PersonaPlex](personaplex.md), with one difference a client must handle:
the two directions have different sample rates. A call sends its
microphone as PCM16 at 16 kHz and receives PCM16 at 24 kHz. The first
message on the line, `session.created`, gives both rates and how many
microphone samples make one frame:

```json
{"type": "session.created", "session": {"input_audio": {"rate": 16000, "frame": 1600}, "output_audio": {"rate": 24000}, "...": "..."}}
```

So [PersonaPlex's client](personaplex.md#use-it) works for this model
with three changes:

| | PersonaPlex | MiniCPM-o |
|---|---|---|
| Microphone rate | 24 kHz | 16 kHz |
| A frame | 80 ms, `2 * 1920` bytes, every `asyncio.sleep(0.08)` | 100 ms, `2 * 1600` bytes, every `asyncio.sleep(0.1)` |
| `voice` | `NATF2` | one of this checkpoint's, or left out |

```python
await ws.send(json.dumps({"type": "session.update", "session": {"instructions": "You are a patient guide."}}))
```

`examples/realtime.py` reads the rates and the frame size from
`session.created`, so the same program works for both models. Give it a
WAV at 16 kHz (`ffmpeg -i in.mp3 -ac 1 -ar 16000 caller.wav`):

```bash
python examples/realtime.py caller.wav --out reply.wav --url http://localhost:8000
```

The model answers each second with a second. What it says about one
second arrives whole, as a second of sound; nothing arrives while it
listens.

**Sending video.** A call may send camera frames, as often as it likes,
in their own event beside the audio:

```python
await ws.send(json.dumps({"type": "input_image_buffer.append", "image": base64.b64encode(jpeg).decode()}))
```

`image` is a JPEG or a PNG of any size. Once a second the model is shown
the latest frame the call sent, together with that second's microphone. A
call that sends no frames is a voice-only call. A browser calling over
WebRTC (`/v1/realtime/calls`) is shown its video track the same way: offer
one beside the audio. A second with a frame takes 66 more positions of the
backbone's context than one without, so a call with its camera on keeps
about a seventh as many seconds in context.

## Request parameters

The fields of `session.update` are listed in
[What the client sends](../serving/api.md#what-the-client-sends). For this
model:

| Field | Default | |
|---|---|---|
| `voice` | `HT_ref_audio` | One of the checkpoint's reference recordings (`assets/*.wav`). |
| `instructions` | `Streaming Omni Conversation.` | The system prompt. |

## How many sessions

One H200; 90-second calls with a question every 15 seconds; the flow in
half precision at five Euler steps unless noted. Calls are read the way
SGLang-Omni's own benchmark reads them: a unit (one second) is late when
its answer is complete more than a second after its microphone was sent.
Single runs.

| Setup | Calls asked for | Calls kept | Late units | Lag p50 / p99 |
|---|---|---|---|---|
| Five flow steps | 144 | 144 | 1 of 12960 | 145 / 613 ms |
| Five flow steps | 160 | 135, the rest refused for memory | 3 of 12150 | 145 / 628 ms |
| The checkpoint's ten flow steps | 112 | 112 | 0 of 10080 | 140 / 719 ms |
| Camera on, a frame a second | 32 | 32 | 1 of 2880 | 154 / 592 ms |

SGLang-Omni, with the same model on the same card at five steps, keeps 64
calls. For the camera runs, 32 calls was the most asked for. The runs, and
what each found, are in
[bench/results/minicpm-o](https://github.com/justkyriecai/cesium/tree/main/bench/results/minicpm-o).

These were calls on the engine, driven by `scripts/minicpm_o_calls.py`.
The server itself was called once over its WebSocket. How many calls it
keeps on time over sockets has not been measured, and `cesium bench` has
no workload for this pipeline.

## Limits

- **A long call forgets its beginning, but not who it is.** The backbone
  keeps 8192 positions of a call. A second is about 15 positions by voice
  and about 80 with a frame: about nine minutes by voice, or a minute and
  a half with the camera on. Past that, the call continues with the last
  8192 positions, preceded by its system prompt and its voice, which are
  always kept. What was said earlier in the call is gone.
- The playground's call page and the LiveKit plugin read the line's rates,
  can send camera frames and can ask the model to stop. They have only
  been run against PersonaPlex's line, not yet against this model's, and
  the page has not been run in a browser.
- `response.cancel` stops what the model is saying from the caller's end:
  nothing more of the turn is spoken, and the server answers
  `response.cancelled`. The model ends its turn with the next second it
  hears, as when it ends a turn itself. Audio already sent is the
  client's to drop; over WebRTC the server drops what its track had not
  yet played.
- Every call's voice is one of the checkpoint's recordings. A caller
  cannot give its own recording yet.
