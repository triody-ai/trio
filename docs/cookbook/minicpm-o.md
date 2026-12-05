# MiniCPM-o

MiniCPM-o 4.5 is OpenBMB's full-duplex model. It takes a call a second at
a time: it hears the second, sees what the camera showed in it, and either
says a second of speech or goes on listening, of its own accord. Speak
over it and it stops. trio serves it as a call on `/v1/realtime`, the
whole model: the ear (Whisper), the eye (SigLIP), the backbone (Qwen3-8B),
the speech decoder, and the flow and vocoder that turn its codes into a
waveform. Every call's second goes through each of them in one batch with
the other calls'.

## What you need

- **A GPU.** Every number below was measured on one H200 141 GB, the
  backbone in bf16
  ([bench/results/minicpm-o](https://github.com/justkyriecai/trio/tree/main/bench/results/minicpm-o)).
  A server sets aside about 1.7 GB a call: 1.2 GB of the backbone's keys
  and values, a context of 8192 positions, 147 MB of the ear's, and a
  third of a gigabyte for the turn it may be speaking. The calls measured

  ([bench/results/minicpm-o](https://github.com/justkyriecai/trio/tree/main/bench/results/minicpm-o)).
  A server sets aside about 2.3 GB a call: 1.8 GB of the backbone's keys
  and values, its last 120 seconds each as long as a second can be (a
  frame, and twenty tokens said), 147 MB of the ear's, and a third of a
  gigabyte for the turn it may be speaking. The calls measured
  below kept 3200 positions and took five steps, 730 MB a call. Smaller
  cards were not measured.
- **The `minicpm-o` extra.** A voice is read from a recording by two ONNX
  models the checkpoint ships:

    ```bash
    pip install 'trio-engine[minicpm-o]'
    ```

## Serve it

```bash
trio serve openbmb/MiniCPM-o-4_5
```

`--sessions` is how many calls the server takes at once, with a slot set
aside for each at startup, as for
[PersonaPlex](personaplex.md#serve-it). The default is 64:

```bash
trio serve openbmb/MiniCPM-o-4_5 --sessions 96
```

The calls below that kept 3200 positions and took five steps were served
so:

```bash
trio serve openbmb/MiniCPM-o-4_5 --sessions 96 --context 3200 --flow-steps 5
```

The first voice is read when the server starts. Another is read the first
time a call asks for it, which takes a few seconds, once.

## Use it

**The protocol** is OpenAI's Realtime API, as for
[PersonaPlex](personaplex.md), with one difference a client must mind:
the two directions are not at one rate. A call sends its microphone as
PCM16 at 16 kHz and hears PCM16 at 24 kHz. The first message a line sends,
`session.created`, says both, and how much microphone a beat takes:

```json
{"type": "session.created", "session": {"input_audio": {"rate": 16000, "frame": 1600}, "output_audio": {"rate": 24000}, "...": "..."}}
```

So [PersonaPlex's client](personaplex.md#use-it) is this model's with
three things changed. The microphone is 16 kHz. A frame is a tenth of a
second, `2 * 1600` bytes, sent every `asyncio.sleep(0.1)`. And `voice` is
one of this checkpoint's, or left out:

```python
await ws.send(json.dumps({"type": "session.update", "session": {"instructions": "You are a patient guide."}}))
```

`examples/realtime.py` reads the rates and the frame from
`session.created`, so it is the same program for both models. Give it a
WAV at 16 kHz (`ffmpeg -i in.mp3 -ac 1 -ar 16000 caller.wav`):

```bash
python examples/realtime.py caller.wav --out reply.wav --url http://localhost:8000
```

The model answers a second with a second: what it says of one arrives
whole, a second of sound, and nothing arrives while it listens.

**Show it something.** A call may send what its camera shows, as often
as it likes, in an event of its own beside the audio:

```python
await ws.send(json.dumps({"type": "input_image_buffer.append", "image": base64.b64encode(jpeg).decode()}))
```

`image` is a JPEG or a PNG of any size. The model is shown the latest a
call has sent, once a second, with that second's microphone; a call that
sends none is a call by voice. A browser's call over WebRTC
(`/v1/realtime/calls`) is shown its video track the same way: offer one
beside the audio. A second with a frame is 66 positions more
of the backbone's context than one without; a call remembers its last
two minutes either way.

## Request parameters

The three fields of `session.update`, which
[What the client sends](../serving/api.md#what-the-client-sends) has. What is this
model's:

| Field | Default | |
|---|---|---|
| `voice` | `HT_ref_audio` | One of the checkpoint's reference recordings (`assets/*.wav`). |
| `instructions` | `Streaming Omni Conversation.` | Its system prompt. |

## What was measured

One H200, 90-second calls with a question every 15 seconds, the flow in
half precision at five Euler steps, read as SGLang-Omni's own benchmark
reads a call (a unit is late when its answer is whole more than a second
after its microphone was): 144 calls with one unit late of 12960, the
median unit answered in 145 ms and the hundredth in 613. Asked for 160,
the server took 135, on time, and refused the rest for memory. With the
checkpoint's own ten steps: 112 calls, none late. SGLang-Omni, the same
model on the same card at five steps, keeps 64. With the camera on, a
frame a second, 32 calls were asked for and kept, one unit late of 2880.
The
runs, and what each found, are in
[bench/results/minicpm-o](https://github.com/justkyriecai/trio/tree/main/bench/results/minicpm-o).

These were calls on the engine, driven by `scripts/minicpm_o_calls.py`.

Through the server, against SGLang-Omni's on the same H200, both at 96
slots and five steps, with calls that come and go at random (Poisson
arrivals, 45 s at the median) and 20 ms of microphone a packet, each
call's p99 latency of a unit averaged over the calls
([bench/results/goodcall](https://github.com/justkyriecai/trio/tree/main/bench/results/goodcall)):

| Calls on the line | 1 | 16 | 32 | 48 | 56 | 64 | 72 |
|---|---|---|---|---|---|---|---|
| trio | 165 ms | **245 ms** | **309 ms** | **374 ms** | **403 ms** | 2.8 % refused | |
| SGLang-Omni | **159 ms** | 293 ms | 510 ms | 1037 ms | 1386 ms | 2294 ms | 2953 ms |

A call alone is as fast on either. From 16 calls on trio's latency
grows a third as fast; SGLang-Omni lets every call in, and its worst is
5.8 s at 64.

## Limits

- **A long call forgets its beginning, not who it is.** The backbone
  keeps the last 120 seconds of a call: what it heard and saw of each and
  what it said of it. When it is to read a second more, the oldest goes,
  and what came after is read as though it followed the prompt, so a call
  of an hour holds and reads as much as one of two minutes. Nothing is
  moved: what is kept stays where it was computed, and the call's queries
  are turned to see it so. It keeps its system prompt and its voice. What
  was said earlier in the call it no longer has.
  `--context N` keeps N positions instead, each where it was computed, as
  a server that keeps positions does: what the calls measured above were
  held to.
- The playground's call page and the LiveKit plugin read the line's rates,
  show the model a camera and ask it to stop, but have been run only
  against PersonaPlex's line: not yet against this model's, and the page
  not in a browser.
- `response.cancel` closes what the model is saying, from the caller's
  end: nothing more of the turn is spoken, and the server answers
  `response.cancelled`. The model ends its turn with the next second it
  hears, as it ends one itself. What was sent already is the client's to
  drop; over WebRTC the server lets go of what its track had not played.
- Every call's voice is one of the checkpoint's recordings; a caller's
  own recording cannot be given yet.
