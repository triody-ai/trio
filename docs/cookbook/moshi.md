# Moshi

Moshi is kyutai's full-duplex speech model: it listens and speaks at once,
a frame of microphone in every 80 ms and a frame of speech back. kyutai
ships it in two voices, `kyutai/moshiko-pytorch-bf16` (a male voice) and
`kyutai/moshika-pytorch-bf16` (a female one). cesium serves either as a
call on `/v1/realtime`, on the same model code as
[PersonaPlex](personaplex.md), NVIDIA's fine-tune of it: every call's frame
is taken on one beat, so the calls of a frame time are one batch through
Mimi, the model and Mimi again.

## What you need

- **A GPU.** The numbers below were measured on one H200 with bf16 weights.
- **The `duplex` extra.** Mimi, the codec, is kyutai's:

    ```bash
    pip install 'cesium-engine[duplex]'
    ```

The weights are not gated.

## Serve it

```bash
cesium serve kyutai/moshiko-pytorch-bf16
```

When the weights are loaded and the kernels warm, it says it is ready. It
serves two wires for one call: `ws://localhost:8000/v1/realtime` for a
program and `http://localhost:8000/v1/realtime/calls` for a browser.
`--sessions` is how many calls it takes at once (64 unless told); one more
is refused.

## Use it

As [PersonaPlex](personaplex.md#use-it) is used: the
[playground](../get_started/playground.md), `examples/realtime.py`, or
OpenAI's Realtime protocol from a program of your own. What differs is what
a call says when it begins: nothing. Moshi is who its checkpoint is. It has
no system prompt, so a call names no role, and it speaks in the one voice it
was trained in, which the server lists under the checkpoint's name:

```python
await ws.send(json.dumps({"type": "session.update", "session": {}}))
```

A call that gives `instructions`, or names a voice other than its own, is
refused with an `invalid_event` that says so, and the line stays up for
the next `session.update`. `/v1/models` says `"instructions": false`, and
the playground shows no role to write.

## How it is served

Moshi and PersonaPlex are one model in cesium (`cesium/models/moshi.py`):
the same temporal transformer, depformer and Mimi, the same CUDA graphs, the
same delay buffer. Where the two checkpoints differ is data, read from the
checkpoint as kyutai's loader reads it (a config.json says PersonaPlex;
kyutai's has none):

| | Moshi | PersonaPlex |
|---|---|---|
| Frames kept in mind (the KV window) | 3000 (4 minutes) | 2048 (2.7 minutes) |
| A call opens with | its first frame | a voice and a role, read as a prompt |
| A step reads the frame it was given | at once | a frame later, as NVIDIA's loop does |
| Codebooks the depformer says | 8 | 8 of the 16 it has |

The first frame a Moshi call answers is not whole: its delayed codebooks
have not been said yet, so kyutai's server sends nothing for it. cesium
sends a frame of silence there, so that every frame of microphone still has
its frame of voice back.

## How it does

On one H200, calls coming and going at random (Poisson arrivals, a call's
length log-normal with a median of 45 s), every call sending 20 ms of
microphone a packet, against kyutai's own server (`python -m moshi.server`)
on the same card. Latency is from the packet that completes a frame to its
frame of voice back, a call's p99, the median over calls:

| Calls on the line | 1 | 16 | 32 | 48 | 64 | 72 |
|---|---|---|---|---|---|---|
| cesium, ms | 35 | 37 | 42 | 50 | 56 | 56 |
| kyutai's server, ms | 20 | one call at a time | | | | |

- kyutai's server answers one call 15 ms sooner, and takes no second
  call while it has one.
- cesium keeps 99 % of calls good, each call's p99 within 70 ms (kyutai's
  floor and 50 ms), up to 65.6 calls on the line on average. At 72 its
  door refuses 5 % of calls, the ones it has no memory for; every call it
  lets in is whole.

Every run is in
[bench/results/goodcall](https://github.com/justkyriecai/cesium/tree/main/bench/results/goodcall).

## Limits

- The model's text and codes agree with kyutai's own loop
  (`moshi.models.lm.LMGen`) token for token on tiny random checkpoints in
  the tests. On the real weights in bf16 on an H200, the two Mimis hear a
  call alike, frame for frame, and the two models say the same text for
  the first 110 of 150 frames and the same codes for the first 43; then
  they part, as two bf16 implementations do.
- Mimi runs as kyutai ships it, a slot a call. Its state is in the
  package's objects, not in pages.
- kyutai's server encodes a call's first frame and then starts its encoder
  afresh; cesium keeps the encoder's state from the first frame on. The
  model reads nothing of that frame either way.
- A call that sends no audio for five minutes is hung up on, as on any
  call of the server (`--idle-timeout`).
