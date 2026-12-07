# Hibiki-Zero

Hibiki-Zero is kyutai's simultaneous speech translator. Someone speaks
French, Spanish, Portuguese or German, and it speaks English while they
talk, in a voice like theirs, with the English text alongside. It is a
3B Moshi: a frame of microphone goes in every 80 ms and a frame of
translation comes back. trio serves it as a call on `/v1/realtime`.
Every call's frame is taken on one beat, so the calls of a frame time are
one batch through Mimi, the model and Mimi again.

## What you need

- **A GPU.** The numbers below were measured on one H200 with bf16
  weights.
- **The `duplex` extra.** Mimi, the codec, is kyutai's:

    ```bash
    pip install 'trio-engine[duplex]'
    ```

- **The weights.** `kyutai/hibiki-zero-3b-pytorch-bf16` is not gated. Its
  license is CC BY-NC-SA 4.0: not for commercial use.

## Serve it

```bash
trio serve kyutai/hibiki-zero-3b-pytorch-bf16
```

When the weights are loaded and the kernels warm it says it is ready, as
in the [quickstart](../get_started/quickstart.md#1-serve-a-model). It
serves two wires for one call: `ws://localhost:8000/v1/realtime` for a
program and `http://localhost:8000/v1/realtime/calls` for a browser.

`--sessions` is how many calls the server takes at once; one more is
refused. A slot for each is set aside at startup. Unless said, it is
what the card's recipe measured (141 on an H200), else 64:

```bash
trio serve kyutai/hibiki-zero-3b-pytorch-bf16 --sessions 32
```

## Use it

**In the browser.** In the [playground](../get_started/playground.md),
press Call and speak French, Spanish, Portuguese or German. The English
comes back a few seconds behind you.

**From Python.** `examples/realtime.py` sends a WAV file as a speaker
would, a frame every 80 ms, and writes the translation as it comes. The
WAV is mono PCM16 at 24 kHz (`ffmpeg -i in.mp3 -ac 1 -ar 24000
speaker.wav`):

```bash
pip install websockets
python examples/realtime.py speaker.wav --out english.wav --url http://localhost:8000
```

**The protocol** is the one [PersonaPlex](personaplex.md#use-it) takes,
OpenAI's Realtime API. The English text comes as
`response.output_audio_transcript.delta`, the speech as
`response.output_audio.delta`. The [API reference](../serving/api.md#v1realtime)
has every event.

## Request parameters

There is nothing to choose. The model translates what it hears into
English, in a voice like the speaker's, and finds the language itself:
`voice` and `instructions` in `session.update` are accepted and not read.
`temperature` is the temperature its text is sampled at; its default is
the release's, 0.8.

## How a call ends

A translation runs a few seconds behind its speaker. When the speaker
hangs up (`input_audio_buffer.commit`), the call is not over: the model
is told the speech has ended, hears silence, and finishes what it was
saying. When it says its text is over the call ends with
`response.done`. This is how kyutai's own `run_inference` ends a file.

## How many calls a card holds

On one H200, calls of French arriving at random (Poisson, a call's
length log-normal around 45 s, 20 ms of microphone a packet), driven and
read by trio's good-call bench (`python -m trio_engine.bench.caller`, then
`python -m trio_engine.bench.goodcall`). Latency is from the packet that
completes a frame to the frame of translation it makes, on one machine.

| Calls on the line (average) | 1 | 64 | 96 | 128 |
|---|---|---|---|---|
| p99 of a call, median over calls | 36 ms | 59 ms | 67 ms | 75 ms |
| calls let in | all | all | all | 94 % |

Every call let in was whole: every frame it was owed, in real time. The
card carries 101 calls on average with 99 % of them good and their p99
within 103 ms. Past that the door refuses the calls it could not keep
on time, and those it lets in stay on time. At the most, 141 calls were on
the line at once; the H200 recipe
(`trio_engine/cookbook/hibiki-zero/h200.toml`) sets 141 slots.

kyutai's own server (`hibiki-zero serve`, bf16, the same card and the
same twelve calls one at a time) answers a call alone in 28 ms. It
serves one call at a time: a second waits for the first to hang up.

## Limits

- One speaker, in one language, a call. The model was trained on calls
  of up to two minutes. It keeps the last 4 minutes in mind (3000
  frames) and lets go of what came before.
- The first two frames of a call are silence: the model says its first
  codebook two frames before the rest, and the frame those make whole is
  the first it says.
- trio feeds a call's first frame to the model as the first step, as
  `LMGen` does when stepped from the start. kyutai's server drops the
  first 80 ms of the microphone, and its batch script plays the model
  two frames of silence first. The three see the same speech a frame
  apart.
- After the speaker hangs up the model hears one frame of Mimi's
  silence over and over, the frame Mimi codes silence as most often.
  kyutai's loop goes on encoding zeros, which Mimi codes as a few frames
  in turn. A call whose model never says its text is over ends after a
  window of silence.
- Mimi runs as kyutai ships it, a slot a call. Its state is in the
  package's objects, not in pages.
