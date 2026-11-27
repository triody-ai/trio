# cesium

cesium is an inference engine for models that run in real time:
full-duplex speech, omni models that answer aloud, text to speech, text,
images and video. A session's inputs and outputs are streams, and each
stream has a clock that says when each position is due. One scheduler
runs every model of every session and orders the work by those
deadlines. When the server cannot keep a new session on time, it refuses
it with a 503 and the reason.

## Try it

```bash
pip install cesium-engine
cesium serve Qwen/Qwen2.5-0.5B-Instruct
```

A model this small runs on a CPU. When the server is ready it prints what
it serves and a first request to send; the
[quickstart](get_started/quickstart.md) continues from there. Every other
model is served by the same command with another checkpoint.

## What it serves

| Pipeline      | A session is                                      | Try it with                        | Serves                                     |
|---------------|---------------------------------------------------|------------------------------------|--------------------------------------------|
| `personaplex` | Full-duplex speech: a call, both sides at once    | `nvidia/personaplex-7b-v1`         | `/v1/realtime`, `/v1/realtime/calls`       |
| `minicpm-o`   | Full duplex with a camera, a second at a time     | `openbmb/MiniCPM-o-4_5`            | `/v1/realtime`, `/v1/realtime/calls`       |
| `qwen3-omni`  | Text in; text and speech out                      | `Qwen/Qwen3-Omni-30B-A3B-Instruct` | `/v1/chat/completions`                     |
| `qwen-omni`   | Text, speech and pictures in; text and speech out | `Qwen/Qwen2.5-Omni-3B`             | `/v1/chat/completions`                     |
| `llm`         | Text: chat and completions                        | `Qwen/Qwen2.5-0.5B-Instruct`       | `/v1/chat/completions`, `/v1/completions`  |
| `orpheus`     | Speech from text                                  | `unsloth/orpheus-3b-0.1-ft`        | `/v1/audio/speech`, `/v1/chat/completions` |
| `dit`         | Images, from an ImageNet class                    | `facebook/DiT-XL-2-256`            | `/v1/images/generations`                   |
| `h3`          | Video with sound, 5 to 15 s                       | `MiniMaxAI/MiniMax-H3`             | `/v1/videos`                               |

`cesium models` prints this table. Each row has a page in the cookbook
with how to serve the model, how to call it, what was measured on it, and
what it needs besides the command: a library, access to gated weights
(PersonaPlex), or a checkpoint converted first. `facebook/DiT-XL-2-256`
is served from the directory `cesium convert-dit` writes, not from the
repository as published ([DiT](cookbook/dit.md#what-you-need)).

## What was measured

Through `cesium serve` on one H100, PersonaPlex-7B held 64 full-duplex
calls of 30 s with no frame of audio more than 80 ms late (two runs), and
128 calls with every frame within 160 ms. With calls of 200 s it held 48
with 4 late frames of 120 001; vLLM-Omni 0.32.0 held 8 with 1.4% of
frames late, on a faster H200. The engine alone, measured in process,
holds 128 calls of 30 s with no frame late; the server does not reach
that yet. The
[results index](https://github.com/justkyriecai/cesium/blob/main/bench/results/README.md)
lists every result with its file and conditions.

## Where to go

- [Installation](get_started/installation.md): pip, Docker or from
  source, and the extra each model needs.
- [Quickstart](get_started/quickstart.md): serve a model and send it a
  request in five minutes, on any machine.
- [Playground](get_started/playground.md): try a server from a browser.
  [A demo across the internet](get_started/demo.md) sets one up on a
  rented GPU.
- Cookbook: [PersonaPlex](cookbook/personaplex.md),
  [MiniCPM-o](cookbook/minicpm-o.md), [Qwen3-Omni](cookbook/qwen3-omni.md),
  [Qwen2.5-Omni](cookbook/qwen-omni.md), [text models](cookbook/llm.md),
  [Orpheus](cookbook/orpheus.md), [DiT](cookbook/dit.md),
  [MiniMax-H3](cookbook/h3.md).
- [Fitting your machine](serving/deploy.md): devices, memory, and how
  many sessions.
- [In production](serving/production.md): refused sessions, health
  checks, metrics, shutdown, and what is left to a gateway.
- [API reference](serving/api.md): every endpoint, following OpenAI's API
  where OpenAI has one.
- [Troubleshooting](serving/troubleshooting.md): what the error messages
  mean and what to do about them.
- [Design](DESIGN.md): why the scheduler makes every decision and a
  stepper makes none.
