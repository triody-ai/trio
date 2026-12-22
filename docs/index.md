# Trio Engine

The first realtime-native inference engine for live models: full-duplex speech,
omni models, TTS, text, images and video, with one scheduler for the whole
model graph. A session is a call, a conversation, a video; its streams
carry what comes in and what goes out, each on a clock that says when every
piece is due, and the scheduler has one job: nothing is late.

## One command

```bash
pip install trio-engine
trio serve Qwen/Qwen2.5-0.5B-Instruct
```

A model this small answers on a CPU. When the server is up it says what it
serves and a first request to send; the [quickstart](get_started/quickstart.md)
goes on from there. Every other model is the same command with another
checkpoint.

## What it serves

| Pipeline           | A session is                                      | Try it with                                         | Serves                                     |
|--------------------|---------------------------------------------------|-----------------------------------------------------|--------------------------------------------|
| `personaplex`      | Full-duplex speech: a call, both sides at once    | `nvidia/personaplex-7b-v1`                          | `/v1/realtime`, `/v1/realtime/calls`       |
| `moshi`            | Full-duplex speech, in its own voice              | `kyutai/moshiko-pytorch-bf16`                       | `/v1/realtime`, `/v1/realtime/calls`       |
| `hibiki-zero`      | Speech translated as it is spoken, into English   | `kyutai/hibiki-zero-3b-pytorch-bf16`                | `/v1/realtime`, `/v1/realtime/calls`       |
| `minicpm-o`        | Full duplex with a camera, a second at a time     | `openbmb/MiniCPM-o-4_5`                             | `/v1/realtime`, `/v1/realtime/calls`       |
| `realtime-venus`   | Full duplex that hands off what takes long        | `inclusionAI/Realtime-Venus/Realtime-Venus-Omni`    | `/v1/realtime`, `/v1/realtime/calls`       |
| `sage-interaction` | Full duplex that hands a task to a backend        | `internlm/Sage-Interaction`                         | `/v1/realtime`, `/v1/realtime/calls`       |
| `qwen-vl`          | Text and images in, text out                      | `Qwen/Qwen3.8-27B`                                  | `/v1/chat/completions`, `/v1/completions`  |
| `nemotron`         | Text, images and audio in, text out               | `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8` | `/v1/chat/completions`, `/v1/completions`  |
| `qwen3-omni`       | Text in; text and speech out                      | `Qwen/Qwen3-Omni-30B-A3B-Instruct`                  | `/v1/chat/completions`                     |
| `qwen3-thinker`    | Text, images and audio in, text out               | `Qwen/Qwen3-Omni-30B-A3B-Instruct`                  | `/v1/chat/completions`, `/v1/completions`  |
| `qwen-omni`        | Text, speech and pictures in; text and speech out | `Qwen/Qwen2.5-Omni-3B`                              | `/v1/chat/completions`                     |
| `llm`              | Text: chat and completions                        | `Qwen/Qwen2.5-0.5B-Instruct`                        | `/v1/chat/completions`, `/v1/completions`  |
| `orpheus`          | Speech from text                                  | `unsloth/orpheus-3b-0.1-ft`                         | `/v1/audio/speech`, `/v1/chat/completions` |
| `dit`              | Images, from an ImageNet class                    | `facebook/DiT-XL-2-256`                             | `/v1/images/generations`                   |
| `h3`               | Video with sound, 5 to 15 s                       | `MiniMaxAI/MiniMax-H3`                              | `/v1/videos`                               |
| `self-forcing`     | Video played as it is made, steered as it plays   | `gdhe17/Self-Forcing`                               | `/v1/videos`                               |

`trio models` prints this table. Each row has a page in the cookbook:
how to serve the model, how to use it, how many sessions a machine was
measured to keep, and what it needs beside the command: a library, access
to gated weights (PersonaPlex), or a checkpoint converted first.
`facebook/DiT-XL-2-256` is served from the directory `trio convert-dit`
writes of it, not from the repository as it is
([DiT](cookbook/dit.md#what-you-need)).

## Where to go

- [Installation](get_started/installation.md): pip, Docker, or from source,
  and what each model needs beside.
- [Quickstart](get_started/quickstart.md): a model served and answering in
  five minutes, on whatever machine you have.
- [Playground](get_started/playground.md): a server tried from a browser,
  and [a demo across the internet](get_started/demo.md).
- Cookbook: [PersonaPlex](cookbook/personaplex.md),
  [MiniCPM-o](cookbook/minicpm-o.md), [Realtime-Venus](cookbook/realtime-venus.md),
  [Sage-Interaction](cookbook/sage-interaction.md),
  [Qwen3-Omni](cookbook/qwen3-omni.md),
  [Qwen2.5-Omni](cookbook/qwen-omni.md), [text models](cookbook/llm.md),
  [Orpheus](cookbook/orpheus.md), [DiT](cookbook/dit.md),
  [MiniMax-H3](cookbook/h3.md).
- [Fitting your machine](serving/deploy.md): devices, memory, how many
  sessions.
- [In production](serving/production.md): on time, or refused. What a
  server owes the layers outside it: what to watch, what to probe, how it
  leaves, and what it leaves to a gateway.
- [API reference](serving/api.md): every endpoint, OpenAI's where OpenAI
  has one.
- [Troubleshooting](serving/troubleshooting.md): what the messages mean and
  what to do.
- [Design](DESIGN.md): why the scheduler decides everything and a stepper
  decides nothing.
