# cesium

The real-time inference engine for live intelligence: full-duplex speech,
omni models, TTS, text, images and video, with one scheduler for the whole
model graph. A session is a call, a conversation, a video; its streams
carry what comes in and what goes out, each on a clock that says when every
piece is due. The scheduler has one job: nothing is late.

## One command

```bash
pip install 'cesium-engine[duplex]'
cesium serve nvidia/personaplex-7b-v1
```

Then open <http://localhost:8000> and talk to it. Interrupt it.

There is nothing to configure. What a checkpoint is, and so how it is
served, is read from the checkpoint; the machine's GPUs are found; when the
server is up it says where to open it, what it serves, a first request to
send, and how to measure how many sessions this machine keeps on time.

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

`cesium models` prints this table. Each row has a page in the cookbook:
what the model needs, how to serve it, how to use it, and how many sessions
a machine was measured to keep.

## Where to go

- [Installation](get_started/installation.md): pip, Docker, or from source.
- [Quickstart](get_started/quickstart.md): a model served and answering in
  five minutes, on whatever machine you have.
- [Fitting your machine](serving/deploy.md): devices, memory, how many
  sessions.
- [In production](serving/production.md): on time, or refused. What a
  server owes the layers outside it: what to watch, what to probe, how it
  leaves, and what it leaves to a gateway.
- [API reference](serving/api.md): every endpoint, OpenAI's where OpenAI
  has one.
- Cookbook: [PersonaPlex](cookbook/personaplex.md),
  [Qwen3-Omni](cookbook/qwen3-omni.md),
  [Qwen2.5-Omni](cookbook/qwen-omni.md), [text models](cookbook/llm.md),
  [Orpheus](cookbook/orpheus.md), [DiT](cookbook/dit.md),
  [MiniMax-H3](cookbook/h3.md).
- [Troubleshooting](serving/troubleshooting.md): what the messages mean and
  what to do.
- [Design](DESIGN.md): why the scheduler decides everything and a stepper
  decides nothing.
