<p align="center">
<img src="docs/assets/t0/readme_hero.png" alt="Trio" width="100%">
</p>
<h1 align="center">Trio Engine</h1>
<h3 align="center">
Realtime-native inference engine for live models
</h3>
<p align="center">
<b>More concurrency, less latency, same hardware.</b>
</p>
<p align="center">
  <a href="https://triody-ai.github.io/trio-engine/"><img src="https://img.shields.io/badge/Trio_Engine-Docs-C3734A?labelColor=1C1B1A" alt="Trio Engine documentation"></a>
  <a href="bench/results/personaplex/"><img src="https://img.shields.io/badge/1_H100-128_duplex_calls-C3734A?labelColor=1C1B1A" alt="PersonaPlex benchmark: 128 in-process duplex calls on one H100"></a>
  <a href="bench/results/goodcall/"><img src="https://img.shields.io/badge/Goodcall-%E2%88%BC8%C3%97_capacity-C3734A?labelColor=1C1B1A" alt="PersonaPlex benchmark: about 8 times vLLM-Omni good-call capacity on one H200 at a 150 ms latency budget"></a>
  <a href="docs/get_started/quickstart.md"><img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python 3.10 or newer"></a>
  <a href="https://github.com/triody-ai/trio-engine/actions/workflows/lint.yml"><img src="https://github.com/triody-ai/trio-engine/actions/workflows/lint.yml/badge.svg?branch=main" alt="Lint status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="Apache 2.0 license"></a>
</p>

<p align="center">
Website: <a href="https://triody.io"><b>https://triody.io</b></a>
</p>

<p align="center">
| <a href="https://triody-ai.github.io/trio-engine/"><b>Docs</b></a> | <a href="docs/get_started/quickstart.md"><b>Quickstart</b></a> | <a href="docs/DESIGN.md"><b>Design</b></a> | <a href="bench/README.md"><b>Benchmarks</b></a> | <a href="https://discord.gg/gkH9NnEYY"><b>Discord</b></a> |
</p>

<p align="center">
<b>2026-12</b>: trio is open source, as a research preview. Tech blog coming soon.
</p>


---

## About

**trio is the first realtime-native inference engine for live models:**
voices that listen while they speak, and next, video steered as it plays
and robots that act as they see. A live model
holds a session for minutes and answers on a clock, where a late step is
a stutter the user hears. Today's engines split it into a chain of stages,
each with its own scheduler and its own slice of GPU memory, so nobody
schedules for the moment the user hears the answer. trio runs every
stage of every session under [one deadline scheduler](docs/DESIGN.md) and
one memory arena per GPU.

**More concurrency, less latency, same hardware**, measured under
[goodcall](bench/README.md) (Poisson arrivals, frame-latency SLO).

On one H100, PersonaPlex keeps **128** full-duplex calls at **46 ms**
median with no frame late when the engine is run **in process**; through
`trio serve` the same card keeps **64** calls at ~43 ms median with 0 late
frames (~50 for calls of any length). See the
[PersonaPlex cookbook](docs/cookbook/personaplex.md).

Under a tight latency budget on one H200, PersonaPlex carries about
**8×** the good-call capacity of vLLM-Omni
(C(B=150 ms): 65.6 vs 8.2 Erlangs;
[goodcall results](bench/results/goodcall/)).

Separately, on Qwen3-Omni (text-in spoken chat, 8 streams), first audio is ~8.5× sooner than
vLLM-Omni ([results](bench/results/qwen3-omni/)).

**128 in-process · 64 through the server · ~8× goodcall at a tight SLO.**

<p align="center">
<img src="docs/assets/t0/deadline-scheduler.png" alt="Live stream clocks set deadlines for one scheduler across sessions and stages. Encoder, decoder, and vocoder share one memory arena per GPU." width="100%">
</p>

## Quickstart

Call PersonaPlex-7B, NVIDIA's full-duplex speech model, on a Linux
machine with an NVIDIA GPU. Its weights are gated: accept the license on
[its Hugging Face page](https://huggingface.co/nvidia/personaplex-7b-v1)
first.

```bash
pip install 'trio-engine[duplex]'
hf auth login
trio serve nvidia/personaplex-7b-v1
```

When the server says it is ready, start the playground from a clone of
this repository, in another terminal:

```bash
python playground/app.py --api-base http://localhost:8000
```

Open <http://localhost:7860>, press **Call** and talk. Interrupt it.

No GPU? `trio serve Qwen/Qwen2.5-0.5B-Instruct` answers on a laptop
CPU, through OpenAI's API. The [quickstart](docs/get_started/quickstart.md)
goes on from here, and [installation](docs/get_started/installation.md)
has the other extras, the Docker image and building from source.

## Models

[MOSS-VL-Realtime](bench/results/moss-vl/README.md) watches one stream of
timestamped frames with `python -m trio_engine.moss`. A frame can carry a
question or arrive while the model is answering. [Try the video playground](examples/moss_live/README.md)
to chat during playback and see frame latency in your browser.

[AmphionLive 1.0 9B](docs/cookbook/amphionlive.md) has a dedicated server
for the native AmphionLive clients and `/v1/realtime`. It streams speech,
transcripts and tool calls. [Try it with a WAV](examples/amphionlive.py).
On one A100 at 6 Erlangs, all 36 calls with distinct recordings received
audio and met a 400 ms decision deadline. At 200 ms, 10 met it.
[Compare three servers and replay the traces](bench/results/amphionlive-9b/stream/README.md).

Each row is one `trio serve` away and has a page in the
[cookbook](docs/cookbook/): what it needs, how to call it, and what a
machine was measured to keep.

| Pipeline           | A session is                                      | Try it with                                         | Serves                                     |
|--------------------|---------------------------------------------------|-----------------------------------------------------|--------------------------------------------|
| `personaplex`      | Full-duplex speech: a call, both sides at once    | `nvidia/personaplex-7b-v1`                          | `/v1/realtime`, `/v1/realtime/calls`       |
| `moshi`            | Full-duplex speech, in its own voice              | `kyutai/moshiko-pytorch-bf16`                       | `/v1/realtime`, `/v1/realtime/calls`       |
| `hibiki-zero`      | Speech translated as it is spoken, into English   | `kyutai/hibiki-zero-3b-pytorch-bf16`                | `/v1/realtime`, `/v1/realtime/calls`       |
| `minicpm-o`        | Full duplex with a camera, a second at a time     | `openbmb/MiniCPM-o-4_5`                             | `/v1/realtime`, `/v1/realtime/calls`       |
| `realtime-venus`   | Full duplex that hands off what takes long        | `inclusionAI/Realtime-Venus/Realtime-Venus-Omni`    | `/v1/realtime`, `/v1/realtime/calls`       |
| `sage-interaction` | Full duplex that hands a task to a backend        | `internlm/Sage-Interaction`                         | `/v1/realtime`, `/v1/realtime/calls`       |
| `nemotron`         | Text, images and audio in, text out               | `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8` | `/v1/chat/completions`, `/v1/completions`  |
| `qwen3-omni`       | Text in; text and speech out                      | `Qwen/Qwen3-Omni-30B-A3B-Instruct`                  | `/v1/chat/completions`                     |
| `qwen3-thinker`    | Text, images and audio in, text out               | `Qwen/Qwen3-Omni-30B-A3B-Instruct`                  | `/v1/chat/completions`, `/v1/completions`  |
| `qwen-omni`        | Text, speech and pictures in; text and speech out | `Qwen/Qwen2.5-Omni-3B`                              | `/v1/chat/completions`                     |
| `llm`              | Text: chat and completions                        | `Qwen/Qwen2.5-0.5B-Instruct`                        | `/v1/chat/completions`, `/v1/completions`  |
| `orpheus`          | Speech from text                                  | `unsloth/orpheus-3b-0.1-ft`                         | `/v1/audio/speech`, `/v1/chat/completions` |
| `dit`              | Images, from an ImageNet class                    | `facebook/DiT-XL-2-256`                             | `/v1/images/generations`                   |
| `h3`               | Video with sound, 5 to 15 s                       | `MiniMaxAI/MiniMax-H3`                              | `/v1/videos`                               |
| `self-forcing`     | Video played as it is made, steered as it plays   | `gdhe17/Self-Forcing`                               | `/v1/videos`                               |

`llm` covers Llama, Mistral, Qwen2, Qwen2.5, Qwen3, Qwen3-MoE, Qwen3.5 and
Qwen3.8.

## Docs

| | |
|---|---|
| [Get started](docs/get_started/quickstart.md) | Serve a model, call it from OpenAI's client, measure it with `trio bench` |
| [Deploy](docs/serving/deploy.md) | Which GPUs, how much memory, how many sessions at once, Docker |
| [In production](docs/serving/production.md) | Admission, `/metrics`, health checks, draining, Kubernetes |
| [A demo across the internet](docs/get_started/demo.md) | A rented GPU and a TURN relay, so anyone can call it |
| [API reference](docs/serving/api.md) | Every endpoint, including OpenAI's Realtime API |
| [Design](docs/DESIGN.md) | What trio holds to, and why |

## taco

[taco](island/README.md) is a voice in the Mac’s notch. Its voice can run
through Trio, MOSS-Live, or OpenAI Realtime. It hands tasks to a local
coding agent (Codex by default, with Claude Code and dsh available) and
reads back the result.

## Contributing

trio welcomes contributions from people and from agents. Each component
is tested against its own oracle (kernels against torch, models token
for token against transformers), and one command tells a change what it
has to pass:

```bash
scripts/dev_setup.sh && pre-commit install    # once
scripts/check
```

A new model, a faster kernel, or a measurement on hardware we haven't run
are all good first contributions. [CONTRIBUTING.md](CONTRIBUTING.md) has
the components, the checks and what CI runs.

## Community

- **Discord**: [discord.gg/gkH9NnEYY](https://discord.gg/gkH9NnEYY).
- **Questions and bugs**: [GitHub Issues](https://github.com/triody-ai/trio-engine/issues).
- **Security issues**: privately, as [SECURITY.md](SECURITY.md) describes.

## Acknowledgements

trio learns from and builds on [vLLM](https://github.com/vllm-project/vllm),
[SGLang](https://github.com/sgl-project/sglang),
[transformers](https://github.com/huggingface/transformers),
[diffusers](https://github.com/huggingface/diffusers), kyutai's
[Moshi](https://github.com/kyutai-labs/moshi) and
[PyO3](https://github.com/PyO3/pyo3), and on the teams who released the
open models it serves.

## License

[Apache 2.0](LICENSE).
