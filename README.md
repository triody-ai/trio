<h1 align="center">trio</h1>
<h3 align="center">
The first realtime-native inference engine for live models
</h3>
<p align="center">
<b>More concurrency, less latency, same hardware.</b>
</p>

<p align="center">
<a href="https://pypi.org/project/trio-engine/"><img alt="PyPI" src="https://img.shields.io/pypi/v/trio-engine"></a>
<a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-blue"></a>
<!-- Discord badge goes here once the server exists. -->
</p>

<p align="center">
| <a href="https://justkyriecai.github.io/trio/"><b>Docs</b></a> | <a href="docs/get_started/quickstart.md"><b>Quickstart</b></a> | <a href="docs/DESIGN.md"><b>Design</b></a> | <a href="bench/README.md"><b>Benchmarks</b></a> | <a href="plan/ROADMAP.md"><b>Roadmap</b></a> | <b>Discord</b> (soon) |
</p>

<p align="center">
<b>2026-12</b>: trio is open source, as a research preview. Tech blog coming soon.
</p>

<!-- Demo video goes here: a call with PersonaPlex, interrupted mid-answer, ~20 s. -->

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
one memory arena per GPU: 128 full-duplex calls on one H100 at 46 ms, no
frame late, and first audio 8.5x sooner than vLLM-Omni
([benchmarks](bench/README.md)).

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

Each row is one `trio serve` away and has a page in the
[cookbook](docs/cookbook/): what it needs, how to call it, and what a
machine was measured to keep.

| Pipeline             | A session is                                      | Try it with                                      | Serves                                     |
|----------------------|---------------------------------------------------|--------------------------------------------------|--------------------------------------------|
| `personaplex`        | Full-duplex speech: a call, both sides at once    | `nvidia/personaplex-7b-v1`                       | `/v1/realtime`, `/v1/realtime/calls`       |
| `moshi`              | Full-duplex speech, in its own voice              | `kyutai/moshiko-pytorch-bf16`                    | `/v1/realtime`, `/v1/realtime/calls`       |
| `hibiki-zero`        | Speech translated as it is spoken, into English   | `kyutai/hibiki-zero-3b-pytorch-bf16`             | `/v1/realtime`, `/v1/realtime/calls`       |
| `minicpm-o`          | Full duplex with a camera, a second at a time     | `openbmb/MiniCPM-o-4_5`                          | `/v1/realtime`, `/v1/realtime/calls`       |
| `realtime-venus`     | Full duplex that hands off what takes long        | `inclusionAI/Realtime-Venus/Realtime-Venus-Omni` | `/v1/realtime`, `/v1/realtime/calls`       |
| `sage-interaction`   | Full duplex that hands a task to a backend        | `internlm/Sage-Interaction`                      | `/v1/realtime`, `/v1/realtime/calls`       |
| `sophon-realtime-v2` | Full-duplex speech that thinks while it talks     | `adventists-ai/Sophon-Realtime-v2-29B`           | `/v1/realtime`                             |
| `qwen3-omni`         | Text in; text and speech out                      | `Qwen/Qwen3-Omni-30B-A3B-Instruct`               | `/v1/chat/completions`                     |
| `qwen-omni`          | Text, speech and pictures in; text and speech out | `Qwen/Qwen2.5-Omni-3B`                           | `/v1/chat/completions`                     |
| `llm`                | Text: chat and completions                        | `Qwen/Qwen2.5-0.5B-Instruct`                     | `/v1/chat/completions`, `/v1/completions`  |
| `orpheus`            | Speech from text                                  | `unsloth/orpheus-3b-0.1-ft`                      | `/v1/audio/speech`, `/v1/chat/completions` |
| `dit`                | Images, from an ImageNet class                    | `facebook/DiT-XL-2-256`                          | `/v1/images/generations`                   |
| `h3`                 | Video with sound, 5 to 15 s                       | `MiniMaxAI/MiniMax-H3`                           | `/v1/videos`                               |
| `self-forcing`       | Video played as it is made, steered as it plays   | `gdhe17/Self-Forcing`                            | `/v1/videos`                               |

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
| [Roadmap](plan/ROADMAP.md) | What comes next, and what is not supported yet |

## One more thing: taco

taco is a voice in the Mac's notch. Say what you want done; what it
cannot do itself, it hands to Claude Code, and it tells you what came of
it when the work is done. Its voice runs on MOSS-Live today and moves to
a model served by trio next. It lives on the
[`island` branch](https://github.com/justkyriecai/trio/tree/island/island).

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

- **Discord**: coming soon.
- **Questions and bugs**: [GitHub Issues](https://github.com/justkyriecai/trio/issues).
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
