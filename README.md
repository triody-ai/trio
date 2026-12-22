<h1 align="center">Trio-Engine</h1>
<h3 align="center">
The real-time inference engine for live intelligence
</h3>

<p align="center">
| <a href="https://triody-ai.github.io/trio-engine/"><b>Docs</b></a> | <a href="docs/get_started/quickstart.md"><b>Quickstart</b></a> | <a href="docs/DESIGN.md"><b>Design</b></a> | <a href="bench/README.md"><b>Benchmarks</b></a> | <a href="plan/ROADMAP.md"><b>Roadmap</b></a> | <a href="CHANGELOG.md"><b>Changelog</b></a> |
</p>

---

Inference engines are built for turns: a prompt in, an answer out, the
next one after. The world doesn't take turns. The person on the call
keeps talking while the model answers. The camera keeps sending frames.
Live intelligence is a model that is there the whole time: listening and
watching, answering on time, interrupted and interrupting.

Trio-Engine serves it. Every model of a session, whatever it is (a language
model, a codec, a denoiser), is scheduled as one graph by one scheduler,
each step placed by when its result will be heard. Faster than the clock
is worth nothing; late is a failure.

## Try it

```bash
pip install cesium-engine
cesium serve Qwen/Qwen2.5-0.5B-Instruct
```

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
```

That model runs on a CPU. One command serves a model, a Hugging Face
repository or a directory: what the checkpoint is, and so how it is
served, is read from the checkpoint, and the machine's GPUs are found.
The API is OpenAI's, so the client you already have works. When the
server is up it prints a first request to send, how to open it in a
browser ([the playground](docs/get_started/playground.md)) and how to
measure it (`cesium bench`).

Python 3.10 or later; Linux with an NVIDIA GPU for anything but a small
text model. [Installation](docs/get_started/installation.md) has the
extras, the Docker image and building from source.

[taco](island/README.md) is a voice app for the Mac notch. Say what you
want done and press Tab to send it to Codex. You can follow the job in the
notch and hear the result when it finishes. Claude Code is optional.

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

`cesium models` prints this table. `llm` is Llama, Mistral, Qwen2, Qwen2.5,
Qwen3, Qwen3-MoE, Qwen3.5 and Qwen3.8. Each row has a page in the
[cookbook](docs/cookbook/): what the model needs installed, how to serve
and call it, and what a machine was measured to keep.
[examples/](examples/) has a short client for each kind.

## On time

Full-duplex speech, PersonaPlex-7B on one H100
([how it was measured](docs/cookbook/personaplex.md#how-many-sessions)):

| | Calls at once | Microphone to speaker | Late frames |
|---|---:|---|---|
| The engine, in process | **128** | 46 ms median, 50 ms p99 | 0 of 48 000 |
| Through `cesium serve`, over WebSockets | **64** | 43 ms median, 53 ms p99 | 0 of 24 000 |

Spoken answers, Qwen3-Omni-30B-A3B on two H100s, against vLLM-Omni 0.32.0
in its official two-GPU deploy ([every level](bench/results/qwen3-omni/),
and where vLLM-Omni still leads):

| | Trio-Engine | vLLM-Omni | |
|---|---:|---:|---|
| First audio, 16 spoken answers at once | **0.14 s** | 1.19 s | 8.5x sooner |
| First audio, 32 spoken answers at once | **0.36 s** | 1.49 s | 4.1x sooner |
| Silence a listener hears, 32 answers at once | **0.03 s** | 0.54 s | 18x less |

Video with sound, MiniMax-H3 on four H200s ([bench/results/h3](bench/results/h3/)):

| | Trio-Engine | against |
|---|---:|---|
| Prompt to mp4, a 5 s video, 50 steps | **73.9 s** | 75.10 s, SGLang's official figure on the same cards |
| A 5 s video behind a 10 s one starts playing after | **20.4 s** | 36.1 s, served in the order they came |

These are single runs; differences under about 10% are noise. `cesium
bench <pipeline>` measures your own machine: how many sessions it keeps
on time, and where the time went.

A server keeps the sessions it has on time and refuses the one it could
not: a session is let in at a door or told why not (a 503, with the
reason), and what was handed over late is a number anyone can read
(`/metrics`). [In production](docs/serving/production.md) is what a
server owes the layers outside it; [deploy](docs/serving/deploy.md) fits
a model to a machine; [the API](docs/serving/api.md) is every endpoint.

## How it works

Engines for omni models grew out of an engine for one autoregressive
model: a chain of stage engines, each with its own scheduler and its own
share of GPU memory, with an orchestrator in front. Nobody sees the whole
session, so nothing is scheduled for the moment a listener hears the
answer.

Trio-Engine starts from one sentence: the real world is streams with clocks.
Four data structures follow, and nothing else.

| | |
|---|---|
| **Stream** | The world itself: positions in order, on a clock that says when each is due. Deadlines are read from it and inherit upstream. |
| **Stepper** | How a model keeps up with the world, one step at a time: a token, a denoising step, an encoder pass, a vocoder window. One scheduler batches steps across sessions, whatever the network. |
| **Page** | The state a stepper keeps between steps. One arena per device; weights, KV, latents and recurrent state are pages in it, so memory flows between models instead of being carved up. |
| **Pipeline** | Which streams a session joins, and through which steppers. It is data: `cesium explain qwen3-omni` prints one. |

<p align="center">
  <img alt="A chain of stage engines, each with its own scheduler and fixed memory and a clock nobody schedules for, against Trio-Engine: streams with clocks through steppers, deadlines inherited upstream from the speaker, one scheduler, one arena per GPU" src="docs/architecture.svg" width="100%">
</p>

The scheduler, memory, execution, kernels and models are separate
components, each tested against its own oracle and none reaching into
another, so one can be made faster without the others being touched.
[docs/DESIGN.md](docs/DESIGN.md) is the reasoning, and what holds the
code to it.

## A library too

```python
from cesium import pipeline
from cesium.engine import Engine
from cesium.models import decoder
from cesium.tokenizer import Tokenizer

lm = decoder("Qwen/Qwen2.5-0.5B-Instruct")  # a stepper called "lm"
prompt_ids = Tokenizer(lm.path).encode("The capital of France is")

engine = Engine("cuda")
engine.add(lm)
engine.open(
    pipeline.llm("lm"), {"lm": ("tokens", prompt_ids)}, {"lm": {"max_new": 64, "temperature": 0.0}}, on_event=print
)  # Output(session=1, stream="lm.text", pos=0, len=1, payload=("tokens", [id])), ..., Finished(session=1)
while engine.step():
    pass
```

Not yet: tensor parallelism, multi-node, speculative decoding,
quantization, video input to the omni models. See
[plan/ROADMAP.md](plan/ROADMAP.md).

## Contributing

```bash
scripts/dev_setup.sh && pre-commit install    # once
scripts/check                                 # what your change has to pass, and no more
```

A new model is a stepper (`manifest`, `bind`, `step`) and a row in the
catalog. [CONTRIBUTING.md](CONTRIBUTING.md) has the components, what
each is tested against and what CI runs.

## License

Apache License 2.0, as found in the [LICENSE](./LICENSE) file.
