<h1 align="center">cesium</h1>
<h3 align="center">
The real-time inference engine for live intelligence
</h3>

<p align="center">
| <a href="https://justkyriecai.github.io/cesium/"><b>Docs</b></a> | <a href="docs/get_started/quickstart.md"><b>Quickstart</b></a> | <a href="docs/DESIGN.md"><b>Design</b></a> | <a href="bench/results/README.md"><b>Results</b></a> | <a href="plan/ROADMAP.md"><b>Roadmap</b></a> | <a href="CHANGELOG.md"><b>Changelog</b></a> |
</p>

---

cesium serves models that run in real time: full-duplex speech, omni
models that answer aloud, text to speech, text, images and video. Most
inference engines are built around a request and its response: a prompt
goes in, an answer comes out. A live session is different. A caller keeps talking
while the model answers, and every frame of the answer has a time by
which the listener must hear it.

In cesium a session's inputs and outputs are **streams**, and each stream
has a **clock** that says when each position is due. All the models a
session runs through (encoders, a language model, a talker, a codec) are
scheduled together by one scheduler, which orders work by those
deadlines. When the server cannot keep a new session on time, it refuses
it with a 503 and the reason, before any part of the answer.

## Try it

```bash
pip install cesium-engine
cesium serve Qwen/Qwen2.5-0.5B-Instruct
```

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
```

This model runs on a CPU. `cesium serve` takes a Hugging Face repository
or a directory, reads from the checkpoint which pipeline serves it, and
uses the GPUs the machine has. The API is OpenAI's, so OpenAI's clients
work against it. When the server is ready it prints a first request to
send, the command that opens it in a browser
([the playground](docs/get_started/playground.md)) and the command that
measures it (`cesium bench`).

It needs Python 3.10 or later, and Linux with an NVIDIA GPU for anything
larger than a small text model.
[Installation](docs/get_started/installation.md) covers the extras each
model needs, the Docker image and building from source.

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

`cesium models` prints this table. `llm` covers Llama, Mistral, Qwen2,
Qwen2.5, Qwen3, Qwen3-MoE, Qwen3.5 and Qwen3.8. Each row has a page in
the [cookbook](docs/cookbook/) with what the model needs installed, how
to serve and call it, and what was measured on it.
[examples/](examples/) has a short client for each kind of model.

## Measured through `cesium serve`

Every number in this section is a server started with `cesium serve`,
called over its HTTP or WebSocket API by a separate client process.
These are single runs unless a run count is given; differences under
about 10% are noise. [bench/results](bench/results/README.md) lists every
result with its file and conditions.

**PersonaPlex-7B, full-duplex calls, one H100.** Each call sends a
microphone frame every 80 ms. A frame of the model's audio is late when
it arrives more than 80 ms (one frame time) after its microphone frame
was sent.

| Calls at once | Call length | Callers start | Result | Runs |
|---:|---|---|---|---|
| 64 | 30 s | together | no frame late of 24 000; 43 ms median, 53 ms p99 | 2 |
| 64 | 30 s | at random moments within 2 s | 7 and 15 frames late of 24 000 | 2 |
| 128 | 30 s | at random moments within 2 s | every frame within 160 ms (two frame times); about a third later than 80 ms | 2 |
| 48 | 200 s | at random moments | 4 frames late of 120 001; none later than 160 ms | 1 |

vLLM-Omni 0.32.0, serving the same model full duplex on the same card
with callers starting together, held 8 calls of 30 s with no frame late
(in two runs of three) and 16 within 160 ms. With 200 s calls it held 8 calls
with 1.4% of frames late, on an H200, which is faster than the H100
cesium ran on. Adding a call costs cesium 0.3 ms a step and vLLM-Omni
4 ms.

The engine measured in process, without the server, holds 128 calls of
30 s with no frame late (0 of 48 000). That is not yet what the server
delivers: the gap is in [the ruler's notes](bench/results/ruler/README.md).

**Qwen3-Omni-30B-A3B, spoken answers, two H100s**, against vLLM-Omni
0.32.0 in its official two-GPU deploy with the same split of the model.
A session is on time when its first word arrives within 1 s and its
audio starts within 2 s and never runs dry.

| | cesium | vLLM-Omni |
|---|---:|---:|
| Sessions kept on time | **64** (3 runs of 3) | 16 (3 of 3); 32 in 1 run of 3 |
| First audio, 32 answers at once | **0.36 s** | 1.49 s; 0.76 s once warm |
| Gaps a listener hears, 32 answers at once | **0.03 s** | 0.54 s |

vLLM-Omni is slower in its first rounds after it starts; its one run
that held 32 sessions came last on its server. On vLLM-Omni's own
benchmark (2500 tokens in, 900 out) its real-time factor is slightly
lower than cesium's at 8 and 16 streams
([bench/results/qwen3-omni](bench/results/qwen3-omni/)).

**MiniMax-H3, video with sound, four H200s**, measured with
`cesium generate` and the engine in process
([bench/results/h3](bench/results/h3/)):

| | cesium | Compared with |
|---|---:|---|
| Prompt to mp4, a 5 s video, 50 steps | **73.9 s** | 75.10 s, SGLang's published figure on the same cards |
| A 5 s video behind a 10 s one starts playing after | **20.4 s** | 36.1 s, served in arrival order |

**MiniCPM-o 4.5, one H200.** The engine in process keeps 144 calls on
time, where SGLang-Omni's server keeps 64. cesium's server has so far
been checked with one call only
([bench/results/minicpm-o](bench/results/minicpm-o/)).

To measure your own machine, `cesium bench <pipeline>` reports how many
sessions it keeps on time and where the time went.
[Fitting your machine](docs/serving/deploy.md) covers devices and memory,
[In production](docs/serving/production.md) covers refusals, health
checks, metrics and shutdown, and [the API](docs/serving/api.md) lists
every endpoint.

## How it works

Engines for omni models usually chain one engine per stage, each with its
own scheduler and a fixed share of GPU memory, behind an orchestrator. No
part of that chain sees the whole session, so nothing schedules for the
moment the listener hears the answer.

cesium is built on four data structures:

| | |
|---|---|
| **Stream** | Positions in order, written by one model or given by the client, with a clock that says when each position is due. Deadlines are inherited upstream. |
| **Stepper** | A model, advanced one step at a time: a token, a denoising step, an encoder or codec window. One scheduler batches steps across sessions. |
| **Page** | State a stepper keeps between steps. Each device has one arena; weights, KV cache, latents and recurrent state are all pages in it, so memory moves between models instead of being split up front. |
| **Pipeline** | Which steppers a session runs through and which streams connect them. It is plain data: `cesium explain qwen3-omni` prints one. |

<p align="center">
  <img alt="A chain of stage engines, each with its own scheduler and fixed memory, against cesium: streams with clocks through steppers, deadlines inherited upstream from the speaker, one scheduler, one arena per GPU" src="docs/architecture.svg" width="100%">
</p>

The scheduler is written in Rust and contains no model-specific code. The
scheduler, memory, execution, kernels and models are separate components,
and each is tested against its own reference.
[docs/DESIGN.md](docs/DESIGN.md) explains the design.

## As a library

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
)  # Output(kind='output', session=1, stream='lm.text', pos=0, len=1, payload=('tokens', [id])) ... Finished(kind='finished', session=1)
while engine.step():
    pass
```

Not supported yet: tensor parallelism (only MiniMax-H3 splits a step
across GPUs), multi-node serving, speculative decoding, quantization
(except MiniMax-H3's `--fp8` and `--fp4`), and video input to the Qwen
omni models. See
[plan/ROADMAP.md](plan/ROADMAP.md).

## Contributing

```bash
scripts/dev_setup.sh && pre-commit install    # once
scripts/check                                 # the checks your change has to pass
```

A new model is a stepper (`manifest`, `bind`, `step`) and a row in the
catalog. [CONTRIBUTING.md](CONTRIBUTING.md) lists the components, what
each is tested against and what CI runs.

## License

Apache License 2.0, as found in the [LICENSE](./LICENSE) file.
