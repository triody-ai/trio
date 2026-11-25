<h1 align="center">cesium</h1>
<h3 align="center">
The real-time inference engine for live intelligence
</h3>

<p align="center">
| <a href="https://justkyriecai.github.io/cesium/"><b>Docs</b></a> | <a href="docs/get_started/quickstart.md"><b>Quickstart</b></a> | <a href="docs/DESIGN.md"><b>Design</b></a> | <a href="bench/README.md"><b>Benchmarks</b></a> | <a href="plan/ROADMAP.md"><b>Roadmap</b></a> | <a href="CHANGELOG.md"><b>Changelog</b></a> | <a href="https://github.com/justkyriecai/cesium/releases"><b>Releases</b></a> |
</p>

---

Inference engines are built for turns: a prompt in, an answer out, the
next one after. The world doesn't take turns. The person on the call
keeps talking while the model answers. The camera keeps sending frames.
The song keeps playing while you change it. Live intelligence is a model
that is there the whole time: listening and watching, answering on time,
interrupted and interrupting.

cesium serves it. A **session** is a call, a conversation, a live edit; it
stays open as long as the world does. Its **streams** carry what comes
in and what goes out, each on a clock that says when every piece is due.
A **pipeline** is the models the session runs through, scheduled as one
graph by one scheduler: every step of every model placed by when its
result will be heard. Faster than the clock is worth nothing; late is a failure. The
scheduler has one job: nothing is late.

On one H100, PersonaPlex-7B holds **128 full-duplex calls at once with no
frame late**: 46 ms median, 50 ms p99, microphone to speaker
([bench](bench/results/personaplex/)). Try it:

```bash
pip install 'cesium-engine[duplex]'
cesium serve nvidia/personaplex-7b-v1
python playground/app.py                  # in a clone of this repository; then open http://localhost:7860 and talk
cesium bench personaplex                  # how many calls your machine keeps on time, and why
```

---

*Latest News* 🔥

- [2026/11] [0.9.0](https://github.com/justkyriecai/cesium/releases/tag/v0.9.0): on time, or refused. A server lets a session in at a door or says why not, counts what it hands over late (`/metrics`), answers whether it is alive and whether it takes sessions, and leaves when its calls are over. An hour of 64 PersonaPlex calls on one H200: none of 2 880 000 frames late ([in production](docs/serving/production.md)).
- [2026/11] [0.8.0](https://github.com/justkyriecai/cesium/releases/tag/v0.8.0): PersonaPlex-7B full duplex: one H100 holds 128 calls at once with no frame late, a 46 ms median and a 50 ms p99 from microphone to speaker ([bench](bench/results/personaplex/)).
- [2026/11] [0.7.0](https://github.com/justkyriecai/cesium/releases/tag/v0.7.0): MiniMax-H3, video with sound, from text, keyframes or references, 5 to 15 s. It plays from its first clip, and a short video behind a long one starts playing 1.77x sooner ([bench](bench/results/h3/)).
- [2026/10] [0.5.0](https://github.com/justkyriecai/cesium/releases/tag/v0.5.0): Qwen3-Omni-30B-A3B on two GPUs. At thirty-two spoken answers at once, the first audio arrives 4x sooner than with vLLM-Omni, and with 18x less silence.
- [2026/10] [0.4.0](https://github.com/justkyriecai/cesium/releases/tag/v0.4.0): images in, for Qwen2.5-Omni.
- [2026/10] [0.3.0](https://github.com/justkyriecai/cesium/releases/tag/v0.3.0): audio in, for Qwen2.5-Omni.
- [2026/10] [0.2.0](https://github.com/justkyriecai/cesium/releases/tag/v0.2.0): Qwen2.5-Omni speaks.
- [2026/10] [0.1.0](https://github.com/justkyriecai/cesium/releases/tag/v0.1.0): first release.

---

## How it works

Multimodal inference engines today grow out of an engine for one
autoregressive model. An omni model (encoders, a thinker, a talker, a
vocoder) becomes a chain of stages: each stage runs its own engine with
its own scheduler and its own share of GPU memory, connectors carry data
between them, and an orchestrator sits in front. That shape has limits
that no amount of tuning removes:

- **No one sees the whole session.** Each stage schedules only itself, so
  nothing schedules for the moment a user hears the answer, and every
  stage adds its own queue as load grows.
- **Resources are split up front.** Each stage's memory is fixed at start,
  and a stage cannot borrow what another leaves idle.
- **Optimizations are coupled.** A change usually runs through a stage, a
  connector and the orchestrator at once. The space of optimizations is
  cut up by the architecture's boundaries, and each change is expensive to
  check.

<p align="center">
  <img alt="A chain of stage engines, each with its own scheduler and fixed memory and a clock nobody schedules for, against cesium: streams with clocks through steppers, deadlines inherited upstream from the speaker, one scheduler, one arena per GPU" src="docs/architecture.svg" width="100%">
</p>

cesium does not orchestrate engines. It starts from one sentence: the real
world is streams with clocks. Four data structures follow, and nothing
else:

| | |
|---|---|
| **Stream** | The world itself: bounded, position-stamped, with a clock. A clock tells when each position is due (when the listener plays it); deadlines are read from it and inherit upstream. |
| **Stepper** | How a model keeps up with the world, one step at a time: AR decode, a denoising step, an encoder pass, a vocoder window. One scheduler batches steps across sessions, whatever the network. |
| **Page** | The state a stepper keeps between steps. One arena per device, one allocator over them all; weights, KV cache, latents and recurrent state are pages in it. Memory flows between models instead of being carved up. |
| **Pipeline** | Which streams a session joins, and through which steppers. It is data: printable, diffable. |

The scheduler does one thing: it keeps every clock on time.
[docs/NAMING.md](docs/NAMING.md) has the vocabulary that follows.

That buys three things:

1. **Scheduling with the whole graph in view.** One scheduler sees every
   model of every session and packs each round earliest deadline first,
   with each deadline set by when a listener will play the result. That is
   one dimension higher than scheduling each stage on its own.
2. **A larger space of optimizations that compose.** The scheduler (Rust),
   memory, execution (CUDA graphs), kernels and models are separate layers.
   Each can be pushed to its limit on its own, and the gains stack.
3. **Faster to the state of the art: agent-first.** Every layer has its own
   oracle. Kernels are checked against torch references, models are
   checked token for token against transformers, and the scheduler has
   unit tests. A change to one layer is checked in that layer alone, so an
   agent (or a person) can optimize freely without breaking the others.

<p align="center">
  <img alt="Stage engines tie each knob to every stage; cesium puts knobs on orthogonal axes, each with its own fast check" src="docs/composition.svg" width="100%">
</p>

The proof: Qwen3-Omni-30B-A3B on two H100s, cesium against vLLM-Omni 0.32.0
in its official two-GPU deploy, with both splitting the model the same
way.

| | cesium | vLLM-Omni | |
|---|---:|---:|---|
| First audio, 16 spoken answers at once | **0.14 s** | 1.19 s | **8.5x sooner** |
| First audio, 32 spoken answers at once | **0.36 s** | 1.49 s | **4.1x sooner** |
| Silence a listener hears, 32 answers at once | **0.03 s** | 0.54 s | **18x less** |
| p99 first audio, vLLM-Omni's own benchmark, 1 stream | **135 ms** | 1477 ms | **10.9x lower** |
| Median first audio, vLLM-Omni's own benchmark, 16 streams | **328 ms** | 894 ms | **2.7x lower** |

**Whole-graph scheduling** is the first three rows: as load grows, first
audio stays nearly flat and nothing stalls. **Composition** is the last two
rows, and how they were reached. Eight rounds of optimization, each
confined to one layer (placement, kernels, execution, kernels, a model,
kernels, the scheduler, kernels) and each checked by that layer's own
oracle, took the 16-stream p99 from 4.4 s to 1.23 s.

<p align="center">
  <img alt="Qwen3-Omni on cesium: where each of eight rounds landed, and how 16-stream p99 and real-time factor moved round by round" src="docs/qwen3-omni.svg" width="100%">
</p>

[bench/results/qwen3-omni](bench/results/qwen3-omni/) has every level and
both clients. It also shows where vLLM-Omni still leads: audio throughput
on long answers at eight streams and more.

Reproduce it on Modal (two H100s, about an hour per engine):

```bash
modal run --detach scripts/modal_cesium_compare.py --gpu 'H100!:2' --engines vllm-omni-official,cesium
```

or by hand on any machine with two GPUs:

```bash
cesium serve Qwen/Qwen3-Omni-30B-A3B-Instruct --device cuda:0,cuda:1 --port 8091
python -m cesium.bench.client --workload spoken-chat --model Qwen/Qwen3-Omni-30B-A3B-Instruct --url http://127.0.0.1:8091 --set 'audio={"format": "wav", "voice": "Ethan"}' --set temperature=0 --sessions 32 --text "In two sentences, what is a page table?" "Tell me a short story about a lighthouse keeper who finds a message in a bottle."
```

The same engine makes video. MiniMax-H3 on four H200s, and its FastH3 on four B200s
([bench/results/h3](bench/results/h3/)):

| | cesium | against |
|---|---:|---|
| Prompt to mp4, a 5 s video, 50 steps | **73.9 s** | 75.10 s, SGLang's official figure on the same cards |
| A 5 s video behind a 10 s one starts playing after | **20.4 s** | 36.1 s, served in the order they came |
| On time, a 10 s video and two of 5 s | **3 of 3** | 1 of 3 |
| A 15 s video plays after (whole at 397.8 s), 50 steps | **389.6 s** | the whole file only, in vLLM-Omni |
| Four FastH3 drafts of a prompt, all out (four B200s) | **16.0 s** | about 18 s one at a time, vLLM-Omni on 8×B300 |

None of it is a video feature. A denoising step is a step like any
other, so a short video's steps go ahead of a long one's by deadline,
and the cards are never idle: the last mp4 is out when it was (47.8 s
against 47.7). The decoder is a window over the latents that hands on
a clip of fragmented mp4 a step, so `GET /v1/videos/{id}/content`
plays from the first clip. An urgent video behind a long one waits a
step (1.8 s), not the long video (61 s). The mixed-length runs are at
6 steps a video, to fit the budget; a step takes what it does at 50.

Supported models:

| | Models |
|---|---|
| Omni | Qwen3-Omni-30B-A3B (MoE, on one GPU or two): text in, text and speech out. Qwen2.5-Omni: text, speech and pictures in, text and speech out |
| Text | Llama 1/2/3, Mistral, Qwen2/2.5, Qwen3, Qwen3-MoE, Qwen3.5 and Qwen3.8 (hybrid linear attention) |
| Speech | Orpheus 3B → SNAC |
| Images | DiT-XL/2 → SD VAE |
| Video | MiniMax-H3: text, keyframes or references (pictures, videos, sounds) in; 5 to 15 s of video with sound out |

Each is token-exact against transformers (or diffusers) on a tiny model
drawn whole: text, codes and audio, on CPU, on CUDA graphs, and on two
GPUs.

## Getting Started

```bash
pip install cesium-engine                 # or the Docker image, or from source: docs/get_started/installation.md
cesium serve Qwen/Qwen2.5-0.5B-Instruct
```

One command serves a model: a Hugging Face repository or a directory.
There is nothing to configure. What the checkpoint is, and so how it is
served, is read from the checkpoint, and the machine's GPUs are found. When
the server is up it says what it serves, a first request to send, how to
try it in a browser, and how to measure it:

```text
  cesium 0.9.0 · Qwen/Qwen2.5-0.5B-Instruct
  Text: chat and completions · ready in 14 s · arena 20.3 GiB

  serves   http://localhost:8000/v1/chat/completions, http://localhost:8000/v1/completions
  try      curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
  play     python playground/app.py --api-base http://localhost:8000
  measure  cesium bench llm Qwen/Qwen2.5-0.5B-Instruct --url http://localhost:8000
  docs     https://justkyriecai.github.io/cesium/cookbook/llm/
```

The API is OpenAI's, so the client you already have works;
[examples/](examples/) has a short program for each kind of model. To try
a server from a browser there is the [playground](playground/), a program
of its own beside the server: `python playground/app.py`, and the page is
whatever the model is: a conversation, a conversation that answers aloud,
a call, a video that plays while it is made.

What `cesium serve` serves (`cesium models` prints this):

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

Each row has a page in the [cookbook](docs/cookbook/): what the model
needs, how to serve and use it, and how many sessions a machine was
measured to keep. To fit a model to a machine (which GPUs, how much of
each, how many calls at once) see
[docs/serving/deploy.md](docs/serving/deploy.md); every endpoint is in
[docs/serving/api.md](docs/serving/api.md).

A server keeps the sessions it has on time and refuses the one it could
not: a session is let in at a door, or told why not (a 503, with the
reason), and what is late is a number anyone can read
(`cesium:positions_late_total`, at `/metrics`). It answers whether it is
alive and whether it takes sessions (`/health`, `/ready`), and told to
stop it shuts the door and waits for the calls it has.
[docs/serving/production.md](docs/serving/production.md) is what it owes
the layers outside it, and what it leaves to them;
[integrations/livekit](integrations/livekit/) puts a call from a
LiveKit room on it.

The engine is a library too:

```python
from cesium import pipeline
from cesium.engine import Engine
from cesium.models import decoder

engine = Engine("cuda")
engine.add(decoder("Qwen/Qwen2.5-0.5B-Instruct"))  # a stepper called "lm"
engine.open(
    pipeline.llm("lm"), {"lm": ("tokens", prompt_ids)}, {"lm": {"max_new": 64, "temperature": 0.0}}, on_event=print
)  # ("output", session, "lm.text", position, length, ("tokens", [id])) ...
while engine.step():
    pass
```

A session names steppers (prompts, sampling) and streams (clocks, the
client's inputs); `cesium explain qwen3-omni` prints a pipeline, what each
stepper reads and writes.

Not yet: tensor parallelism, multi-node, speculative decoding,
quantization, video input to the omni models. See [plan/ROADMAP.md](plan/ROADMAP.md).

## Contributing

```bash
cargo test                                    # the scheduler, allocator and streams
maturin develop --release && pytest           # engine, models, server (CPU)
modal run scripts/modal_gpu.py                # kernels, graphs, models against transformers on GPU
```

A new model is a stepper (`manifest`, `bind`, `step`). A new kernel goes
into the registry once it matches its torch reference.
[docs/DESIGN.md](docs/DESIGN.md) explains why the scheduler decides
everything and a stepper decides nothing.

## License

Apache License 2.0, as found in the [LICENSE](./LICENSE) file.
