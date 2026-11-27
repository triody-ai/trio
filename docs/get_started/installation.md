# Installation

cesium runs on Linux with an NVIDIA GPU. It also runs on a CPU and on Apple
Silicon, which is enough to try a small text model and to develop on; the
fast kernels and CUDA graphs are CUDA's.

## pip

```bash
pip install cesium-engine
```

Python 3.10 or later. The wheel carries the scheduler, already built; no
Rust toolchain is needed. PyTorch comes with it, with CUDA on Linux.

Text models and `cesium bench` need nothing more. The other models need a
library cesium does not install by default. For four of them it is an extra,
named for what it adds:

| Extra | For | Adds |
|---|---|---|
| `cesium-engine[duplex]` | PersonaPlex | Mimi, the codec a call is heard and spoken through (kyutai's `moshi`), and WebRTC, the wire a browser calls over (`aiortc`) |
| `cesium-engine[minicpm-o]` | MiniCPM-o | what a voice is read from a recording with (`onnxruntime`, `torchaudio`, `transformers`), and WebRTC (`aiortc`) |
| `cesium-engine[tts]` | Orpheus | SNAC, its codec |
| `cesium-engine[h3]` | MiniMax-H3 | its text encoder and the mp4 muxer (`diffusers`, `transformers`, `av`) |

```bash
pip install 'cesium-engine[duplex]'
```

A server asked for a model whose extra is missing says so, and what to
install, before it loads anything.

For the other three no extra exists yet, and the library is installed by
name:

| For | Install beside `cesium-engine` | It is |
|---|---|---|
| Qwen3-Omni, Qwen2.5-Omni | `pip install transformers` | the vocoder, the encoders' configuration and, for Qwen3-Omni, the tokenizer |
| DiT | `pip install diffusers` | the VAE that turns latents into a picture |

A server started without one of these does not say so in a line of its
own: it stops with Python's `ModuleNotFoundError`, which names the library.

`duplex` and `h3` do not install into one environment: `moshi` pins a
`huggingface_hub` older than `diffusers` takes. Give each its own
environment, or use the Docker image, which has both.

The fast kernels are compiled on the machine they run on, the first time a
server starts, so the machine needs a C compiler (`apt install
build-essential`). The Docker image has one.

## Docker

```bash
docker run --gpus all -p 8000:8000 \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -e HF_TOKEN \
    ghcr.io/justkyriecai/cesium serve nvidia/personaplex-7b-v1
```

What follows the image's name is the `cesium` command line. The volume
keeps downloaded weights between runs, and `HF_TOKEN` is passed through for
gated models. It needs the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

The image has what the `tts` and `h3` extras bring, and `moshi`. So it
serves the text models, Orpheus, MiniMax-H3, Qwen3-Omni, Qwen2.5-Omni, DiT,
and PersonaPlex over the WebSocket (`/v1/realtime`). It does not have
`aiortc`, `onnxruntime` or `torchaudio`: a call over WebRTC
(`/v1/realtime/calls`) is answered with a 501, so the playground's call
goes over the WebSocket, and MiniCPM-o is refused when the server starts,
with the extra it lacks.

A release's image is tagged with its version (`:0.9.0`); `:latest` is the
last release.

## From source

For development, or for a change that is not released yet. This needs a
Rust toolchain ([rustup.rs](https://rustup.rs)).

```bash
git clone https://github.com/justkyriecai/cesium.git
cd cesium
pip install maturin
maturin develop --release        # builds the Rust core into the environment; run it again after a change in core/
pip install -e '.[dev]'
```

## Check it

```bash
cesium models                                   # what it serves
cesium serve Qwen/Qwen2.5-0.5B-Instruct         # a small model, on whatever the machine has
```

When the server says it is ready it prints a first request to send. The
[quickstart](quickstart.md) goes on from here.
