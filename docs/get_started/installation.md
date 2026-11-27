# Installation

This page covers installing cesium with pip, running it from the Docker
image, and building it from source. cesium runs on Linux with an NVIDIA
GPU. It also runs on a CPU and on Apple Silicon, which is enough to try a
small text model and to develop on; the fast kernels and CUDA graphs need
CUDA.

## pip

```bash
pip install cesium-engine
```

It needs Python 3.10 or later. The wheel contains the scheduler already
built, so no Rust toolchain is needed. PyTorch is installed with it, with
CUDA on Linux.

Text models and `cesium bench` need nothing more. The other models need a
library that cesium does not install by default. Each has an extra that
installs it:

| Extra | For | Adds |
|---|---|---|
| `cesium-engine[duplex]` | PersonaPlex | Mimi, the audio codec a call is heard and spoken through (kyutai's `moshi`), and WebRTC, which browsers call over (`aiortc`) |
| `cesium-engine[minicpm-o]` | MiniCPM-o | what reads a voice from a recording (`onnxruntime`, `torchaudio`, `transformers`), and WebRTC (`aiortc`) |
| `cesium-engine[omni]` | Qwen3-Omni, Qwen2.5-Omni | the vocoder and the encoders, which come from `transformers` |
| `cesium-engine[tts]` | Orpheus | SNAC, its audio codec |
| `cesium-engine[dit]` | DiT | the VAE that turns latents into a picture (`diffusers`) |
| `cesium-engine[h3]` | MiniMax-H3 | its text encoder and the mp4 muxer (`diffusers`, `transformers`, `av`) |

```bash
pip install 'cesium-engine[duplex]'
```

If an extra is missing, the server says which one and how to install it
before it loads anything.

`duplex` and `h3` cannot be installed into one environment: `moshi` pins
an older `huggingface_hub` than `diffusers` requires. Use a separate
environment for each, or the Docker image, which has both.

The fast kernels are compiled on the machine they run on, the first time
a server starts, so the machine needs a C compiler (`apt install
build-essential`). The Docker image has one.

## Docker

```bash
docker run --gpus all -p 8000:8000 \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -e HF_TOKEN \
    ghcr.io/justkyriecai/cesium serve nvidia/personaplex-7b-v1
```

The arguments after the image name are the `cesium` command line. The
volume keeps downloaded weights between runs, and `HF_TOKEN` is passed
through for gated models. Docker needs the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
to reach the GPUs.

The image includes every extra, so it serves every pipeline in the
catalog and takes calls over both the WebSocket and WebRTC.

Each release's image is tagged with its version (`:0.9.0`); `:latest` is
the most recent release.

## From source

Build from source for development, or to use a change that has not been
released yet. This needs a Rust toolchain ([rustup.rs](https://rustup.rs)).

```bash
git clone https://github.com/justkyriecai/cesium.git
cd cesium
pip install maturin
maturin develop --release        # builds the Rust core into the environment; run it again after a change in core/
pip install -e '.[dev]'
```

## Check the install

```bash
cesium models                                   # the pipelines it serves
cesium serve Qwen/Qwen2.5-0.5B-Instruct         # a small model, on whatever the machine has
```

When the server is ready it prints a first request to send. The
[quickstart](quickstart.md) continues from there.
