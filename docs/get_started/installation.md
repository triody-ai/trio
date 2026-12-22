# Installation

trio runs on Linux with an NVIDIA GPU. It also runs on a CPU and on Apple
Silicon, which is enough to try a small text model and to develop on; the
fast kernels and CUDA graphs are CUDA's.

## pip

```bash
pip install trio-engine
```

Python 3.10 or later. The wheel carries the scheduler, already built; no
Rust toolchain is needed. PyTorch comes with it, with CUDA on Linux.

Text models and `trio bench` need nothing more. The other models need a
library trio does not install by default, and each has an extra that
brings it:

| Extra | For | Adds |
|---|---|---|
| `trio-engine[duplex]` | PersonaPlex | Mimi, the codec a call is heard and spoken through (kyutai's `moshi`), and WebRTC, the wire a browser calls over (`aiortc`) |
| `trio-engine[minicpm-o]` | MiniCPM-o | what a voice is read from a recording with (`onnxruntime`, `torchaudio`, `transformers`), and WebRTC (`aiortc`) |
| `trio-engine[omni]` | Qwen3-Omni, Qwen2.5-Omni | the vocoder and the encoders, which are `transformers`' modules |
| `trio-engine[tts]` | Orpheus | SNAC, its codec |
| `trio-engine[dit]` | DiT | the VAE that turns latents into a picture (`diffusers`) |
| `trio-engine[h3]` | MiniMax-H3 | its text encoder and the mp4 muxer (`diffusers`, `transformers`, `av`) |

```bash
pip install 'trio-engine[duplex]'
```

A server asked for a model whose extra is missing says so, and what to
install, before it loads anything.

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
    ghcr.io/triody-ai/trio serve nvidia/personaplex-7b-v1
```

What follows the image's name is the `trio` command line. The volume
keeps downloaded weights between runs, and `HF_TOKEN` is passed through for
gated models. It needs the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

The image has every extra: it serves whatever the catalog has, and takes
a call over either wire.

A release's image is tagged with its version (`:0.10.0`); `:latest` is the
last release.

## From source

For development, or for a change that is not released yet. This needs a
Rust toolchain ([rustup.rs](https://rustup.rs)).

```bash
git clone https://github.com/triody-ai/trio-engine.git
cd trio-engine
pip install maturin
maturin develop --release        # builds the Rust core into the environment; run it again after a change in core/
pip install -e '.[dev]'
```

## Check it

```bash
trio models                                   # what it serves
trio serve Qwen/Qwen2.5-0.5B-Instruct         # a small model, on whatever the machine has
```

When the server says it is ready it prints a first request to send. The
[quickstart](quickstart.md) goes on from here.
