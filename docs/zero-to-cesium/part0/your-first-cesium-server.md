# Part 0.2 Your first cesium server

In this lesson you serve Qwen2.5-0.5B-Instruct with cesium, send it a first request, and take a first look at how cesium sees a model as a pipeline. The model's weights are about 1 GB, and it answers on an NVIDIA GPU, on Apple Silicon and even on a CPU alone, which makes it a good first server. The end of the lesson shows how to start a model that speaks and a full-duplex call. Those need a data-center GPU; a reader without one can just read along, and nothing later depends on it.

## Deploying cesium locally

### Requirements

- **System**: Linux with an NVIDIA GPU is the supported setup; the fast kernels and CUDA graphs exist only on CUDA. macOS (Apple Silicon) and a plain CPU run small text models too, which is enough for this lesson and for development.
- **Python**: 3.10 or later.
- **A C compiler**: the fast kernels are written in Triton, which compiles them on the machine the first time a server starts, so it needs `gcc` or `clang`. On Ubuntu, install one with `sudo apt install build-essential`.
- **An NVIDIA driver** (with an NVIDIA GPU): check it with

```bash
nvidia-smi
```

If it shows the GPU, you are set. The CUDA Toolkit need not be installed separately: PyTorch's Linux wheel carries its own CUDA runtime.

### A Python environment

Install into an environment of its own:

```bash
python3 -m venv ~/cesium-env
source ~/cesium-env/bin/activate
```

conda does the same:

```bash
conda create -n cesium python=3.12 -y
conda activate cesium
```

Every command that follows runs in this environment; activate it again in each new terminal.

### Installing cesium

```bash
pip install --upgrade pip
pip install cesium-engine
```

The wheel carries the Rust scheduler already built, so no Rust toolchain is needed; PyTorch is installed with it as a dependency. Check it:

```bash
cesium --version
```

If it prints a version (such as `cesium 0.9.0`), it is installed.

Some models need a library that cesium does not install by default. Each has an extra that adds it:

| Extra | For | What it adds |
|---|---|---|
| `cesium-engine[duplex]` | PersonaPlex (full duplex) | the Mimi codec (kyutai's `moshi`), and WebRTC for a browser's call (`aiortc`) |
| `cesium-engine[minicpm-o]` | MiniCPM-o (full duplex with a camera) | what a voice is read from a recording with (`onnxruntime`, `torchaudio`, `transformers`), and WebRTC (`aiortc`) |
| `cesium-engine[omni]` | Qwen3-Omni, Qwen2.5-Omni (models that answer aloud) | the vocoder and the encoders, which are `transformers` modules |
| `cesium-engine[tts]` | Orpheus (speech synthesis) | the SNAC codec |
| `cesium-engine[dit]` | DiT (images) | the VAE that turns latents into a picture (`diffusers`) |
| `cesium-engine[h3]` | MiniMax-H3 (video) | the text encoder and the mp4 muxer (`diffusers`, `transformers`, `av`) |

A server asked for a model whose extra is missing says so, and what to install, before it loads anything. `duplex` and `h3` cannot be installed into one environment: `moshi` pins a `huggingface_hub` older than the one `diffusers` needs. To use both, give each its own environment, or use the Docker image, which has every extra. This lesson needs only the base install.

### Faster model downloads (in mainland China)

The weights are on Hugging Face and are downloaded the first time a server starts. A direct connection from mainland China is slow; the hf-mirror mirror helps:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

`export` lasts only for the current terminal, so set it in the terminal that starts the server. To keep it set:

```bash
echo 'export HF_ENDPOINT=https://hf-mirror.com' >> ~/.bashrc
```

### What cesium serves

```bash
cesium models
```

It prints a table, one row a **pipeline**:

```text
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
```

The second column says what a **session** is on that pipeline: a conversation, an answer that is spoken, a call, a video. The table comes from one file in the code, `python/cesium/catalog.py`, a row a pipeline. The command line's choices, the message a server prints when it is ready and the table in the docs are all read from it.

### Starting a server

```bash
cesium serve Qwen/Qwen2.5-0.5B-Instruct
```

The argument is a Hugging Face repository or a local directory, and nothing else needs saying: cesium reads from the checkpoint what model it is and which pipeline serves it, and runs it on the devices the machine has. With CUDA it uses CUDA; without, it falls back to Apple's MPS, then to the CPU. The first line it prints says what it decided, in the form `cesium: <model> as llm on <devices>`, for example `on cuda (NVIDIA H100 80GB HBM3)` or `on cpu`.

It downloads the weights, loads them, warms up, and prints:

```text
  cesium 0.9.0 · Qwen/Qwen2.5-0.5B-Instruct
  Text: chat and completions · ready in 14 s · arena 20.3 GiB

  serves   http://localhost:8000/v1/chat/completions, http://localhost:8000/v1/completions
  try      curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
  play     python playground/app.py --api-base http://localhost:8000
  measure  cesium bench llm Qwen/Qwen2.5-0.5B-Instruct --url http://localhost:8000
  docs     https://justkyriecai.github.io/cesium/cookbook/llm/
```

Two things are worth noticing. Warming up is not optional: before the server listens, it runs a short prompt and a long one through the pipeline, so that the Triton kernels are compiled for the block sizes they will use and CUDA graphs are captured before the first session rather than during it. The first real request does not pay for a compiler. `arena 20.3 GiB` is the memory cesium set aside on the card, once: weights, the KV cache and every other per-session state are taken from it in pages, which Part II chapter 5 covers.

Closing this terminal stops the server. Leave it running and do the rest in a new terminal.

### Sending requests

Check that the server is up:

```bash
curl http://localhost:8000/health
```

It answers `{"status":"ok","sessions":0}`; `sessions` is how many sessions are open now.

Send a first chat request:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Introduce yourself in one sentence."}],
    "max_tokens": 128
  }'
```

If the JSON that comes back has the model's answer in it, it worked. The server has loaded one model, so the request may leave out `model`.

cesium's API is compatible with OpenAI's, so OpenAI's Python client works with it (`pip install openai`). This one streams, printing the answer as it is generated:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
model = client.models.list().data[0].id
stream = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

With a clone of cesium's source at hand, you can also start the playground in another terminal and talk to the server in a browser:

```bash
python playground/app.py --api-base http://localhost:8000
```

Open <http://localhost:7860>. The playground is a program of its own: it imports nothing of cesium and talks to the server only through the API, like any client. The page becomes what the model is: a conversation for a text model, a conversation that answers aloud for a model that speaks, a call for a full-duplex model. The repository's `examples/` also has one short program for each kind of model (`chat.py`, `spoken_chat.py`, `speech.py`, `image.py`, `video.py`, `realtime.py`).

### A look at the pipeline

cesium sees every model as a **pipeline**: some nodes, with streams between them. `cesium explain` loads no weights; it only prints the pipeline:

```bash
cesium explain llm
```

```text
lm       -> lm.text
outputs  lm.text
```

A text model has one node, `lm`, which writes one stream, `lm.text`, and the client reads that stream. Now a model that speaks:

```bash
cesium explain qwen3-omni
```

```text
thinker                      -> thinker.text, thinker.hidden
talker    <- thinker.hidden  -> talker.codes
code2wav  <- talker.codes    -> code2wav.audio
outputs   thinker.text, code2wav.audio
```

Three models, three nodes: the thinker writes text and also its hidden states; the talker reads the hidden states and writes speech codes; code2wav reads the codes and writes sound. The client reads the text and the sound together. A full-duplex call looks like this:

```bash
cesium explain personaplex
```

```text
inputs    mic
mimi_enc  <- mic             -> mimi_enc.codes
moshi     <- mimi_enc.codes  -> moshi.text, moshi.codes
mimi_dec  <- moshi.codes     -> mimi_dec.pcm
outputs   moshi.text, mimi_dec.pcm
```

There is one more line, `inputs mic`: no node writes the microphone's stream; the client sends it in, frame by frame, for as long as the call lasts.

Keep these three pictures in mind. All of Part II is about what these nodes and streams are as data structures in cesium, who decides which node runs next, and why this design keeps the sound on time.

### Measuring it

```bash
cesium bench llm Qwen/Qwen2.5-0.5B-Instruct --url http://localhost:8000
```

It drives the server with more and more sessions at once and reports the most this machine kept **on time**, with the familiar readings, TTFT and TPOT, read from the same records. Part I chapter 6 defines each reading. Without `--url` it starts a server of its own, and then also says where the time before the first token went and what a batch of each stepper costs. On a GPU, stop the server you started first: the second would find the card's memory taken.

### More models (optional)

These need data-center GPUs. Try them if you have the hardware; otherwise read along.

**A model that speaks.** Qwen3-Omni-30B-A3B was measured on two H100 80 GB, the thinker on the first card and the talker and code2wav on the second. It also runs on one large card (an H200). It needs the `omni` extra:

```bash
pip install 'cesium-engine[omni]'
cesium serve Qwen/Qwen3-Omni-30B-A3B-Instruct
```

Add `"modalities": ["text", "audio"]` to a request, and the answer comes back as both text and speech.

**A full-duplex call.** PersonaPlex-7B was measured on one H100 80 GB and needs the `duplex` extra. Its weights are gated: accept the license on its Hugging Face page first, then log in on the machine:

```bash
pip install 'cesium-engine[duplex]'
hf auth login
cesium serve nvidia/personaplex-7b-v1
```

A call comes over `/v1/realtime`, a WebSocket, or over `/v1/realtime/calls`, WebRTC, the wire a browser calls over. Open the playground and you can talk to it directly.

MiniCPM-o 4.5 is a call too, and it also sees what a camera shows, a second at a time. It needs the `minicpm-o` extra and was measured on one H200; the serve command is `cesium serve openbmb/MiniCPM-o-4_5`. The playground gives it the call page, but that page has not yet been run against this model in a browser.

### Common problems

**It started on `cpu` or `mps`**: the first line it printed names the device. On a machine with an NVIDIA GPU, this means torch cannot see the GPU:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

`False` with a CUDA version means the driver is the problem; `None` means a CPU-only build of torch was installed.

**`N GiB of weights do not fit what is left of cuda:0's arena`**: the arena takes 0.9 of the first device and 0.6 of the others by default, and the model is larger than that. Try `--gpu-memory-utilization 0.95` first; with two devices, `0.9,0.9`. cesium does not quantize models today, and does not split one language model over several cards.

**`CUDA out of memory` while starting**: the arena is one allocation, and the card did not have that much free, usually because another process holds memory there. Look with `nvidia-smi`, pick another card (`CUDA_VISIBLE_DEVICES=1`), or make `--gpu-memory-utilization` smaller.

**Minutes before it is ready**: the first time, it downloads the weights; then it loads them, captures CUDA graphs, and warms up, compiling the Triton kernels. The ready message gives the total time. Without a C compiler, the Triton compile fails.

**A 503**: nothing is wrong with the request; the server is full, and `error.code` says why: `sessions`, it holds as many sessions as it was told to (`--sessions`); `memory`, there is no memory for another session; `late`, one more session would make the open ones late; `closing`, the server is shutting down. cesium refuses a session rather than take one it cannot keep on time. Part II chapter 6 covers this.

**`address already in use`**: port 8000 is taken. Pick another, `cesium serve ... --port 8001`, and change the port in your requests too.

**The answers look wrong**: run every kernel on its torch reference and try again:

```bash
CESIUM_REFERENCE_KERNELS=1 cesium serve Qwen/Qwen2.5-0.5B-Instruct
```

If the answers are now right, the problem is in a kernel; if they are still wrong, it is in the model.

**Anything else**: in an issue, give the command you ran, the first line cesium printed (`cesium: <model> as <pipeline> on <devices>`) and the whole error message. The server's common problems are on the documentation's [When it does not work](../../serving/troubleshooting.md) page.

### Without an NVIDIA GPU

This lesson can be done on a Mac or a CPU. Part I is concepts only, and the mini cesium of Part II uses only the Python standard library; neither needs a GPU. Only the optional models at the end of this lesson and the benchmark numbers quoted in Part II need data-center GPUs. To reproduce them yourself, rent an H100 by the hour.
