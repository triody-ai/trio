# Troubleshooting

This page lists the messages cesium prints when it cannot do what was
asked, what each means, and what to do. A message that starts with
`cesium:` comes from the command line, printed instead of a traceback;
most of these appear before the server is up. The others come from a
running server.

## Starting a server

### `<model> is gated. Accept its license at https://huggingface.co/<model>, then log in ...`

The repository requires you to accept its terms (PersonaPlex does). Open
the link, accept the terms, then give this machine your token:

```bash
hf auth login        # or: export HF_TOKEN=hf_...
```

In Docker, pass the token through: `docker run -e HF_TOKEN ...`.

### `<model> is not a directory here, nor a model Hugging Face shows this machine`

The name is neither a local directory nor a repository you can access.
Check the spelling. A relative path is resolved from the directory you
ran the command in. If the repository is private, log in as above.

### `cannot reach Hugging Face, and <model> is not in this machine's cache`

The machine has no network access to the Hugging Face Hub, and the
weights were never downloaded here. Download them once on a machine with
network access, or copy the checkpoint over, and serve the directory:

```bash
hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir ./qwen
cesium serve ./qwen
```

A model already in the cache is served from it without network access.

### `cesium does not know how to serve <model> (its model_type is ...)`

cesium identifies a checkpoint by a file only its layout has, by the
`model_type` in its `config.json`, or by its name. This checkpoint
matched none of them. The message ends with the table of what cesium
serves.

- If the checkpoint is a fine-tune of a model in the table, published
  under its own name, name the pipeline:
  `cesium serve ./my-voice --pipeline orpheus`.
- If its architecture is not in the table, cesium has no stepper for it.
- `facebook/DiT-XL-2-256` holds pickled weights and cannot be served as
  it is. `cesium serve` prints the two commands that convert it and serve
  the result.

### `the <pipeline> pipeline needs <module>: pip install 'cesium-engine[<extra>]'`

Some models need packages that cesium does not install by default. Run
the command the message gives:

| Model | Extra |
|---|---|
| PersonaPlex | `pip install 'cesium-engine[duplex]'` |
| MiniCPM-o | `pip install 'cesium-engine[minicpm-o]'` |
| Qwen3-Omni, Qwen2.5-Omni | `pip install 'cesium-engine[omni]'` |
| Orpheus | `pip install 'cesium-engine[tts]'` |
| DiT | `pip install 'cesium-engine[dit]'` |
| MiniMax-H3 | `pip install 'cesium-engine[h3]'` |

### `N GiB of weights do not fit what is left of cuda:0's arena (M GiB in all)`

The model is larger than the arena on that device. The arena is a
fraction of the card: 0.9 on the first device and 0.6 on the others by
default. The message ends with two things to try, in order:

1. Give the arena more of the device ([Memory](deploy.md#memory)):
   `--gpu-memory-utilization 0.95`, or `0.9,0.9` for two devices.
2. Give the model a second device, if it can spread over two
   ([Devices](deploy.md#devices)); Qwen3-Omni can.

If neither works, use a larger card. cesium does not quantize a model to
make it fit, and does not split one language model over several devices.

### `CUDA out of memory` while starting

The arena is a single allocation of the size you asked for, and the card
did not have that much free. Another process is using memory on it; check
with `nvidia-smi`. Stop the other process, pick another card
(`CUDA_VISIBLE_DEVICES=1`), or ask for a smaller arena
(`--gpu-memory-utilization 0.5`).

If the error comes later, after the arena was allocated, the memory left
outside the arena was too small for the captured CUDA graphs and the
kernels' workspaces. Give the arena a little less.

A server of calls also uses memory outside the arena for every slot
(`--sessions`), whether a call is using the slot or not. PersonaPlex on an
H200 (140 GiB, with an arena of 125 GiB) uses this much outside the arena:

| `--sessions` | Outside the arena |
|---|---|
| 64 | 5 GiB |
| 128 | 8 GiB |
| 192 | 10 GiB |
| 256 | 14 GiB |

At 256 slots, less than a gigabyte is left: calls then fail with this
error at their first step, and the session log shows `"ended": "failed"`.
Ask for the number of slots the machine keeps on time
([how many](../cookbook/personaplex.md#how-many-sessions)), not more, or
give the arena less.

### It started on `cpu`, or on `mps`

The first line cesium prints says where the model runs:
`cesium: <model> as llm on cpu`. Without CUDA, cesium falls back to
Apple's MPS, then to the CPU. On a machine with a GPU, this means torch
cannot see the GPU:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

`False` with a CUDA version means a driver problem. `None` as the version
means a CPU-only build of torch is installed. A CPU is fine for a small
text model and too slow for the others.

### It takes minutes to become ready

Loading reads the weights, and downloads them the first time. The server
then warms up before it starts listening, so that kernels are compiled
and CUDA graphs captured before the first session rather than during it.
A server that answers in text runs one short prompt and one long prompt
through its pipeline. The ready message shows how long startup took.

The fast kernels are written in Triton, which compiles them on the
machine and needs a C compiler (`gcc` or `clang`) to do so. To rule out
the kernels when an answer looks wrong, run on the torch reference
kernels:

```bash
CESIUM_REFERENCE_KERNELS=1 cesium serve <model>
```

## Requests

A request the server cannot do as asked gets a 400 whose `error.message`
says what to change. [The API reference](api.md) lists the messages by
endpoint; the ones below need more explanation.

### `prompt (N) plus max_tokens (M) exceeds the context of L`

The prompt and the requested answer length together do not fit the
model's context. Ask for fewer tokens, or shorten the prompt. A request
without `max_tokens` gets 256 tokens, or as many as the context has room
for, so it gets this error only when its prompt alone fills the context.

### `<model> does not speak` / `<model> takes no clips or images`

The request asked a text model for audio, or sent it a clip or a picture.
Spoken answers need an omni model (Qwen3-Omni, Qwen2.5-Omni); clips and
pictures as input need Qwen2.5-Omni.

### `stop strings cannot cut speech`

A spoken answer cannot be cut at a string: by the time the string
appears, the words before it are already being spoken. Remove `stop`, or
ask for text only.

### ``this server makes t2va and fl2va; ref2va is served by `cesium serve --ref2va` ``

MiniMax-H3's reference task (ref2va) uses its own transformer, so one
server serves either ref2va or the other two tasks, not both.

### A 503: `the server holds as many sessions as it was told to, and all are taken`

The request is fine: the server is full, and refused the session rather
than accept one it could not keep on time.
[Refused sessions](api.md#refused-sessions) lists the other reasons and
what a client should do. To take more sessions on this server, raise
`--sessions` after measuring that the machine holds them; see
[Concurrent sessions](deploy.md#concurrent-sessions).

## Calls

### The page shows no microphone prompt, or the call never starts

A browser gives a page the microphone only on `localhost` or over HTTPS.
Opening the [playground](../get_started/playground.md) by its machine's
address over plain HTTP does not work. Forward its port
(`ssh -N -L 7860:localhost:7860 host`) and open `http://localhost:7860`,
or put it behind HTTPS.

### The audio breaks up as calls are added

Frames are late: the machine has more calls than it can keep on time.
Measure it, and serve fewer calls (`--sessions`):

```bash
cesium bench personaplex --url http://localhost:8000
```

The steppers' Python needs CPU cores next to the GPU. In a container with
too few cores, every Mimi batch ran three times slower; the measured runs
had eight cores.

### The socket closes with code 1013, after an `error`

The server refused the call at admission, and `error.code` gives the
reason ([A call's errors](api.md#a-calls-errors)). The open calls are not
affected. Try again, or try another server. To take more calls on this
server, see [Concurrent sessions](deploy.md#concurrent-sessions).

### The socket closes with code 1008

The close reason says why.

If the socket closes as soon as it opens, either the server has no
full-duplex model (`/v1/realtime` is served for PersonaPlex and
MiniCPM-o), or the server requires a key the client did not send
([Network and authentication](deploy.md#network-and-authentication)). If
the handshake itself fails (HTTP 403), the server is a MiniMax-H3 server,
which has no calls.

If the socket closes with 1008 during a call, the server ended the call
for one of two reasons. Either the client sent no audio for
`--idle-timeout` seconds, and received an `idle` error first; or the
client stopped reading the model's output, and received no error
([A call's errors](api.md#a-calls-errors)).

### A call from a browser stutters

The playground shows, under the Call button, which transport the call
uses. If it says WebSocket, the browser found no UDP path to the server
and the call runs over TCP, which falls behind on a lossy path
([why](api.md#v1realtimecalls)). The server's session log counts the
ticks the call missed because of this as `slipped`. Give the server a UDP
path: open UDP to it, or start it with a reachable TURN relay
([A way to the server](api.md#a-way-to-the-server)).

If it says WebRTC and the call still stutters, the readings next to it
show why: a path that loses packets, or one with so much jitter that the
browser buffers a lot of audio to absorb it.

## Reporting a problem

Include the command you ran, the first line cesium printed
(`cesium: <model> as <pipeline> on <devices>`), and the full message.
Issues are at <https://github.com/justkyriecai/cesium/issues>.
