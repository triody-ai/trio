# When it does not work

What cesium says when it cannot do what was asked, and what to do. An
error that starts with `cesium:` is the command line's own, said in
place of a traceback: most come before the server is up. The rest come
from a running server.

## Starting a server

### `<model> is gated. Accept its license at https://huggingface.co/<model>, then log in ...`

The repository asks you to accept its terms (PersonaPlex does). Open the
link, accept, then give this machine your token:

```bash
hf auth login        # or: export HF_TOKEN=hf_...
```

In Docker, pass the token through: `docker run -e HF_TOKEN ...`.

### `<model> is not a directory here, nor a model Hugging Face shows this machine`

The name is neither a directory nor a repository you can see. Check the
spelling. A relative path is taken from where you ran the command. If the
repository is private, log in as above.

### `cannot reach Hugging Face, and <model> is not in this machine's cache`

There is no network to the hub and the weights were never downloaded
here. Download once with a network, or copy the checkpoint over and serve
the directory:

```bash
hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir ./qwen
cesium serve ./qwen
```

A model already in the cache is served from it without a network.

### `cesium does not know how to serve <model> (its model_type is ...)`

cesium tells what a checkpoint is from a file only its layout has, the
`model_type` in its `config.json`, or its name, and this one matched
nothing. The message ends with the table of what cesium serves.

- If it is a fine-tune of a model in the table under a name of its own,
  say which: `cesium serve ./my-voice --pipeline orpheus`.
- If its architecture is not in the table, cesium has no stepper for it.
- `facebook/DiT-XL-2-256` itself holds pickled weights and is not served
  as it is: `cesium serve` says the two commands that convert it and serve
  what they wrote.

### `the <pipeline> pipeline needs <module>: pip install 'cesium-engine[<extra>]'`

Some models need a package cesium alone does not install. Run the command
the message gives:

| Model | Extra |
|---|---|
| PersonaPlex | `pip install 'cesium-engine[duplex]'` |
| MiniCPM-o | `pip install 'cesium-engine[minicpm-o]'` |
| Qwen3-Omni, Qwen2.5-Omni | `pip install 'cesium-engine[omni]'` |
| Orpheus | `pip install 'cesium-engine[tts]'` |
| DiT | `pip install 'cesium-engine[dit]'` |
| MiniMax-H3 | `pip install 'cesium-engine[h3]'` |

### `N GiB of weights do not fit what is left of cuda:0's arena (M GiB in all)`

The model is larger than the arena on that device, which is a fraction
of the card: 0.9 on the first device and 0.6 on the others by default.
The message ends with the two things to try, in order: give the arena
more of the device ([Memory](deploy.md#memory):
`--gpu-memory-utilization 0.95`, or for two devices `0.9,0.9`), or give
the model a second device where it spreads over two
([Devices](deploy.md#devices): Qwen3-Omni does). Failing both, use a
larger card: cesium does not quantize a model to make it fit, and does
not split one language model over devices.

### `CUDA out of memory` while starting

The arena is one allocation of the size you asked for, and the card did
not have that much free. Something else holds memory there: look with
`nvidia-smi`. Stop the other process, pick another card
(`CUDA_VISIBLE_DEVICES=1`), or ask for a smaller arena
(`--gpu-memory-utilization 0.5`).

If it comes later, after the arena was made, the memory left outside the
arena was too little for the captured graphs and the kernels' workspaces:
give the arena a little less.

A server of calls takes some of that memory for every slot
(`--sessions`), whether a call is in it or not. PersonaPlex on an H200
(140 GiB, an arena of 125) holds 5 GiB outside the arena with 64 slots,
8 with 128, 10 with 192 and 14 with 256, which leaves under a gigabyte:
its calls then fail with this error at their first step, and the session
log says `"ended": "failed"`. Ask for the slots the machine keeps on
time ([how many](../cookbook/personaplex.md#how-many-sessions)), not for
more, or give the arena less.

### It started on `cpu`, or on `mps`

The first line cesium prints says where the model is going:
`cesium: <model> as llm on cpu`. Without CUDA it falls back to Apple's
MPS, then to the CPU. On a machine with a GPU this means torch cannot see
it:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

`False` with a CUDA version means the driver; `None` means a CPU-only
build of torch was installed. A CPU is fine for a small text model and
too slow for the rest.

### It takes minutes to say it is ready

Loading reads the weights (the first time, it downloads them). Then the
server warms up before it listens, so that kernels are compiled and CUDA
graphs captured before the first session, not during it: a server that
answers in text runs a short prompt and a long one through its pipeline.
The time is in the ready message.

The fast kernels are written in Triton, which compiles them on the
machine and needs a C compiler to do it (`gcc` or `clang`). To rule the kernels out when an answer looks wrong, run
on the torch references:

```bash
CESIUM_REFERENCE_KERNELS=1 cesium serve <model>
```

## Requests

A request refused for what it asks gets a 400 whose `error.message`
says what to change. [The API reference](api.md) lists the messages by
endpoint; these are the ones that need more said.

### `prompt (N) plus max_tokens (M) exceeds the context of L`

The prompt and the answer you asked for do not fit the model's context
together. Ask for fewer tokens, or shorten the prompt. A request that
names no `max_tokens` gets 256 tokens, or as many as the context has
room for, and meets this only when its prompt alone fills the context.

### `<model> does not speak` / `<model> takes no clips or images`

The request asked a text model for audio, or gave it a clip or a picture.
Spoken answers need an omni model (Qwen3-Omni, Qwen2.5-Omni); clips and
pictures in need Qwen2.5-Omni.

### `stop strings cannot cut speech`

A spoken answer cannot be cut at a string: by the time the string is
seen, the words before it are already being said. Drop `stop`, or ask for
text alone.

### ``this server makes t2va and fl2va; ref2va is served by `cesium serve --ref2va` ``

MiniMax-H3's reference task has a transformer of its own. A server makes
one or the other.

### A 503: `the server holds as many sessions as it was told to, and all are taken`

Nothing is wrong with the request: the server is full, and said so
rather than take a session it could not keep on time.
[Refused at the door](api.md#refused-at-the-door) has the other reasons
and what a client does; to take more on this server, give it more
(`--sessions`), having measured that the machine holds them:
[Sessions at once](deploy.md#sessions-at-once).

## Calls

### The page shows no microphone prompt, or the call never starts

A browser gives a page the microphone only on `localhost` or over HTTPS.
Reaching the [playground](../get_started/playground.md) by its machine's
address over plain HTTP will not do: forward its port
(`ssh -N -L 7860:localhost:7860 host`) and open `http://localhost:7860`,
or put it behind HTTPS.

### The audio breaks up as calls are added

Frames are late: the machine is past what it holds on time. Measure it,
and serve fewer calls (`--sessions`):

```bash
cesium bench personaplex --url http://localhost:8000
```

The steppers' Python needs CPU cores beside the GPU. A container short of
cores ran every Mimi batch three times slower; the measured runs had
eight.

### The socket closes with code 1013, after an `error`

The server refused the call at its door, and `error.code` says why
([A call's errors](api.md#a-calls-errors)). The calls that are open are
untouched. Try again, or try another server; to take more on this one,
see [Sessions at once](deploy.md#sessions-at-once).

### The socket closes with code 1008

The close's reason says which. Closed as soon as it opens: the server
has no full-duplex model (`/v1/realtime` is served for PersonaPlex and
MiniCPM-o), or it asks for a key the client did not send
([Where it listens](deploy.md#where-it-listens)). A handshake that fails
outright (HTTP 403) is a MiniMax-H3 server, which has no calls.

Closed with 1008 during a call: the server ended it. Either the line
sent no audio for `--idle-timeout` seconds, and was told `idle` first;
or the client stopped reading what the model said, and was not told
([A call's errors](api.md#a-calls-errors)).

### A call from a browser stutters

The playground says under the Call button which wire the call is on. If
it says WebSocket, the browser found no way to the server over UDP, and
the call is over TCP ([why that is late](api.md#v1realtimecalls)): the
server's session log counts the beats the call missed for it as
`slipped`. Give the server a way over UDP: open UDP to it, or start it
with a TURN relay that can be reached
([A way to the server](api.md#a-way-to-the-server)).

If it says WebRTC and still stutters, the reading beside it says why: a
path that loses packets, or one whose jitter the browser holds a lot of
audio to ride out.

## Asking for help

Say what you ran, the first line cesium printed (`cesium: <model> as
<pipeline> on <devices>`), and the whole message. Issues are at
<https://github.com/justkyriecai/cesium/issues>.
