# Fitting a machine

On a machine the model fits, `cesium serve <model>` needs no flags. This
page covers the flags for everything else: which devices to use, how much
memory to give each, how many sessions to accept, and how to measure what
the machine can hold.

```bash
cesium serve <model> [--device ...] [--gpu-memory-utilization ...] [--host ...] [--port ...]
```

`<model>` is a Hugging Face repository or a local directory.
`cesium models` lists the pipelines cesium serves and a model to try each
with.

## Devices

By default cesium uses the machine's GPUs, starting from the first, as
many as the model can spread over:

| Model | Devices it uses |
|---|---|
| Text models, Qwen2.5-Omni, PersonaPlex, MiniCPM-o, Orpheus, DiT | one |
| Qwen3-Omni | two, when the machine has two: the thinker on the first, the talker and code2wav on the second |
| MiniMax-H3 | all of them: the transformer and the decoder are split over every device |

Without CUDA, cesium uses Apple's MPS if it is available, and the CPU
otherwise. A CPU is enough for a small text model and for trying things
out; the other models need a GPU.

`CUDA_VISIBLE_DEVICES` chooses which GPUs cesium can see, and `--device`
chooses which of those it uses:

```bash
CUDA_VISIBLE_DEVICES=2,3 cesium serve Qwen/Qwen3-Omni-30B-A3B-Instruct
cesium serve Qwen/Qwen3-Omni-30B-A3B-Instruct --device cuda:0,cuda:1
cesium serve Qwen/Qwen3-Omni-30B-A3B-Instruct --device cuda:0       # all of it on one card
cesium serve Qwen/Qwen2.5-0.5B-Instruct --device cpu
```

With several devices, the first stepper of the pipeline (the thinker)
runs on the first device and the other steppers share the last one.

## Memory

Each device has one arena: a single allocation, made at startup, that
holds everything the model keeps on that device as pages. Weights, KV
cache, latents and the hidden states one model hands to another are all
pages in it. Because no memory is divided between a model's stages, there
is one setting, the size of each device's arena:

```bash
cesium serve <model> --gpu-memory-utilization 0.9       # a fraction of the device
cesium serve <model> --gpu-memory-utilization 40G       # or bytes
cesium serve <model> --gpu-memory-utilization 0.9,0.6   # one value per device, in order
```

The default is `0.9,0.6`: the first device gives 0.9 of its memory to its
arena, and every other device gives 0.6. The last value applies to all
remaining devices. `--memory` is an alias for the same flag.

The memory outside the arena is for CUDA itself, the captured CUDA
graphs and the kernels' workspaces. If another process uses part of the
card, give the arena less. If the weights do not fit, cesium says so and
stops; see [Troubleshooting](troubleshooting.md).

A session whose input is complete when it opens (a prompt, a chat) takes
pages as it runs, and waits when none are free. When a running session
needs more pages and there are none, the scheduler preempts the most
recently admitted session: it frees that session's pages and recomputes
them later.

## Concurrent sessions

A server keeps every session it accepts on time. When it cannot do that
for a new session, it refuses it with a one-word reason.
[Refused sessions](api.md#refused-sessions) lists the reasons and what the
client receives. This section explains what decides each one.

`--sessions` sets how many sessions may be open at once. One more is
refused with `sessions`:

```bash
cesium serve Qwen/Qwen3-Omni-30B-A3B-Instruct --sessions 32
cesium serve nvidia/personaplex-7b-v1 --sessions 128
```

By default a server has no limit. A full-duplex model sets aside a slot
for every call at startup, so it always has a limit: 64 by default.
[`cesium bench`](#measuring-capacity) finds how many sessions a machine
keeps on time.

The other two reasons, `memory` and `late`, have no flag and apply only
to calls. A call is a session that keeps receiving input from the world,
like a microphone that stays open. It cannot wait for resources the way a
prompt can, so the server admits it only if the resources are there:

- **Memory.** A call's memory is bounded by the model's context. At
  admission, the server counts that whole bound together with everything
  the open calls may still take. An admitted call is therefore never
  short of memory because of another call, and is never preempted. Since
  a call may last as long as it likes, the bound is a full context: for
  PersonaPlex, 2.7 minutes of KV cache, about a gigabyte. A PersonaPlex
  server that limits call length (`--max-session-seconds`) reserves only
  that much per call and holds more calls: a one-minute limit reserves a
  third of the memory.
- **Time.** The calls of one frame time run as one batch. A batch that
  takes longer than a frame time falls further behind with every frame.
  The server learns the cost of a step as it runs, and refuses a call
  that would make a round of steps no longer fit in a frame time. This
  catches a machine that is running out of time, which can be predicted;
  it cannot catch a step that stalls. The prediction comes from the
  batches the server has already run, which works when calls arrive one
  at a time and each adds one more than the server has run. So set
  `--sessions` to what `cesium bench` measured, and treat this check as a
  safety net below it.

### Call timeouts

A call holds its slot while it is open, so the server limits how long a
slot can be held without use:

| Flag | Default | Meaning |
|---|---|---|
| `--idle-timeout` | 300 s | How long a call may send no audio. 0 means no limit. |
| `--max-session-seconds` | no limit | How long a call may last. |

A call that leaves two seconds of the model's output unread is treated as
no longer listening. Each of these calls is ended;
[A call's errors](api.md#a-calls-errors) says what the client is told and
how its socket closes.

`--max-num-batched-tokens` (alias `--max-tokens`, 8192 by default) is the
most tokens one batch of a language model may hold, as in vLLM.

## Choosing the pipeline

cesium tells what a checkpoint is from the checkpoint itself: a file only
its layout has, the `model_type` in its `config.json`, or its name. If
cesium cannot tell, or tells wrongly (a fine-tune under a name of its
own, for example), name the pipeline:

```bash
cesium serve ./my-voice --pipeline orpheus
```

`cesium models` lists the pipelines.

## Network and authentication

`--host` defaults to 0.0.0.0 and `--port` to 8000. By default the server
asks for no key and serves plain HTTP.

```bash
cesium serve <model> --api-key "$KEY"                               # or CESIUM_API_KEY in the environment
cesium serve <model> --ssl-keyfile key.pem --ssl-certfile cert.pem
```

With `--api-key`, every request under `/v1` must carry the key as
`Authorization: Bearer <key>`, which is what OpenAI's clients send as
`api_key`. A request without it gets a 401, and a call's socket is closed
with code 1008 and the reason. The probes and `/metrics` are not under
`/v1` and need no key, so monitoring does not need the clients'
credentials. The key is one key for the whole server, meant for a server
that is not on the open internet. Per-user access, rate limits and
permissions belong to [a gateway](production.md#what-cesium-leaves-to-a-gateway).
With both `--ssl` flags, the server serves HTTPS, and calls use `wss://`.

The [playground](../get_started/playground.md) listens on its own port
(7860) and passes the server's key for its pages
(`python playground/app.py --api-key`). A browser gives a page the
microphone only on `localhost` or over HTTPS, so the playground's
full-duplex page needs one of the two. `cesium bench --url` reads the key
from `CESIUM_API_KEY`.

## Stopping a server

When a server is told to stop (`SIGTERM`, or Ctrl-C), it does not drop
its open sessions. It stops admitting new ones first, then waits for the
open ones:

1. It opens no new sessions: a new session is refused with `closing`, and
   [`/ready`](api.md#ready) returns 503, so a balancer sends no more.
2. It tells every call how long it has (`closing_ms`, see
   [Server shutdown](api.md#server-shutdown)).
3. The open sessions run to their end, for at most `--shutdown-timeout`
   seconds (30 by default).
4. Any call still open then is told it is over, and its socket is closed
   with code 1001. The process exits with status 0.

```bash
cesium serve nvidia/personaplex-7b-v1 --shutdown-timeout 300   # five minutes for calls to finish
cesium serve Qwen/Qwen2.5-0.5B-Instruct --shutdown-timeout 0   # exit at once
```

The server exits as soon as the last session has ended, without waiting
for the timeout. A second signal makes it exit immediately. Calls still
open at the timeout are cut off. To let calls finish, set the timeout to
the longest a call may last, and configure whatever stops the process to
wait that long before killing it.

A server whose engine has stopped does not wait, since none of its
sessions will end. It prints the reason and exits with a non-zero status,
so a process supervisor restarts it.

## Docker

```bash
docker run --gpus all -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface -e HF_TOKEN \
  ghcr.io/justkyriecai/cesium serve Qwen/Qwen2.5-0.5B-Instruct
```

The volume keeps downloaded weights between runs. `-e HF_TOKEN` passes
your Hugging Face token through, for gated models. The arguments after
the image name are the `cesium` command line.

## Measuring capacity

`cesium bench` measures how many sessions a machine keeps on time. It
starts the server as `cesium serve` would, sends it a workload with a
clock over real HTTP, and searches for the largest number of sessions
that all stay on time:

```bash
cesium bench llm                                   # the pipeline's usual model
cesium bench llm Qwen/Qwen2.5-1.5B-Instruct        # or one you name
cesium bench personaplex --url http://localhost:8000   # a server already running
```

It prints one line for every number of sessions it tries, then the
result:

```text
Qwen/Qwen2.5-0.5B-Instruct · 1x NVIDIA L4 · 186 sessions on time (chat; 176 tight, 192 loose)
```

A session is on time when every position of its output arrived by the
time its clock gave it: a token, a chunk of audio, a frame of a call. The
three numbers are the same run read at three tolerances. Below the
result, the report explains it: each stream's time to its first position
and between positions, and, when `cesium bench` started the server
itself, where a single session's time to first position went, the number
a replay of the run predicts, and the cost of a batch of each stepper.

`cesium bench --help` lists the flags and the pipelines it can measure.
`--workload` takes a file, or the name of one in `cesium/bench/workloads`:
`chat`, `spoken-chat`, `speech`, `image`, `call`, `call-spread`,
`call-hour`, `barge-in`. Results are single runs unless you ask for
repeats (`--repeats`); differences under about 10% are noise.
