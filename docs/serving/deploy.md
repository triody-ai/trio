# Fitting a machine

`cesium serve <model>` needs nothing else on a machine it fits. This page
is what to say when you want it another way: which devices, how much of
each, how many calls, and how to find out what the machine holds.

```bash
cesium serve <model> [--device ...] [--gpu-memory-utilization ...] [--host ...] [--port ...]
```

`<model>` is a Hugging Face repository or a directory. `cesium models`
lists what cesium serves and a model to try each with.

## Devices

Unless told, cesium takes the machine's GPUs, as many as the model
spreads over, starting from the first:

| Model | Devices it takes |
|---|---|
| Text models, Qwen2.5-Omni, PersonaPlex, Orpheus, DiT | one |
| Qwen3-Omni | two, when the machine has them: the thinker on the first, the talker and code2wav on the second |
| MiniMax-H3 | all of them: the transformer and the decoder split over every one |

Without CUDA it uses Apple's MPS if there is one, and the CPU otherwise.
A CPU is enough for a small text model and for trying things out; the
other models want a GPU.

`CUDA_VISIBLE_DEVICES` chooses which GPUs cesium sees, and `--device`
which of those it uses:

```bash
CUDA_VISIBLE_DEVICES=2,3 cesium serve Qwen/Qwen3-Omni-30B-A3B-Instruct
cesium serve Qwen/Qwen3-Omni-30B-A3B-Instruct --device cuda:0,cuda:1
cesium serve Qwen/Qwen3-Omni-30B-A3B-Instruct --device cuda:0       # all of it on one card
cesium serve Qwen/Qwen2.5-0.5B-Instruct --device cpu
```

With several devices, the first stepper of the pipeline (the thinker) is
on the first and the rest share the last.

## Memory

Each device has one arena, and everything a model keeps there is pages in
it: weights, KV cache, latents, the vectors one model hands another.
There is no memory to divide between a model's stages, so there is one
knob, the size of each device's arena:

```bash
cesium serve <model> --gpu-memory-utilization 0.9       # a fraction of the device
cesium serve <model> --gpu-memory-utilization 40G       # or bytes
cesium serve <model> --gpu-memory-utilization 0.9,0.6   # a value a device, in order
```

The default is `0.9,0.6`: the first device gives its arena 0.9 of its
memory and every other 0.6. The last value holds for the devices after
it. `--memory` is the same flag.

What is left outside the arena is for CUDA itself, the captured graphs and
the kernels' workspaces. If another process holds part of the card, give
the arena less. If the weights do not fit, cesium says so and stops; see
[When it does not work](troubleshooting.md).

A session whose input is whole (a prompt, a chat) takes its pages as it
runs, and waits when there are none. A running session that cannot grow
preempts the one admitted last, whose pages are freed and computed again
later.

## Sessions at once

A server keeps the sessions it has on time, and refuses the one it could
not: a session is let in at the door, or told why not, and one that is
refused changes nothing for the ones that are open. Refused, a request
gets a 503 and a call an `error` and a close with code 1013; both say why
in a word ([the API](api.md#refused-at-the-door)). The answer to each is
another server, or this one a little later.

| Reason | The door refuses when |
|---|---|
| `sessions` | As many sessions are open as `--sessions` says. |
| `memory` | A call's memory is not there. |
| `late` | With the call, the calls that are open would be late. |

`--sessions` is how many sessions may be open at once:

```bash
cesium serve Qwen/Qwen3-Omni-30B-A3B-Instruct --sessions 32
cesium serve nvidia/personaplex-7b-v1 --sessions 128
```

Unless said, a server takes as many as come. A full-duplex model sets a
slot aside for every call at startup, so it has a number always: 64
unless said. [`cesium bench`](#how-many-sessions-the-machine-holds) finds
the number a machine keeps on time.

The other two reasons need no flag, and are for calls: a session the
world is still feeding, a microphone that stays open. Such a session
cannot wait for what it needs as a prompt can, so it is let in only with
it:

- **Memory.** A call's memory has a bound, the model's context, and all
  of it is counted at the door with all that the open calls may still
  take. A call that is let in is never short of memory for another's
  sake, and never preempted. A call may last as long as it likes, so the
  bound is a whole context: for PersonaPlex 2.7 minutes of KV, about a
  gigabyte. A server that says how long a call may last
  (`--max-session-seconds`) owes a call only that much, and holds more
  of them: a call of a minute is a third of the memory.
- **Time.** The calls of a frame time are one batch, and a batch that
  takes longer than a frame time falls further behind at every frame. The
  server learns what a step costs as it runs, and refuses the call with
  which a round of steps would no longer fit. This is the machine out of
  time, which can be foreseen; a step that stalls cannot. Nor is a batch
  much larger than any the server has run foreseen well: calls that come
  one after another are each one more than it has run, but of 128 that
  came at once to an H200 with 64 talking, it let in between 43 and 117
  from one run to the next. So set `--sessions` to what `cesium bench`
  measured and leave this as the net under it.

### How long a call may hold its slot

A call holds a slot while it is open, and three kinds held theirs for
nobody. Each is ended, and what ends it is [said to it](api.md#a-calls-errors)
where it is there to hear:

| | Default | |
|---|---|---|
| `--idle-timeout` | 300 s | A line that sends no audio this long is hung up on. 0: any. |
| `--max-session-seconds` | none | A call that has lasted this long is told, and hung up on once the model has been heard out. A call is then let in with the memory of that long and no more, so a server of short calls holds more of them. |
| (no flag) | 2 s | A call that leaves this much of what the model said unread has stopped listening, and is let go of. |

`--max-num-batched-tokens` (8192 by default) is how many tokens one batch
of a language model may hold, as in vLLM.

## A fine-tune under a name of its own

cesium tells what a checkpoint is from the checkpoint: a file only its
layout has, the `model_type` in its `config.json`, or its name. A
checkpoint it cannot tell, or tells wrongly, is served as you say:

```bash
cesium serve ./my-voice --pipeline orpheus
```

`cesium models` lists the pipelines.

## Where it listens

`--host` (0.0.0.0 by default) and `--port` (8000). Unless told, the
server asks for no key and speaks plain HTTP.

```bash
cesium serve <model> --api-key "$KEY"                               # or CESIUM_API_KEY in the environment
cesium serve <model> --ssl-keyfile key.pem --ssl-certfile cert.pem
```

With `--api-key`, everything under `/v1` is asked for with it
(`Authorization: Bearer <key>`, which is what OpenAI's clients send as
`api_key`), and is a 401 without. The probes and `/metrics` are not under
`/v1` and ask for none: what watches a server is not what uses it. It is
one key for the whole server, a lock on a door that is not on the open
internet; who may come in, how often, and what each may do are
[a gateway's](production.md#what-a-gateway-is-for). With the two `--ssl`
flags the server speaks HTTPS, and calls are `wss://`.

The [playground](../get_started/playground.md) listens on a port of its
own (7860), and carries the server's key for its pages
(`python playground/app.py --api-key`); a browser gives a page the
microphone only on `localhost` or over HTTPS, so its page for a
full-duplex model needs one of the two. `cesium bench --url` reads the
key from `CESIUM_API_KEY`.

`GET /health` answers once the model is loaded and warm.

## Stopping a server

A server told to stop (`SIGTERM`, or Ctrl-C) does not drop the sessions
it has. It shuts its door first, and waits for them:

1. It opens nothing more: a session that comes is refused, `closing`, and
   [`/ready`](api.md#ready) is a 503, so a balancer sends no one.
2. Every call is told how long it has (`closing_ms`,
   [the API](api.md#when-the-server-leaves)).
3. The sessions that are open run to their end, for at most
   `--shutdown-timeout` seconds: 30 unless said.
4. A call still open then is told it is over and its socket is closed
   (1001); the process ends, with status 0.

```bash
cesium serve nvidia/personaplex-7b-v1 --shutdown-timeout 300   # five minutes for calls to finish
cesium serve Qwen/Qwen2.5-0.5B-Instruct --shutdown-timeout 0   # go at once
```

It goes as soon as the last session has ended, not when the time is up.
Told a second time, it goes now. A call cut off by the timeout is cut
off; to let calls finish, give them as long as a call may last, and tell
whatever stops the process to wait that long before it kills it.

A server whose engine has stopped does not wait, since no session of its
will end: it says why, and the process ends with a status that is not 0,
so that whatever restarts processes restarts it.

## Docker

```bash
docker run --gpus all -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface -e HF_TOKEN \
  ghcr.io/justkyriecai/cesium serve Qwen/Qwen2.5-0.5B-Instruct
```

The volume keeps downloaded weights between runs. `-e HF_TOKEN` passes
your token through for gated models. What follows the image name is the
`cesium` command line.

## How many sessions the machine holds

`cesium bench` answers it. It starts the server as `cesium serve` would,
drives it over real HTTP with a workload that has a clock, and searches
for the most sessions that stay on time:

```bash
cesium bench llm                                   # the pipeline's usual model
cesium bench llm Qwen/Qwen2.5-1.5B-Instruct        # or one you name
cesium bench personaplex --url http://localhost:8000   # a server already running
```

It prints one line, and why:

```text
Qwen/Qwen2.5-0.5B-Instruct · NVIDIA L4 · 186 sessions on time (chat; 176 tight, 192 loose)
```

A session is on time when every position of its output came by the time
its clock said: a token, a chunk of audio, a frame of a call. The three
numbers are the same run read at three tolerances.

| Flag | |
|---|---|
| `--url` | Measure a server already running, cesium's or any engine's that speaks the same API, instead of starting one. |
| `--workload` | A name from `cesium/bench/workloads` (`chat`, `spoken-chat`, `speech`, `image`, `call`, `call-spread`, `call-hour`, `barge-in`), or a file. |
| `--most` | Stop looking for capacity here. 256 by default. |
| `--levels 1,32,64` | Run these numbers of sessions instead of searching. |
| `--repeats` | Run every level this many times. |
| `--out result.json` | Write the records, the readings, the workload's hash, the commit and the hardware. |
| `--warmed` | The server at `--url` has answered already: send no session to warm it. |
| `--device` | As for `serve`. |

Pipelines with a workload: `llm`, `qwen3-omni`, `qwen-omni`,
`personaplex`, `orpheus`, `dit`. Numbers are single runs unless you ask
for repeats; differences under about 10% are noise.
