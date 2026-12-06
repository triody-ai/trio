# In production

A server in production is one of several, behind something that sends it
sessions, watched by something that restarts it. This page is what cesium
owes those layers, and how to read it: one sentence, kept on every server
whatever it serves.

> **On time, or refused.** A session a server lets in is kept on time. One
> it could not keep is refused at the door, with the reason, and the ones
> that are open do not hear of it.

Everything below follows from it. Who is let in is decided at one place,
the door. What is late is counted, where anyone can see. Whether the door
is open is a question with an answer. A server that is leaving shuts the
door and waits for the sessions inside.

## The door

A server refuses the session it could not keep, and says why in a word.
[The API](api.md#refused-at-the-door) has the reasons and what a client
sees; [Sessions at once](deploy.md#sessions-at-once) has what decides
each and how to set the number.

A refusal is the system working: the client, or the balancer before the
server, tries another server.

## Watching a server

### The one number

```text
cesium:positions_late_total{stream="mimi_dec.pcm"} 0
```

What the server handed over after its time: a frame of a call, a chunk of
a spoken answer. It is what a server is for, and the one number to alarm
on. Beside it is `cesium:positions_total`, what it handed over in all, so
the two divide.

A stream has a time for each of its positions when it has a clock: a
call's frames, a spoken answer's samples, a video given a deadline. Text
nobody is listening to has none, and is counted without being judged.

### /metrics

`GET /metrics`, in Prometheus' format, on every server. The rest of it
says why the one number is what it is.

| Metric | |
|---|---|
| `cesium:sessions` | Sessions open now. |
| `cesium:sessions_free` | How many more the door would let in by their number: what to scale on. Not there when the server takes as many as come. |
| `cesium:sessions_opened_total` | Sessions the door let in. |
| `cesium:sessions_refused_total{reason}` | Sessions it did not, by [its reason](deploy.md#sessions-at-once): `sessions`, `memory`, `late`, `closing`. |
| `cesium:sessions_closed_total{how}` | Sessions over, by how: `finished`, `failed`, `aborted` (the client went), and the server's own reasons for ending a call: `idle`, `slow`, and `late`, a call the door let in whose prompt the server found no time to read while its line rang. Such a call was told `late` as one refused at the door is, and is counted here, opened and closed, not among the refused. |
| `cesium:positions_total{stream}` | Elements handed over, by the stream a client reads them on. |
| `cesium:positions_late_total{stream}` | Those handed over after their time. |
| `cesium:lateness_seconds{stream}` | A histogram: how long after its time. On time is 0, the first bucket. |
| `cesium:first_position_seconds{stream}` | A histogram: from a session's opening to its first element. A first token, a first frame, the first clip of a video. |
| `cesium:step_seconds{stepper}` | A histogram: what a batch of a stepper took. |
| `cesium:batch_size{stepper}` | A histogram: the steps in a batch. |
| `cesium:arena_bytes{device}`, `cesium:arena_used_bytes{device}` | A device's arena, and what of it is held: weights, and the sessions' pages. |
| `cesium:preemptions_total` | Running sessions whose pages were taken for an older one. On a server of calls it stays 0: a call is let in with its memory. |

An element of several positions, a chunk of audio, is one, and is as late
as its first position, as [`cesium bench`](deploy.md#how-many-sessions-the-machine-holds)
reads it. Late is judged when the engine hands an element over, against
the time its clock gives it: the wire to the client is not in it.

Everything is counted where the scheduler already is and read in one
call, so a scrape costs the sessions nothing.

Reading them together:

- `positions_late_total` rising with `sessions` near what the machine
  holds: it holds fewer. Measure it (`cesium bench`) and lower
  `--sessions`.
- `sessions_refused_total{reason="sessions"}` rising: the server is full
  and saying so, which is what it should do. Add a server, or scale on
  `sessions_free`.
- `sessions_refused_total{reason="late"}` or
  `sessions_closed_total{how="late"}` rising with `sessions_free` above
  0: the machine is out of time before it is out of slots. `--sessions`
  is set higher than it holds.
- `step_seconds` of one stepper growing while `batch_size` does not:
  something beside the server has the device, or the cores.

### A line a session

When a session ends, the server writes a line to stderr, beside the line
a request gets:

```json
{"session": 412, "request": "call-7", "pipeline": "personaplex", "seconds": 184.201, "positions": 4605, "late": 0, "slipped": 0, "ended": "finished"}
```

| Field | |
|---|---|
| `session` | The server's number for it. A call's is the `session.id` it was told. |
| `request` | The request's name, its [`X-Request-Id`](api.md#x-request-id): what a client saw and what the server wrote down are put together by it. |
| `pipeline` | What the server serves. |
| `seconds` | How long it was open. |
| `positions`, `late` | Elements its reader got, and how many of those after their time. |
| `slipped` | A call: beats that went without it, because a frame of its microphone came too late for one. Each puts the call a frame time further behind its caller for the rest of the call, and moves its clock with it: it is the wire's lateness, or the client's, and is not counted the server's. |
| `ended` | `finished`, `failed`, `aborted` (the client went away), or the server's reason for ending it: `idle`, `slow`, `late`. |

`late` here is at the reader, a step further out than `/metrics`: it
counts the server's own delay in handing an element to its connection
with the engine's in making it. When the two disagree, the difference is
the server's, not the model's: too many sessions for the cores beside the
GPU.

A MiniMax-H3 server keeps each video's status instead
([`GET /v1/videos/{id}`](api.md#get-v1videosid)).

## Alive, and ready

Two questions are asked of a process from outside, and they have
different answers. Whether it is worth keeping is
[`GET /health`](api.md#health), a liveness probe; whether it takes
sessions is [`GET /ready`](api.md#ready), a readiness probe. A full
server is alive and not ready: it is not restarted, it is sent no one,
and the calls it has go on. A server whose engine has stopped also ends
its own process, with a status that is not 0 and a line that says why.
A step that fails fails the sessions it was for, and the server goes on;
one that leaves the GPU able to run nothing more (an illegal address, a
failed assertion in a kernel) stops the engine, since every step after
it would fail.

The server listens only once the model is loaded and warm, which takes
from seconds to minutes: give a startup probe that long.

## Leaving

Told to stop, a server [shuts its door and waits](deploy.md#stopping-a-server)
for the sessions it has, `--shutdown-timeout` seconds at most. Whatever
stops the process has to wait as long before it kills it. A call lasts
minutes, so for a server of calls both are minutes: a rolling update
that gives a pod thirty seconds cuts off every call older than that.

## Under Kubernetes

What the above comes to, for a server of calls that may each last five
minutes:

```yaml
containers:
  - name: cesium
    image: ghcr.io/justkyriecai/cesium
    args: ["serve", "nvidia/personaplex-7b-v1", "--sessions", "64", "--shutdown-timeout", "300"]
    ports: [{containerPort: 8000}]
    startupProbe:   {httpGet: {path: /health, port: 8000}, periodSeconds: 5, failureThreshold: 120}
    livenessProbe:  {httpGet: {path: /health, port: 8000}, periodSeconds: 10}
    readinessProbe: {httpGet: {path: /ready,  port: 8000}, periodSeconds: 2, failureThreshold: 1}
    resources: {limits: {nvidia.com/gpu: 1}}
terminationGracePeriodSeconds: 330   # --shutdown-timeout, and a little
```

- **One call, one server.** A call is one socket, or over WebRTC one peer
  connection, and stays on the server that took it. Balance by connection
  (least connections does well), and let `/ready` take a full server out:
  the calls it has stay up. A call over WebRTC is set up by one `POST`
  through the balancer and then carried outside it, between the caller
  and that server, which needs [a way to it](api.md#a-way-to-the-server).
- **Scale on room.** `sum(cesium:sessions_free)` over the servers is how
  many more calls the fleet takes. Add a server while there is still
  room for the calls that come during the minutes one takes to start.
- **Scale in slowly.** A server taken away waits for its calls; one that
  is taken away faster than its calls end cuts them off.
- **CPU beside the GPU.** The steppers' Python and the codec need cores:
  the measured runs had eight.

## Calls from the world

A cesium server takes a call over two wires: a WebSocket
([`/v1/realtime`](api.md#v1realtime)), PCM16 at the rates the line
names, for a client near it; and WebRTC
([`/v1/realtime/calls`](api.md#v1realtimecalls)), Opus over UDP, for a
browser across the internet. A telephone's SIP is a voice framework's,
and the repository has the piece between cesium and one such framework:
[`integrations/livekit`](https://github.com/justkyriecai/cesium/tree/main/integrations/livekit),
a LiveKit realtime model that is a full-duplex model on a cesium server.
The agent needs no speech recognition, turn detection or text-to-speech:
the model hears and speaks itself.

## What a gateway is for

cesium keeps what needs a session's state and its clock: who is let in,
what is late, when the server may go. What needs to know who is asking,
how many servers there are, or what network a call comes over is not an
engine's, and cesium does not do it:

| | Whose |
|---|---|
| Who may use the server, per-key limits, quotas, billing | A gateway's. cesium has [one key](deploy.md#where-it-listens) for the whole server, and gives every session's count and length in [its log](#a-line-a-session). |
| Which server a session goes to, and how many servers there are | A balancer's and an autoscaler's. cesium tells them what they need: [`/ready`](api.md#ready), `cesium:sessions_free`, and a refusal that says try another. |
| How fast new connections come | A balancer's. A server answers a line on the loop its calls' audio passes through: 128 lines opened in the same 15 ms held it for 30 ms, and in about one such burst in three the 64 calls that were talking had a frame late, by under 20 ms. Clients that all come back at once, after a failover, are spread out before the server. |
| SIP, telephone codecs, a TURN relay | A voice framework's, and the network's. cesium takes a call over [a WebSocket or WebRTC](#calls-from-the-world), and is a backend to a framework for the rest. |
| Running the tools a model calls | The client's. |

This is where vLLM and SGLang draw the line too.

## What stays the same

Four things are what the outside holds a server by: the HTTP API, the
command line's flags, the names of the metrics, and the events of a
call. A change to one of them keeps the old for a minor release, says so
when the old is used, and is in the [changelog](https://github.com/justkyriecai/cesium/blob/main/CHANGELOG.md).
