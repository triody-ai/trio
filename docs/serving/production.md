# Running in production

In production, a server is usually one of several. A load balancer sends
it sessions, and a supervisor (Kubernetes, systemd) restarts it when it
fails. This page describes what a cesium server gives those layers and
how to read it. The behaviour is the same on every server, whatever model
it serves.

## Admission and lateness

When the server cannot keep a new session on time, it refuses it. The
refusal comes before any part of the answer and carries a one-word
reason. The sessions already open are not affected.

Four things follow from this:

- Admission is decided in one place, the scheduler's door
  (`Engine.open`), which either opens a session or raises `Refused` with a
  reason.
- Every position handed over late is counted, and the count is public at
  [`/metrics`](#metrics).
- Whether the server takes new sessions is a probe with a yes-or-no
  answer: [`/ready`](#health-and-readiness-probes).
- A server that is shutting down stops admitting sessions and waits for
  the open ones to finish.

[Refused sessions](api.md#refused-sessions) lists the reasons and what a
client sees; [Concurrent sessions](deploy.md#concurrent-sessions) explains
what decides each reason and how to set the session limit.

A refusal is the system working as intended: the client, or the balancer
in front of the server, retries on another server.

## Metrics

### The main metric: late positions

```text
cesium:positions_late_total{stream="mimi_dec.pcm"} 0
```

This counts what the server handed over after its due time: a frame of a
call, a chunk of a spoken answer. Delivering on time is what the server
is for, so this is the metric to alert on. Next to it,
`cesium:positions_total` counts everything handed over, so the two give a
late fraction.

Only a stream with a clock has due times: a call's frames, the samples of
a spoken answer, a video given a deadline. Text that nobody listens to in
real time has no clock; it is counted in `positions_total` but never late.

### /metrics

`GET /metrics` returns Prometheus' text format on every server. The other
metrics explain why the late count is what it is.

| Metric | Meaning |
|---|---|
| `cesium:sessions` | Sessions open now. |
| `cesium:sessions_free` | How many more sessions the server would admit by count: the metric to scale on. Absent when the server has no session limit. |
| `cesium:sessions_opened_total` | Sessions admitted. |
| `cesium:sessions_refused_total{reason}` | Sessions refused, by [reason](api.md#refused-sessions): `sessions`, `memory`, `late`, `closing`. Refusals of a broken engine are not counted. |
| `cesium:sessions_closed_total{how}` | Sessions ended, by how: `finished`, `failed`, `aborted` (the client went away), or the server's own reason for ending a call: `idle`, `slow` (the client stopped reading), or `late`. A `late` call was admitted, but the server found no time to read its prompt while its line rang. The client is told `late`, as for a refusal, but the call is counted here, as opened and closed, not among the refused. |
| `cesium:positions_total{stream}` | Elements handed over, by the stream a client reads them on. |
| `cesium:positions_late_total{stream}` | Elements handed over after their due time. |
| `cesium:lateness_seconds{stream}` | Histogram: how long after its due time each element was handed over. On time is 0, in the first bucket. |
| `cesium:first_position_seconds{stream}` | Histogram: time from a session's opening to its first element: a first token, a first frame, the first clip of a video. |
| `cesium:step_seconds{stepper}` | Histogram: how long a batch of each stepper took. |
| `cesium:batch_size{stepper}` | Histogram: steps per batch. |
| `cesium:arena_bytes{device}`, `cesium:arena_used_bytes{device}` | A device's arena size, and how much of it is in use (weights and the sessions' pages). |
| `cesium:preemptions_total` | Running sessions whose pages were taken for an older session. On a server of calls it stays 0, because a call is admitted only with its memory. |

An element that spans several positions, such as a chunk of audio, counts
as one element, and is as late as its first position. This is how
[`cesium bench`](deploy.md#measuring-capacity) reads it too. Lateness is
judged when the engine hands an element over, against the time its clock
gives it; the network to the client is not included.

All of this is counted inside the scheduler and read in one call, so a
scrape adds no work for the sessions.

How to read the metrics together:

| Symptom | Meaning and action |
|---|---|
| `positions_late_total` rising while `sessions` is near the machine's capacity | The machine holds fewer sessions than the limit allows. Measure it (`cesium bench`) and lower `--sessions`. |
| `sessions_refused_total{reason="sessions"}` rising | The server is full and says so, as intended. Add a server, or scale on `sessions_free`. |
| `sessions_refused_total{reason="late"}` or `sessions_closed_total{how="late"}` rising while `sessions_free` is above 0 | The machine runs out of time before it runs out of slots: `--sessions` is higher than the machine holds. |
| `step_seconds` of one stepper growing while `batch_size` does not | Something else is using the device or the CPU cores. |

### Session log

When a session ends, the server writes one JSON line to stderr, next to
the request log line:

```json
{"session": 412, "request": "call-7", "pipeline": "personaplex", "seconds": 184.201, "positions": 4605, "late": 0, "slipped": 0, "ended": "finished"}
```

| Field | Meaning |
|---|---|
| `session` | The server's id for the session. For a call, the `session.id` the client was given. |
| `request` | The request's [`X-Request-Id`](api.md#x-request-id). It joins what a client saw with what the server logged. |
| `pipeline` | The pipeline the server serves. |
| `seconds` | How long the session was open. |
| `positions`, `late` | Elements the reader received, and how many of them arrived after their due time. |
| `slipped` | Calls only: ticks that went without this call because a microphone frame arrived too late for them. Each one moves the call, and its clock, one frame time further behind the caller for the rest of the call. This is lateness of the network or the client, and is not counted against the server. |
| `ended` | `finished`, `failed`, `aborted` (the client went away), or the server's reason for ending it: `idle`, `slow`, `late`. |

`late` in the log is measured at the reader, one step further out than
`/metrics`: it includes the server's own delay in passing an element to
its connection, as well as the engine's delay in making it. When the two
disagree, the difference is the server's, not the model's; the usual
cause is too many sessions for the CPU cores next to the GPU.

A MiniMax-H3 server does not write these lines; it keeps each video's
status instead ([`GET /v1/videos/{id}`](api.md#get-v1videosid)).

## Health and readiness probes

A process is asked two different questions from outside.
[`GET /health`](api.md#health) is the liveness probe: whether the
process is worth keeping. [`GET /ready`](api.md#ready) is the readiness
probe: whether it takes new sessions. A full server is alive but not
ready: it is not restarted, it receives no new sessions, and its open
calls continue. A server whose engine has stopped also exits on its own,
with a non-zero status and a line that gives the reason.

The server starts listening only after the model is loaded and warmed
up, which takes from seconds to minutes. Give the startup probe that long.

## Shutdown

When told to stop, a server [stops admitting sessions and waits](deploy.md#stopping-a-server)
for the open ones, for at most `--shutdown-timeout` seconds. Whatever
stops the process must wait at least as long before it kills it. A call
lasts minutes, so for a server of calls both values are minutes: a
rolling update that gives a pod thirty seconds cuts off every call older
than that.

## Kubernetes

The settings above, for a server of calls that may each last five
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

- **A call stays on one server.** A call is one WebSocket, or one WebRTC
  peer connection, and stays on the server that accepted it. Balance by
  connection (least connections works well), and let `/ready` take a full
  server out of rotation; its open calls stay up. A WebRTC call is set up
  by one `POST` through the balancer, and its media then flows directly
  between the caller and that server, which needs
  [a way to the server](api.md#a-way-to-the-server).
- **Scale on free slots.** `sum(cesium:sessions_free)` over all servers
  is how many more calls the fleet can take. Add a server while there is
  still room for the calls that arrive during the minutes a new server
  takes to start.
- **Scale in slowly.** A server being removed waits for its calls; one
  removed faster than its calls end cuts them off.
- **Give the GPU CPU cores.** The steppers' Python and the audio codec
  need cores. The measured runs had eight.

## Call transports

A cesium server takes calls over two transports:

| Transport | Endpoint | Audio | For |
|---|---|---|---|
| WebSocket | [`/v1/realtime`](api.md#v1realtime) | PCM16 at the rates the server announces | a client close to the server |
| WebRTC | [`/v1/realtime/calls`](api.md#v1realtimecalls) | Opus over UDP | a browser across the internet |

Telephone calls over SIP belong to a voice framework. The repository has
the piece that connects cesium to one such framework:
[`integrations/livekit`](https://github.com/justkyriecai/cesium/tree/main/integrations/livekit),
a LiveKit realtime model backed by a full-duplex model on a cesium
server. The agent needs no speech recognition, turn detection or
text-to-speech, because the model hears and speaks by itself.

## What cesium leaves to a gateway

cesium handles what needs a session's state and its clock: admission,
lateness, and when the server may shut down. What needs to know who is
asking, how many servers there are, or which network a call comes over
belongs to other layers, and cesium does not do it:

| Concern | Who handles it |
|---|---|
| Who may use the server, per-key limits, quotas, billing | A gateway. cesium has [one key](deploy.md#network-and-authentication) for the whole server, and logs every session's counts and duration in [the session log](#session-log). |
| Which server a session goes to, and how many servers run | A load balancer and an autoscaler. cesium gives them what they need: [`/ready`](api.md#ready), `cesium:sessions_free`, and a refusal that tells the client to try another server. |
| How fast new connections arrive | A load balancer. The server accepts connections on the same event loop its calls' audio passes through. 128 connections opened within the same 15 ms blocked it for 30 ms; in about one such burst in three, the 64 calls already talking had one frame late, by under 20 ms. Clients that all reconnect at once, after a failover, should be spread out before they reach the server. |
| SIP, telephone codecs, a TURN relay | A voice framework, and the network. cesium takes calls over [a WebSocket or WebRTC](#call-transports) and serves as a backend to a framework for the rest. |
| Running the tools a model calls | The client. |

vLLM and SGLang draw the same line.

## Stability

Four things are the interface the outside depends on: the HTTP API, the
command-line flags, the metric names, and the events of a call. A change
to any of them keeps the old form for one minor release, warns when the
old form is used, and is listed in the
[changelog](https://github.com/justkyriecai/cesium/blob/main/CHANGELOG.md).
