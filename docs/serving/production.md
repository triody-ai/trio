# In production

A server in production is one of several, behind something that sends it
sessions, watched by something that restarts it. This page is what cesium
owes those layers, and how to read it: one sentence, kept on every server
whatever it serves.

> **On time, or refused.** A session a server lets in is kept on time. One
> it could not keep is refused at the door, with the reason, and the ones
> that are open do not hear of it.

Everything below follows from it. What is late is counted, where anyone
can see. Whether the door is open is a question with an answer. A server
that is leaving shuts the door and waits for the sessions inside.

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
| `cesium:sessions_closed_total{how}` | Sessions over, by how: `finished`, `failed`, `aborted` (the client went), and the server's own reasons for ending one. |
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
- `sessions_refused_total{reason="late"}` rising with `sessions_free`
  above 0: the machine is out of time before it is out of slots.
  `--sessions` is set higher than it holds.
- `step_seconds` of one stepper growing while `batch_size` does not:
  something beside the server has the device, or the cores.

### A line a session

When a session ends, the server writes a line to stderr, beside the line
a request gets:

```json
{"session": 412, "request": "call-7", "pipeline": "personaplex", "seconds": 184.201, "positions": 4605, "late": 0, "ended": "finished"}
```

| Field | |
|---|---|
| `session` | The server's number for it. A call's is the `session.id` it was told. |
| `request` | The request's name: the `X-Request-Id` it came with, or one the server gave it. The answer carries it back in the same header, so what a client saw and what the server wrote down are put together by it. |
| `pipeline` | What the server serves. |
| `seconds` | How long it was open. |
| `positions`, `late` | Elements its reader got, and how many of those after their time. |
| `ended` | `finished`, `failed`, `aborted` (the client went away), or the server's reason for ending it. |

`late` here is at the reader, a step further out than `/metrics`: it
counts the server's own delay in handing an element to its connection
with the engine's in making it. When the two disagree, the difference is
the server's, not the model's: too many sessions for the cores beside the
GPU.

A MiniMax-H3 server keeps each video's status instead
([`GET /v1/videos/{id}`](api.md#get-v1videosid)).

## What a gateway is for

cesium keeps what needs a session's state and its clock: who is let in,
what is late, when the server may go. What needs to know who is asking,
how many servers there are, or what network a call comes over is not an
engine's, and cesium does not do it:

| | Whose |
|---|---|
| Who may use the server, per-key limits, quotas, billing | A gateway's. cesium has [one key](deploy.md#where-it-listens) for the whole server, and gives every session's count and length in [its log](#a-line-a-session). |
| Which server a session goes to, and how many servers there are | A balancer's and an autoscaler's. cesium tells them what they need: [`/ready`](api.md#ready), `cesium:sessions_free`, and a refusal that says try another. |
| WebRTC, SIP, telephone codecs, resampling | A voice framework's. cesium speaks one wire format, and is a backend to one. |
| Running the tools a model calls | The client's. |

This is where vLLM and SGLang draw the line too.
