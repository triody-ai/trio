# Production

2026-11-12 · branch `production` · design draft. What was built, and
where it differs from this draft, is in "Implementation" at the end.

The benchmark is vLLM and SGLang: what an inference engine needs before
it can take real traffic. This note first draws the boundary of the
engine, then lists the work. The research comes from reading the four
repositories at their HEAD on that day; none of their servers was run.
Sources are at the end.

## The goal

The scheduler's job is that nothing is late. Today it is responsible only
for sessions it has already admitted; nothing decides admission. One
session too many makes every session late, and nothing outside the
engine can tell. Production means completing the contract:

- Admitted sessions are on time.
- A session the engine cannot keep on time is refused at admission, with
  a reason, and no other session is affected.
- Lateness is counted and visible from outside.
- When the engine shuts down, it first stops admitting, then waits for
  the sessions inside to finish.

Everything else follows from these four. This note adds no fifth data
structure and puts no model name in `sched.rs`.

## Where the engine ends

vLLM and SGLang are called production-grade not because they have many
features but because they keep the same contract with the layers outside
them, and only that contract:

| Contract | vLLM / SGLang | cesium today |
|---|---|---|
| Observable | `/metrics`, request logs, OTel | Nothing. The journal exists only under `CESIUM_JOURNAL`, for bench |
| Honest | Readiness and liveness are separate; if the engine dies the process exits | `/health` always returns `ok` and does not check the engine thread |
| Bounded under overload | A limit; when full, 503, and the outer layer retries another replica | PersonaPlex has a slot count; everything else is unbounded |
| Clean shutdown | SIGTERM drains, with a timeout; disconnect cancels | Disconnect cancels (`Server.generate`); no draining |
| Signals for outer layers | Load and headroom, for routing and autoscaling | None |
| Stable interface | Deprecation policy, performance regression checks before release | Nothing written down |

There is one rule for drawing the line:

> **What needs the state and the clock of a session belongs to the
> engine. What needs identity, the fleet or the network belongs to the
> outer layers.**

By that rule:

| | Owner | Why |
|---|---|---|
| Admission, metrics, health, draining, session limits | Engine | Only the scheduler knows who will be late |
| Realtime sessions: state, barge-in, capabilities | Engine | The session lives in this process. Both Omni projects also keep it in the worker |
| Tool call parsing and constrained decoding | Engine, per model | It is how the model's output is read. PersonaPlex cannot call tools, so there is nothing to do now |
| Tool execution | Outer layer | The engine does not know what a tool is |
| Rate limits, tenants, quotas, billing | Gateway | Needs to know who the caller is. The engine providing `usage` and metrics is enough |
| Real authentication | Gateway | The engine has one static key, as both projects do |
| Cross-replica routing, autoscaling | Routing layer | Needs to know the fleet. The engine only makes itself routable |
| WebRTC, SIP, Opus, G.711, resampling | Voice framework | Needs to know the network. None of the four projects or the two reference servers does this in the engine |

## The work: seven items

Each item says which part of the goal it follows from, and who its first
user is.

### 1. The door: `open` can refuse

Today `open` always succeeds. When memory runs out, the engine preempts
the most recently admitted session. `DUPLEX.md` already chose the design
but built only "wait", not "refuse". This item finishes it:

```
open(session) -> a session, or a refusal(reason)

reason = closing | broken | sessions | memory | late
```

- `closing`, `broken`: the engine is shutting down, or has already
  failed.
- `sessions`: `--sessions` is reached. Today this flag means something
  only for PersonaPlex. It changes to mean the same thing for every
  pipeline: the number of sessions open at once. Without it there is no
  limit.
- `memory`: the manifest's reservation does not fit. A full-duplex
  session's usage is constant (`context` already does this), so this is a
  comparison, not a prediction.
- `late`: the cost model predicts that with this session added, a live
  deadline will be missed. The check in `pack` that compares predicted
  time against slack (`late = t - slack` in `sched.rs`) becomes a
  function, called once at open and as before while packing. When the
  cost model has no samples it predicts nothing, and only the first four
  reasons apply.

**There is no waiting queue.** For a session with a clock, queueing is
another name for being late. A session without a clock was promised
nothing; it is bounded only by `sessions` and `memory`, as today.

A refusal has one shape outside the engine:

| Entry point | Refusal |
|---|---|
| HTTP | 503, OpenAI's error shape, `type: "server_error"`, `code` is the reason |
| `/v1/realtime` | An `error` event, `code` is the reason, `retryable: true`; then close with 1013 |

Today a full server returns `invalid_request_error`, which blames the
client. That changes.

Other engines do not have this. vLLM's and SGLang's admission is an
integer. vLLM-Omni's documentation says that a 200 from `/health` does
not guarantee admission capacity. They have no deadlines, so they can
only count heads.

First user: PersonaPlex's 65th call.

### 2. Counting: lateness is visible

`cesium bench` measures, from the client, when each position arrives. The
server measures the other half of the same thing: when each position was
handed to the connection, and how far from its deadline.
`GET /metrics`, in Prometheus format:

| Metric | Meaning |
|---|---|
| `cesium:sessions` | Sessions open now |
| `cesium:sessions_free` | How many more can be opened; not exported when there is no limit |
| `cesium:sessions_opened_total` | |
| `cesium:sessions_refused_total{reason}` | Refusals at the door, by reason |
| `cesium:sessions_closed_total{how}` | `finished`, `aborted`, `failed`, `idle`, `slow`, `shutdown` |
| `cesium:positions_total{stream}` | Positions handed over |
| `cesium:positions_late_total{stream}` | Those past their deadline. **This is the only one alerts should watch** |
| `cesium:lateness_seconds{stream}` | Histogram: distance from the deadline |
| `cesium:first_position_seconds{stream}` | Histogram: open to first position (first token, first audio) |
| `cesium:step_seconds{stepper}`, `cesium:batch_size{stepper}` | Histograms |
| `cesium:arena_bytes{device}`, `cesium:arena_used_bytes{device}` | |
| `cesium:preemptions_total` | Should always be zero for full-duplex sessions |

Two rules:

- **Counts are kept in Rust and read once per scrape.** No extra Python
  object on the hot path. Through `cesium serve`, the zero-late capacity
  today is 64 calls; inside the engine it is 128. The difference is the
  interpreter. This work must not make it worse.
- **No second set of readings.** Definitions follow `BENCH.md` word for
  word. Text sessions additionally export TTFT and ITL under vLLM's
  names, so existing dashboards work unchanged.

Logs: one JSON line per session when it ends, with id, pipeline,
duration, positions, late positions, and how it ended. A request with
`X-Request-Id` gets it back unchanged; without one, the session id is
used.

OpenTelemetry is not done now. The journal already answers where a
session's time went in more detail than spans would.

First user: scrape `/metrics` while `cesium bench --url` runs; the
server's late count is no higher than the client's.

### 3. Honest health checks: `/health` and `/ready`

| | A 200 means | For |
|---|---|---|
| `/health` | The engine thread is alive and not `broken` | Liveness probe |
| `/ready` | The door is open: not `closing`, and the session count is below the limit | Readiness probe, load balancer |

If the engine thread dies, the process exits with a non-zero status.
Today it logs one line, `engine loop died`, the process stays up, and
`/health` keeps returning `ok`. That is the worst kind of failure. Both
vLLM and SGLang crash instead of becoming zombies.

`/ready` says whether the door is open. It does not guarantee that a
given session will get in; `open` says that.

### 4. Clean shutdown: close the door, then wait

After SIGTERM:

1. The engine enters `closing`. Every `open` is refused, and `/ready`
   returns 503.
2. Each call is told once how many milliseconds remain.
3. The engine waits for sessions to end on their own, for at most
   `--shutdown-timeout` seconds, default 30 (Kubernetes' default grace
   period).
4. Sessions still open get an `error`, their connections close with
   1001, and the process exits.

Draining is not a new mechanism: it is the door with reason `closing`,
plus a timer.

Session resumption is not done. When the timeout is reached the call
drops; to keep calls up, set a longer timeout.

First user: `kill -TERM` while `cesium bench` runs; sessions that end
within the timeout have no late frames.

### 5. Limits: one session cannot hold up the others

Three limits, all stated in terms of streams, with no new concept:

| Flag | Default | Meaning |
|---|---|---|
| `--idle-timeout` | 300 s | If an input stream gets no `append` for this long, the session ends |
| `--max-session-seconds` | none | After the session has been open this long, its input stream is closed; it ends when the model finishes speaking |
| (no flag) | 2 s of output | If output is not read and this much piles up, the session ends |

The third is an unbounded `asyncio.Queue` today: a client that never
reads can use up the process's memory. A stream's buffer is already the
only flow control; this applies it to the last leg as well.

### 6. Realtime: an honest protocol

What LiveKit requires of a realtime backend is a capability table, not
the whole protocol. Its own PersonaPlex plugin sets everything to false
except "audio out". So the goal is not completeness but honesty:

- On connect, send `session.created` with `capabilities`: what this model
  can do. For PersonaPlex today the answer is audio out and the text of
  what it says, nothing else.
- Say what cannot be done; never ignore it silently. Today a second
  `session.update` and `response.cancel` are silently dropped. They change
  to a non-fatal `error` with `code: "not_supported"`, and the call
  continues.
- Every `error` carries `code` and `retryable`.
- The shutdown notice adds no new event. `session.updated` already
  carries advice (`audio_start_ms`, `frame_early_ms`); it gains
  `closing_ms`.
- One encoding on the wire: PCM16, 24 kHz, mono, base64. No second one.

Added later, per model, not now: text injection
(`conversation.item.create`), tools, transcription of the user's side,
server-side turn detection. The first model that needs one is its test.

**Integration is a plugin.** `integrations/livekit/` is a program of its
own, like the playground: it does not import cesium, is not in the
wheel, and reaches the server only through the API. Resampling and
WebRTC are LiveKit's. Acceptance: a person in a LiveKit room talks with
PersonaPlex once and can interrupt it.

### 7. One key

The minimum, as vLLM and SGLang do it, and nothing more:

- `--api-key`: one static bearer token. It covers `/v1` only, not
  `/health`, `/ready` or `/metrics`.
- `--ssl-keyfile`, `--ssl-certfile`: passed through to uvicorn.
- The playground gets `--api-key` and sends it for the page.

Flag names follow vLLM. Tenants, rate limits and key rotation belong to
the gateway.

## Multiple replicas: making the engine routable

No router is written. A call is one WebSocket, so it is naturally pinned
to one replica, and a least-connections load balancer is enough. What the
engine has to provide is already listed above:

- `/ready`: when full or shutting down, take no new sessions.
- `cesium:sessions_free`: autoscaling reads it.
- 503 and 1013: the client or gateway retries another replica.

`docs/serving/deploy.md` gets a Kubernetes section: the liveness probe on
`/health`, the readiness probe on `/ready`, a grace period a little
longer than `--shutdown-timeout`, and scaling on `sessions_free`. No Helm
chart.

`ROADMAP.md`'s "Across machines" is a different thing: one pipeline split
across several machines. It is not a requirement for production.

## Release checks

The numbers in the README must hold for the version that is released.

- Before every release, run `cesium bench personaplex`. If capacity drops
  by more than 10%, do not release.
- One soak test: 64 calls, one hour, zero late frames, flat arena usage.
  The longest run today is 200 seconds.
- The public surface is four things: the HTTP API, the command-line
  flags, the metric names and the realtime events. When one of them
  changes, the old form stays for one minor version with a warning, and
  the change goes in CHANGELOG.

## Not doing

As important as what is done.

| | Why |
|---|---|
| Rate limits, tenants, quotas, billing | The gateway's |
| Router, service discovery, Helm chart | The routing layer's |
| WebRTC, SIP, Opus, G.711 | The voice framework's |
| Tool execution | The outer layer's |
| Session resumption | Use timeouts first |
| OpenTelemetry | The journal is already more detailed |
| Quantization, hot-loading LoRA | Cost; later |

## Deferred

**Long calls.** Memory is already bounded (KV keeps only the last 2048
frames). What is missing is the persona: after 2.7 minutes the system
prompt slides out of the window. The research so far, to pick up from
later:

- NVIDIA's reference implementation changed its approach on 2026-11-05
  (`NVIDIA/personaplex` 16419a2). It does not re-encode the prompt. It
  pins the prompt's KV and, every step, re-rotates those keys' RoPE by how
  far the window has moved, so that the prompt always sits just before
  the window's oldest frame. This is the same design as item 4 of
  `DUPLEX.md`.
- One question to settle first: here, prompt pages for the same persona
  are shared across sessions, and each call has moved its window by a
  different amount, so the pages cannot be rewritten in place. The offset
  has to be applied per row in the attention kernel.
- "Infinitely stable" is only a claim in its README, with no data. The
  model was trained on at most 2048 frames. A long-call evaluation is
  needed first, to know whether the change is right.

**Per model.** Streaming ASR, cloneable TTS, Qwen3-Omni audio input, tool
call parsing. Each one goes with its first model in `ROADMAP.md`.

**Front end in its own process.** Already in `ROADMAP.md`. It would push
capacity through the server from 64 calls toward 128, which is worth
more than any item in this note, but it is performance, not contract.
Every item here keeps one rule: no Python work is added to the engine
thread.

## Tests

Each item has its own oracle, as in the other layers.

- `sched.rs`, CPU:
  - When memory is short, `open` is refused with reason `memory`, and no
    preemption happens.
  - When lateness is predicted, it is refused with reason `late`; live
    sessions' deadlines do not move.
  - After `closing`, every `open` is refused; existing sessions run to
    the end.
  - Counts: positions and late positions match what a replay of the same
    journal reads.
- `tests/test_server.py`, CPU:
  - The 503 shape; realtime `error` carries `code` and closes with 1013.
  - When the engine thread dies, `/health` is 503 and the process exits.
  - SIGTERM: `/ready` is 503 immediately, sessions finish, and the
    process exits after the timeout.
  - A client that does not read is closed, and other sessions are not
    affected.
  - A request without the key gets 401; `/health` needs no key.
- GPU, `scripts/modal_personaplex.py`:
  - Open calls until one is refused: every admitted call has zero late
    frames. **This is the acceptance test for the whole note.**
  - With `/metrics` being scraped, the median and p99 at 64 calls do not
    change.

## Order

| | Work | What it shows |
|---|---|---|
| 1 | The door: five reasons for `open`, two refusal shapes | The 65th call is refused, the first 64 have no late frame |
| 2 | `/health`, `/ready`, process exits when the engine dies | Kill the engine thread and the probes know at once |
| 3 | SIGTERM: close the door, notify, wait, exit | A rolling deploy does not cut calls that finish within the timeout |
| 4 | `/metrics` and session logs | One line on the dashboard: late count, always zero |
| 5 | The three limits | A client that does not read holds up nobody |
| 6 | Realtime: capabilities, `not_supported`, `closing_ms` | Nothing in the protocol is silent |
| 7 | `integrations/livekit/` | A call with it in a LiveKit room |
| 8 | `--api-key`, TLS | |
| 9 | Deployment docs, soak test, release checks | One hour, 64 calls, zero late |

The door comes first because every other item uses it. Draining is one
of its reasons, readiness is one reading of it, and `sessions_free` is
its headroom.

After each step, check that `core/src/sched.rs` contains no model name
and no HTTP name.

## Sources

The HEAD of each repository on 2026-11-12, from reading code and the
repository's docs, without running anything.

| | What the engine does itself | What it leaves to outer layers |
|---|---|---|
| vLLM (94febce) | `/metrics` (`vllm/v1/metrics/loggers.py`); `/health` returns 503 when the engine dies, and a watchdog makes the process exit; `--shutdown-timeout`; `--max-num-queued-reqs`, 503 when full; `--api-key`, TLS; tool parsing | `docs/usage/security.md`: authentication and rate limiting in a reverse proxy; "does not provide tenant isolation". Routing and autoscaling are in production-stack and AIBrix |
| SGLang (a8ff994) | `--enable-metrics`; `/ready` separate from `/health`; a subprocess watchdog; SIGTERM waits for in-flight requests to reach zero; `--max-queued-requests`, 503 when full; `--api-key`, TLS; tool parsing | Rate limiting, JWT, multiple models and cache-aware routing are in its own Rust gateway, a separate binary |
| vLLM-Omni (7979211) | Realtime sessions, capability negotiation, `max_sessions`, a slow-consumer limit (2 MiB / 512 events), `session.resume` | No router of its own; no WebRTC in the server |
| SGLang-Omni (dace4cd) | Realtime sessions, running and queued limits per stage, a 300 s idle timeout | Its own router pins a session to one worker and explicitly does not retry; no WebRTC |
| LiveKit Agents (b7c9e2d) | | The backend contract is a capability table (`llm/realtime.py`); resampling and Opus are in plugins; its PersonaPlex plugin declares only audio out |

Not verified: how the four servers actually behave at runtime; any data
for PersonaPlex's "infinitely stable conversation"; OpenAI's newer
realtime protocol (seen only in LiveKit's type files).

## Implementation

2026-11-12, branch `production`, branched from `usability`. The draft
above was not revised. This section records what was built, where it
differs from the draft, and what is not yet verified. The public
description is in `docs/serving/production.md`.

| | What was built | Where |
|---|---|---|
| 1 Door | A refusal of `open` is a return value (`NotOpened::Refused(Refusal)`), not an error; `hold`, `shut`, `room`; each of the four reasons has tests | `admit`, `owed`, `beat`, `round` in `core/src/sched.rs` |
| 2 Probes | `/health` checks whether the engine is broken, `/ready` whether the door is open; if the engine thread or a worker thread dies, the engine is `broken` and the process exits with a non-zero status | `engine.py`, `front.py` |
| 3 Shutdown | The first signal closes the door, notifies and waits; a second one exits at once. Uses uvicorn's tick every 0.1 s; no thread | `front.Leaving` |
| 4 Counting | Counts in `count.rs`, read with one `counts()` call; `/metrics`; one log line per session; every request has a name (`X-Request-Id`) | `core/src/count.rs`, `front.exposition`, `server.Session.close` |
| 5 Limits | Idle 300 s, unread 2 s, maximum duration (optional) | `watch` and `Session.hear` in `server.py` |
| 6 Protocol | `session.created` carries the capabilities the model itself declares; what it cannot do returns `not_supported`; every `error` carries `code` and `retryable` | `server.py`, `capabilities` in `models/moshi.py` |
| 7 Plugin | A LiveKit realtime model, a program of its own | `integrations/livekit/` |
| 8 Key | `--api-key` (or `CESIUM_API_KEY`), `--ssl-keyfile`, `--ssl-certfile`; the playground and bench send it | `front._Keyed` |
| 9 Docs and release | `docs/serving/production.md` (with a Kubernetes section); two pre-release commands in `CONTRIBUTING.md`; the `call-hour` workload | |

From now on the server holds each session in one object
(`server.Session`): opening, reading events and letting go all happen in
that one place. It replaces `Server.generate`, the queue held by the call
handler, and cleanup code that was written three times.

### Differences from the draft

- **`memory` and `late` apply only to sessions the world is still
  feeding.** The draft said every session is bounded by `memory`. During
  the work it became clear that a session whose input is complete (one
  prompt) can wait for memory, as today: it takes pages as it runs and
  waits a round when there are none. What cannot wait is a session whose
  microphone is still open: a frame that has arrived has arrived. So the
  line is not "has a clock" (a call has no clock before its first frame
  either), but "has a client-given stream still open". The scheduler
  already has a word for that (`fed`).
- **Memory is not a reservation; it is one calculation at the door.** For
  each open session, take its manifest bound (the KV window, resident
  state, a page stream's buffer) minus what it already holds; add these
  up, add the new session's, and ask the arena whether it fits
  (`Arena::fits`). There is no new state to maintain. Nothing is evicted
  or reclaimed to get this answer, so when it is wrong it errs toward
  refusing.
- **`late` means "the machine has no time left", not "nobody will be
  late".** In one beat (two steps of the world's clock), every stepper has
  to run once with the rows of all sessions. If the cost model predicts
  that with this session added one round no longer fits in a beat, the
  session is refused. It cannot foresee a stalled step (GC, another
  process taking cores), nor that spread-out phases make one beat run
  several batches. Between the measured capacity and this line, frames
  can still be late. So `--sessions` must still be set from what
  `cesium bench` measured, and `late` is the safety net under it. With no
  samples, the cost model predicts nothing.
- **Lateness is counted in two places, with different meanings, on
  purpose.** The late count in `/metrics` is judged against the clock at
  the moment the engine hands an element over, the same moment the
  journal records the output. A session's `late` in its log line is
  judged at the moment the reader gets it. The difference is what the
  server itself adds (the event loop and the engine thread share one
  interpreter lock). That is the 64-versus-128 gap in `ROADMAP.md`, now
  visible.
- **TTFT and ITL are not exported a second time under vLLM's names.**
  `cesium:first_position_seconds` is first token and first audio; two
  names for the same number would be redundant.
- **A request without a name gets one from the server, not the session
  id.** One request can open several sessions (`n` images), and the name
  has to exist before a session is opened.
- **Two bugs found along the way were fixed.** A step's cost counted
  every position a call had ever computed as state it reads, but it reads
  only those in the window, so the longer the call, the worse the
  prediction. One existing test did not wait for the server thread it
  started to exit; the event loop was still running when the interpreter
  exited, causing occasional segfaults.

### GPU results

2026-11-12 to 13, one H200 on NUS Hopper (140 GiB, arena 125.3 GiB, 12
cores, client and server on the same machine), the real PersonaPlex-7B,
`scripts/accept.py`. Each entry is a single run; differences between runs
of the same entry are noise. The door, shutdown and soak rows were rerun
on the branch's last code-changing commit (`cost: the fit forgets only
along what it is shown`).

| | Result |
|---|---|
| Against `usability` | Two servers started one after the other on the same node, 64 calls: the engine's own median from frame received to audio out was 30.9 ms vs 31.4 ms; no regression |
| Door: `sessions` | `--sessions 64`, 80 incoming calls: 64 admitted, 16 refused; 24 000 frames from admitted calls, server-counted late frames 0. Again with 64 calls, and again while scraping `/metrics` 5 times a second: both 0 |
| Door: `memory` | `--sessions 192`, no time limit, 192 incoming calls: 112 admitted, 80 refused, 0 preemptions, 28 006 frames, 0 late |
| Door: `late` | `--sessions 192 --max-session-seconds 60`, 128 more calls arriving while 64 are talking: each time some are admitted and the rest refused, none failed. How many are admitted is unstable: 43 to 117 across fourteen runs (86 to 92 in the runs before the cost-model change, see below). Six of the fourteen runs had a "queue at the door" that was later dropped |
| Open calls unaffected by new arrivals | In the entry above, on the beat when new calls dialled in, the 64 talking calls: 0 late frames in nine of fourteen runs, 64 late frames in five (one frame per call, once, under 20 ms, mostly under 5 ms). Before the change: 576 to 1 152 frames, up to 0.64 s late |
| No headroom once the door is full | In three of fourteen runs, after all admitted calls started talking, everyone was late by one or several beats: at 137 calls the model step was 50 ms, one step took 73 ms, and the next four beats were late, 539 frames, all under 20 ms; the other two runs (137 and 161 calls) were one beat each, under 5 ms |
| New calls talk as soon as they connect | Same 64 talking calls, 128 more arriving and talking immediately with no wait: 46 admitted, 82 refused at the door (`late`), none failed, 40 602 frames, 0 late; new calls' median 66 ms, worst 89 ms, 32 of 46 within 80 ms throughout (on the previous commit: 86 admitted, 42 refused, also 0 late, 0 failed). Before "picked up only after the prompt is read": new calls' p95 was 13 s late, 13 calls were hung up, 22 670 of 46 363 frames were late |
| Shutdown | SIGTERM while 16 calls talk: `/ready` says `closing`, the 16 calls finish, exit code 0 after 27 to 28 s |
| Soak: 64 calls, one hour | 2 880 017 frames, **server-counted late frames 0**. Arena usage the same from minute 5 to minute 60 (80.453 GiB), 0 preemptions, all 64 calls ran the full hour, server exit code 0. Client (same machine): median 68 ms, p99 94 ms, worst 113 ms, all within 160 ms; only 6 of 64 calls stayed within 80 ms throughout. Two runs before the cost-model fix were not zero: 64 calls had 4 848 late frames (0.17%, in runs); 48 calls, from minute 16, had one row per batch and delivered only half the frames in the hour (see below) |
| Soak: 48 calls, one hour | Rerun after the fix: 2 160 005 frames, server-counted late frames 0, arena 63.953 GiB throughout, 0 preemptions, all 48 calls ran the full hour, exit code 0; 49 of 45 201 batches had a single row (at start and end). Client median 52 ms, p99 67 ms, worst 82 ms: 43 of 48 calls within 80 ms throughout, the other 5 at most 2 ms over |
| `--sessions` that is not a graph size | `--sessions 100 --max-session-seconds 60`, 116 incoming: 100 admitted, 16 refused (`sessions`), 37 500 frames, 0 late, model step about 28 ms, 97 of 100 client calls within 80 ms throughout. The same run before the change: step about 60 ms, 1 700 late frames, no client call within 80 ms throughout (see below). `--sessions 64` is the same on both: 64 admitted, 16 refused, 0 late |
| GPU memory the slots use outside the arena | 64 slots 5 GiB, 128 slots 8, 192 slots 10, 256 slots 14; the default arena leaves 14.5, so a 256-slot server admits calls and then runs out of memory |

**What the client hears and what the server counts are different
numbers.** The server's lateness is judged against the clock when the
engine hands a frame over. The client's measurement starts when the
microphone produced the frame, and adds the wait for the beat (up to
20 ms when sending every 20 ms) and the wire. At 64 calls the client's
median was 42 to 71 ms across runs; in one of twelve waves, 29 of 64
calls had frames over 80 ms (worst 104 ms), while the server counted no
late frame. At 110 calls, 99 of 110 client calls stayed within 80 ms
throughout. At 137 to 156 calls (near the most `late` admits), the median
was 67 to 91 ms, all within 160 ms. So the draft's statement stands:
`--sessions` is set from measured capacity, and the two computed door
checks are the net under it.

### Problems acceptance forced, not in the draft

Acceptance failed on its first run, for three reasons, from the outside
in:

- **The measuring tool was wrong** (`bench`, `scripts/accept.py`). The
  benchmark client built each call's microphone sample by sample after
  timing had started. For 64 calls that took tens of seconds and used up
  the 15 seconds before connecting, so every call started talking as soon
  as it connected. The second wave built its microphones on the same
  event loop, which delayed the first wave's handshakes until they timed
  out. Microphones are now built before timing starts, and the acceptance
  calls share one room and send every 20 ms.
- **`late` refused too early.** It counted every row at the context of a
  full window, but a call limited to one minute has at most 750 frames.
  The memory check already counted "the most it will keep"; now both
  checks read the same quantity (`kept`).
- **A call arriving while others talk makes the talking calls late.**
  This was the largest problem, and the draft did not anticipate it at
  all. Reading a new call's prompt and stepping frames run on the same
  stepper, and a running batch cannot be interrupted. The scheduler
  either packed waiting prompts into one large batch (a third of a
  second) or put them into the frame batch (in PersonaPlex, one prompt
  row in a batch sends the whole batch down the slow path).

The first attempt at the third problem was to make the cost model
smarter: count one more "row" per step, fit a separate regression for
prompt batches, tune the scaling, and have the server call itself at
startup to train it. Every attempt passed in replay and failed on the
GPU, five times in all, and each time the cause was a fact the stepper
knew and the regression could not infer from outside. The final approach
was different (`sched: a batch of chunks is bounded by what its program
was seen to take`):

- **The stepper says what it runs prompt chunks as**: at most how many
  rows, and which token sizes of program (`Manifest.chunks`). PersonaPlex
  declares the prefill graphs it captured. For such a stepper, the
  scheduler puts only one kind of work in a batch.
- **The scheduler does not predict; it records.** After each program
  runs, it records how long it took. It trusts a longer time at once and
  a shorter time slowly. A prompt batch that has to make way for frames
  gets the largest program that can finish before the next frame must
  start, and fills it. A program that has not run yet is estimated from
  the next smaller one that has, scaled by tokens. If none has run, the
  smallest is used.
- **How long to wait**: until the frame's own deadline has passed. If the
  frame never comes (the caller dropped), the prompt does not starve.
- **Session setup cost is not in the batch**: a voice's embedding is moved
  to the GPU once per voice (previously about 5 ms per call, in the first
  step).

The regression remains, used only where it has always been accurate:
frame batches of one token per row (the round for `late`, and whether a
batch should wait). As a result, the prompts of 64 calls arriving at
once went from two batches (0.32 s and 0.19 s) to four batches of 16
rows, about 57 ms each.

Further down there were two more, both forced by the fact that the
benchmark client waits 15 seconds before talking and real clients do
not:

- **A call is picked up only after its prompt is read** (`server: a line
  is picked up when its prompt has been read`). Before, the client was
  told the line was connected as soon as the call was admitted, before
  the prompt was read. A caller who talked at once was behind from the
  first frame, and the batches that caught up the late calls took the
  gaps that other calls' prompts needed, so the delay cascaded. Now
  `session.updated` is sent only after the model has read the prompt. A
  line rings for at most 5 seconds; if the prompt is not read by then, the
  call is refused with `late`. On a stepper that declares prompt
  programs, ongoing conversation always comes before prompts, and prompts
  make way whether or not they have a deadline.
- **Calls with the same voice and persona do not reread the prompt**
  (`sched: a call finds the prompt of a call like it computed`). Nodes
  that read a stream were entirely excluded from content-indexed pages.
  The nodes that really cannot be indexed are those that produce pages
  for positions each step and those with recurrent state; the check now
  asks those two things. Block names are now computed from the stepper
  and the cond (before, only from tokens, which was wrong for any node
  with a cond). In the benchmark each call's persona carries a unique
  marker, so this had no effect on the numbers above; it matters for
  deployments with a shared persona.
- **Calls with the same voice and different personas share the voice
  part** (`moshi: a prompt says what is at each of its positions`).
  Prompt tokens used to be only position numbers, with all content in the
  cond, so personas that differed by one character shared nothing. Now
  the prompt says what is at each position (voice frame numbers, then
  text tokens), and the cond is only the voice. It is named by content
  like a text prompt, and the pages of the voice part are shared by
  everyone using that voice. Checked frame by frame against the reference
  implementation on CPU (`tests/test_moshi.py`). On GPU (H200, incoming
  calls each with a different persona), the prompt a call reads went from
  about 102 positions to about 54, and a 16-row batch from 56 to 59 ms to
  34 to 41 ms. So with 64 calls talking, a whole batch of new prompts fits
  between two frames, and no longer has to be split into small programs
  of 384 to 768 tokens (13 batches became 8).

The last one was forced by the one-hour soak, and it was not introduced
by this branch; it had always been on `main`:

- **The steady state broke the cost model** (`cost: the fit forgets only
  along what it is shown`). Once windows are full, a call server runs the
  same batch every beat: the same number of rows, each with an equally
  full window. Recursive least squares with a forgetting factor of 0.995
  forgot all directions at once, so with each beat it knew less about
  every batch except the current one. "Knowing nothing" grows without
  bound in the covariance, and 0.995 to the power of -7 500 exceeds what a
  float can hold next to another direction. After ten minutes the weights
  were rounding error: a single row was predicted at 0 seconds, so leaving
  a step out of a batch looked free, and the scheduler split every batch
  into single rows. In the 48-call hour, 127 606 of 149 035 batches had
  one row, for 32 minutes, and the frames delivered were a ninth of what
  was due. It reproduces offline by feeding the same batch 45 000 times
  (a single row predicted at twenty million seconds). Now what has been
  seen is stored as information, and a sample fades only what was seen
  along its own direction (directional forgetting): what it is shown it
  tracks as before, and what it is not shown it keeps. The 0.17% in the
  64-call run also disappeared under the same configuration. That run
  had no journal, so the claim that it had the same cause rests on it
  disappearing after the fix, not on seeing split batches at the time.

**A step in a long call costs more than in a short one.** In the soak the
model step averaged 35.6 ms: once the window is full (2 048 frames, after
2.7 minutes), each step reads the whole window's KV, whereas the same 64
rows in a half-minute call take 20 ms. A round went from 31 ms to 45 ms,
within the 70 ms beat, so the server was never late. But the client's
median was 68 ms and p99 94 ms, and 58 of 64 calls had frames over
80 ms. "64 calls" was measured with 30-second calls; a service with long
calls must be measured with long calls (`--workload call-hour`), and on
an H200, for the client to stay within one frame throughout,
`--sessions` must be below 64. The 48-call hour measured exactly this:
the step averaged 28.7 ms, client median 52 ms, worst 82 ms, 43 of 48
calls within one frame throughout, the other 5 at most about 2 ms over
on their worst frame. So on an H200, the number of hour-long calls for
which the client stays within one frame throughout is around 48,
slightly below. Only these two points were measured; no further search
was done. The `late` check did not stop the 64 calls because they all
arrived together: nobody was talking yet, so there was no beat to
compare against.

**One more call can mean one more graph size.** The model runs a batch of
frames at the size of a captured graph (1, 2, 4, 8, 16, 24, 32, 48, 64,
96, 128, 192, 256 rows, padding the rest), so a step's time is linear in
the rows of the size actually run, and a staircase in the batch's own
rows. Measured per size on the H200 (with short context):

| Rows | 1 | 16 | 32 | 48 | 64 | 96 | 128 | 192 |
|---|---|---|---|---|---|---|---|---|
| Model step, ms | 8.4 | 10.8 | 13.3 | 15.9 | 18.1 | 23.2 | 28.2 | 38.9 |

That is 8.3 ms plus 0.158 ms per row, off by less than 0.3 ms at every
size. The encode and decode steps are 6 to 7 ms each and barely change
with rows. Two changes followed:

- **When the limit is not a graph size, the last calls did not use a
  graph** (`graph: a full batch is a graph whatever the most rows is`).
  With `--sessions 100` the largest graph was 96 rows, and once the 97th
  call was admitted the whole batch fell back to the slow path that
  launches kernels one by one: a 60 ms step, and all 100 calls late. Now
  the limit is itself a size. Any ordinary configuration could hit this,
  whatever the arrival pattern.
- **The cost model fits by the size actually run** (`sched: a batch of
  positions costs what the program that runs it costs`). Before, it used
  the batch's own row count, so when the 65th and 129th calls were
  admitted it expected 0.16 ms more, and the actual increase was 5 ms and
  11 ms. The stepper now declares its sizes (`Manifest.position_rows`). A
  deployment whose limit is fixed at measured capacity (for example 64)
  never hits this: the steps are all below the limit and far from a beat
  (33 rows take 2.6 ms more than 32, in a 28 ms round). It matters when
  `--sessions` is set higher than the machine can handle: the `late`
  check no longer admits wrongly at a step. When calls arrive one at a
  time, every size below the one being asked about has already run by
  then.

### Three scenarios we decided not to handle

To force problems out, acceptance used three extreme arrival patterns.
After measuring and trying fixes, we decided these are not how real calls
arrive, and the product adds nothing for them now. The measurements stay
here so they do not have to be repeated.

- **A large batch of calls arriving at the same instant.** The rows above
  with "128 more while 64 are talking". Real calls arrive one at a time,
  each only one row more than what the server has already run, and the
  `late` check is accurate for that pattern. When 128 arrive at once it
  has to extrapolate to batches it has never run, and it admitted 43 to
  117 across fourteen runs. Two fixes were tried, and neither was kept:
  - A 25% margin on the door: it was wrong by seventy percent, not ten.
  - Before opening the door, the server runs every batch size once with
    its own calls (eight frames per size). Each size's time was measured
    precisely, within 0.1 ms across four freshly started servers. But
    context is short during warm-up, and shorter the larger the batch, so
    the regression fit the context term as negative (64 rows with 750
    positions of context each predicted at 8.6 ms, lower than the 18.1 ms
    at 100 positions), and the door was still optimistic (admitting 73 to
    98). A version that warms up at the context calls finally keep was
    written but stopped before it ran on a GPU: it added over a hundred
    lines and about ten seconds of startup, to handle a scenario that
    does not occur.
- **128 connections dialling in at the same instant.** The 64 talking
  calls are one frame late on that beat (under 20 ms), about one run in
  three. One case was caught with the journal on: there was no prompt
  batch around that beat. The handshakes, `session.created`,
  tokenization and session opening all ran on the event loop, which also
  carries the beat and every call's audio; the beat was 30 ms late, and
  the engine's three steps in that beat were 27 ms slower in total from
  contending for the interpreter lock. Three fixes were tried, and none
  was kept:
  - Moving the beat to its own thread: it traded "a frame handed over
    late" for "silence inserted into the call".
  - Queueing after the handshake, one at a time, 1 ms apart: six runs
    each on the GPU, no measurable difference.
  - The server accepting connections one at a time from the listening
    socket itself (instead of letting uvicorn accept them all at once):
    it needs several of uvicorn's private attributes to assemble its
    protocol factory; on CPU the longest loop stall went from 23 ms to
    3 ms in two of four runs and did not change in the other two.
  `docs/serving/production.md` keeps its statement: how fast connections
  arrive is the concern of the layer in front.
- **Hour-long calls.** The server's own count is zero late frames (64
  calls and 48 calls, one hour each), and memory is flat. What the client
  hears slows once the window is full (step from 20 ms to 35 ms): at 64
  calls only 6 stayed within one frame throughout, at 48 calls 43 did.
  For the client to stay within one frame throughout, the number of
  hour-long calls on an H200 is around 48. Only these two points were
  measured; no further search.

### Not yet verified or not yet done

- **Near capacity, a call whose prompt cannot be read rings for 5 seconds
  before it is refused.** The `late` check counts only the steady-state
  round, not the prompt read. A call admitted but unable to read its
  prompt is now refused when the ring times out, rather than at the door
  immediately. Having the door count the prompt read would be cleaner;
  not done.
- A case like the 256 slots, "admitted and then out of memory", is
  invisible to the door, which counts only pages in the arena. For now it
  is only written in `docs/serving/troubleshooting.md`.
- The LiveKit plugin was verified against the server's protocol and the
  startup of a real `AgentSession`, but not in a room with a person,
  backed by PersonaPlex on a GPU (`livekit-server` could not be started
  on this machine).
- TLS was verified with a self-signed certificate for the handshake
  (`tests/test_front.py`), not with a CA-signed certificate.
