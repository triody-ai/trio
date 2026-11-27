# Ruler runs, 2026-11-10 and 11

This is a log of the runs made with the ruler (`cesium bench` and its client,
`cesium.bench.client`) when it was new, in the order they were made: what was
run, what it showed, and what was changed because of it. It covers text and
Qwen2.5-Omni on an L4, PersonaPlex-7B full duplex on one H100 (cesium in
process, through `cesium serve`, and vLLM-Omni on the same card), and
Qwen3-Omni-30B on two H100s against vLLM-Omni.
[plan/BENCH.md](../../../plan/BENCH.md) defines every reading.

Each JSON file is one run as `cesium bench --out` writes it: the records, every
reading, the workload's hash and the commit. Runs are single unless a section
says otherwise. Later sections correct earlier ones in places; each
correction says which numbers it replaces.

**Grades of tolerance.** Every workload has three: *tight*, *target* and
*loose*. For text (`chat`) they are 0.25, 0.5 and 1 s; for calls (`call`,
`call-spread`) they are 40, 80 and 160 ms.

**Lateness, for calls.** A call's frame of audio is due when the microphone
frame it answers is complete. Its lateness is how long after that it
arrived, so lateness here is the latency from microphone to speaker. A frame
is late when its lateness is over 80 ms (one frame time), because the next
frame is then already due. "Calls wholly within 80 ms" counts the calls with
no frame later than that.

## Text and Qwen2.5-Omni on one L4 (2026-11-10)

`modal run scripts/modal_gpu.py --bench <pipeline>`: `cesium bench` on Modal,
one L4, the server as `cesium serve` starts it.

| Pipeline | Model | Workload and clock | Sessions on time (tight / target / loose) | Replay predicts |
|---|---|---|---|---|
| llm | Qwen2.5-0.5B-Instruct | `chat`: first token within 1 s, then 20 a second | 176 / **186** / 192 | 192 (3% off) |
| qwen-omni | Qwen2.5-Omni-3B | `spoken-chat`: text as `chat`; audio from 2 s, never dry | 0 / **0** / 0 | 0 |

Files: `llm-chat-1x-NVIDIA-L4.json`, `qwen-omni-spoken-chat-1x-NVIDIA-L4.json`.

**llm.** At 186 sessions: TTFT 729 ms (p99 777 ms), TPOT 55 ms, 3074 tokens
per second. One session alone gets its first token in 13 ms, 7 ms of it the
model's step. The repeated input came back no faster (ratio 1.02) and with
the same output.

**qwen-omni.** An L4 does not keep one spoken answer on this clock. The first
audio arrives at 3.1 s, 1.1 s late, and the next two chunks are later still
(1.6 s and 1.7 s) before the vocoder gets ahead of playback from the fourth
chunk on. The attribution shows where the time went: the thinker computed
for 1.7 s and waited 0.5 s before the talker's first step, and the vocoder
took 1.0 s over its first chunk. Text is on time (49 ms to the first word,
35 ms per token). Once audio starts, it comes at RTF 0.67.

## PersonaPlex-7B, full duplex, one H100

### In process and through the server (2026-11-10)

Two measurements on the same card on the same day disagree, and both are
correct: the engine in process holds 128 calls, the server about 32.

| Calls | Engine in process: p50 / p99 / max, late frames | Through `cesium serve`, run 1: p50 / p99 / max | Run 2: p50 / p99 / max | Calls on time at 80 ms, run 1 / run 2 |
|---|---|---|---|---|
| 1 | | 25 / 26 / 26 ms | 27 / 31 / 34 ms | 1 / 1 |
| 32 | 27 / 29 / 44 ms, 0 of 12 000 | 59 / 64 / 67 ms | 67 / 75 / 87 ms | 32 / 29 |
| 64 | 34 / 37 / 37 ms, 0 of 24 000 | 74 / 118 / 155 ms | 126 / 155 / 191 ms | 0 / 0 |
| 96 | | 129 / 435 / 521 ms | 189 / 266 / 337 ms | 0 / 0 |
| 128 | 48 / 53 / 60 ms, **0 of 48 000** | 132 / 160 / 226 ms | 236 / 277 / 346 ms | 0 / 0 |

**In process** (`modal run scripts/modal_personaplex.py::evaluate --sessions 32,64,128 --no-check`,
`../personaplex/rerun-in-process.json`): the method of
[the 0.8.0 numbers](../personaplex/README.md), run again. The engine runs on
a thread, the script appends every call's microphone on one clock, and
latency is from a frame's append to its audio. 128 calls, no frame late, a
median of 48 ms: the 0.8.0 number reproduces.

**Through the server** (`modal run scripts/modal_personaplex.py::bench`,
`personaplex-call-1x-NVIDIA-H100-80GB-HBM3-run1.json` and `-run2.json`):
`cesium serve --pipeline personaplex --sessions 128` in one process and the
ruler in another. Every call is a WebSocket on `/v1/realtime`, sending the
reference's test clip a frame every 80 ms for 30 s; the clock starts 15 s
after the line opens. This column is what a user of the server gets, and it
holds **about 32 calls**, not 128. Above 32 calls the two runs differ by up
to 2x, more than noise, so no number above 32 is reliable from these runs.

What the two columns say together: one call costs the same either way
(25 ms), so the model and the kernels are not the difference. At 32 calls the
server path is already 30 to 40 ms behind the engine alone. Two likely
causes, neither changed in this run:

- The server appends each call's frame as its message arrives and gives the
  scheduler no clock for the microphone. This is the case the 0.8.0 notes
  call *spread*, which they handle with clocks on `mic` and `mimi_dec.pcm`.
- Every frame crosses Python twice, as JSON and base64, on the event loop,
  which shares the interpreter with the engine.

Two caveats on the ruler itself:

- The client's own lag in sending frames (one asyncio process for every
  call) was 8 ms at p99 at 32 calls and 25 ms at 128. It is included in the
  lateness above, so the server column is pessimistic by that much; that does
  not bring 128 calls under 80 ms.
- Before this run, `/v1/realtime` sent no audio at all: the server stored its
  event loop only on the HTTP path. The fix (`server: a call hears the model`)
  is the only change to the code measured.

Against others, from [the 0.8.0 notes](../personaplex/README.md) and not
measured here: a community PR for vLLM-Omni reports 8 sessions at a p99 near
150 ms on one H100, and NVIDIA's own server holds 4. Against those, 32 calls
at a p99 of 64 to 75 ms through cesium's server is four times the calls at
half the tail. The 0.8.0 claim of 16 times was for the engine in process,
not the server.

### What the journal showed in the server (2026-11-10)

The engine's journal was read on the server while the ruler called it
(`CESIUM_JOURNAL=1`, `GET /journal`: per stepper, the batches, their rows and
their time, and how long each frame took from being given to its answer being
made). It showed three problems; two were fixed.

- **A wake was missed.** While a batch was held for its deadline, input that
  arrived woke the engine's thread, and the thread went back to sleep until
  the hold ran out. On dated streams every step therefore ran at the last
  moment whatever had arrived. The fix is one line in `Engine.step`; a
  three-stage pipeline of sleeping steppers on a CPU went from 51 ms to 31 ms
  (`engine: input that comes while a batch is held`).
- **One scheduler tick per message.** Each call's frame was appended as its
  message arrived, and each append ticked the scheduler: 128 ticks per frame
  time, and batches of whoever had arrived so far. Now:
  - everything that arrives in one turn of the event loop is appended
    together (`Engine.append_all`);
  - a call's `mic` and `mimi_dec.pcm` streams get their clock when the call's
    first frame arrives (`Engine.clock`, new in the core: a stream the client
    gives sets its start time when the client starts sending);
  - WebSockets are not compressed.
- **Not fixed: 128 calls.** Under the server, Mimi's encoder and decoder take
  15 ms and 13 ms per step at 128 rows, against 6 ms each in process. With the
  model's 34 ms that is more than a frame time leaves, so the scheduler can no
  longer wait for late arrivals, and a frame time splits into a batch of about
  120 and one of the rest. The steps were thought to be slow because the event
  loop and the steppers share one interpreter. uvloop did not help, and a
  5 ms switch interval made it worse. (The next section found the real cause.)

| Calls | Before: p50 / p99 | Frames appended together, clocks: p50 / p99 / max | And the wake fixed: p50 / p99 / max | Calls on time at 80 ms, with the wake fixed | Engine alone (journal), given to made: p50 / p99 |
|---|---|---|---|---|---|
| 32 | 59 to 67 / 64 to 75 ms | 57 / 61 / 63 ms | **36 / 41 / 45 ms** | 32 | 30 / 35 ms |
| 64 | 74 to 126 / 118 to 155 ms | 51 / 72 / 108 ms | **47 / 56 / 134 ms** | 0 (one frame time of 134 ms; all 64 within 160 ms) | 39 / 47 ms |
| 128 | 132 to 236 / 160 to 277 ms | 114 / 189 / 211 ms | 192 / 219 / 290 ms | 0 | 165 / 202 ms |

Files: `-journal` (before the fixes, with the journal on), `-together`,
`-together-switch5ms`, `-woken`, `-uvloop`. These are single runs on rented
CPUs beside the GPU. In the uvloop run, 64 calls had a client lag of 60 ms at
p99 where the run before had 5 ms, so its numbers say more about that
machine than about uvloop. What holds across runs: up to 64 calls the server
now adds about 8 ms to the engine, and a frame time is one batch. At 128
calls it does not hold.

### 128 calls: no hold for clockless streams, and a 10 ms lead (2026-11-10)

The steps were not slow because of the interpreter. When a frame time split
into two batches, two model steps and two of each Mimi step ran on the card
in 80 ms. They overlapped and all ran slower, which left no time to wait for
calls whose frames were a few milliseconds behind, so the next frame time
split too. Two changes broke the loop:

- The scheduler no longer holds a batch for a stream that has no clock. A
  caller who was connected but had not spoken used to make everyone else's
  steps wait for their deadline.
- The lead on a call's clock is now the wire's 10 ms. The 20 ms it had at
  first was time a held batch could not spend waiting.

With one batch per frame time, the steps cost what they cost in process:
Mimi 6 ms and 7 ms, the model 34 ms.

| Calls | Lateness p50 / p95 / p99 / max | Frames within 80 ms | Frames within 160 ms | Calls wholly within 80 ms / 160 ms |
|---|---|---|---|---|
| 64 | 45 / 50 / 52 / 54 ms | all 24 000 | all | 64 / 64 |
| 96 | 54 / 58 / 61 / 115 ms | all but 96 of 36 000 (one frame time, the 160th) | all | 0 / 96 |
| 96, the run before | 59 / 68 / 174 / 221 ms | | | 0 / 0 |
| 128 | 64 / 116 / 120 / 136 ms | 38 641 of 48 000 (80.5%) | all | 0 / 128 |
| 128, the run before | 63 / 74 / 92 / 185 ms | | | 0 / 1 |
| 128, a run that was cut off | 255 / . / 374 / 404 ms | | | 0 / 0 |

Files: `-lead10` (64, 96 and 128 calls; the "run before" rows) and
`-lead10-late` (96 and 128, with late frames counted). The cut-off run is not
kept.

**64 calls hold with room. 96 calls hold within 160 ms in one run of two, and
in that run miss 80 ms by one frame time in 375. 128 calls are not stable**:
three runs of the same code gave medians of 63, 64 and 255 ms.

At 128 calls the three steps take 47 ms of a frame's 80, the frames of one
frame time arrive over 10 to 15 ms, and the wire takes 8 ms. When the slack
runs out, the scheduler splits the batch to save the earliest deadline. A
split is the most expensive thing here, because the model's step costs nearly
the same for 5 rows as for 128. The scheduler's cost model is additive in
rows; this stepper's cost is not. That was the next thing to change, and it
was not changed in this run.

Against 80 ms (the next frame is already due) the server now holds 64 calls
and nearly 96. Against 160 ms (two frame times) it holds 96 in the better
run and 128 when the run goes well. Before this day's changes it held 32 and
64.

### 128 calls: steps due together stay together (2026-11-10)

The split came from a scheduler rule: a step that would make an on-time
batch late waits for the next batch. That is right when cost is per row,
because the step that waits loses nothing. Here a step costs the model's
34 ms for 5 rows as for 128, so the calls left out paid a whole step to save
the others a millisecond, and their step delayed the next frame time. A step
now waits only when waiting costs less than taking it would cost the batch
(`sched: steps due together stay together`). Where cost is per row nothing
changes; a test covers each case.

`-together-128x3`: 128 calls, three runs in a row on one server.

| Run | Lateness p50 / p99 / max | Calls with every frame within 160 ms |
|---|---|---|
| 1 | 65 / 78 / 114 ms | 128 |
| 2 | 62 / 70 / 106 ms | 128 |
| 3 | 63 / 76 / 131 ms | 128 |

The three runs agree, where three runs before the change gave medians of 63,
64 and 255 ms. In the first run, 47 634 of 48 000 frames were within 80 ms
(99.2%); the last late one was at frame 374. Through the server, one H100 now
carries **128 calls with a p99 under one frame time and every frame within
two**. "No frame late", which the engine achieves in process, the server
does not yet achieve: a few frame times in a call still run over 80 ms.

### Against vLLM-Omni on the same card (2026-11-10)

[The 0.8.0 notes](../personaplex/README.md) say vLLM-Omni runs PersonaPlex
turn by turn. That is out of date: vLLM-Omni 0.32.0 serves it full duplex on
`/v1/realtime?duplex=1`
([its realtime duplex API](https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/realtime_duplex_api/)).

The run: `modal run scripts/modal_cesium_compare.py::personaplex --repeats 3`
on one H100, with:

- vLLM-Omni's own deploy file (`personaplex.yaml`), with room for 24 calls
  set up as the file's notes say (`max_sessions` and both stages'
  `max_num_seqs` raised together, stage 0 at 0.75 of the card). A call holds
  1.5 GiB of KV there, so 24 calls is about what 80 GB holds.
- vLLM-Omni's own client (`vllm_omni.clients.duplex.DuplexClient`).
- The ruler's workload: the same clip a frame every 80 ms for 30 s, the same
  persona, the same readings.

**A correction.** The first reading of this run, in this file for a few
hours, said vLLM-Omni kept no call within 80 ms, not even one call alone.
That was wrong by one frame. vLLM-Omni numbers its audio one frame behind
cesium: its frame t is acoustic frame t, built from step t and step t + 1 (its
`stage_input_processors/personaplex.py` says so and drops the last frame,
which is why 375 frames in give 374 out). cesium's frame t is what step t
completed, acoustic frame t - 1, as the reference numbers it. Both hand a
listener the same sound after the same step, so vLLM-Omni's position p is due
one frame later than cesium's, and its numbers below are read that way
(`scripts/modal_cesium_compare.py::calls` has the clock).

vLLM-Omni, three runs per level, each number the range over the three
(`personaplex-call-vllm-omni-*-24-x3.json`). That file was written before the
correction: its lateness is 80 ms too high, and its "late at 160 ms" is late at
80 ms. `personaplex-call-vllm-omni-*-24.json` is the first single run, with the
same offset.

| Calls | vLLM-Omni: lateness p50 / p99 / max | Frames later than 80 ms | Calls wholly within 80 ms | Within 160 ms |
|---|---|---|---|---|
| 1 (the warm-up call; printed by the run, not in the file) | 29 / 59 ms | 3 of 374 | | |
| 8 | 56 to 64 / 64 to 76 / 67 to 105 ms | 8, 0, 0 of 2 992 | 8 in two runs of three | 8 |
| 16 | 69 to 71 / 111 to 117 / 125 to 152 ms | 14 to 18% | 0 | 16 |
| 24 | 116 to 122 / 148 to 218 / 218 to 281 ms | 88 to 91% | 0 | 0 |

cesium through its server, three runs per level (`personaplex-call-*-x3.json`):

| Calls | cesium: lateness p50 / p99 / max | Frames later than 80 ms | Calls wholly within 80 ms | Within 160 ms |
|---|---|---|---|---|
| 32 | 32 / 36 to 37 / 38 to 74 ms | 0, 0, 0 of 12 000 | 32, 32, 32 | 32 |
| 64 | 40 to 42 / 47 to 62 / 50 to 98 ms | 64, 0, 28 of 24 000 | 0, 64, 36 | 64 |
| 96 | 49 to 51 / 56 to 69 / 124 to 125 ms | 96 to 288 of 36 000 | 0 | 96 |
| 128 | 60 to 65 / 94 to 123 / 121 to 150 ms | 800 to 986 of 48 000 (2%) | 0 | 128 |

On one H100, with calls that share a frame clock: **within 80 ms, cesium
holds 32 calls in every run and 64 in one run of three (the other two miss by
one frame time in 375); vLLM-Omni holds 8, in two runs of three. Within
160 ms, cesium holds 128 and vLLM-Omni 16.** One call alone costs the two
about the same, 25 ms and 29 ms. The difference is what each added call
costs: 0.3 ms on cesium, 4 ms on vLLM-Omni.

The late frames were not where they were expected. They are not a call's
first frames: they come in runs of one to four frame times anywhere in the
call, with every call late together, which is one step taking twice its
time. With the journal off it is no better (`-x3-nojournal`: 128 calls on
another machine gave a p99 of 186 to 253 ms, against 70 to 123 ms in the two
runs before), so the journal is not the cause, and at 128 calls the result
depends on the machine the server lands on. **"128 calls, no frame late" is
the engine's number in process. Through the server it is 32.** What stalls a
step was not known at this point (see "Where the stalls came from" below).

### Callers who share no clock (2026-11-10)

Every run above opens its calls at the same instant, so every call's frame is
due at the same moment and a frame time is one batch: the easiest case for
the scheduler. `call-spread` opened each call 13.7 ms after the one before,
so frames spread across the frame time, as real callers' do. Two runs per
level (`personaplex-call-spread-1x-*-x2.json`,
`personaplex-call-spread-vllm-omni-*-24-x2.json`).

| Calls | cesium: lateness p50 / p99 / max | Calls wholly within 80 ms / 160 ms | vLLM-Omni: p50 / p99 / max | Wholly within 80 ms / 160 ms |
|---|---|---|---|---|
| 8 | | | 68 to 69 / 85 / 129 to 144 ms | 0 / 8 |
| 16 | | | 80 to 81 / 101 to 102 / 129 to 152 ms | 0 / 16 |
| 32 | 48 to 49 / 65 to 67 / 71 to 87 ms | 30, 28 / 32 | | |
| 64 | 91 / 106 to 108 / 114 to 143 ms | 0 / 64 | | |
| 128 | 145 to 151 / 187 to 234 / 214 to 300 ms | 0 / 0 | | |

With callers out of step, cesium holds about 32 calls within 80 ms and 64
within 160 ms. vLLM-Omni holds none wholly within 80 ms at 8 calls (95% of its
frames are) and 16 within 160 ms. At 24 calls out of step (`-24-24x2`, two
runs) it does not keep up with the clock at all: it returns 7 200 to 7 400 of
9 000 frames and ends 12 to 13 s behind.

cesium loses a lot to callers out of step: 64 calls go from a median of 41 ms
to 91 ms. The journal shows why: three batches of 21 rows per frame time where
two of 32 would do, each paying the model's fixed step cost, overlapping on
the card. The scheduler releases a batch when its earliest deadline requires,
and with fixed-cost steps under load that is too often. Not changed in this
run.

### The server gives the frame clock (2026-11-10)

Where a call's frames begin is arbitrary until someone fixes it. In this
change the server does: it has one frame clock, and `session.updated` carries
`frame_starts_in_ms`, when its next frame starts. A client that starts its
first frame then (once, before anyone has spoken) ends every frame at the
same moment as every other such call. Nothing was added to the scheduler:
frames due together arrive together and are one batch, through the existing
hold. The ruler's client keeps the clock, as the page at `/` did, and its
lateness is still read against the call's own frames. A client that does not
keep the clock is out of step as before.

The same callers, 13.7 ms apart, two runs per level
(`personaplex-call-spread-*-clocked-x2.json`):

| Calls | Before: p50 / p99 | With the clock: p50 / p99 / max | Frames later than 80 ms | Calls wholly within 80 ms / 160 ms |
|---|---|---|---|---|
| 32 | 48 to 49 / 65 to 67 ms | 36 to 38 / 42 / 44 and 135 ms | 0 and 32 of 12 000 | 32 and 0 / 32 |
| 64 | 91 / 106 to 108 ms | 47 / 54 to 56 / 58 and 149 ms | 0 and 128 of 24 000 | 64 and 0 / 64 |
| 128 | 145 to 151 / 187 to 234 ms | 68 to 70 / 196 to 215 / 224 to 261 ms | 3 to 15% | 0 / 0 |

Every level runs one batch per frame time again (the journal's median rows per
batch are 32, 64 and 128), and the medians match those of calls opened at the
same instant: callers out of step cost nothing once they keep the clock. 64
calls out of step went from none within 80 ms to all of them, in the run that
had no stall.

What remained was the stall, the same one as with calls in step: a run of
frame times somewhere in a call where a step takes twice its time and every
call is late together. One run in two had one at 32 and at 64 calls; at 128
both runs did, and long ones.

### The ruler's own pauses (2026-11-10)

The journal located the stalls. At 64 and 96 calls, the engine's own time
from a frame given to its answer made never passed 57 ms and 74 ms, while the
client read frames 98 ms and 125 ms late. The client's own lag in sending
frames, 4 ms at p99, was 20 to 54 ms at its worst. The client was pausing:
Python's garbage collector, walking tens of thousands of records. A pause of
the ruler reads as every call late together, which is what the stalls looked
like. The client now runs with the collector off (`bench: the ruler does not
pause`), and its worst lag fell to 5 to 10 ms.

Calls in step again, two runs per level (`personaplex-call-*-nogc-x2.json`):

| Calls | Lateness p50 / p99 / max | Frames later than 80 ms | Calls wholly within 80 ms / 160 ms |
|---|---|---|---|
| 64 | 43 / 50 to 53 / 60 ms | **0 and 0 of 24 000** | 64 and 64 / 64 |
| 96 | 54 to 56 / 66 / 86 and 126 ms | 59 and 192 of 36 000 | 37 and 0 / 96 |
| 128 | 65 to 68 / 80 and 197 / 90 and 217 ms | 419 and 1 172 of 48 000 | 32 and 0 / 128 and 0 |

**64 calls, no frame late, in both runs.** Every earlier reading by the
client in this log (the three-run tables, the callers out of step, with and
without the clock) has the client's pauses in its tail: the medians are
valid, but the late-frame counts are too high by an amount that was not
measured. vLLM-Omni's runs were driven by its own client, in a process with
the collector on, at 24 calls at most; its tails may include the same, and
were not run again.

What remained at 96 and 128 calls was the engine's: its own given-to-made
time reached 118 ms once at 96 calls, a frame time or two in a call where a
step took twice its time. That stall was real and not yet understood.

### The server's beat (2026-11-10)

The frame clock asked the client to keep time, and a client's packets do not:
two callers on different networks arrive out of step by the difference of
their paths, whatever they were told. So the clock was replaced by the beat
(`server: calls are given on the server's beat`):

- The server takes a frame from every call's microphone on its own beat and
  gives them to the engine together. Nothing is asked of the client.
- On a call's first beat, the server fills the frame with silence. After
  that, a frame's worth has arrived by every beat. A client that sends 20 ms
  at a time waits one message for the beat, not half a frame. A client that
  sends a whole frame at a time waits out its phase, 40 ms on average, and
  should send less at a time; the page at `/` and the `call` workloads now
  send 20 ms.
- The server reports how much silence it put first (`session.updated`,
  `audio_start_ms`), and the ruler reads the call's frames as due that much
  sooner; otherwise the server would be read as early.

Packets do not keep time either, so the server keeps each call in step at
every beat, using what the call has buffered beyond a frame (its margin)
(`server: a call keeps step through packets that do not`):

- A beat that finds a call slightly short fills the frame with silence rather
  than skip it. What arrived late is buffered from then on, so the margin
  grows by exactly what the network was late by.
- What a call holds beyond its margin is dropped: a whole frame at once after
  a missed beat, the rest every five seconds. A call on a steady path holds
  next to nothing; a call on a bad path pays only for its own path.
- Each adjustment is sent to the client, and the ruler moves the call's clock
  with it.

`call-spread` no longer opens its calls 13.7 ms apart, which is a pattern:
each call opens at a random moment within two seconds.

The beat on a GPU: callers at random moments within two seconds
(`call-spread`), one H100, the client's collector off.
`personaplex-call-spread-*-beat-x2.json` (20 ms per message, two runs),
`-beat-40ms` and `-beat-80ms` (one run each):

| Calls | Message size | Lateness p50 / p99 / max | Engine alone, given to made p50 | Calls wholly within 80 ms / 160 ms |
|---|---|---|---|---|
| 32 | 20 ms | 47 to 50 / 61 to 62 / 67 to 70 ms | 34 ms | **32 and 32** / 32 |
| 64 | 20 ms | 58 to 73 / 76 to 104 / 89 to 152 ms | 44 ms | 46 and 0 / 64 |
| 64 | 40 ms | 66 / 89 / 98 ms | 39 ms | 37 / 64 |
| 64 | 80 ms | 77 / 122 / 126 ms | 36 ms | 28 / 64 |
| 96 | 20 ms | 70 to 74 / 89 to 91 / 102 to 114 ms | 55 ms | 17 and 8 / **96 and 96** |
| 96 | 40 ms | 83 / 137 / 223 ms | 49 ms | 0 / 0 |
| 128 | 20 ms | 122 to 201 / 485 to 698 ms | 98 ms | 0 / 0 |
| 128 | 40 ms | 86 / 113 / 124 ms | 56 ms | 0 / **128** |
| 128 | 80 ms | 114 / 214 / 343 ms | 58 ms | 0 / 2 |

The beat works as intended: at every level a frame time is one batch (the
journal's median rows per batch equal the number of calls), with callers who
agreed on nothing and a server that asked them for nothing. A call pays the
wait for the beat, which is its lateness minus the engine's own time: 14 ms
when sending 20 ms at a time, 27 ms sending 40 ms, 41 ms sending a whole
frame, as predicted.

The expected cost also appeared. Messages a fifth of a frame long are four
times as many messages, and at 128 calls (6 400 messages a second) the
interpreter the engine shares could not carry them: the model's step went
from 34 ms to 42 ms, Mimi's from 7 ms to 20 ms, and the calls fell behind.
At 40 ms per message the steps were back to their cost and 128 calls held
within two frame times. So message size looked like a trade-off whose best
point moves with the number of calls (20 ms up to 96 calls, 40 ms at 128),
which a client should not have to know. (The next section shows this reading
was wrong.)

Against the client-kept clock this replaced: 64 calls had a median of 47 ms
there and 58 to 73 ms here; 128 calls had 68 to 70 ms and have 86 ms. That
10 to 20 ms is the price of asking the client for nothing.

vLLM-Omni with the same callers
(`personaplex-call-spread-vllm-omni-*-random-x2.json`, its client's collector
off too, two runs):

| Calls | vLLM-Omni: lateness p50 / p99 / max | Frames later than 80 ms | Calls wholly within 80 ms / 160 ms |
|---|---|---|---|
| 8 | 68 to 74 / 88 to 89 / 98 to 105 ms | 13 to 22% | 1 and 0 / 8 |
| 16 | 91 to 94 / 108 to 110 / 122 to 135 ms | 90% | 0 / 16 |

**Callers out of step, one H100: within 80 ms cesium holds 32 calls whole and
vLLM-Omni none of 8; within 160 ms cesium holds 96 (128 when sending 40 ms at
a time) and vLLM-Omni 16.**

### Where the stalls came from (2026-11-10)

Three things were believed about the server, and only one was true. The
journal now records how much CPU each server thread used, when the garbage
collector ran, and which steps took twice their time
(`personaplex-call-spread-*-listens`, `-20ms-cpu`, `-80ms-cpu`; one server,
callers at random moments).

- **The interpreter is not the limit.** At 128 calls sending 20 ms at a time,
  6 400 messages a second, the event loop's thread used 21% of a core and all
  Python threads together two thirds of one; the model's step was 2.6 ms
  slower than with a quarter of the messages. The run that fell apart at this
  load in the previous section did not fall apart again (a median of 71 ms, a
  p99 of 91 ms). There is no evidence for moving the wire out of the engine's
  interpreter, and it was not done.
- **The stall was the server's garbage collector.** A second-generation
  collection, 25 to 51 ms, about once in thirty seconds, under whatever step
  was running: the journal has a model step of 77 ms with 51 ms of it
  collecting. That is the frame time or two in which every call was late
  together. The server no longer collects while a session is open (`server:
  nothing is collected while a session is open`).
- **A client need not be asked for anything.** A call that is told how early
  its frames are and starts them later (`listens`) gains 7 to 10 ms in the
  median over one that sends 20 ms at a time and is told nothing. The rest of
  this section uses callers who are told nothing.

With the collector quiet (`-quiet-20ms`, two runs per level; 30 s calls, 20 ms
per message, nothing asked of the client):

| Calls | Lateness p50 / p99 / max | Frames later than 80 ms | Calls wholly within 80 ms / 160 ms |
|---|---|---|---|
| 64 | 53 to 57 / 69 to 73 / 84 to 85 ms | 7 and 15 of 24 000 | 57 and 51 / 64 |
| 96 | 65 to 67 / 80 to 81 / 85 to 87 ms | 1 to 2% | 66 and 78 / 96 |
| 128 | 76 / 94 / 98 to 102 ms | 35 to 37% | 35 and 40 / 128 |

A run's worst frame is now within 10 ms of its p99, where it used to be 100 to
600 ms beyond it. At 64 calls the late frames are a handful in a call's first
twenty. At 96 calls they are in the run's last two seconds, when the calls
that began first hang up while the others are still talking.

Other files from this round: `-quiet-listens` (callers told how early their
frames are, with the collector quiet; one run: 96 calls at 63 / 98 / 151 ms,
128 calls at 64 / 87 / 143 ms, all within 160 ms) and `-80ms-cpu` (128 calls
sending a whole frame at a time, the collector on: 101 / 143 / 170 ms, 117
calls within 160 ms).

### Calls of 200 s (2026-11-10 and 11)

Every number above is a call of 30 s, and that favours cesium. Its KV grows
with a call until 2 048 frames (2.7 minutes), and a 30 s call holds a third of
what a long one does: 128 of them fit on an H100, about 50 long ones do.
vLLM-Omni sets aside a call's whole window when it opens, 24 calls on the card
however short. So the comparison was run at a length past both: 200 s, callers
at random moments, 20 ms per message, nothing asked of the client
(`personaplex-call-spread-*-long-48.json`,
`personaplex-call-spread-vllm-omni-*-long.json`; one run each).

| Engine | Calls | Lateness p50 / p99 / max | Frames later than 80 ms | Later than 160 ms |
|---|---|---|---|---|
| cesium | 48 | 56 / 75 / 81 ms | **4 of 120 001** | 0 |
| vLLM-Omni | 16 | 105 / 209 / 294 ms | 95% | 2% |

On 2026-11-11, vLLM-Omni at fewer calls, 200 s each, the same callers
(`personaplex-call-spread-vllm-omni-NVIDIA-H200-24-long-4-8.json`, one run
each). **Modal gave this run an H200**, where every other run here had an
H100. The H200 has about 40% more memory bandwidth, so these two rows favour
vLLM-Omni. The scripts now pin the H100 (`H100!`).

| Calls | Lateness p50 / p99 / max | Frames later than 80 ms | Later than 160 ms | Goodput at 80 ms / 160 ms |
|---|---|---|---|---|
| 4 | 35 / 54 / 88 ms | 6 of 9 996 (0.06%) | 0 | 4.0 / 4.0 |
| 8 | 62 / 81 / 121 ms | 271 of 19 992 (1.4%) | 0 | 7.9 / 8.0 |
| 16 (H100, above) | 105 / 209 / 294 ms | 95% | 2% | 0.7 / 15.7 |

Goodput is on-time audio per second: calls times the share of frames on time,
each engine at its best level. For calls of 200 s, **cesium gives 48 at 80 ms
against vLLM-Omni's 7.9, six times as much, and 48 against 15.7 at 160 ms,
three times.** Counting whole calls with under 1% of frames late, 48 against
4. vLLM-Omni's best level at 80 ms lies somewhere between 8 and 16 calls,
which were not run, so six times is what was measured, not a bound; and
vLLM-Omni ran on the faster card.

cesium's lateness rises as the window fills, a median of 49 ms over a call's
first 40 s and 62 ms over its last, and then stops rising. **Forty-eight calls
of 200 s, every frame but four within one frame time; vLLM-Omni, with a third
as many calls, has one frame in twenty within it.** How many calls vLLM-Omni
holds within 80 ms at this length was not found; at 30 s it was 8 in step and
none wholly out of step.

## Qwen3-Omni-30B, cesium and vLLM-Omni, two H100s (2026-11-10)

`modal run scripts/modal_cesium_compare.py --gpu 'H100!:2' --engines cesium,vllm-omni-official --no-theirs`,
`qwen3-omni-compare-HBM3x2-ruler.json`. Both servers ran on the same two cards
with the same split (the thinker on cuda:0, the talker and code2wav on cuda:1):
`cesium serve --pipeline qwen3-omni --device cuda:0,cuda:1`, and vLLM-Omni
0.32.0 as its recipe serves it (`vllm serve --omni`, its default deploy
`qwen3_omni_moe.yaml`). One client for both, the ruler (`cesium.bench.client`,
the `spoken-chat` workload): two prompts (a two-sentence answer and a short
story), N sessions opened at once, greedy, Ethan's voice, wav chunks. The
clock: the first word within 1 s and 20 words a second after; audio from 2 s
and never dry after (100 ms of tolerance).

| Sessions at once | On time, cesium | On time, vLLM-Omni | First audio p50, cesium / vLLM-Omni | RTF p50, cesium / vLLM-Omni | First word p50, cesium / vLLM-Omni |
|---|---|---|---|---|---|
| 2 | 2 | 2 | **0.08** / 0.17 s | 0.13 / **0.12** | 0.06 / 0.06 s |
| 8 | 8 | 8 | **0.11** / 1.56 s | **0.17** / 0.21 | **0.09** / 0.59 s |
| 16 | 16 | 16 | **0.13** / 1.57 s | **0.21** / 0.27 | **0.10** / 0.69 s |
| 32 | **32** | 0 | **0.30** / 1.95 s | **0.32** / 0.39 | **0.19** / 0.88 s |
| 64 | **64** | 0 | **0.38** / 1.80 s | **0.44** / 0.59 | **0.31** / 0.92 s |

On this clock cesium kept every session on time up to 64, the most run.
vLLM-Omni kept 16, and at 32 none: its audio starts in time and then runs dry
(the worst listener is 0.8 s behind at 32 sessions, 2.7 s at 64).

cesium's limit, from a second run of cesium alone
(`qwen3-omni-compare-HBM3x2-ruler-ceiling.json`, the same command with
`--engines cesium --levels 48,64,96`):

| Sessions at once | On time (tight / target / loose) | First audio p50 | RTF p50 / max | First word p50 |
|---|---|---|---|---|
| 96 | 68 / **96** / 96 | 0.40 s | 0.63 / 0.73 | 0.23 s |
| 128 | 44 / 44 / 47 | 0.60 s | 0.88 / 1.03 | 0.38 s |
| 192 | 0 / 0 / 0 | 0.63 s | 1.27 / 1.48 | 0.46 s |

The 96 did not hold when run again (`-ruler-ceiling-again`, cesium alone, 96
sessions twice and 128 once):

| Sessions at once | On time, target | RTF p50 / max |
|---|---|---|
| 96 | 48 | 0.74 / 0.90 |
| 96 | 62 | 0.80 / 0.92 |
| 128 | 0 | 0.99 / 1.18 |

Three runs at 96 sessions gave 96, 48 and 62 on time; two at 128 gave 44 and
0.

Both engines again at the levels that decide the comparison (`-ruler-again`:
cesium at 64 twice; vLLM-Omni at 16, 32, 16, 32 in that order on one server):

| Engine | Sessions | On time | First audio p50 | RTF p50 |
|---|---|---|---|---|
| cesium | 64 | 64 | 0.31 s | 0.39 |
| cesium | 64 | 64 | 0.22 s | 0.40 |
| vLLM-Omni | 16 | 16 | 1.80 s | 0.28 |
| vLLM-Omni | 32 | 0 | 2.71 s | 0.40 |
| vLLM-Omni | 16 | 16 | 0.54 s | 0.20 |
| vLLM-Omni | 32 | **32** | 0.76 s | 0.35 |

**cesium held 64 sessions in three runs of three. vLLM-Omni held 16 in three
of three, and 32 in one of three**: the last run on its server, where its
first audio was 0.5 to 0.8 s instead of 1.8 to 2.7 s. vLLM-Omni's server is
slower over its first rounds after starting than after them, and the first
comparison above ran each of its levels once, soon after it came up, with
one short request to warm it. So "64 against 16" is what was measured cold;
warm, vLLM-Omni holds at least 32, and levels above that were not run.
cesium's limit is between 64 and 96 sessions. The comparison is a factor of
two to four, not yet pinned down.

Each session's worst lateness is in the reading, so the same run can be read
against other clocks. Asked for audio within 1 s instead of 2 s, cesium still
keeps all 64; vLLM-Omni keeps 2 and no more, since from 8 sessions on its
first audio is at 1.6 s. The two are level only for one answer alone: the
same first word, and vLLM-Omni's RTF slightly better.

These are single runs; vLLM-Omni's own client and workload were not run this
time ([the earlier comparison](../qwen3-omni/README.md) has both).
