# What the ruler read

`cesium bench <pipeline>` on Modal (`modal run scripts/modal_gpu.py --bench <pipeline>`), one L4, the server as
`cesium serve` starts it. Each file is one run as `--out` writes it: the records, every reading, the workload's
hash, the commit. [docs/BENCH.md](../../../docs/BENCH.md) defines the readings. Single runs.

| pipeline | model | workload | sessions on time (tight / target / loose) | replay predicts |
|---|---|---|---|---|
| llm | Qwen2.5-0.5B-Instruct | chat: first token in 1 s, then 20 a second | 176 / **186** / 192 | 192 (3% off) |
| qwen-omni | Qwen2.5-Omni-3B | spoken-chat: audio from 2 s, never dry | 0 / **0** / 0 | 0 |

**llm.** At 186 sessions: TTFT 729 ms (p99 777 ms), TPOT 55 ms, 3074 tokens a second. One session's first
token is 13 ms, 7 ms of it the model's step. The repeated input came back no faster (ratio 1.02) and said
the same.

**qwen-omni.** An L4 does not hold one spoken answer on this clock: the first audio is at 3.1 s, 1.1 s late,
and the next two chunks later still (1.6 s, 1.7 s) before the vocoder gets ahead of the playback from the
fourth on.
The attribution says where it went: the thinker computed for 1.7 s and waited 0.5 s before the talker's first
step, and the vocoder took 1.0 s over its first chunk. Text is on time (49 ms to the first word, 35 ms a
token); the audio, once it starts, comes at RTF 0.67.

## PersonaPlex-7B, full duplex, one H100 (2026-11-10)

Two things were measured on the same card on the same day, and they do not agree. Both are true.

| calls | the engine, in process: p50 / p99 / max, late frames | through `cesium serve`, run 1: p50 / p99 / max | run 2: p50 / p99 / max | calls on time (80 ms), run 1 / run 2 |
|---|---|---|---|---|
| 1 | | 25 / 26 / 26 ms | 27 / 31 / 34 ms | 1 / 1 |
| 32 | 27 / 29 / 44 ms, 0 of 12 000 | 59 / 64 / 67 ms | 67 / 75 / 87 ms | 32 / 29 |
| 64 | 34 / 37 / 37 ms, 0 of 24 000 | 74 / 118 / 155 ms | 126 / 155 / 191 ms | 0 / 0 |
| 96 | | 129 / 435 / 521 ms | 189 / 266 / 337 ms | 0 / 0 |
| 128 | 48 / 53 / 60 ms, **0 of 48 000** | 132 / 160 / 226 ms | 236 / 277 / 346 ms | 0 / 0 |

**In process** (`modal run scripts/modal_personaplex.py::evaluate --sessions 32,64,128 --no-check`,
`../personaplex/rerun-in-process.json`): the method of [the 0.8.0 numbers](../personaplex/README.md), run again.
The engine on a thread, the microphones appended by the script on one clock, latency from a frame's append to
its audio. 128 calls, no frame late, 48 ms in the median: the number reproduces.

**Through the server** (`modal run scripts/modal_personaplex.py::bench`, the two `personaplex-call-*` files):
`cesium serve --pipeline personaplex --sessions 128` in one process, the ruler in another, every call a
WebSocket on /v1/realtime, the reference's test clip a frame every 80 ms for 30 s, the clock started 15 s after
the line opens. Lateness is against the clock: a frame's audio is due when its microphone frame was. What a
user of the server gets is this column, and it holds **about 32 calls**, not 128. Above 32 the two runs differ
by up to 2x: single runs, and the differences are not noise-sized, so neither is the number.

What the two columns say together: one call costs the same either way (25 ms), so the model and the kernels
are not the difference. At 32 calls the server path is already 30 to 40 ms behind the engine alone. The
server appends each call's frame as its message arrives and gives the scheduler no clock for the microphone,
which is the case the 0.8.0 notes call *spread* and answer with clocks on `mic` and `mimi_dec.pcm`; and every
frame crosses Python twice as JSON and base64 on the event loop that shares the interpreter with the engine.
Neither was changed here: this is a measurement.

Two caveats on the ruler itself. Its own lag giving frames (one asyncio process for every call) was 8 ms at
p99 at 32 calls and 25 ms at 128, and it is inside the lateness above: the server column is that much
pessimistic, which does not move 128 calls under 80 ms. And before any of this could be measured,
/v1/realtime sent no audio at all: the server remembered its event loop only on the HTTP path
(`server: a call hears the model`). That one line is the only change to what was measured.

Against others, as [the 0.8.0 notes](../personaplex/README.md) have it and not measured again here: a
community PR for vLLM-Omni reports 8 sessions at a p99 near 150 ms on one H100; NVIDIA's own server, 4. Against
those, 32 calls at a p99 of 64 to 75 ms through cesium's server is still four times the calls at half the tail;
the 16x belongs to the engine, not yet to the server.

### After the server was looked at (same day, same card)

The journal was read on the server while the ruler called it (`CESIUM_JOURNAL=1`, `GET /journal`: per stepper
the batches, their rows and their time; and how long each frame took from being given to its answer being
made). It named three things, and two were fixed:

- **A wake slept through.** With a batch held for its deadline, input that came woke the engine's thread and
  the thread went back to sleep until the hold ran out. On dated streams every step ran just in time
  whatever had come. One line in `Engine.step`; a three-stage pipeline of sleeping steppers on a CPU went
  from 51 ms to 31 (`engine: input that comes while a batch is held`).
- **A tick a message.** Each call's frame was appended as its message came, and each append ticked the
  scheduler: 128 ticks a frame time for one batch, and batches of whoever had come so far. Now what comes in
  one turn of the event loop goes in together (`Engine.append_all`), a call's `mic` and `mimi_dec.pcm` are
  dated when its first frame comes (`Engine.clock`, new in the core: a stream the world gives tells its time
  when the world starts giving it), and WebSockets are not compressed.
- **Not fixed: 128 calls.** Mimi's encoder and decoder take 15 and 13 ms a step at 128 rows under the server
  and 6 each in process; with the model's 34 that is past what a frame leaves, the scheduler can no longer
  wait for stragglers, and a frame time splits into a batch of ~120 and one of the rest. The steps are slow
  because the event loop and the steppers share one interpreter. uvloop did not help; the 5 ms switch
  interval made it worse. This wants the wire in a process of its own, which is a design, not a patch.

| calls | before: p50 / p99 | frames together, clocks: p50 / p99 / max | and the wake: p50 / p99 / max | calls on time (80 ms) | the engine alone (journal): given to made, p50 / p99 |
|---|---|---|---|---|---|
| 32 | 59 to 67 / 64 to 75 ms | 57 / 61 / 63 ms | **36 / 41 / 45 ms** | 32 | 30 / 35 ms |
| 64 | 74 to 126 / 118 to 155 ms | 51 / 72 / 108 ms | **47 / 56 / 134 ms** | 0 (one frame time of 134 ms; 64 within 160) | 39 / 47 ms |
| 128 | 132 to 236 / 160 to 277 ms | 114 / 189 / 211 ms | 192 / 219 / 290 ms | 0 | 165 / 202 ms |

Files: `-journal` (before, with the journal), `-together`, `-together-switch5ms`, `-woken`, `-uvloop`. Single
runs on rented CPUs beside the GPU: the uvloop run's 64 calls had a client lag of 60 ms at p99 where the run
before had 5, so its numbers say more about that machine than about uvloop. What holds across runs: up to 64
calls the server now adds about 8 ms to the engine and a frame time is one batch; at 128 it does not hold.

### 128 calls, looked at again

The steps were not slow because of the interpreter. A frame time that split into two batches put two model
steps and two of each Mimi step on the card in 80 ms; they overlapped and all ran slower, which left no room
to wait for the calls whose frames were a few milliseconds behind, so the next frame time split too. Two
changes took the loop apart:

- the scheduler no longer holds a batch for a stream that has no clock (a caller who is connected and has not
  spoken used to make everyone else's steps wait for their deadline);
- the lead on a call's clock is the wire's 10 ms, where the 20 it was given at first was time a held batch could
  not spend waiting.

With one batch a frame time the steps cost what they cost in process: Mimi 6 and 7 ms, the model 34.

| calls | lateness p50 / p95 / p99 / max | frames within 80 ms | frames within 160 ms | calls with every frame within 80 ms / 160 ms |
|---|---|---|---|---|
| 64 | 45 / 50 / 52 / 54 ms | all 24 000 | all | 64 / 64 |
| 96 | 54 / 58 / 61 / 115 ms | all but 96 of 36 000 (one frame time, the 160th) | all | 0 / 96 |
| 128 | 64 / 116 / 120 / 136 ms | 38 641 of 48 000 (80.5%) | all | 0 / 128 |
| 128, the run before | 63 / 74 / 92 / 185 ms | | | 0 / 1 |
| 128, a run that was cut off | 255 / . / 374 / 404 ms | | | 0 / 0 |

Files: `-lead10` (64, 96, 128) and `-lead10-late` (96, 128, with late frames counted). **64 calls hold with
room. 96 hold at 160 ms and miss 80 ms by one frame time in 375. 128 is not stable**: three runs of the same
code gave a median of 63, 64 and 255 ms. At 128 the three steps take 47 of a frame's 80 ms, the frames of one
frame time arrive over 10 to 15, and the wire takes 8: when the slack runs out the scheduler splits the batch
to save the earliest deadline, and a split is what costs most here, since the model's step costs nearly the
same for 5 rows as for 128. Its cost model is additive in rows; this stepper's cost is not. That is the next
thing to change, and it was not changed here.

For the frame times asked about: against **80 ms** (the next frame is already due) the server holds 64 calls
and nearly 96; against **160 ms** (two frame times) it holds 96 in every run and 128 when the run is a good
one. Before today's changes it held 32 and 64.

### 128 calls, held together

The split was the scheduler's own rule: a step that would make an on-time batch late waits for the next
batch. That is right where cost is per row, since the step that waits loses nothing. Here a step costs the
model's 34 ms for 5 rows as for 128, so the calls left out paid a whole step to save the others a
millisecond, and their step delayed the next frame time. A step now waits only when waiting costs it less
than taking it would cost the batch (`sched: steps due together stay together`); where cost is per row
nothing changes, and a test holds each case.

`-together-128x3`: 128 calls, three times in a row on one server.

| run | lateness p50 / p99 / max | calls with every frame within 160 ms |
|---|---|---|
| 1 | 65 / 78 / 114 ms | 128 |
| 2 | 62 / 70 / 106 ms | 128 |
| 3 | 63 / 76 / 131 ms | 128 |

The three agree, where three runs before the change gave medians of 63, 64 and 255 ms. In the first, 47634 of
48000 frames were within 80 ms (99.2%), the last late one at frame 374. So through the server one H100 now carries
**128 calls with a p99 under a frame time**, every frame within two; "no frame late", which the engine does in
process, it does not do through the server yet: a few frame times in a call still run over 80 ms.

### Against vLLM-Omni, on the same card

[The 0.8.0 notes](../personaplex/README.md) say vLLM-Omni runs PersonaPlex turn by turn. That is out of date:
0.32.0 serves it full duplex on `/v1/realtime?duplex=1`
([its realtime duplex API](https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/realtime_duplex_api/)).
`modal run scripts/modal_cesium_compare.py::personaplex --repeats 3`: one H100, its own deploy file
(`personaplex.yaml`) with room for 24 calls made as the file's notes say to make it (`max_sessions` and both
stages' `max_num_seqs` raised together, stage 0 at 0.75 of the card; a call holds 1.5 GiB of KV there, so 24 is
about what 80 GB takes), its own client (`vllm_omni.clients.duplex.DuplexClient`), and the ruler's workload:
the same clip a frame every 80 ms for 30 s, the same persona, the same readings.

**A correction.** The first reading of this run, in this file for a few hours, said vLLM-Omni kept no call
within 80 ms, one call alone included. That was wrong by a frame. vLLM-Omni numbers its audio one frame
behind cesium: its frame t is acoustic frame t, put together from step t and step t + 1 (its
`stage_input_processors/personaplex.py` says so and drops the last frame, which is why 375 frames in give 374
out), where cesium's frame t is what step t made whole, acoustic frame t - 1, as the reference numbers it. Both
hand a listener the same sound after the same step, so vLLM-Omni's position p is due a frame later than
cesium's, and its numbers below are read that way (`scripts/modal_cesium_compare.py::calls` has the clock).

Three runs a level, each number the range over them (`personaplex-call-vllm-omni-*-24-x3.json`; that file was
written before the correction and its lateness is 80 ms high, its "late at 160 ms" is late at 80):

| calls | vLLM-Omni: lateness p50 / p99 / max | frames later than 80 ms | calls with every frame within 80 ms | within 160 ms |
|---|---|---|---|---|
| 1 (the warm-up call) | 29 / 59 ms | 3 of 374 | | |
| 8 | 56 to 64 / 64 to 76 / 67 to 105 ms | 8, 0, 0 of 2 992 | 8 in two runs of three | 8 |
| 16 | 69 to 71 / 111 to 117 / 125 to 152 ms | 14 to 18% | 0 | 16 |
| 24 | 116 to 122 / 148 to 218 / 218 to 281 ms | 88 to 91% | 0 | 0 |

And cesium through its server, the same three runs a level (`personaplex-call-*-x3.json`):

| calls | cesium: lateness p50 / p99 / max | frames later than 80 ms | calls with every frame within 80 ms | within 160 ms |
|---|---|---|---|---|
| 32 | 32 / 36 to 37 / 38 to 74 ms | 0, 0, 0 of 12 000 | 32, 32, 32 | 32 |
| 64 | 40 to 42 / 47 to 62 / 50 to 98 ms | 64, 0, 28 of 24 000 | 0, 64, 36 | 64 |
| 96 | 49 to 51 / 56 to 69 / 124 to 125 ms | 96 to 288 of 36 000 | 0 | 96 |
| 128 | 60 to 65 / 94 to 123 / 121 to 150 ms | 800 to 986 of 48 000 (2%) | 0 | 128 |

So on one H100, calls that share a frame clock: **within 80 ms cesium holds 32 calls in every run and 64 in one
of three (the other two miss by one frame time in 375); vLLM-Omni holds 8, in two runs of three. Within 160 ms
cesium holds 128 and vLLM-Omni 16.** One call alone costs the two about the same, 25 and 29 ms. The difference
is what a call added costs: 0.3 ms on cesium, 4 on vLLM-Omni.

The late frames are not where they were guessed to be. They are not a call's first frames: they come in runs
of one to four frame times anywhere in the call, every call late together, which is a step that took twice
its time. With the journal off it is no better (`-x3-nojournal`: 128 calls on another machine gave a p99 of 186
to 253 ms, against 70 to 123 on the two before), so the journal is not the cause, and 128 calls depend on the
machine the server lands on. **"128 calls, no frame late" is the engine's number in process. Through the
server it is 32.** What stalls a step is not known.

### Callers who share no clock

Everything above opens its calls at one instant, so every call's frame is due at the same moment and a frame
time is one batch: the case the scheduler likes best. `call-spread` opens each call 13.7 ms after the one
before, so the frames are spread over the frame time, as real callers' are. Two runs a level.

| calls | cesium: lateness p50 / p99 / max | calls wholly within 80 ms / 160 ms | vLLM-Omni: p50 / p99 / max | wholly within 80 ms / 160 ms |
|---|---|---|---|---|
| 8 | | | 68 to 69 / 85 / 129 to 144 ms | 0 / 8 |
| 16 | | | 80 to 81 / 101 to 102 / 129 to 152 ms | 0 / 16 |
| 32 | 48 to 49 / 65 to 67 / 71 to 87 ms | 30, 28 / 32 | | |
| 64 | 91 / 106 to 108 / 114 to 143 ms | 0 / 64 | | |
| 128 | 145 to 151 / 187 to 234 / 214 to 300 ms | 0 / 0 | | |

Out of step, cesium holds about 32 calls within 80 ms and 64 within 160; vLLM-Omni none wholly within 80 at 8
calls (95% of its frames are) and 16 within 160. At 24 calls out of step (`-24x2`, two runs) it does not keep
up with the clock at all: it returns 7 200 to 7 400 of 9 000 frames and ends 12 to 13 s behind. cesium's own loss to callers out of
step is large: 64 calls go from a median of 41 ms to 91. The journal shows why: three batches of 21 rows a
frame time where two of 32 would do, each paying the model's fixed step, overlapping on the card. The
scheduler lets a batch go when its earliest deadline says, and with fixed-cost steps under load that is too
often. Not changed here.

### The server gives the clock

A frame is 1920 samples of a stream, and where a call's frames begin is nobody's until someone says. The server
says: it has one frame clock, and `session.updated` carries `frame_starts_in_ms`, when its next frame starts. A
client that starts its first frame then (once, before anyone has spoken) ends every frame when every other
such call does. Nothing was added to the scheduler: frames due together arrive together and are one batch, by
the hold that was already there. The ruler's client keeps the clock, as the page at `/` does, and its lateness
is still read against the call's own frames. A client that does not keep it is out of step as before.

The same callers out of step, 13.7 ms apart, two runs a level (`personaplex-call-spread-*-clocked-x2.json`):

| calls | before: p50 / p99 | with the clock: p50 / p99 / max | frames later than 80 ms | calls wholly within 80 ms / 160 ms |
|---|---|---|---|---|
| 32 | 48 to 49 / 65 to 67 ms | 36 to 38 / 42 / 44 and 135 ms | 0 and 32 of 12 000 | 32 and 0 / 32 |
| 64 | 91 / 106 to 108 ms | 47 / 54 to 56 / 58 and 149 ms | 0 and 128 of 24 000 | 64 and 0 / 64 |
| 128 | 145 to 151 / 187 to 234 ms | 68 to 70 / 196 to 215 / 224 to 261 ms | 3 to 15% | 0 / 0 |

Every level runs one batch a frame time again (the journal's median rows a batch are 32, 64 and 128), and the
medians are what calls opened at one instant get: callers out of step cost nothing once they keep the clock.
64 calls out of step went from none within 80 ms to all of them, in the run that had no stall.

What is left is the stall, the same one as with calls in step: a run of frame times somewhere in a call where
a step takes twice its time and every call is late together. One run in two had one at 32 and at 64 calls;
at 128 both did, and long ones. It is the only thing between these numbers and "no frame late", and it is
not understood.

That asked the client to keep time, and a client's packets do not: two callers on different networks arrive
out of step by the difference of their paths, whatever they were told. So it was replaced by the beat
(`server: calls are given on the server's beat`). The server takes a frame from every call's microphone on its
own beat and gives them to the engine together; nothing is asked of a client. Where a call's frames begin is
the server's to say, so on a call's first beat it makes the frame up with silence, and after that a frame's
worth has come by every beat: a client that sends 20 ms at a time waits a message for the beat, not half a
frame. One that sends a whole frame at a time waits out its phase, 40 ms in the mean, and should send less at
a time; the page at `/` and the `call` workloads now send 20 ms. The server says how much silence it put first
(`session.updated`, `audio_start_ms`), and the ruler reads its frames that much sooner due, or the server
would be read early.

Packets do not keep time either, so being in step is kept up at every beat, by what a call has in hand
beyond a frame, its margin. A beat that finds a call a little short makes the frame up with silence rather
than go without it, and what came late is in hand from then on: the margin grows by what the network was late
by, and no more. What a call holds beyond its margin is let go, a whole frame at once after a beat it missed,
the rest every five seconds. A call on a steady path holds next to nothing; one on a bad path pays for its own
path. Each move is told to the client, and the ruler moves the call's clock with it.

`call-spread` no longer opens its calls 13.7 ms apart, which is a pattern: each opens at a moment of its own
within two seconds.

**The beat on a GPU.** Callers who pick up at moments of their own within two seconds (`call-spread`), one
H100, the client's collector off. `personaplex-call-spread-*-beat-x2.json` (20 ms a message, two runs),
`-beat-40ms`, `-beat-80ms` (one run each):

| calls | a message | lateness p50 / p99 / max | the engine alone, given to made p50 | calls wholly within 80 ms / 160 ms |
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

It does what it was for: at every level a frame time is one batch (the journal's median rows a batch are the
number of calls), with callers who agreed on nothing and a server that asked them for nothing. What a call
pays for it is the wait for the beat, which is the lateness less the engine's own time: 14 ms sending 20 ms at
a time, 27 ms sending 40, 41 ms sending a whole frame, as reckoned.

And the cost that was feared is there. Messages a fifth of a frame long are four times the messages, and at 128
calls (6 400 a second) the interpreter the engine shares cannot carry them: the model's step goes from 34 ms to
42, Mimi's from 7 to 20, and the calls fall behind. At 40 ms a message the steps are back to their cost and
128 calls hold within two frame times. So the size of a message is a trade with a best point that moves with
the number of calls, 20 ms up to 96 and 40 ms at 128, which is not a thing a client should have to know.
What removes the trade is the wire off the engine's interpreter.

Against the clock the client kept, which this replaced: 64 calls had a median of 47 ms there and 58 to 73
here, 128 had 68 to 70 and has 86. That is the price of asking the client for nothing, 10 to 20 ms.

vLLM-Omni with the same callers (`personaplex-call-spread-vllm-omni-*-random-x2.json`, its client's collector
off too, two runs):

| calls | vLLM-Omni: lateness p50 / p99 / max | frames later than 80 ms | calls wholly within 80 ms / 160 ms |
|---|---|---|---|
| 8 | 68 to 74 / 88 to 89 / 98 to 105 ms | 13 to 22% | 1 and 0 / 8 |
| 16 | 91 to 94 / 108 to 110 / 122 to 135 ms | 90% | 0 / 16 |

**Callers out of step, one H100: within 80 ms cesium holds 32 calls whole and vLLM-Omni none of 8; within 160 ms
cesium holds 96 (128 sending 40 ms at a time) and vLLM-Omni 16.**

### What the numbers were waiting for: evidence

Three things were believed about the server and one was true. The journal now says what each thread of the
server took of a CPU, when the collector ran, and which steps took twice their time
(`personaplex-call-spread-*-listens`, `-20ms-cpu`, `-80ms-cpu`, one server, callers at moments of their own).

- **The interpreter is not what gives.** At 128 calls sending 20 ms at a time, 6 400 messages a second, the
  event loop's thread took 21% of a core and every Python thread together two thirds of one; the model's step
  was 2.6 ms slower than with a quarter of the messages. The run that fell apart at that load earlier did not
  fall apart again (a median of 71 ms, a p99 of 91). Moving the wire out of the engine's interpreter has
  nothing to rest on, and was not done.
- **The stall was the server's collector.** A collection of the second generation, 25 to 51 ms, once in thirty
  seconds, under whatever step was running: the journal has a model step of 77 ms with 51 of it collecting.
  That is the frame time or two a call in which every call was late together. Nothing is collected now while
  a session is open (`server: nothing is collected while a session is open`).
- **A client need not be asked for anything.** Told how early its frames are and starting them later
  (`listens`), a call gains 7 to 10 ms in the median over one that sends 20 ms at a time and is told nothing.
  The rest of this section is callers who are told nothing.

With the collector quiet (`-quiet-20ms`, two runs a level; 30 s calls, 20 ms a message, nothing asked of the
client):

| calls | lateness p50 / p99 / max | frames later than 80 ms | calls wholly within 80 ms / 160 ms |
|---|---|---|---|
| 64 | 53 to 57 / 70 to 73 / 84 to 85 ms | 7 and 15 of 24 000 | 57 and 51 / 64 |
| 96 | 65 to 67 / 80 to 81 / 85 to 87 ms | 1 to 2% | 66 and 78 / 96 |
| 128 | 76 / 94 / 98 to 102 ms | 35 to 37% | 35 and 40 / 128 |

The worst frame of a run is now within 10 ms of its p99, where it was 100 to 600 ms beyond. At 64 calls the
late frames are a handful in a call's first twenty; at 96 they are the run's last two seconds, when the calls
that began first hang up beside the ones still talking.

### Calls as long as calls are

Every number above is a call of 30 s, and that flatters cesium. Its KV grows with a call until 2 048 frames,
2.7 minutes, and a 30 s call holds a third of what a long one does: 128 of them fit an H100, about 50 long
ones do. vLLM-Omni sets a call's whole window aside when it opens, 24 calls on the card however short. So
the comparison that matters was run at a length past both: 200 s, callers at moments of their own, 20 ms a
message, nothing asked of the client (`personaplex-call-spread-*-long-48.json`,
`personaplex-call-spread-vllm-omni-*-long.json`; one run each).

| | calls | lateness p50 / p99 / max | frames later than 80 ms | later than 160 ms |
|---|---|---|---|---|
| cesium | 48 | 56 / 75 / 81 ms | **4 of 120 001** | 0 |
| vLLM-Omni | 16 | 105 / 209 / 294 ms | 95% | 2% |

vLLM-Omni at fewer calls, 200 s each, the same callers (`personaplex-call-spread-vllm-omni-NVIDIA-H200-24-long-4-8.json`,
one run each). **Modal gave this run an H200**, where every other run here had an H100: the H200 has about 40%
more memory bandwidth, so these two rows flatter vLLM-Omni. The scripts now pin the H100 (`H100!`).

| calls | lateness p50 / p99 / max | frames later than 80 ms | later than 160 ms | goodput at 80 ms / 160 ms |
|---|---|---|---|---|
| 4 | 35 / 54 / 88 ms | 6 of 9 996 (0.06%) | 0 | 4.0 / 4.0 |
| 8 | 62 / 81 / 121 ms | 271 of 19 992 (1.4%) | 0 | 7.9 / 8.0 |
| 16 (H100, above) | 105 / 209 / 294 ms | 95% | 2% | 0.8 / 15.7 |

Goodput is on-time audio a second, each engine at its best level: calls times the share of frames on time.
For calls of 200 s, **cesium 48 at 80 ms against vLLM-Omni's 7.9, six times, and 48 against 15.7 at 160 ms,
three times.** By whole calls under 1% late, 48 against 4. vLLM-Omni's peak at 80 ms lies somewhere between
8 and 16 calls, which were not run, so six times is what was measured and not a bound; and it was measured
on the faster card.

cesium's lateness climbs as the window fills, a median of 49 ms over a call's first 40 s and 62 over its last,
and stops there. **Forty-eight calls of three minutes, every frame but four inside one frame time; vLLM-Omni
with a third as many calls has one frame in twenty inside it.** How many calls vLLM-Omni holds within 80 ms
at this length was not found; at 30 s it was 8 in step and none wholly out of step.

### Part of the stall was the ruler's

The journal settled where the stalls were. At 64 and 96 calls the engine's own time from a frame given to its
answer made never passed 57 and 74 ms, while the client read frames 98 and 125 ms late; and the client's own
lag giving frames, 4 ms at p99, was 20 to 54 ms at its worst. The client was pausing: Python's collector,
walking tens of thousands of records. A pause of the ruler reads as every call late together, which is what
the stalls looked like. The client now runs with the collector off (`bench: the ruler does not pause`), and
its worst lag fell to 5 to 10 ms.

Calls in step again, two runs a level (`personaplex-call-*-nogc-x2.json`):

| calls | lateness p50 / p99 / max | frames later than 80 ms | calls wholly within 80 ms / 160 ms |
|---|---|---|---|
| 64 | 43 / 50 to 53 / 60 ms | **0 and 0 of 24 000** | 64 and 64 / 64 |
| 96 | 54 to 56 / 66 / 86 and 126 ms | 59 and 192 of 36 000 | 37 and 0 / 96 |
| 128 | 65 to 68 / 80 and 197 / 90 and 217 ms | 419 and 1 172 of 48 000 | 32 and 0 / 128 and 0 |

**64 calls, no frame late, both runs.** Every number above this section that was read by the client before
this (the three-run tables, the calls out of step, with and without the clock) has the client's pauses in
its tail: the medians stand, the late-frame counts are too high by some amount nobody measured. vLLM-Omni's
runs were driven by its own client in a process with the collector on, 24 calls at most; its tails may carry
the same and were not run again.

What is left at 96 and 128 is the engine's: its own given-to-made reached 118 ms once at 96 calls, a frame
time or two in a call where a step takes twice its time. That one is real and still not understood.

## Qwen3-Omni-30B, cesium and vLLM-Omni, two H100s (2026-11-10)

`modal run scripts/modal_cesium_compare.py --gpu 'H100!:2' --engines cesium,vllm-omni-official --no-theirs`,
`qwen3-omni-compare-HBM3x2-ruler.json`. Both servers on the same two cards with the same split (the thinker on
cuda:0, the talker and code2wav on cuda:1): `cesium serve --pipeline qwen3-omni --device cuda:0,cuda:1`, and
vLLM-Omni 0.32.0 as its recipe serves it (`vllm serve --omni`, its default deploy `qwen3_omni_moe.yaml`).
One client for both, the ruler (`cesium.bench.client`, the `spoken-chat` workload): two prompts (a two-sentence
answer, a short story), N sessions opened at once, greedy, Ethan's voice, wav chunks. The clock: the first
word within 1 s and 20 a second after; audio from 2 s and never dry after (100 ms of tolerance).

| sessions at once | on time, cesium | on time, vLLM-Omni | first audio p50, cesium / vLLM-Omni | RTF p50, cesium / vLLM-Omni | first word p50, cesium / vLLM-Omni |
|---|---|---|---|---|---|
| 2 | 2 | 2 | **0.08** / 0.17 s | 0.13 / **0.12** | 0.06 / 0.06 s |
| 8 | 8 | 8 | **0.11** / 1.56 s | **0.17** / 0.21 | **0.09** / 0.59 s |
| 16 | 16 | 16 | **0.13** / 1.57 s | **0.21** / 0.27 | **0.10** / 0.69 s |
| 32 | **32** | 0 | **0.30** / 1.95 s | **0.32** / 0.39 | **0.19** / 0.88 s |
| 64 | **64** | 0 | **0.38** / 1.80 s | **0.44** / 0.59 | **0.31** / 0.92 s |

On this clock cesium keeps every session on time up to 64 here; vLLM-Omni keeps 16 and at 32 none: its audio
starts in time and then runs dry (a listener 0.8 s behind at 32, 2.7 s at 64).

cesium's own edge, from a second run of cesium alone (`qwen3-omni-compare-HBM3x2-ruler-ceiling.json`, the same
command with `--engines cesium --levels 48,64,96`):

| sessions at once | on time (tight / target / loose) | first audio p50 | RTF p50 / max | first word p50 |
|---|---|---|---|---|
| 96 | 68 / **96** / 96 | 0.40 s | 0.63 / 0.73 | 0.23 s |
| 128 | 44 / 44 / 47 | 0.60 s | 0.88 / 1.03 | 0.38 s |
| 192 | 0 / 0 / 0 | 0.63 s | 1.27 / 1.48 | 0.46 s |

The 96 did not hold when run again (`-ruler-ceiling-again`, cesium alone, 96 sessions twice and 128 once):

| sessions at once | on time, target | RTF p50 / max |
|---|---|---|
| 96 | 48 | 0.74 / 0.90 |
| 96 | 62 | 0.80 / 0.92 |
| 128 | 0 | 0.99 / 1.18 |

Three runs at 96 sessions gave 96, 48 and 62 on time; at 128, 44 and 0.

Both engines again at the levels that decide it (`-ruler-again`: cesium at 64 twice; vLLM-Omni at 16, 32, 16, 32
in that order on one server):

| engine | sessions | on time | first audio p50 | RTF p50 |
|---|---|---|---|---|
| cesium | 64 | 64 | 0.31 s | 0.39 |
| cesium | 64 | 64 | 0.22 s | 0.40 |
| vLLM-Omni | 16 | 16 | 1.80 s | 0.28 |
| vLLM-Omni | 32 | 0 | 2.71 s | 0.40 |
| vLLM-Omni | 16 | 16 | 0.54 s | 0.20 |
| vLLM-Omni | 32 | **32** | 0.76 s | 0.35 |

**cesium held 64 sessions in three runs of three. vLLM-Omni held 16 in three of three, and 32 in one of
three**: the one that came last on its server, where its first audio was 0.5 to 0.8 s and not 1.8 to 2.7. Its
server is slower over its first rounds than after them, and the first comparison above ran each of its
levels once, soon after it came up, with one short request to warm it. So "64 against 16" is what was
measured cold; warm, vLLM-Omni holds at least 32, and what it holds above that was not run. cesium's own edge
is between 64 and 96. The honest reading is a factor of two to four, not yet pinned down.

The reading carries each session's worst lateness, so the same run answers for other clocks. Asked for audio
within 1 s instead of 2, cesium still keeps all 64; vLLM-Omni keeps 2 and no more, since from 8 sessions on its
first audio is at 1.6 s. Where they are level is one answer alone: the same first word, and vLLM-Omni's RTF a
hair better.

Single runs, one each; vLLM-Omni's own client and workload were not run this time
([the earlier comparison](../qwen3-omni/README.md) has both).
