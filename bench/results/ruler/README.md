# What the ruler read

`omni bench <pipeline>` on Modal (`modal run scripts/modal_gpu.py --bench <pipeline>`), one L4, the server as
`omni serve` starts it. Each file is one run as `--out` writes it: the records, every reading, the workload's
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

| calls | the engine, in process: p50 / p99 / max, late frames | through `omni serve`, run 1: p50 / p99 / max | run 2: p50 / p99 / max | calls on time (80 ms), run 1 / run 2 |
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
`omni serve --pipeline personaplex --sessions 128` in one process, the ruler in another, every call a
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
those, 32 calls at a p99 of 64 to 75 ms through omni's server is still four times the calls at half the tail;
the 16x belongs to the engine, not yet to the server.

### After the server was looked at (same day, same card)

The journal was read on the server while the ruler called it (`OMNI_JOURNAL=1`, `GET /journal`: per stepper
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
`modal run scripts/modal_omni_compare.py::personaplex`, `personaplex-call-vllm-omni-*.json`: one H100, its own
deploy file (`personaplex.yaml`) with room for 24 calls made as the file's notes say to make it (`max_sessions`
and both stages' `max_num_seqs` raised together, stage 0 at 0.75 of the card; a call holds 1.5 GiB of KV there,
so 24 is about what 80 GB takes), its own client (`vllm_omni.clients.duplex.DuplexClient`, which acknowledges
every event), and the ruler's workload: the same clip a frame every 80 ms for 30 s, the same persona, the same
clock, the same readings.

| calls | vLLM-Omni: lateness p50 / p99 / max | frames within 80 ms | frames within 160 ms | omni through its server, p50 / p99 |
|---|---|---|---|---|
| 1 (its warm-up call; printed by the run, not in the file) | 109 / 139 / 349 ms | none | all but 3 of 374 | 25 / 26 ms |
| 8 | 144 / 163 / 185 ms | none | 98.6% | |
| 16 | 186 / 212 / 292 ms | none | 19% | |
| 24 | 216 / 284 / 412 ms | none | 3% | 36 / 41 ms at 32 |

vLLM-Omni keeps no call within 80 ms, one call alone included, and none wholly within 160 ms; by frames it is
within 160 ms up to 8 calls. omni's server keeps 64 calls wholly within 80 ms and 128 within 160. At a median of
about 45 ms omni carries 64 calls where vLLM-Omni carries one at 109.

What to hold against this comparison. It is one run a level. vLLM-Omni's deploy decodes greedily and omni
samples at 0.8, which costs vLLM-Omni nothing. Nothing above 24 calls was tried, since the card does not hold
more of its sessions. It returned 374 frames for 375 given, and its frames were read position for position as
omni's are; if its first frame answers the second microphone frame its numbers would be 80 ms better, but its
slope (4.6 ms a call) and its 8-call tail (163 ms) are what a community measurement of it reported (150 ms at
8 calls, 4.4 ms a call), which reads them the same way.

## Qwen3-Omni-30B, omni and vLLM-Omni, two H100s (2026-11-10)

`modal run scripts/modal_omni_compare.py --gpu 'H100!:2' --engines omni,vllm-omni-official --no-theirs`,
`qwen3-omni-compare-HBM3x2-ruler.json`. Both servers on the same two cards with the same split (the thinker on
cuda:0, the talker and code2wav on cuda:1): `omni serve --pipeline qwen3-omni --device cuda:0,cuda:1`, and
vLLM-Omni 0.32.0 as its recipe serves it (`vllm serve --omni`, its default deploy `qwen3_omni_moe.yaml`).
One client for both, the ruler (`omni.bench.client`, the `spoken-chat` workload): two prompts (a two-sentence
answer, a short story), N sessions opened at once, greedy, Ethan's voice, wav chunks. The clock: the first
word within 1 s and 20 a second after; audio from 2 s and never dry after (100 ms of tolerance).

| sessions at once | on time, omni | on time, vLLM-Omni | first audio p50, omni / vLLM-Omni | RTF p50, omni / vLLM-Omni | first word p50, omni / vLLM-Omni |
|---|---|---|---|---|---|
| 2 | 2 | 2 | **0.08** / 0.17 s | 0.13 / **0.12** | 0.06 / 0.06 s |
| 8 | 8 | 8 | **0.11** / 1.56 s | **0.17** / 0.21 | **0.09** / 0.59 s |
| 16 | 16 | 16 | **0.13** / 1.57 s | **0.21** / 0.27 | **0.10** / 0.69 s |
| 32 | **32** | 0 | **0.30** / 1.95 s | **0.32** / 0.39 | **0.19** / 0.88 s |
| 64 | **64** | 0 | **0.38** / 1.80 s | **0.44** / 0.59 | **0.31** / 0.92 s |

On this clock omni keeps every session on time up to 64 here; vLLM-Omni keeps 16 and at 32 none: its audio
starts in time and then runs dry (a listener 0.8 s behind at 32, 2.7 s at 64).

omni's own edge, from a second run of omni alone (`qwen3-omni-compare-HBM3x2-ruler-ceiling.json`, the same
command with `--engines omni --levels 48,64,96`):

| sessions at once | on time (tight / target / loose) | first audio p50 | RTF p50 / max | first word p50 |
|---|---|---|---|---|
| 96 | 68 / **96** / 96 | 0.40 s | 0.63 / 0.73 | 0.23 s |
| 128 | 44 / 44 / 47 | 0.60 s | 0.88 / 1.03 | 0.38 s |
| 192 | 0 / 0 / 0 | 0.63 s | 1.27 / 1.48 | 0.46 s |

**The capacity is 96 against 16**, with the edge between 96 and 128: at 128 the audio still starts in 0.6 s
but is made at about the rate it is played, and two thirds of the sessions run dry or get their words late;
at 192 it is slower than playback for everyone.

The reading carries each session's worst lateness, so the same run answers for other clocks. Asked for audio
within 1 s instead of 2, omni still keeps all 64; vLLM-Omni keeps 2 and no more, since from 8 sessions on its
first audio is at 1.6 s. Where they are level is one answer alone: the same first word, and vLLM-Omni's RTF a
hair better.

Single runs, one each; vLLM-Omni's own client and workload were not run this time
([the earlier comparison](../qwen3-omni/README.md) has both).
