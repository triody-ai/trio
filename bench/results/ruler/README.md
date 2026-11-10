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

On this clock omni keeps every session on time at every level tried, 64 the most; vLLM-Omni keeps 16 and at
32 none: its audio starts in time and then runs dry (a listener 0.8 s behind at 32, 2.7 s at 64). The capacity
is at least 64 against 16, and omni's own edge was not found: nothing above 64 was run.

The reading carries each session's worst lateness, so the same run answers for other clocks. Asked for audio
within 1 s instead of 2, omni still keeps all 64; vLLM-Omni keeps 2 and no more, since from 8 sessions on its
first audio is at 1.6 s. Where they are level is one answer alone: the same first word, and vLLM-Omni's RTF a
hair better.

Single runs, one each; vLLM-Omni's own client and workload were not run this time
([the earlier comparison](../qwen3-omni/README.md) has both).
