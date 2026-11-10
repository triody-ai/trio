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
