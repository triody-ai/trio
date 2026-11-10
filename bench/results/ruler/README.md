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
