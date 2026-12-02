# PersonaPlex-7B on one H100: the tuned run

vLLM-Omni's fastest published PersonaPlex run
([vllm-omni#8329](https://github.com/vllm-project/vllm-omni/pull/8329), head
`e9f3873`) and cesium, on the same card, both driven by **vLLM-Omni's own
load driver**. That pull request publishes its numbers with this driver,
and here it ran as published. On top of the driver's own measures sit
cesium's: frame latency, TTFP, and what each part of the engine did.

This run was the second of three. The comparison now stands in
`../README.md`, which is the third (`../limits/`). The first is
`../as-shipped/`.

## How the tuned run ran

The run used the same driver, adapter and load as `../as-shipped/README.md`
describes:
- N calls start in one tick, each playing the same 30 s clip on a fixed
  80 ms grid, then 20 s of drain;
- `scripts/personaplex_load.py` translates the wire for cesium and keeps
  every packet.

What changed from `../as-shipped/`:

- **Machine:** RunPod secure cloud, one H100 80 GB HBM3, US-MO-1, a
  container of 26 vCPU (it reports the host's 208; `lscpu.txt`).
- **Host, the same for both servers and for the driver:**
  - `uclamp_min=1024`, as #8329 ran its H100, so idle cores are not
    clocked down;
  - `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` at 4,
    since a pool sized to the host's 208 CPUs is not this container's.
- **vLLM-Omni:** its deploy as shipped, raised to 128 sessions, with more
  of the card for Stage 0, whose KV bounds the calls it holds
  (`vllm-omni-deploy.yaml`):
  - Stage 0 at 0.75 of the card, Stage 1 at 0.12;
  - KV for 3000-token sessions, and 87 k tokens in all.
- **cesium:** `--sessions 144 --max-session-seconds 60
  --gpu-memory-utilization 0.88`.
  - Told how long a call lasts (the driver's last about 53 s), the door
    owes a call the KV of that, not of its whole 2048-frame window.
  - `--sessions 160` at 0.9 did not start (`cesium-server-oom160.log`):
    a session's Mimi slot is outside the arena.
- **Levels:** each server climbs from 64 while it keeps 90 % of its calls
  in real time, and goes down from 64 (48, 32, 16) if 64 fails. Both
  failed 64 and held 48.
- **Split drivers:** cesium was then driven at 64 by two drivers of 32,
  and at 128 by four, started together (`cesium-split64/`,
  `cesium-split128/`). The budget did not cover restarting vLLM-Omni
  (5 min of compiling) to do the same.

## The driver's bar

A call is in real time if:
- it keeps pace: stream RTF ≤ 1.01 and drift ≤ 200 ms;
- a player with 120 ms of buffer never runs dry.

| engine | N | ok | client RTF p50 | stream RTF p50 / max | drift max ms | stalled (steady) | real time |
|---|---|---|---|---|---|---|---|
| vllm-omni | 48 | 48/48 | 1.006 | 1.001 / 1.003 | 68 | 1 (33 ms) | 47/48 |
| vllm-omni | 64 | 64/64 | 1.019 | 1.001 / 1.003 | 88 | 64 (14744 ms) | 0/64 |
| cesium | 48 | 48/48 | 1.000 | 1.000 / 1.000 | 2 | 0 (0 ms) | **48/48** |
| cesium | 64 | 60/64 | 1.019 | 0.999 / 1.003 | 83 | 64 (21082 ms) | 0/64 |
| cesium, 2 drivers | 64 | 64/64 | 1.000 | 1.000 / 1.000 | 2 | 0 (0 ms) | **64/64** |
| cesium, 4 drivers | 128 | 128/128 | 1.001 | 1.000 / 1.009 | 242 | 1 (7 ms) | **126/128** |

## What a caller hears

A frame's latency runs from the send of input frame k completing to the
packet that completes output frame k arriving. It is late past 80 ms.

| engine | N | TTFP p50 / max ms | frame latency p50 / p90 / p99 / max ms | late frames | GPU util | GPU mem GiB | server CPU s |
|---|---|---|---|---|---|---|---|
| vllm-omni | 48 | 299 / 317 | 442 / 604 / 663 / 705 | 19008 of 19008 (100 %) | 29 % | 66.3 | 79 |
| vllm-omni | 64 | 371 / 404 | 472 / 644 / 840 / 1069 | 25344 of 25344 (100 %) | 32 % | 66.3 | 90 |
| cesium | 48 | 64 / 66 | 65 / 68 / 71 / 74 | 0 of 19200 (0 %) | 18 % | 77.7 | 16 |
| cesium | 64 | 120 / 124 | 301 / 359 / 387 / 689 | 23733 of 25449 (93 %) | 19 % | 77.7 | 18 |
| cesium, 2 drivers | 64 | 76 / 124 | 76 / 116 / 119 / 124 | 12800 of 25600 (50 %) | – | – | – |
| cesium, 4 drivers | 128 | 101 / 138 | 101 / 135 / 288 / 319 | 40026 of 51170 (78 %) | – | – | – |

## What cesium did

From `/journal` over the level, with mic→PCM made measured inside the
engine. The two-driver run's journal was not kept.

| engine | N | mimi_dec batch p50 / p99 ms (rows) | mimi_enc batch p50 / p99 ms (rows) | moshi batch p50 / p99 ms (rows) | mic→PCM made p50 / p99 ms | slow steps | GC pauses (max ms) |
|---|---|---|---|---|---|---|---|
| cesium | 48 | 5.9 / 7.7 (48) | 6.2 / 7.3 (48) | 18.2 / 20.3 (48) | 32.8 / 36.3 | 0 | 1 (78) |
| cesium | 64 | 6.2 / 8.3 (64) | 6.7 / 9.1 (64) | 20.8 / 23.2 (64) | 37.4 / 65.4 | 0 | 1 (70) |
| cesium, 4 drivers | 128 | 6.8 / 9.9 (128) | 7.2 / 9.3 (128) | 31.8 / 38.5 (128) | 50.8 / 72.5 | 2 | 1 (182) |

## What the numbers say

1. **At 64 calls the driver breaks, not either server.**
   - The driver runs every call on one asyncio loop in one Python
     process. At 64 calls its sends start up to 0.4 s late against
     either server: p99 377 ms with cesium, 397 ms with vLLM-Omni,
     against 11 and 33 ms at 48.
   - The steady player's stalls fall on 60 calls at once, at 22, 26 and
     28 s into cesium's run.
   - cesium's journal over the same level has no slow step, and its
     speech made at most 67 ms after its microphone.
   - Split over two drivers, the same 64 calls are all in real time with
     no stall. Split over four, 126 of 128 are: one ran dry for 7 ms, one
     drifted 242 ms.
   - vLLM-Omni was not split. By this bar its limit is somewhere at or
     above 48 on this machine. #8329 reports 80 on its own H100 host.

2. **The host was most of what held vLLM-Omni back in `../as-shipped/`.**
   - With uclamp and thread pools of 4, its API server spent 30 CPU-s at
     64 calls, against 953 before.
   - Its stream RTF at 64 went from 1.585 to 1.001.

3. **What a caller hears differs by a factor of seven at 48.**
   - vLLM-Omni: 442 ms p50, 663 ms p99. It sends speech back in chunks of
     five frames, and a frame waits for its chunk.
   - cesium: 65 ms p50, 71 ms p99, with no frame late. That is the
     engine's 33 ms plus the wait for the beat.
   - The wait for the beat depends on the phase between the driver's grid
     and the server's beat, because the driver does not read
     `frame_early_ms`. With two drivers, one's calls heard frames at
     65 ms (the median) and the other's at 114 ms.
   - **Lever:** set each call's beat by its first frame. Then no client
     waits.

4. **cesium at 128 is the engine at 51 ms.**
   - The model's batch of 128 takes 32 ms.
   - Mic→PCM made is 51 ms p50 and 73 ms p99, and 2 steps were slow.
   - GC paused once for 182 ms. The collector is meant to be off while a
     call is open (`engine._unstopped`), so this pause is the first thing
     to place in time.

## What is not in these numbers

- vLLM-Omni driven by several drivers, and so its limit past 48 on this
  machine.
- More than one run of a level.
- Calls longer than 30 s.
- Different callers. Every call plays the same clip, and nobody
  interrupts.

**Cost.** RunPod H100 SXM at $4.39 an hour, 22 minutes: $1.55. The
`../as-shipped/` run cost $1.90.
