# PersonaPlex-7B, full duplex, on one H100: vLLM-Omni against cesium

vLLM-Omni's fastest published PersonaPlex run
([vllm-omni#8329](https://github.com/vllm-project/vllm-omni/pull/8329), head
`e9f3873`) and cesium, on one card, both measured by **vLLM-Omni's own load
driver**. That pull request publishes its numbers with this driver, and
here it ran as published. On top of the driver's own measures sit cesium's:
frame latency, late frames, TTFP, and what each part of the engine did.

The first run, as first set up (the tuned run is `../tuned/`, read `../README.md` first): one run of each level, one machine. They
were made by `scripts/pod_personaplex_vs_vllm_omni.sh` (`setup`, then
`run`) and tabulated by `scripts/personaplex_compare.py`.

## How it ran

- **Machine.** RunPod secure cloud, one H100 80 GB HBM3 (SXM), a Xeon
  Platinum 8480+ container of 28 vCPU (the container reports
  `os.cpu_count()` 224; `lscpu.txt`, `nvidia-smi.txt`).
- **The load.** The driver's own load, as #8329 ran it:
  - N calls start in one tick.
  - Every call plays the same clip on a fixed 80 ms grid: the first
    30 s of NVIDIA's `assets/test/input_assistant.wav`
    (`clip.sha256`), 400 frames with the driver's tail.
  - Then 20 s of drain.
  - Voice NATF2, greedy.
  - A warm-up of 2 calls runs before the levels 1, 16, 32, 64, 80
    and 128.
- **vLLM-Omni.** The pull request's head, on vllm 0.30.0
  (`../vllm-omni.lock`). It ran `vllm_omni/deploy/personaplex.yaml` as
  shipped, with the limits raised to 128 sessions as its comment says
  (`vllm-omni-deploy.yaml`):
  - stage 0 at 0.70 of the card, stage 1 at 0.15;
  - CUDA graphs for Mimi, the depformer and decode;
  - stage 1 eager, as shipped.
- **cesium.** This branch: `cesium serve <checkpoint> --sessions 128`,
  with `CESIUM_JOURNAL=1`.
- **The driver, unchanged.** It is `scripts/personaplex_load.py`, which
  loads it from the checkout and adds three things:
  - `--wire cesium` translates the words of cesium's `/v1/realtime` and
    nothing of the pacing or the arithmetic:
    - PCM16 for float32;
    - the voice without `.pt`;
    - `input_audio_buffer.commit` for `session.close`;
    - pickup (`session.updated`) as `session.created`;
    - the fields its acceptance asks of an audio event, stamped on;
    - the `scheduler_data_plane` check, which is vLLM-Omni's proof of
      its own data path, waived.
  - The driver at that head refuses more than 64 sessions, though #8329
    reports 80 to 128 with it. That cap is lifted, and no other check.
  - Every session keeps `raw`: each audio packet's arrival time and size,
    and the driver's own send times. Our measures are taken from these.
- **Recorded at every level** (`<engine>/n<N>/`):
  - `sessions.json`: the driver's rows, without the timelines;
  - `gpu.csv`: nvidia-smi every 200 ms;
  - `cpu.json`: CPU seconds of each server process, and of the machine;
  - for cesium, `journal.json` (`GET /journal`) and `metrics.txt`.
- **Full packets.** Every packet of every run is in `raw.tgz`, which is
  not committed (`summary.json` holds what was taken from it).

## vLLM-Omni's measures

A session counts as real time when its RTF is ≤ 1.01, its drift is
≤ 200 ms, and its steady player never stalls. The steady player is a
120 ms jitter buffer.

| engine | N | ok | client RTF p50 | stream RTF p50 / max | drift max ms | stalled (steady) | real time |
|---|---|---|---|---|---|---|---|
| vllm-omni | 1 | 1/1 | 1.002 | 1.000 / 1.000 | -1 | 0 (0 ms) | 1/1 |
| vllm-omni | 16 | 16/16 | 1.007 | 1.001 / 1.005 | 134 | 16 (4626 ms) | 0/16 |
| vllm-omni | 32 | 32/32 | 1.015 | 1.001 / 1.006 | 143 | 32 (13971 ms) | 0/32 |
| vllm-omni | 64 | 64/64 | 1.543 | 1.585 / 1.680 | 19411 | 64 (1571132 ms) | 0/64 |
| cesium | 1 | 1/1 | 0.999 | 1.000 / 1.000 | -1 | 0 (0 ms) | 1/1 |
| cesium | 16 | 16/16 | 1.001 | 1.000 / 1.000 | 0 | 0 (0 ms) | **16/16** |
| cesium | 32 | 32/32 | 1.000 | 1.000 / 1.000 | 0 | 0 (0 ms) | **32/32** |
| cesium | 64 | 56/64 | 1.010 | 0.999 / 1.001 | 31 | 56 (8983 ms) | 0/64 |
| cesium | 80 | 39/80 | 1.014 | 1.000 / 1.001 | 15 | 56 (15717 ms) | 0/80 |
| cesium | 128 | 56/128 | 1.011 | 1.001 / 1.002 | 45 | 56 (8299 ms) | 0/128 |

vLLM-Omni was not run at 80 and 128. The cap above had not been lifted
yet when it ran, and the budget did not cover a second start (5 min 23 s,
most of it Triton compiling both stages; cesium is ready in 21 s).

## What a caller hears

A frame's latency is measured from the microphone giving it (the send of
input frame k completing) to the speaker having all of output frame k
(the packet that completes its 1920 samples arriving). A frame is late
when that is more than 80 ms, because the next frame was already there.
Chunked output is charged for the frames it holds back.

| engine | N | TTFP p50 / max ms | frame latency p50 / p90 / p99 / max ms | late frames | GPU util | GPU mem GiB |
|---|---|---|---|---|---|---|
| vllm-omni | 1 | 116 / 116 | 297 / 457 / 462 / 466 | 396 of 396 (100 %) | 12 % | 62.2 |
| vllm-omni | 16 | 245 / 269 | 523 / 737 / 913 / 1020 | 6336 of 6336 (100 %) | 27 % | 62.3 |
| vllm-omni | 32 | 340 / 416 | 714 / 935 / 1129 / 1367 | 12672 of 12672 (100 %) | 25 % | 62.9 |
| vllm-omni | 64 | 596 / 1134 | 16159 / 23751 / 27097 / 29266 | 25344 of 25344 (100 %) | 40 % | 62.3 |
| cesium | 1 | 36 / 36 | 36 / 37 / 39 / 48 | 0 of 400 (0 %) | 12 % | 78.5 |
| cesium | 16 | 107 / 110 | 106 / 109 / 113 / 117 | 6400 of 6400 (100 %) | 13 % | 78.5 |
| cesium | 32 | 85 / 85 | 89 / 96 / 99 / 102 | 12647 of 12800 (98.8 %) | 15 % | 78.5 |
| cesium | 64 | 92 / 103 | 93 / 107 / 140 / 430 | 18365 of 22400 (82.0 %) | 18 % | 78.5 |
| cesium | 80 | 62 / 64 | 198 / 284 / 297 / 635 | 15020 of 22344 (67.2 %) | 18 % | 78.6 |
| cesium | 128 | 97 / 101 | 106 / 123 / 144 / 448 | 21081 of 22400 (94.1 %) | 18 % | 78.6 |

cesium's memory is its arena, taken whole at start (70.7 GiB). It says
nothing of what the calls use.

## What cesium did

Each part of the engine, from `/journal` over the level:

- A batch's wall time on its worker, p50 / p99, with the rows in a batch
  in parentheses.
- Mic→PCM made: from the microphone's frame being given to the engine,
  to its frame of speaker PCM being made.
- CPU s: the server's CPU seconds over the level (about 53 s).

| N | mimi_dec | mimi_enc | moshi | mic→PCM made p50 / p99 ms | slow steps | GC pauses (max ms) | server CPU s |
|---|---|---|---|---|---|---|---|
| 1 | 6.3 / 7.0 (1) | 7.2 / 7.5 (1) | 12.3 / 12.9 (1) | 26.4 / 28.2 | 0 | 1 (10) | 10.8 |
| 16 | 6.4 / 7.4 (16) | 7.6 / 8.3 (16) | 17.0 / 19.0 (16) | 33.0 / 37.1 | 0 | 2 (64) | 15.3 |
| 32 | 7.4 / 9.3 (32) | 7.3 / 8.0 (32) | 19.2 / 21.5 (32) | 36.5 / 40.5 | 0 | 2 (99) | 17.2 |
| 64 | 7.3 / 11.3 (56) | 6.7 / 8.9 (56) | 23.3 / 30.0 (56) | 40.7 / 69.6 | 0 | 2 (121) | 21.8 |
| 80 | 6.9 / 9.4 (56) | 7.6 / 10.1 (56) | 23.7 / 29.2 (56) | 42.3 / 67.0 | 0 | 2 (145) | 22.7 |
| 128 | 7.5 / 9.9 (56) | 7.5 / 9.3 (56) | 24.4 / 28.7 (56) | 44.3 / 64.5 | 0 | 1 (138) | 22.7 |

The server's CPU seconds by thread at 64 (`cpu_seconds`):

| thread | CPU s |
|---|---|
| `cesium-cuda` | 12.7 |
| `MainThread` (the server) | 5.7 |
| `cesium-mimi_dec` | 3.0 |
| `cesium-engine` | 0.45 |

## What the numbers say

1. **Up to 32 calls, cesium holds vLLM-Omni's own bar and vLLM-Omni does
   not.** By the driver's definition, every cesium session at 16 and 32 is
   real time, with no stall of the steady player. At 16 and 32, every
   vLLM-Omni session stalls (4.6 s and 14.0 s of stalls in all). At 64,
   vLLM-Omni falls behind by 19 s over the call (stream RTF 1.59).

2. **vLLM-Omni's latency is its chunking, and then its CPU.**
   - A frame comes back 297 ms after it was spoken with one call, and
     0.5 to 0.7 s at 16 and 32. Stage 1 decodes 5 frames a chunk.
   - Its API server process spent 541 CPU-s at 16 and 953 CPU-s at 64,
     about 10 and 15 cores. The stage engines spent 20 to 30.
   - With 28 vCPU behind a container that reports 224, the driver
     itself fell 4.8 s behind its grid at 64.
   - #8329 ran with `uclamp_min=1024`. This machine did not have it,
     and set no thread limits.
   - A rerun with `OMP_NUM_THREADS` / a CPU set, or on a bigger host,
     is owed before 64 is read as its ceiling.

3. **cesium's step is not what makes its frames late. The beat's phase
   is.**
   - At 16 calls, a frame's speaker PCM is made 33 ms after the engine
     is given its microphone frame. The caller hears it at 106 ms.
   - The difference is the wait for the server's beat. cesium's Mic
     runs every call on a server clock (`Server.epoch`) and tells the
     client how early its frames come (`frame_early_ms`). This driver
     sends on its own grid and ignores that, so each frame waits up to
     a frame for the beat.
   - All calls start in one tick, so they share one phase, and it
     varies by run:
     - per-call latency floor 95–100 ms at 16, 71–79 ms at 32,
       44–67 ms at 64;
     - 30 ms with one call, where the phase happened to fall close.
   - **Lever:** set a call's beat by its first frame, so the client's
     grid is the server's.
   - With that, the floor is mic→PCM plus the network: 26 to 44 ms from
     1 to 128 calls, under the 80 ms bar at every level measured here.

4. **cesium refuses calls past 56 for memory.**
   - Every refusal at 64, 80 and 128 is `memory`
     (`server_error_codes`).
   - The door admits a fed call only if its whole KV window (2048
     frames, PersonaPlex's) fits with every open call's, about 1.1 GiB a
     call against an arena of 70.7 GiB.
   - A 30 s call uses about 800 positions of it.
   - vLLM-Omni bounds a call at 3000 tokens (`max_model_len`) and takes
     them as it goes.
   - This is what the cookbook says the server does: with no
     `--max-session-seconds`, an H100 takes about 50 calls of any
     length. The run did not set it.
   - The 128 of `../../personaplex/README.md` and `../../ruler` were measured
     with the call's length bounded (or in-process, before the door
     counted the window). They were on an H100 too.
   - **Next run:** `--max-session-seconds 60`. Beyond that, FP8 KV
     would halve what a call is owed.

5. **What the clock does when the client is late.**
   - From 64 calls up, the driver (on the same 28 vCPU) sends up to
     370 ms late. A frame that misses its beat is "slipped": the clock
     does not wait, and the call goes on (4–5 slips a call in the server
     log).
   - At 80, 17 calls came out with 401 output frames for 400 input
     frames. The driver's strict frame count rejects that (the `drain`
     errors), and the extra frame shifts the latency of the rest of the
     call (p50 198 ms).
   - The stalls of cesium's steady player at 64 are not these slips.
     With a 120 ms buffer replayed from the packets, every call ran dry
     at one moment, 25.0 s in, for 205 ms. That is one stall of the
     whole server, and the collector's 121 ms pause is the first
     suspect.
   - **Lever:** a slipped frame's late audio should replace the filler,
     not follow it, so input and output stay one to one.

6. **GC.** The collector's longest pause grows with the calls: 64 ms at
   16, 121 at 64, 145 at 80. Its 2 pauses a level are the largest single
   stalls in the journal, and a likely part of the max frame latencies at
   64 and up (430–635 ms). Not yet lined up in time.

## What is not in these numbers

- One run of each level. The driver shared the server's 28 vCPU.
- vLLM-Omni at 80 and 128, and with its CPU limited (point 2).
- What either engine says: all audio is the same clip, and nobody
  interrupts.
- Cost: RunPod H100 SXM at $4.39 an hour, about 25 minutes for both
  sweeps with setup, and about $1.90 with the CPU pod that prepared the
  locks.
