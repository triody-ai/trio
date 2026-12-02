# PersonaPlex-7B, full duplex, on one H100: vLLM-Omni against cesium

vLLM-Omni's fastest published PersonaPlex run
([vllm-omni#8329](https://github.com/vllm-project/vllm-omni/pull/8329), head
`e9f3873`) and cesium, on the same card, each set up as well as the card
allows and pushed until it no longer keeps its calls in real time. Both
are driven by **vLLM-Omni's own load driver**, the one that pull request
publishes its numbers with. On top of the driver's measures sit cesium's:
frame latency, TTFP, and what each part of the engine did.

The runs were made by `scripts/pod_personaplex_vs_vllm_omni.sh` (`setup`,
then `run`) and tabulated by `scripts/personaplex_compare.py`. Each lives
in a directory of its own:

- **`limits/`**: the comparison below.
- **`tuned/`**: the same setup, with one driver for all calls, which
  broke at 64 calls before either server did.
- **`as-shipped/`**: vLLM-Omni's deploy as shipped and the host as it
  came. Its README has the method in full.

Each level keeps the driver's rows (`sessions.json`), the GPU every
200 ms, the server's CPU seconds by thread, its `/metrics` before and
after, and cesium's `/journal`. Every packet is in `raw.tgz` beside it,
which is not in git.

## How it ran

- **Machine:** RunPod secure cloud, one H100 80 GB HBM3, a container of
  26 vCPU.
- **Host, the same for both:**
  - `uclamp_min=1024`, as #8329 ran its H100;
  - thread pools of 4, since a pool sized to the host's 208 CPUs is not
    this container's.
- **vLLM-Omni** (`vllm-omni-deploy.yaml`): its deploy raised to 160
  sessions, with Stage 0 at 0.76 of the card and Stage 1 at 0.12.
  `max_model_len` stays at 3000.
- **cesium:** `--sessions 160 --max-session-seconds 60
  --gpu-memory-utilization 0.87`.
- **Load:** N calls start in one tick. Each plays the same 30 s clip on
  an 80 ms grid, then drains for 20 s.
- **Drivers:** a level's calls are split over drivers of at most 24
  calls (`scripts/personaplex_load.py --per-driver 24`). The tuned run
  showed one driver falling behind at 64 calls.
- **Levels:**
  - Each server climbs 1, 16, 32, 48, … while it keeps 90 % of its calls
    in real time.
  - At the first level it fails, it tries halfway back to the last level
    it held.
  - Then it repeats the highest level it held (`-again`).
- **Two passes:**
  - `strict/` judged a level by the driver's whole bar.
  - `pace/` climbed on from where `strict/` stopped (cesium from 32,
    vLLM-Omni from 80), judging a level by RTF and drift alone.

## The bar

By the driver, a call is in real time if:
- its stream RTF is at most 1.01 and its drift at most 200 ms;
- a player with 120 ms of buffer never runs dry;
- the driver accepts it.

The tables below hold to all of that but one check. The driver refuses a
call answered with more frames than it sent, and at two levels cesium
answered 401 frames for 400. That is the server's beat falling on the
edge of a driver's frames ("What the numbers say", 4). It is fixed on
this branch but not yet measured, and here such a call counts as in
real time if it passes the rest. The driver's own count is in each
`table.md`.

## Calls held

`refused`: calls the server did not let in. `stalled`: calls whose
steady player ran dry. `drift`: calls drifting past 200 ms. `+1 frame`:
calls answered with a frame more than they sent.

| engine | N | in real time | refused | stalled | drift | +1 frame |
|---|---|---|---|---|---|---|
| vllm-omni | 1 | 1/1 | 0 | 0 | 0 | 0 |
| vllm-omni | 16 | 16/16 | 0 | 0 | 0 | 0 |
| vllm-omni | 32 | 32/32 | 0 | 0 | 0 | 0 |
| vllm-omni | 48 | 48/48 | 0 | 0 | 0 | 0 |
| vllm-omni | 64 | **64/64** | 0 | 0 | 0 | 0 |
| vllm-omni | 72 | 71/72 | 0 | 1 | 0 | 0 |
| vllm-omni, again | 72 | 26/72 | 0 | 46 | 0 | 0 |
| vllm-omni | 80 | 49/80 | 0 | 31 | 0 | 0 |
| vllm-omni, `pace/` | 80 | 57/80 | 0 | 23 | 0 | 0 |
| vllm-omni | 88 | 0/88 | 0 | 88 | 2 | 0 |
| vllm-omni, again | 88 | 9/88 | 0 | 79 | 0 | 0 |
| vllm-omni | 96 | 0/96 | 0 | 96 | 96 | 0 |
| cesium | 1 | 1/1 | 0 | 0 | 0 | 0 |
| cesium | 16 | 16/16 | 0 | 0 | 0 | 0 |
| cesium | 24 | 24/24 | 0 | 0 | 0 | 0 |
| cesium, again | 24 | 24/24 | 0 | 0 | 0 | 0 |
| cesium | 32 | 28/32 | 0 | 4 | 0 | 17 |
| cesium, `pace/` | 32 | 32/32 | 0 | 0 | 0 | 0 |
| cesium | 48 | 37/48 | 0 | 11 | 0 | 31 |
| cesium | 64 | 64/64 | 0 | 0 | 0 | 0 |
| cesium | 80 | 80/80 | 0 | 0 | 0 | 0 |
| cesium | 96 | 96/96 | 0 | 0 | 0 | 0 |
| cesium | 112 | 110/112 | 0 | 2 | 1 | 0 |
| cesium | 128 | **128/128** | 0 | 0 | 0 | 0 |
| cesium | 144 | 133/144 | 7 | 4 | 0 | 0 |
| cesium, again | 144 | 123/144 | 4 | 0 | 17 | 4 |
| cesium | 152 | 130/152 | 22 | 0 | 0 | 0 |
| cesium | 160 | 139/160 | 21 | 0 | 0 | 16 |

## What a caller hears

A frame's latency runs from the send of input frame k completing to the
packet that completes output frame k arriving. It is late past 80 ms.

| engine | N | TTFP p50 ms | frame latency p50 / p90 / p99 ms | late frames | GPU util | server CPU s |
|---|---|---|---|---|---|---|
| vllm-omni | 1 | 112 | 285 / 445 / 447 | 100 % | 14 % | 22 |
| vllm-omni | 32 | 164 | 377 / 538 / 587 | 100 % | 42 % | 76 |
| vllm-omni | 64 | 245 | 418 / 579 / 629 | 100 % | 42 % | 92 |
| vllm-omni | 80 | 248 | 493 / 658 / 775 | 100 % | 39 % | 99 |
| vllm-omni | 96 | 291 | 647 / 1494 / 1830 | 100 % | 39 % | 104 |
| cesium | 1 | 36 | 33 / 34 / 34 | 0 % | 11 % | 9 |
| cesium, `pace/` | 32 | 86 | 79 / 86 / 89 | 50 % | 15 % | 14 |
| cesium | 64 | 98 | 95 / 117 / 120 | 67 % | 20 % | 18 |
| cesium | 96 | 90 | 91 / 122 / 126 | 65 % | 23 % | 22 |
| cesium | 128 | 112 | 122 / 135 / 142 | 100 % | 26 % | 27 |
| cesium | 144 | 131 | 130 / 302 / 383 | 100 % | 28 % | 30 |
| cesium | 160 | 132 | 128 / 172 / 195 | 89 % | 30 % | 35 |

## What cesium did

From `/journal` over each level of `pace/`. Mic→PCM made is measured
inside the engine, from a frame given to the frame of speech made for it.

| N | mimi_enc batch p50 / p99 ms | moshi batch p50 / p99 ms | mimi_dec batch p50 / p99 ms | mic→PCM made p50 / p99 ms | slow steps | GC pauses (max ms) |
|---|---|---|---|---|---|---|
| 32 | 6.8 / 7.4 | 15.7 / 16.7 | 6.5 / 7.7 | 30.6 / 33.3 | 0 | 2 (38) |
| 64 | 6.8 / 8.0 | 21.3 / 23.8 | 6.3 / 7.7 | 37.6 / 41.2 | 1 | 2 (132) |
| 96 | 7.0 / 7.7 | 28.1 / 31.4 | 6.9 / 8.6 | 46.0 / 49.6 | 2 | 2 (167) |
| 128 | 7.3 / 10.3 | 32.1 / 39.6 | 7.2 / 14.3 | 53.5 / 69.4 | 5 | 1 (308) |
| 144 | 8.2 / 10.9 | 36.8 / 43.0 | 7.0 / 10.5 | 59.2 / 65.9 | 2 | 2 (288) |
| 160 | 7.1 / 20.4 | 29.5 / 43.1 | 7.4 / 24.9 | 61.9 / 143.6 | 185 | 2 (437) |

## What the numbers say

1. **On this card cesium holds 128 calls and vLLM-Omni 64.**
   - vLLM-Omni holds 64 with no stall.
     - 72 held once in two runs: 71/72, then 26/72.
     - 80 held 49 and 57 calls, and from 88 almost none were in real
       time.
   - cesium keeps every level from 64 to 128 at 98 % or more, and 128
     with no stall.
     - 144 held once in two runs: 133/144, then 123/144.
     - 152 and 160 hold 130 and 139 calls.
   - #8329 reports 80 for vLLM-Omni on its own H100 host. On this host
     80 held 57 of 80 at best.

2. **Neither stops for want of GPU.**
   - **vLLM-Omni:** its GPU is 33–43 % busy at every level past 32. Its
     stream RTF stays at 1.003 or below through 88, yet the steady player
     runs dry: speech comes in chunks of five frames, and the chunks come
     late. At 96 the streams fall behind outright, drifting over a
     second.
   - **cesium:** its GPU is 30 % busy at 160, and the model's batch of
     137 takes 37 ms of the 80.
     - Past about 138 calls the door refuses the rest as `late`. Its fit
       of what a round of steps costs says one more call would no longer
       fit a beat, and the calls already open would be late.
     - The refused calls were never opened, and the calls let in stayed
       in real time.
     - At 160 the door still let in 139, and 185 steps ran slow.

3. **What a caller hears differs by four to nine times.**
   - **vLLM-Omni:** a frame arrives 285 ms after it was sent with one
     call, and 418 ms (p50) with 64. Every frame is late, since a frame
     waits for its chunk of five.
   - **cesium:** 33 ms with one call. With many it is 79–130 ms (p50).
     - The engine's part is 31–62 ms, mic→PCM made.
     - The rest is the wait for the beat. The calls are split over
       drivers that each start their grid at a time of their own, the
       driver ignores `frame_early_ms`, and the server keeps one beat for
       all calls, so most drivers wait out their phase.

4. **The beat fell on a driver's edge at 32 (`strict/`) and at 48
   (`pace/`).**
   - The server's beat ran from its own start, wherever that fell
     against a caller.
   - A call whose frames came on its edge was in step only with a frame
     of silence in hand. It was heard a frame later and answered with a
     frame more than it sent: 17 of 32 calls, and 31 of 48.
   - Others drifted in and out and ran dry for 0–2 ms.
   - **Fix:** on this branch the first call sets the beat, a quarter of
     a frame time after its audio comes, as the scheduler's beat already
     was. Its effect here is not measured yet.

5. **The collector pauses once or twice a level, longer with more
   calls.**
   - It paused for 38 ms at 32 calls, 308 ms at 128 and 437 ms at 160.
   - The collector is meant to be off while a call is open
     (`engine._unstopped`), so these pauses are the first thing to place
     in time.

## What is not in these numbers

- **The KV each server keeps for a call differs.**
  - cesium was told a call lasts at most 60 s, so its door owes a call
    the KV of 60 s.
  - vLLM-Omni allocates KV as a call goes, up to 3000 tokens (4 min).
  - For calls of minutes, cesium's door would let fewer in. Told
    nothing, it held 56 (`as-shipped/`).
- **The beat fix**, measured.
- **One run of each level**, but for the repeats.
- **Every call plays the same 30 s clip**, and nobody interrupts.

**Cost.** RunPod H100 SXM at $4.39 an hour: $3.28 for both passes. The
`tuned/` run cost $1.55 and `as-shipped/` $1.90.
