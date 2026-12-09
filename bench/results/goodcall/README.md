# Good calls under random arrivals, on one H200

How many calls one card keeps good as they come and go at random, and what
each call's latency is as the calls on the line grow. PersonaPlex-7B on
trio against vLLM-Omni, MiniCPM-o 4.5 on trio against SGLang-Omni.
Every system is driven by the same client (`python -m trio_engine.bench.caller`)
and read by the same reader (`python -m trio_engine.bench.goodcall`).

## How

- **Arrivals:** Poisson, a call's length log-normal (median 45 s), from an
  empty server: a warm-up of twice the mean call, then a window of 300 s
  whose calls are measured, run until each has hung up. A load is in
  Erlangs, the calls on the line on average. A table of arrivals is made
  once a load and a seed (`tables/`) and drives every system.
- **The wire:** every call sends 20 ms of microphone a packet, as a
  browser does, to every server. What a server does with packets that are
  not its frames is its own.
- **Latency:** client and server on one machine, from the packet that
  completes a frame (PersonaPlex, 80 ms) or a unit (MiniCPM-o, a second)
  to all of its answer back: the engine's time, no network.
- **A good call** is let in, picked up within 5 s, whole (every frame or
  unit it is owed is answered, in real time), with no error. Every server
  is hung up on by the same rule: as soon as it has answered what the
  reader will ask of it.
- **F**, the model's own floor: the least, over the systems, of the median
  per-call p99 of twelve calls one at a time. PersonaPlex 35.6 ms,
  MiniCPM-o 156 ms, both trio's.
- **C(B)**: the most Erlangs at which 99 % of the calls are good with their
  p99 within F + B.
- Each baseline is read at the best of its configurations at each load
  (vLLM-Omni's `codec_chunk_frames` 1, 2 and 5; SGLang-Omni's `half`),
  trio at one. One seed a load.

Systems: vLLM-Omni `e9f3873` (#8329), its deploys here as `deploy-*.yaml`;
SGLang-Omni `ae65c7c5`, `half`, 96 slots; trio at 96 slots for
MiniCPM-o. Each call's record is on the lab's scratch; every reading of
every run is in `personaplex.json.gz` and `minicpm-o.json.gz`.

## Latency against the calls on the line

`latency-p99.svg` (and `-p95`): each call's p99, averaged over the calls,
its worst call dotted, a rule where more than 1 % of calls first fail.

| PersonaPlex, ms | 1 | 8 | 16 | 24 | 32 | 40 | 48 | 56 | 64 | > 1 % fail |
|---|---|---|---|---|---|---|---|---|---|---|
| trio | 36 | 35 | 38 | 43 | 47 | 52 | 54 | 59 | 62 | 72 |
| vLLM-Omni | 107 | 157 | 188 | 293 | 584 | 594 | | | | 48 |

| MiniCPM-o 4.5, ms | 1 | 8 | 16 | 24 | 32 | 40 | 48 | 56 | 64 | 72 | > 1 % fail |
|---|---|---|---|---|---|---|---|---|---|---|---|
| trio | 165 | 201 | 245 | 287 | 309 | 341 | 374 | 403 | | | 64 |
| SGLang-Omni | 159 | 227 | 293 | 376 | 510 | 633 | 1037 | 1386 | 2294 | 2953 | 80 |

- trio's calls fail at its door, which refuses a call it has no memory
  for (5 % at 72 for PersonaPlex, 2.8 % at 64 for MiniCPM-o); every call it
  lets in is whole.
- vLLM-Omni holds more calls only with larger chunks (`cc2` from 24,
  `cc5` from 32), trading latency for them; at 48 calls 15 % break.
- SGLang-Omni lets everyone in, and its latency climbs: its worst call is
  5.8 s at 64.

Realtime-Venus, MiniCPM-o trained to hand tasks off, served at 96 slots
the same way (trio alone: nothing else serves it), its calls asked tasks
and telling no results: 143, 274, 338, 374, 398 and 421 ms at 1, 32, 48,
56, 64 and 72 calls, every call let in and whole; C(B) 36 at 300 ms and at
least 72 from 500 (`../realtime-venus/README.md`).

## C(B)

`personaplex.svg`, `minicpm-o.svg`; the tables in `personaplex.txt`,
`minicpm-o.txt`. `<8` is below the least load run, not zero.

| PersonaPlex, B in ms | 25 | 50–100 | 150 | 200 | 300 | 400–500 | 750–1000 |
|---|---|---|---|---|---|---|---|
| trio | 32.6 | 65.6 | 65.6 | 65.6 | 65.6 | 65.6 | 65.6 |
| vLLM-Omni | <8 | <8 | 8.2 | 10.5 | 17.7 | 24.0 | 40.5 |

| MiniCPM-o 4.5, B in ms | ≤100 | 150 | 200 | 300 | 400 | 500 | 750 | 1000 |
|---|---|---|---|---|---|---|---|---|
| trio | <8 | 8.7 | 16.1 | 35.1 | 57.7 | 58.9 | 58.9 | 58.9 |
| SGLang-Omni | <8 | <8 | 8.4 | 16.4 | 17.6 | 24.2 | 26.5 | 35.7 |

## Moshi against kyutai's own server

kyutai's Moshi (`kyutai/moshiko-pytorch-bf16`) on `trio serve`, every
call keeping its 3000 frames, against kyutai's `python -m moshi.server`
(moshi 0.2.13) on the same card, at `ad60fb9`; `moshi.txt`,
`moshi.json.gz`. kyutai's server speaks Ogg Opus, still 20 ms of
microphone a packet, and leaves a call's first frame unanswered: its
frames are paired with the microphone's a frame later. It takes one call
at a time, so only its floor is run.

| Moshi, ms | alone | 1 | 16 | 32 | 48 | 64 | 72 |
|---|---|---|---|---|---|---|---|
| trio | 35 | 35 | 37 | 42 | 50 | 56 | 56, 5 % refused |
| kyutai | 20 | one call at a time | | | | | |

- One call alone is answered 15 ms sooner by kyutai's server than by
  trio's (F = 20.3 ms here); trio's 35 ms is PersonaPlex's floor too.
- trio carries 65.6 Erlangs with 99 % of calls good from B = 50 ms on
  (3.4 at 25 ms); kyutai's server carries one call.
- PersonaPlex at the same commit, against the runs above (`fd62782`):
  34, 36, 44, 58, 60 ms at 1, 16, 32, 64 and 72 calls (36, 38, 47, 62,
  61 before), 21 refused at 72 both times.

## Hibiki-Zero

Callers speak French (`fr24k-240.wav`, kyutai's samples looped), the
same tables as PersonaPlex's. kyutai's own server (`hibiki-zero serve`
at `871e89d`, bf16) serves one call at a time, so it ran the twelve
serial calls alone; its 0x01 Opus pages are decoded on arrival to be
counted, and its first two frames, which it never sends, are its shift
(+160 ms), so both are timed from the frame a step read. `hibiki-zero.txt`
and `.svg`; F is kyutai's, 27.6 ms.

| Hibiki-Zero, ms | 1 | 64 | 96 | 128 | > 1 % fail |
|---|---|---|---|---|---|
| trio | 36 | 59 | 67 | 75 | 128 (6.4 % refused) |
| kyutai | 28 | | | | serves one call at a time |

trio carries 70.8 Erlangs at B = 50 ms and 101 from B = 75 ms on,
trio at `25f8f4c`.

## Reproducing

`scripts/hpc_goodcall.sh submit 'PLAN'` on a snapshot of a commit (the
script's header has the plan's form); `progress.log` is every job of these
runs. The baselines ran at `6bd257e`, trio at `fd62782` (the runs'
directories on scratch name them `7ed0b69` and `64c81cb`, as they were on
the branch they were run from). Between the two, the scheduler stopped
holding a batch for input that cannot come before the next beat (trio's
alone), and the client counts the units a call is owed from where the
server says its units begin, which of these servers only trio says.
