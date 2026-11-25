# MiniCPM-o 4.5, full duplex, on one H200

How many calls one card keeps on time, SGLang-Omni's and cesium's, and what
cesium says against the vendor's own loop. 2026-11-24 and 25, NUS Hopper,
one H200 141 GB and the 12 cores that come with it (Xeon 8480+), the
site's PyTorch container; `openbmb/MiniCPM-o-4_5` at `fb09628e`, bf16.

**The two columns are not yet the same thing.** SGLang-Omni is the whole
model: microphone in, waveform out. cesium has the ear, the backbone and
the speech decoder; the waveform (flow and HiFT) is being written, and a
call of cesium's ends at the speech decoder's codes. In the first round
it had no ear either, and was given what the vendor's made of the
microphone. What a column of cesium's says is of that much of the model.

## The call

`scripts/sglang_omni_calls.py` and `scripts/minicpm_o_calls.py`, the same
call either way: 90 s of microphone, every 15 s a question (two clips of
SGLang-Omni's own tests, in turn) and then silence to answer in; N calls
opened across the first 15 s, their seconds beginning all over the second.
The model takes a second at a time (a unit) and answers it: it listens, or
says a second of speech. Default voice and instructions, sampled as each
engine samples by default. About a fifth of the units speak, in both
(`speaking_units_fraction`: 0.10 to 0.26 there, 0.19 to 0.24 here).

- **lag**: when a unit's answer was whole, less when the client had sent
  the unit's last audio. SGLang-Omni's is the receipt of its own
  `sglang.unit.done`, scored by its own `score_session`; cesium's is the
  backbone at the `<unit>` it waits at and the speech decoder stopped, and
  the wait for the server's beat (a tenth of a second) is counted.
- **late**: a unit whose lag is over a second, or never answered.
- **holds N calls**: SGLang-Omni's own gate (its guide, "Serving
  metrics"): at most 1% of units late, no call failed or refused.

## SGLang-Omni: the baseline, frozen

Commit `ae65c7c5` (main of 2026-11-24), torch 2.14.1+cu130, sglang 0.5.23.
`scripts/hpc_sglang_omni_minicpm.sh`; every level ran once, and none was
run again. Four launches, from its documents to the most it lists:

| config | what it adds to `--variant session --enable-realtime` |
|---|---|
| `documented` | nothing but `--max_sessions` |
| `budgeted` | the memory recipe of its own capacity record (its PR 2869), sized for an H200 |
| `compiled` | and torch.compile of the thinker, the talker and the flow model |
| `half` | and the flow model in bfloat16, which its guide says changes the voice slightly |

Late units of all, and lag in ms (p50 / p99):

| calls | documented | budgeted | compiled | half |
|---|---|---|---|---|
| 8 | 0 of 720, 40 / 230 | 0, 35 / 209 | 0, 39 / 213 | 0, 41 / 254 |
| 16 | 0 of 1440, 45 / 335 | 0, 41 / 302 | 0, 41 / 295 | 2, 43 / 343 |
| 32 | 0 of 2880, 64 / 536 | 0, 59 / 561 | 0, 59 / 506 | 0, 52 / 462 |
| 48 | | 0 of 4320, 69 / 628 | 0, 73 / 671 | 0, 79 / 651 |
| 64 | | **79 of 5760 (1.37%)**, 113 / 1047 | **113 (1.96%)**, 94 / 1257 | 4 (0.07%), 88 / 830 |
| 72 | | | | **576 of 6480 (8.9%)**, 95 / 1794 |
| 80 | | | | **1147 of 7200 (15.9%)**, 105 / 3328 |
| 96 | | | | **1388 of 8640 (16.1%)**, 115 / 3535 |

It holds **48 calls** as documented and budgeted, and **64** with the
flow in half precision; 72 it does not, and no call failed or was refused
at any level above. `documented` reserves every slot a full-length call
and was launched with 8 and 32 slots; the others with 64. The 72 and up
are a server of 96 slots with its pools sized by the slot (3200 positions
of thinker KV and 256 MiB of perception, which is what the recipe gives a
slot at 64). Left at the recipe's 16 GiB, perception ran out of memory at
96 calls, and those levels are not read: `half/undersized/`. So sized, 128
slots do not fit the card.

Its own recorder, at 8 calls (`documented/m8-n8.stages.json`, p50 of a
stage's service time): perception 8 ms, thinker 23 ms a unit that listens,
talker 60 ms a unit that speaks and the voice decoder 39 ms (its p95: the
units that speak). A unit that speaks is whole in 190 ms.

For scale, its record on an H100 is 4 calls held, 8 in doubt.

## cesium against the vendor's loop

`scripts/minicpm_o_vendor.py`: the checkpoint's own `MiniCPMODuplex`,
unchanged, greedy, over the call's microphone, in float32 (transformers
4.51.0, which it asks for). It wrote down what it gave its backbone (a
prompt of 8 tokens, 60 vectors of reference audio and 2 tokens; ten vectors
a second) and what it said. `scripts/minicpm_o_calls.py check`: cesium,
greedy, over the same vectors.

| | text tokens | S3 codes | turns ended |
|---|---|---|---|
| vendor, float32 | 282 | 50 | 1 |
| cesium, float32 (`check-float32.json`) | 282, all equal | 50, all equal | 1 |
| cesium, bfloat16 (`check-bfloat16.json`) | 282, all equal | equal to the 14th | 1 |

Token for token in the vendor's precision, on the real weights, the first
time they were loaded. In the precision it serves in the text is the same
and the codes part at the fourteenth, as a sampled decoder's do in bf16.
The vendor's loop took 100 ms a second of call, one call at a time; cesium
took 3.5 s for the 90.

## cesium: three runs

`scripts/hpc_minicpm_o_calls.sh`. Late units of all, lag p50 / p99 in ms.

| calls | run 1: as written | run 2: deadlines | run 3: and room |
|---|---|---|---|
| 8 | **156 of 720 (22%)**, 483 / 8016 | 0, 73 / 211 | |
| 16 | **288 of 1440 (20%)**, 514 / 3057 | 0, 85 / 246 | |
| 32 | **487 of 2880 (17%)**, 513 / 2211 | 0, 87 / 298 | |
| 48 | **796 of 4320 (18%)**, 500 / 2562 | 0, 89 / 320 | |
| 64 | (54 let in) **19%** | 0 of 5760, 94 / 378 | 0, 95 / 362 |
| 80 | | 0 of 7200, 90 / 382 | |
| 96 | | 1 of 8640, 214 / 656 | 0 of 8640, 103 / 394 |
| 104 | | | 2 of 9360 (0.02%), 278 / 617 |
| 112 | | (107 let in) 1 of 9630, 455 / 769 | **139 of 10080 (1.4%)**, 441 / 856 |
| 120 | | | **761 of 10800 (7%)** |
| 128 | | (107 let in) 11 of 9630 (0.11%), 417 / 839 | **368 of 11520 (3.2%)** |

**Run 1** is the branch as it was, with the one change without which no
call was let in (below). A fifth of the units late at 8 calls, with the
card a tenth busy: not a slow engine, a wrong clock. **Run 2** dates what
a node says of an element by that element. **Run 3** makes a window that
emits pages wait for room; it ran with 3200 positions of context a call,
as SGLang-Omni's larger servers have, where run 2 had 4096 and its door let
107 in and refused the rest (`refused_why`: memory).

The backbone and the speech decoder hold **104 calls** by SGLang-Omni's
gate, 96 with no unit late, where SGLang-Omni holds 64 of the whole model.
At 48 calls the 99th unit of a hundred is whole in 320 ms against its 630
to 670; at 64, 378 against 830. Those are not the same work: its 39 ms of
voice decoder and 8 ms of perception are in its numbers and nothing of
either is in cesium's.

What stops cesium at 112 is not the card, which is 40% busy. Every stepper
of a device runs on one thread: at 96 calls the backbone's batches are 40 s
of the 90, the speech decoder's 17 s, and there are 15 000 batches, each
through the scheduler and Python. The speech decoder's are 3.5 rows each:
it says a code a batch, 26 batches a unit, and calls speak at different
times.

## The second round: where the time went

`cesium/run-4` to `run-6`. A level now says, from the engine's journal,
how long a row was ready before its step and how much of the level each
stepper ran (`waits`). At 128 calls the steppers of the device ran 58% of
the time, the card was half idle, and a unit's answer was half a second
old: nothing was slow, rows were waiting for each other.

| calls | run 4: five codes a batch | run 5: a batch of what is ready | run 6: and cesium's ear |
|---|---|---|---|
| 96 | 0 of 8640, 109 / 336 | | |
| 112 | 0 of 10080, 176 / 646 | | |
| 128 | **389 of 11520 (3.4%)** | 0 of 11520, 111 / 354 | 0 of 11520, 122 / 380 |
| 160 | | 0 of 14400, 114 / 368 | 0 of 14400, 128 / 420 |
| 192 | | 0 of 17280, 125 / 411 | |
| 224 | | 0 of 20160, 133 / 457 | |

5. **The speech decoder said a code a batch** (`speech.py`,
   `sched/autoregressive.rs`): 26 batches a second of speech, two thirds
   of the engine's batches, three rows each. A node that reads a stream
   may now run several positions a batch on the device, and stops where it
   says fewer than it was asked for. Five codes a batch: run 4.
6. **An element waited for everyone's talk to end** (`reader.py`). The
   two decoders ran the elements they read apart from the positions they
   say, as a prompt is run apart from talk: a new second waited for every
   call that was speaking to finish its unit, and a new call's prompt,
   ranked after all talk, waited for a lull that never came (the units
   answered a minute late in run 3). One batch of whatever is ready: run 5.
7. **Nearly half the arena was empty** (`engine.py`). A chunk was the
   largest page rounded up to a power of two: 4 MiB for the backbone's
   page of 2.25, one page in each. The door counted a call at that price
   and let in 136; with chunks of whole pages it lets in the 224 asked for.
8. **A second was held for the next beat's calls** (the bench's clock). An
   answer is due when its second is whole; with a lead of less the
   scheduler held it, the engine idle, for calls that had not come.

Run 6 hears the microphone with cesium's own ear, held to the vendor's on
the real weights (`run-6/check-float32.json`): its vectors are within
0.03 of 13, and microphone to codes is the vendor's loop token for token,
282 text tokens and 50 codes. With it, 160 calls have no unit late and the
hundredth unit is whole in 420 ms; SGLang-Omni's 64 calls, the whole
model, have theirs in 830. The ear keeps thirty seconds of keys and values
a call, 147 MB, and the levels above 160 were not run with it.

## What the first round found

1. **No call was let in** (`python/cesium/pipeline.py`). The backbone's
   outputs had the default buffer, a million positions, and the door sets
   aside a buffer's worth of pages for the second output of a call the
   world feeds: every call was refused for memory. The branch's own test
   failed on it. Their buffer is now 8192.
2. **An answer was dated by the second after it**
   (`core/src/sched/deadline.rs`). A node that reads an element and says a
   piece of it had its steps dated by the next element, which it reads only
   when it has stopped; the scheduler, for which sooner than the clock is
   worth nothing, held every step of a spoken unit back. Run 1 against
   run 2. `stretch_tests::what_is_said_of_an_element_is_due_when_the_element_is`.
3. **A reader that fell behind ended the call** (`core/src/sched/window.rs`).
   A window that emits pages ran with room for one position and pushed
   ten: `output window full`, and the call failed (4 of 112, 8 of 128 in
   `run-2/context-3200/`). It waits for a step's worth now.
   `stretch_tests::a_window_that_emits_pages_waits_for_room_for_a_steps_worth`.
4. **The test's own premise** (`tests/models/test_minicpm_o.py`). It
   expected a random model never to stop of itself; it had never run as far
   as that line. The three calls are now a model that talks on, one that
   takes turns, and one that mostly stops at once, and each is checked to
   be that.

And of the baseline's harness, none of it SGLang-Omni's fault: the site's
container names `MASTER_PORT`, which every one of its stages then took for
its own; its startup lock is an `flock` in the temporary directory, and one
left on a shared directory by a job that died was waited for by the next;
torchcodec found no FFmpeg. `scripts/hpc_sglang_omni_minicpm.sh` says how
each is met.

## What is not known yet

- cesium with a waveform. A call's codes are spoken by a flow model of 16
  layers, ten steps of it twice over, and a vocoder: SGLang-Omni's own
  count is 39 ms a unit that speaks, at five steps. Until cesium's runs,
  its 160 and 224 are an upper bound on what the whole model will hold.
- Where SGLang-Omni stops between 64 and 72; and where cesium stops at
  all: at 224 calls the device's thread is three quarters busy and the
  card a little over half.
- Every level is one run.
- The door foresees a round as a step of each stepper. A unit of this model
  is up to fifty, and what the door lets in is bounded by memory alone.
