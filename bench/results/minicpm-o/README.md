# MiniCPM-o 4.5 full-duplex benchmarks on one H200

This note records how many full-duplex calls one card keeps on time with
SGLang-Omni and with cesium, and how cesium's output compares with the
vendor's own loop.

Setup: 2026-11-24 and 25, on NUS Hopper. One H200 141 GB and the 12 cores that
come with it (Xeon 8480+), in the site's PyTorch container
(`pytorch_2.8.0_cuda_13.0.sif`). Model `openbmb/MiniCPM-o-4_5` at revision
`fb09628e`, bf16.

## Summary

From the third round on, both engines run the same thing: the whole model,
from microphone in to waveform out, with the flow model in half precision and
five Euler steps per chunk.

| | calls kept on time | notes |
|---|---:|---|
| SGLang-Omni (`half`) | 64 | 4 of 5760 units late; 72 calls are 8.9% late |
| cesium, 5 flow steps | 144 | 1 unit late of 12960 (run 17) |
| cesium, 5 flow steps, 160 asked | 135 | the other 25 refused for memory; 3 of 12150 late |
| cesium, the checkpoint's 10 flow steps | 112 | none late |
| cesium, camera on (one frame a second) | 32 | the most that was asked for |

In the first two rounds, cesium's call stopped at the speech decoder's codes
(no flow model or vocoder), so those columns measure only that part of the
model. In the first round cesium also had no audio encoder of its own and was
given the vendor's encoder output for the microphone.

## What is kept

This note and one file, `summary.json`, with one line per level: units late,
lag quantiles, time to the first sound of an answer, how busy each stepper
was, and the card. It holds:

- every level of SGLang-Omni's four configurations and the command each was
  launched with, because its baseline is frozen and will not be run again;
- cesium's last four runs (16 to 19);
- cesium's two checks against the vendor's loop (`against_the_vendors_loop`).

The readings of cesium's runs 1 to 15 are in the tables below. The raw files a
run wrote (every unit of every call, the configurations as SGLang-Omni printed
them, its own recorder's stages) are in this branch's history, not in its
tree.

## The workload

`scripts/sglang_omni_calls.py` (SGLang-Omni) and `scripts/minicpm_o_calls.py`
(cesium) run the same call:

- 90 s of microphone audio, with a question every 15 s (two clips from
  SGLang-Omni's own tests, `query_to_draw.wav` and `query_to_cars.wav`, in
  turn), followed by silence to answer in.
- N calls are opened spread across the first 15 s, so their seconds are
  staggered.
- The model takes one second of audio at a time (a unit) and answers each
  unit: it either listens or says a second of speech.
- Default voice and instructions; each engine samples with its own defaults.
- About a fifth of the units speak in both engines (`speaking`: 0.10 to 0.26
  for SGLang-Omni, 0.19 to 0.24 for cesium).

Readings:

| term | meaning |
|---|---|
| lag | the time a unit's answer is complete, minus the time the client sent the unit's last audio. For SGLang-Omni it is the receipt of its own `sglang.unit.done` event, scored by its own `score_session`. For cesium it is when the backbone reaches the `<unit>` token it waits at and the speech decoder has stopped; the wait for the server's beat (a tenth of a second) is included. |
| late | a unit whose lag is over one second, or that was never answered |
| holds N calls | SGLang-Omni's own gate (its guide, "Serving metrics"): at most 1% of units late, and no call failed or refused |

## SGLang-Omni: the frozen baseline

Commit `ae65c7c5` (main of 2026-11-24), torch 2.14.1+cu130, sglang 0.5.23,
launched by `scripts/hpc_sglang_omni_minicpm.sh`. Every level ran once and was
not run again. Four configurations, from its documentation up to the most it
lists:

| config | what it adds to `--variant session --enable-realtime` |
|---|---|
| `documented` | only `--max_sessions` |
| `budgeted` | the memory recipe from its own capacity record (its PR 2869), sized for an H200 |
| `compiled` | the above, plus torch.compile of the thinker, the talker and the flow model |
| `half` | the above, plus the flow model in bfloat16, which its guide says changes the voice slightly |

The exact command lines are in `summary.json` under `launched_with`.

Units late of all units, and lag p50 / p99 in ms:

| calls | documented | budgeted | compiled | half |
|---|---|---|---|---|
| 8 | 0 of 720, 40 / 230 | 0, 35 / 209 | 0, 39 / 213 | 0, 41 / 254 |
| 16 | 0 of 1440, 45 / 335 | 0, 41 / 302 | 0, 41 / 295 | 2, 43 / 343 |
| 24 | 0 of 2160, 58 / 453 | 0, 55 / 424 | 0, 57 / 426 | 0, 58 / 418 |
| 32 | 0 of 2880, 64 / 536 | 0, 59 / 561 | 0, 59 / 506 | 0, 52 / 462 |
| 48 | | 0 of 4320, 69 / 628 | 0, 73 / 671 | 0, 79 / 651 |
| 64 | | **79 of 5760 (1.37%)**, 113 / 1047 | **113 (1.96%)**, 94 / 1257 | 4 (0.07%), 88 / 830 |
| 72 | | | | **576 of 6480 (8.9%)**, 95 / 1794 |
| 80 | | | | **1147 of 7200 (15.9%)**, 105 / 3328 |
| 88 | | | | **1438 of 7920 (18.2%)**, 109 / 4164 |
| 96 | | | | **1388 of 8640 (16.1%)**, 115 / 3535 |

(`documented` also ran 1, 2, 4 and 12 calls with none late; those levels are
in `summary.json`.)

- SGLang-Omni holds **48 calls** with `documented` and `budgeted`, and **64**
  with the flow model in half precision. It does not hold 72. No call failed or
  was refused at any level in the table.
- `documented` reserves a full-length call's worth for every slot, and was
  launched with 8 and 32 slots. The others were launched with 64 slots.
- The levels from 72 up ran on a server with 96 slots, its pools sized per
  slot: 3200 positions of thinker KV and 256 MiB of perception per slot, which
  is what the recipe gives a slot at 64 slots. With perception left at the
  recipe's 16 GiB, perception ran out of memory at 96 calls; those levels are
  not counted (`undersized_and_not_read`). Sized this way, 128 slots do not fit
  on the card.
- Its own recorder at 8 calls (p50 of each stage's service time): perception
  8 ms, thinker 23 ms per listening unit, talker 60 ms per speaking unit, and
  the voice decoder 39 ms (its p95, which is the speaking units). A speaking
  unit is complete in 190 ms.
- For scale, SGLang-Omni's own record on an H100 is 4 calls held and 8 in
  doubt.

## cesium against the vendor's loop

`scripts/minicpm_o_vendor.py` runs the checkpoint's own `MiniCPMODuplex`,
unchanged and greedy, over the call's microphone in float32 (transformers
4.51.0, the version it asks for). It records what it gave its backbone (a
prompt of 8 tokens, 60 vectors of reference audio and 2 tokens; ten vectors
per second) and what it said. `scripts/minicpm_o_calls.py check` runs cesium,
greedy, over the same vectors.

| | text tokens | S3 codes | turns ended |
|---|---|---|---|
| vendor, float32 | 282 | 50 | 1 |
| cesium, float32 | 282, all equal | 50, all equal | 1 |
| cesium, bfloat16 | 282, all equal | the first 14 equal (48 codes in all) | 1 |

- In the vendor's precision, cesium matches token for token on the real
  weights, the first time they were loaded.
- In the precision cesium serves in (bfloat16), the text is identical and the
  codes diverge after the fourteenth, as a sampled decoder's do in bf16.
- The vendor's loop took 100 ms per second of call, one call at a time; cesium
  took 3.5 s for the 90 s call.

## The first round: runs 1 to 3

`scripts/hpc_minicpm_o_calls.sh`. The call ends at the speech decoder's codes.
Units late of all units, and lag p50 / p99 in ms:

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

- **Run 1** is the branch as it was, plus the one change without which no call
  was let in (finding 1 below). A fifth of the units were late at 8 calls,
  with the card a tenth busy: the engine was not slow, the deadlines were
  wrong.
- **Run 2** dates the steps a node takes on an element by that element
  (finding 2).
- **Run 3** makes a window node that emits pages wait for room (finding 3). It
  ran with 3200 positions of context per call, as SGLang-Omni's larger servers
  have. Run 2 had 4096, and at that size the door (cesium's admission check)
  let 107 calls in and refused the rest for memory (`refused_why`: memory).

The backbone and the speech decoder hold **104 calls** by SGLang-Omni's gate,
and 96 with no unit late; SGLang-Omni holds 64 of the whole model. At 48
calls, cesium's p99 lag is 320 ms against SGLang-Omni's 630 to 670; at 64, 378
against 830. These are not the same work: SGLang-Omni's numbers include its
39 ms of voice decoder and 8 ms of perception, and cesium's include neither.

What stops cesium at 112 calls is not the card, which is 40% busy. All
steppers of a device run on one thread. At 96 calls, the backbone's batches
take 40 s of the 90 and the speech decoder's 17 s, and there are 15,000
batches, each going through the scheduler and Python. The speech decoder's
batches average 3.5 rows: it produces one code per batch, 26 batches per unit,
and calls speak at different times.

### What the first round found

1. **No call was let in** (`python/cesium/pipeline.py`). The backbone's
   outputs had the default buffer of a million positions, and the door sets
   aside a buffer's worth of pages for the second output of a call the world
   feeds, so every call was refused for memory. The branch's own test failed
   on this. Their buffer is now 8192.
2. **An answer was dated by the following second**
   (`core/src/sched/deadline.rs`). A node that reads an element and produces a
   piece of it had its steps dated by the next element, which it reads only
   after it has stopped. Since finishing ahead of the clock is worth nothing to
   the scheduler, it held back every step of a spoken unit. This is run 1
   against run 2. Test:
   `stretch_tests::what_is_said_of_an_element_is_due_when_the_element_is`.
3. **A reader that fell behind ended the call** (`core/src/sched/window.rs`).
   A window node that emits pages ran with room for one position and pushed
   ten: `output window full`, and the call failed (4 of 112 and 8 of 128 in
   run 2 at a context of 3200). It now waits for room for a step's worth.
   Test: `stretch_tests::a_window_that_emits_pages_waits_for_room_for_a_steps_worth`.
4. **The test's own premise was wrong** (`tests/models/test_minicpm_o.py`). It
   expected a random model never to stop by itself, but it had never run as
   far as that line. Its three calls are now a model that keeps talking, one
   that takes turns, and one that mostly stops at once, and each is checked to
   behave that way.

Problems in the baseline's harness, none of them SGLang-Omni's fault: the
site's container sets `MASTER_PORT`, which each of its stages then took as its
own; its startup lock is an `flock` in the temporary directory, and a lock
left on a shared directory by a job that died blocked the next job; torchcodec
found no FFmpeg. `scripts/hpc_sglang_omni_minicpm.sh` handles each of these.

## The second round: where the time went

Runs 4 to 6. Each level now also records, from the engine's journal, how long
a row was ready before its step and what fraction of the level each stepper
was running (`waits`). At 128 calls the device's steppers ran 58% of the
time, the card was half idle, and a unit's answer was half a second old:
nothing was slow, rows were waiting for each other.

| calls | run 4: five codes a batch | run 5: a batch of what is ready | run 6: and cesium's audio encoder |
|---|---|---|---|
| 96 | 0 of 8640, 109 / 336 | | |
| 112 | 0 of 10080, 176 / 646 | | |
| 128 | **389 of 11520 (3.4%)** | 0 of 11520, 111 / 354 | 0 of 11520, 122 / 380 |
| 160 | | 0 of 14400, 114 / 368 | 0 of 14400, 128 / 420 |
| 192 | | 0 of 17280, 125 / 411 | |
| 224 | | 0 of 20160, 133 / 457 | |

5. **The speech decoder produced one code per batch**
   (`models/minicpm_o/speech.py`, `sched/autoregressive.rs`): 26 batches per
   second of speech, two thirds of the engine's batches, three rows each. A
   node that reads a stream may now run several positions per batch on the
   device, and stops early when it produces fewer than it was asked for. Five
   codes a batch is run 4.
6. **An element waited for everyone's speech to end**
   (`models/minicpm_o/reader.py`). The two decoders ran the elements they read
   separately from the positions they produce, the way a prompt is run
   separately from generation. So a new second waited for every speaking call
   to finish its unit, and a new call's prompt, ranked after all generation,
   waited for a lull that never came (in run 3, units were answered a minute
   late). One batch of whatever is ready is run 5.
7. **Nearly half the arena was empty** (`engine.py`). A chunk was the largest
   page size rounded up to a power of two: 4 MiB for the backbone's 2.25 MiB
   page, one page per chunk. The door counted a call at that price and let in
   136; with chunks of whole pages it lets in the 224 asked for.
8. **A second was held for the next beat's calls** (the bench's clock). An
   answer is due when its second is complete; with a lead shorter than that,
   the scheduler held it, with the engine idle, for calls that had not
   arrived yet.

Run 6 hears the microphone with cesium's own audio encoder (the "ear"), checked
against the vendor's on the real weights (`against_the_vendors_loop` in
`summary.json`): its vectors are within 0.03 of a magnitude of 13, and
microphone to codes matches the vendor's loop token for token, 282 text tokens
and 50 codes. With it, 160 calls have no unit late and a p99 lag of 420 ms;
SGLang-Omni's 64 calls of the whole model have 830 ms. The ear keeps thirty
seconds of keys and values per call, 147 MB, and the levels above 160 were not
run with it.

## The third round: the whole model

Runs 7 to 13. A call is now the whole model: cesium's ear, the backbone, the
speech decoder, and the flow model and vocoder that turn its codes into sound
(`flow.py`, `hift.py`, `wave.py`), with a voice read from the checkpoint's
reference recording (`voice.py`). Each part is checked against the vendor's on
the real weights, against a turn of the vendor's `Token2wav` recorded on a card
(`scripts/minicpm_o_voice.py`): the flow's mel within 7e-6, the vocoder's
waveform within 6e-4, and the sound the stepper hands over for every unit
within 1e-3 (`tests/models/test_minicpm_o_flow.py`,
`test_minicpm_o_voice.py`). Microphone to codes still matches the vendor's loop
token for token. A speaking unit counts as answered when its sound is handed
over.

The flow runs in float16 with five Euler steps, which is what SGLang-Omni's
`half` runs (`n_timesteps: 5` in its configs here); run 12 uses the
checkpoint's own ten. Each cell gives calls let in, units late, and lag p50 /
p99 in ms:

| asked | run 7: a turn a batch, 10 steps | run 8: turns together, 10 | run 9: a round by its workers, 5 | run 10: silence, and the vocoder | runs 11 and 13: a server its own size | run 12: 10 steps |
|---|---|---|---|---|---|---|
| 8 | 8, 8 of 720 (1.1%), 81 / 1088 | | | | | |
| 64 | 8 let in | 53, 30 of 4770, 117 / 662 | 64, 40 of 5760, 119 / 542 | | | |
| 96 | | 58, 39 of 5220, 132 / 825 | 88, 53 of 7920, 125 / 637 | 96, 1 of 8640, 135 / 569 | | **96, 11 of 8640, 132 / 726** |
| 112 | | | | | **112, 0 of 10080, 138 / 576** | |
| 120 | | | | | 119, 0 of 10710, 134 / 603 | |
| 128 | | 65, **67 of 5850 (1.15%)** | 95, 72 of 8550, 133 / 802 | 124, 3 of 11160, 147 / 613 | 124, 0 of 11160, 138 / 593 | 96, 0 of 8640, 136 / 744 |
| 136 | | | | | 123, 0 of 11070, 138 / 624 | |
| 144 | | | | | 125, 5 of 11250, 140 / 614 | |
| 152 | | | | | 144, 1 of 12960, 149 / 657 | |
| 160 | | 69, 53 of 6210, 129 / 918 | 111, 73 of 9990, 134 / 870 | 121, 21 of 10890, 148 / 692 | | |
| 192 | | | 116, 84 of 10440, 145 / 849 | | | |

SGLang-Omni's best on the same model at the same five steps is 64 calls, 4 of
5760 late, 88 / 830; at 72 calls, 8.9% late. By its gate, which counts a level
with any call refused as not held, cesium holds 112 calls, and 96 at ten
steps. At the levels it does not hold whole, it serves 119 to 144 calls on
time. The median time from the end of a question to the first sound of its
answer is 1.30 to 1.35 s here (runs 11 and 13) and 1.76 s for SGLang-Omni.

9. **Every turn was its own batch** (`flow.py`). The flow batched only turns
   that were equally far along with the same number of codes to say, and
   calls do not start together: 120 ms a turn, and the door let in eight calls
   (run 7). A batch is now one row per turn, padded to the longest, with each
   row told which keys and frames are its own. Four dissimilar turns batched
   together produce what each produces alone, to 1e-4.
10. **Five thousand launches a chunk** (`flow.py`, `graph.py`). Each Euler
    step is sixteen blocks, run twice. On the card that was 120 ms of launching
    from Python regardless of the number of rows, while a row's math takes a
    millisecond. Captured as one CUDA graph per batch size, a chunk takes
    45 ms alone and sixty-four take 230 ms. This is run 8.
11. **The door added up steppers that run in parallel** (`sched/door.rs`). A
    round was costed as the sum of every stepper's step, but the flow has a
    worker of its own: the fifty-fourth call was refused by a machine whose two
    workers were each half idle. A round is now the steps of each worker added
    up, and the longest of the workers. This is run 9, with the baseline's five
    steps.
12. **A second of nothing was counted a second late** (`wave.py`). The vendor
    speaks a turn's first unit once it has five codes. For a unit with fewer,
    the node handed over nothing, its codes went with the next unit's, and the
    bench waited a second for a sound that was never due: every late unit of
    run 9 is one of these, at 1.2 to 1.8 s. Such a unit is now handed over as
    what is heard, a second of silence. This is run 10.
13. **The vocoder ran one length at a time** (`hift.py`). Its convolutions
    look both ways, so only frames of one length could form a batch, and a
    turn's first and last chunks can be any length: three hundred launches a
    turn, ten milliseconds, which the door counted as part of a turn's cost.
    It is now one graph per length. Run 10: all 96 let in, one unit late.
14. **A server built for 224 calls held 224 ears.** The ear keeps thirty
    seconds of keys and values per call, 147 MB, set aside when the server is
    built. The bench built one server for its largest level and ran every
    level on it, so at 128 the door refused four calls for memory. Runs 11
    and 13 run each level on a server of its own size.

What now limits cesium is the door, and what it counts is real. It lets a call
in if a round fits in the beat with every call speaking at once, while only a
fifth of them do. The flow's worker then costs 6 ms per call (the vocoder runs
a turn at a time unless the turns are whole units, and each turn's state is
copied to the batch and back), or 0.8 s of the beat for 124 calls. What the
door lets in varies with what it has learned of that slope, 124 to 144 calls,
and every level it let in was on time: the worst is 21 units late of 10890.
Memory is the next limit, at about 146 calls at this context (3200 positions,
472 MB of keys and values per call, plus the ear's 147 MB).

## The fourth round: vocoder batches, memory, the camera, a server

Runs 14 to 19.

15. **The vocoder ran one turn at a time** (`hift.py`). One graph per length
    meant sixty graphs and one replay per turn: four of the six milliseconds a
    call cost the flow's worker, which is what the door counted. A batch is
    now one row per chunk, whatever its length: each row is zeroed past its
    own end before every convolution, the source's spectrum is mirrored about
    each row's own end, and a row's last samples cover only the windows of its
    own frames. Four dissimilar chunks batched together equal what they are
    alone, to 1e-5. Run 14 repeats the third round's calls:

    | asked | let in | late | lag p50 / p99, ms |
    |---|---|---|---|
    | 128 | 128 | 0 of 11520 | 140 / 589 |
    | 144 | **144** | 3 of 12960 (0.02%) | 150 / 640 |
    | 160 | 149 | 0 of 13410 | 149 / 650 |

    By SGLang-Omni's gate, cesium holds 144 calls to its 64. The median time
    from the end of a question to the first sound is 1.35 s.
16. **The flow's per-turn state was allocated by torch** (`wave.py`). It took
    a quarter of a gigabyte per turn when the turn began. Calls do not all
    speak at once, so a server of a hundred calls normally held only a quarter
    of what it would need if they all spoke at the same second; the arena
    could be given only four fifths of the card, and that was a guess. The
    state is now one slot per turn in the arena, set aside at bind together
    with the graphs' own tensors, and the arena is given nine tenths of the
    card. Runs 17 (five steps) and 18 (the checkpoint's ten) repeat the audio
    levels with this change:

    | asked | steps | let in | late | lag p50 / p99, ms |
    |---|---|---|---|---|
    | 144 | 5 | **144** | 1 of 12960 | 145 / 613 |
    | 160 | 5 | 135, the rest refused for memory | 3 of 12150 | 145 / 628 |
    | 112 | 10 | **112** | 0 of 10080 | 140 / 719 |
    | 128 | 10 | 110, the rest refused for memory | 11 of 9900 (0.11%) | 140 / 702 |

    Past 144 calls, refusals are now for memory, which is a call's full cost:
    472 MB of keys and values at 3200 positions, the ear's 147 MB, and a
    turn's 106 MB (five steps, half precision) or 212 MB (ten).
17. **The camera** (`see.py`, `sense.py`). A camera frame belongs to the
    second it was sent in and arrives with that second's microphone audio; the
    node that hears also sees, and a second with a frame adds sixty-six
    vectors to the backbone's input. On the real weights, a thirty-second call
    with a frame every second matches the vendor's loop token for token, 119
    text tokens and 163 codes (`with_a_camera` in `summary.json`); the vision
    encoder's vectors are within 0.22 of a magnitude of 43. The model describes
    what it is shown: "A bird fossil appears, then a road scene. There are two
    cars driving on the road." Run 16 is calls with the camera on, two
    pictures in turn, one frame a second, with the backbone keeping 8192
    positions. (A second is eighty positions; at the 3200 of the other runs, a
    call lost its system prompt after half a minute, and its thread with it.)

    | asked | let in | late | lag p50 / p99, ms |
    |---|---|---|---|
    | 16 | 16 | 0 of 1440 | 121 / 404 |
    | 24 | 24 | 0 of 2160 | 132 / 493 |
    | 32 | 32 | 1 of 2880 | 154 / 592 |

    No more calls were asked for. The one late unit's sound came thirteen
    seconds after its codes: the bench looked for a unit's sound only after
    the backbone's last token of that unit, and a fast flow may already be
    past it (fixed since in `scripts/minicpm_o_calls.py`). SGLang-Omni also
    takes a camera (`sglang.input_image.append`, up to four frames a unit, and
    slices of them, which cesium does not cut), but its baseline here was run
    by voice alone and is frozen. So there is nothing to compare these numbers
    against, and they say nothing about which engine keeps more calls with a
    camera.
18. **A server** (`assembly.py`, `calls.py`, `models/minicpm_o/call.py`).
    `cesium serve openbmb/MiniCPM-o-4_5` ran on the card and was called once
    over its WebSocket by `examples/realtime.py`: half a minute of microphone
    audio up at 16 kHz, 9.3 s of speech down at 24 kHz, no unit late
    (`scripts/hpc_minicpm_o_calls.sh`, `WHAT=...-serve`). This was one call;
    how many calls a server keeps on time over sockets was not measured.
19. **A call lost its identity** (`sched/autoregressive.rs`). The backbone
    keeps a sliding window of a call and released its first pages as the call
    went on, and with them its system prompt and voice. The calls with a
    camera at 3200 positions produced noise from their thirty-fifth second on
    (in the 32- and 48-call levels that were run first and are not kept). A
    node may now keep its prompt: its pages stay first in the page table and
    the window's pages follow, which the kernels read like any page table.
    Run 19 is run 16 again at 3200 positions, where the window moves from the
    call's thirty-fifth second on: 16 calls, none late of 1440, 116 / 380; 32
    calls, none late of 2880, 149 / 559. What a call says in its last seconds
    matches what it said in its first ("Two vehicles can be seen traveling on
    the road."). With the prompt kept and the window not yet moved, a call
    still matches the vendor's token for token.

## Open questions

- Where SGLang-Omni stops between 64 and 72 calls, and where cesium would stop
  if the door let more in. In run 17 at 144 calls, the device's thread is
  three quarters busy, the flow's worker 59%, and the card 65.5% (72% at the
  160-call level).
- Every level is a single run, and the door's count varies between runs: 119,
  124, 123, 125 and 144 let in of 120, 128, 136, 144 and 152 asked for.
- Each turn's flow state is still copied to the batch and back, a millisecond
  a turn. The card is 65 to 72% busy at 144 to 160 calls asked, so the limit
  is memory and not the card.
- How many calls with a camera the card keeps: 32 were asked for and kept,
  with the device's thread three quarters busy.
- How a call that has outlasted its window compares with the vendor's, which
  rebuilds its context differently at that point. Here it is checked only for
  staying on topic.
- The door predicts a round as one step of each stepper with every call
  speaking. A unit of this model is five steps of the speech decoder and
  several of the backbone, and a fifth of the calls speak, so it counts the
  first too low and the second too high.
- How many calls a server keeps on time over its sockets: these runs are
  calls on the engine, plus one call to the server.
