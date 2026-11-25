# MiniCPM-o 4.5, full duplex, on one H200

How many calls one card keeps on time, SGLang-Omni's and cesium's, and what
cesium says against the vendor's own loop. 2026-11-24 and 25, NUS Hopper,
one H200 141 GB and the 12 cores that come with it (Xeon 8480+), the
site's PyTorch container; `openbmb/MiniCPM-o-4_5` at `fb09628e`, bf16.

**From the third round on the two are the same thing**: the whole model,
microphone in, waveform out, the flow in half precision and five Euler
steps a chunk. SGLang-Omni keeps 64 calls on time. cesium keeps 144, one
unit late of 12960; asked for 160 it serves 135 on time and refuses the
rest for memory; with the checkpoint's own ten steps it keeps 112, none
late. With a camera on, a frame a second, it keeps 32 (the most that was
asked). In the first two rounds
cesium's call ended at the speech decoder's codes (and in the first it had
no ear, and was given what the vendor's made of the microphone): what a
column of those says is of that much of the model.

**What is kept here.** A level is a file of its readings: the units late,
the lag's quantiles, what each stepper ran, the card. The list of every
call's every unit, nine tenths of a file, is not kept. SGLang-Omni's four
configurations are all here, since its baseline is frozen and will not be
run again. Of cesium's nineteen runs the files of the last five are
(`cesium/run-15` to `run-19`), with the latest check against the vendor's
loop by voice (`cesium/check-*.json`); the readings of runs 1 to 14 are
the tables below, and their files are in this branch's history.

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

Runs 4 to 6. A level now says, from the engine's journal,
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
the real weights (`cesium/check-float32.json`): its vectors are within
0.03 of 13, and microphone to codes is the vendor's loop token for token,
282 text tokens and 50 codes. With it, 160 calls have no unit late and the
hundredth unit is whole in 420 ms; SGLang-Omni's 64 calls, the whole
model, have theirs in 830. The ear keeps thirty seconds of keys and values
a call, 147 MB, and the levels above 160 were not run with it.

## The third round: the whole model

Runs 7 to 13. A call is the model whole: cesium's ear, the
backbone, the speech decoder, and the flow and the vocoder that speak its
codes (`flow.py`, `hift.py`, `wave.py`), a voice read from the checkpoint's
reference recording (`voice.py`). Each is held to the vendor's on the real
weights, against a turn of the vendor's `Token2wav` written down on a card
(`scripts/minicpm_o_voice.py`): the flow's mel within 7e-6, the vocoder's
waveform within 6e-4, the sound the stepper hands over of every unit
within 1e-3 (`tests/models/test_minicpm_o_flow.py`,
`test_minicpm_o_voice.py`); microphone to codes is still the vendor's loop
token for token (`cesium/check-float32.json`). A unit that speaks is
answered when its sound is handed over.

The flow is in float16 and takes five Euler steps, which is what
SGLang-Omni's `half` runs (`n_timesteps: 5` in its configs here); run 12
is the checkpoint's own ten. Calls let in of those asked for, units late,
and the lag of the median unit and of the hundredth, in ms:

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

SGLang-Omni's best, the same model at the same five steps: 64 calls, 4 of
5760 late, 88 / 830; at 72, 8.9% late. By its gate, which counts a level
with a call refused as not held, cesium holds 112 and at ten steps 96;
what it serves on time of a level it does not hold whole is 119 to 144.
A question is answered, to the first sound, in 1.30 to 1.35 s at the
median here (runs 11 and 13) and in 1.76 s there.

9. **Every turn was a batch of its own** (`flow.py`). The flow ran
   together only the turns that were as far along as each other with as
   many codes to say, and calls do not begin together: 120 ms a turn, and
   the door let in eight calls (run 7). A batch is now a row a turn, as
   long as the longest, each told which keys and frames are its own; four
   turns that are not alike make together what each makes alone, to 1e-4.
10. **Five thousand launches a chunk** (`flow.py`, `graph.py`). The Euler
    steps are sixteen blocks, twice over, a step: on the card 120 ms of
    launching from Python whatever the rows, where a row's math is a
    millisecond. Captured as a CUDA graph a batch size, a chunk is 45 ms
    alone and sixty-four are 230. Run 8.
11. **The door added up what runs at once** (`sched/door.rs`). A round was
    the sum of every stepper's step, and the flow has a worker of its own:
    the fifty-fourth call was refused by a machine whose two workers were
    each half idle. A round is now a worker's steps added up, and the
    longest of the workers. Run 9, with the five steps of the baseline.
12. **A second of nothing was counted a second late** (`wave.py`). The
    vendor speaks a turn's first unit once it has five codes; of one with
    fewer the node handed over nothing, its codes went with the next
    unit's, and the bench waited a second for a sound that was never due:
    every late unit of run 9 is one of these, 1.2 to 1.8 s. Such a unit is
    now what is heard of it, a second of silence. Run 10.
13. **The vocoder ran a length at a time** (`hift.py`). Its convolutions
    read both ways, so only frames of one length are a batch, and a turn's
    first and last chunks are of any length: three hundred launches a turn,
    ten milliseconds, which the door took for what a turn costs. It is a
    graph a length now. Run 10: all 96 let in, one unit late.
14. **A server made for 224 calls held 224 ears.** The ear keeps thirty
    seconds of keys and values a call, 147 MB, set aside when the server
    is made; the bench made one server for its largest level and ran every
    level on it, and at 128 the door refused four calls for memory.
    Runs 11 and 13 are every level on a server of its own size.

What stops cesium now is the door, and what the door counts is real. It
lets a call in if a round fits the beat with every call speaking at once,
which a fifth of them do: the flow's worker is then 6 ms a call (the
vocoder a turn at a time unless the turns are whole units, and what a turn
keeps copied to the batch and back), 0.8 s of 124 calls' beat. What it
lets in varies with what it has learnt of that slope, 124 to 144, and every
level it let in was on time: the worst is 21 units late of 10890. Memory is
the next wall, at about 146 calls of this context (3200 positions, 472 MB
of keys and values a call, and the ear's 147).

## The fourth round: any length together, an eye, a server

Runs 14 to 19, of which the files of 15 to 19 are kept.

15. **The vocoder ran a turn at a time** (`hift.py`). A graph a length
    was sixty graphs and a replay a turn: four milliseconds of the six a
    call cost the flow's worker, which is what the door counted. A batch
    is now a row a chunk, whatever its length: a row is nothing past its
    own end before every convolution, the source's spectrum is mirrored
    about each row's own end, and a row's last samples are over the
    windows of its own frames. Four chunks that are not alike are
    together what they are alone, to 1e-5. Run 14, the calls of round
    three again:

    | asked | let in | late | lag, ms |
    |---|---|---|---|
    | 128 | 128 | 0 of 11520 | 140 / 589 |
    | 144 | **144** | 3 of 12960 (0.02%) | 150 / 640 |
    | 160 | 149 | 0 of 13410 | 149 / 650 |

    By SGLang-Omni's gate cesium holds 144 calls to its 64. A question
    is answered, to the first sound, in 1.35 s at the median.
16. **What a turn's flow keeps was torch's** (`wave.py`). A quarter of a
    gigabyte a turn, taken when a turn began: a server of a hundred calls
    held a quarter of that until the second they all spoke, and the arena
    was given four fifths of the card on a guess. It is a slot a turn in
    the arena now, set aside at bind with the graphs' own tensors, and
    the arena is given nine tenths of the card. Runs 17 (five steps) and
    18 (the checkpoint's ten) are the audio levels again with it:

    | asked | steps | let in | late | lag, ms |
    |---|---|---|---|---|
    | 144 | 5 | **144** | 1 of 12960 | 145 / 613 |
    | 160 | 5 | 135, the rest refused for memory | 3 of 12150 | 145 / 628 |
    | 112 | 10 | **112** | 0 of 10080 | 140 / 719 |
    | 128 | 10 | 110, the rest refused for memory | 11 of 9900 (0.11%) | 140 / 702 |

    What is refused past 144 is now refused for memory, which is what a
    call costs counted whole: 472 MB of keys and values at 3200
    positions, the ear's 147, and a turn's 106 (five steps, halves) or
    212 (ten).
17. **The eye** (`see.py`, `sense.py`). A frame of the camera is the
    second's it was sent in and comes with that second's microphone; the
    node that hears also sees, and a second with a frame is sixty-six
    vectors more to the backbone. On the real weights, a call of thirty
    seconds with a frame in every one is the vendor's loop token for
    token, 119 of text and 163 codes (`run-15/check-float32.json`); the
    eye's vectors are within 0.22 of 43. The model says what it is shown:
    "A bird fossil appears, then a road scene. There are two cars driving
    on the road." Run 16 is calls with the camera on, two pictures in
    turn, a frame a second, the backbone keeping 8192 positions (a second
    is eighty of them, and at the 3200 of the other runs a call lost its
    system prompt after half a minute and its thread with it):

    | asked | let in | late | lag, ms |
    |---|---|---|---|
    | 16 | 16 | 0 of 1440 | 121 / 404 |
    | 24 | 24 | 0 of 2160 | 132 / 493 |
    | 32 | 32 | 1 of 2880 | 154 / 592 |

    No more were asked for. The one late unit's sound came thirteen
    seconds after its codes: the bench had looked for a unit's sound after
    the backbone's last token of it, which a quick flow may be ahead of
    (`scripts/minicpm_o_calls.py`, since). SGLang-Omni takes a camera too
    (`sglang.input_image.append`, up to four frames a unit, and slices of
    them, which cesium does not cut); its baseline here was run by voice
    alone and is frozen, so there is nothing to hold these against, and
    they say nothing of which keeps more calls with a camera.
18. **A server** (`assembly.py`, `calls.py`, `models/minicpm_o/call.py`).
    `cesium serve openbmb/MiniCPM-o-4_5` on the card, called once over its
    WebSocket by `examples/realtime.py`: half a minute of the microphone
    up at 16 kHz, 9.3 s of speech down at 24 kHz, no unit late
    (`scripts/hpc_minicpm_o_calls.sh`, `WHAT=...-serve`). One call: what a
    server keeps on time over sockets was not measured.

19. **A call lost who it was** (`sched/autoregressive.rs`). The
    backbone keeps a window of a call, and let its first pages go as it
    went on, its system prompt and its voice with them: the calls with a
    camera at 3200 positions said noise from their thirty-fifth second
    (the levels of 32 and 48 that were first run, and are not kept). A
    node may now keep its prompt: its pages stay first in the table and
    the window's follow, which the kernels read as they read any table.
    Run 19 is run 16 again at 3200 positions, where the window moves from
    the call's thirty-fifth second on: 16 calls, none late of 1440, 116 /
    380; 32 calls, none late of 2880, 149 / 559; and what a call says in
    its last seconds is what it said in its first ("Two vehicles can be
    seen traveling on the road."). With the prompt kept and no window
    moved, a call is still the vendor's token for token.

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
   run 2 at a context of 3200). It waits for a step's worth now.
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

- Where SGLang-Omni stops between 64 and 72, and where cesium would if
  the door let more in: at 144 calls the device's thread is three quarters
  busy, the flow's 60%, and the card 72%.
- Every level is one run, and the door's count moves with the run: 119,
  124, 123, 125 and 144 let in of 120, 128, 136, 144 and 152 asked for.
- What a turn's flow keeps is still copied to the batch and back, a
  millisecond a turn; and the card is 65 to 72% busy at 144 calls, so the
  wall is memory and not the card.
- How many calls with a camera the card keeps: 32 were asked for and kept,
  with the device's thread three quarters busy.
- What a call that has outlasted its window says against the vendor's,
  which rebuilds its context there another way: here it is read only as
  staying on its subject.
- The door foresees a round as a step of each stepper with every call
  speaking. A unit of this model is five steps of the speech decoder and
  several of the backbone, and a fifth of the calls speak: it counts the
  first too low and the second too high.
- What a server keeps on time over its sockets: these are calls on the
  engine, and one call to the server.
