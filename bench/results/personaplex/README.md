# PersonaPlex-7B, full duplex, on one H100

How many calls one card holds with no frame late, and what cesium says
against NVIDIA's own loop on the same audio. Everything here ran on
Modal (`scripts/modal_personaplex.py`), one H100 80 GB, bf16 weights,
the reference's test clip (`assets/test/input_assistant.wav`, the first
12 s) as every caller's voice, voice NATF2 and the assistant role prompt.

## Against the reference

`moshi.offline`, greedy, over the clip: 150 frames, 89 of system prompt
before them. cesium, greedy, over the same frames (`check.json`,
`reference.json`):

| | frames | text agrees from the start | equal in all | audio frames |
|---|---|---|---|---|
| cesium against NVIDIA's loop | 150 | 106 | 114 | 150 |

The first 106 frames agree token for token: the model listens (PAD)
while the user speaks and opens with the same word. From there the two
part, as two bf16 implementations do once they sample over a long
context; both answer the question about rice. On a tiny random checkpoint
in the release's layout the pipeline follows a port of the reference's loop
frame for frame, text and codes (`tests/models/test_moshi.py`).

## Calls at once

Every call: a frame of 1920 samples every 80 ms, in real time, for 30 s
(375 frames, so a context of about 460 frames with the prompt); its
microphone appended as the frame comes; the frame's audio back through
Mimi, the model and Mimi. A frame is **late** when its audio comes more
than a frame (80 ms) after the microphone gave it: the next frame is
already there. Latency is microphone in to speaker out, the whole pipeline.
The engine runs on a thread of its own, as the server runs it, with
the three steppers on two workers (the decoder apart).

### 128 calls, one clock

`bench-aligned-7.json`: 128 calls sharing the frame clock (as a server
slicing PCM on one clock has them), so the scheduler gets one batch a
stepper a frame with every call in it.

| calls | p50 | p90 | p99 | max | late frames | Mimi encode | model step | Mimi decode |
|---|---|---|---|---|---|---|---|---|
| 128 | 46.2 ms | 49.0 | 50.2 | 74.1 | **0 of 48 000** | 6.2 ms | 33.9 ms | 5.6 ms |

The last three columns are a batch's wall time on its worker, every call
in it. 128 calls, 375 frames each, 30 s in real time, and no frame came
back later than the next one was due: the worst frame of every frame
time is between 42 and 51 ms, 74 for the first (the run before,
`bench-aligned-6.json`, had its first two frame times late and nothing
else, before the workers touched the device at start).

The model's step at 128 calls is 34 ms: 22 of the graph (the 7B
temporal transformer, every call's 17 embeddings summed in one lookup),
5 of the depformer (eight codebooks, one captured graph), and the rest
the Python that feeds and closes the rows. Up to 128 the step grows
0.2 ms a call: the weights are read once a step.

### Where the late frames were

Earlier runs of the same code (`bench-aligned-5.json`, 64 and 128 calls)
had 2.4 and 3.7 % of frames late, every one of them in the first 9 to
14 frame times: a stall of 0.7 to 1 s at frame 0 that the next frames
spent catching up on, and then zero late frames for 360 frame times. The
worst frame of every frame time (`worst_by_frame_ms` in the results) and
a timer over the parts of the first steps (`steps`) found it to be
first-time work landing on a call's first frame, all of it now paid at
bind:

- Mimi reset a call's slot when the call joined, one walk over every
  streaming module per call, a hundred of them at once at frame 0. Freed
  slots are now reset together, once, when one is next taken.
- The first `sample` of the process took 246 ms (torch's first `topk` and
  `multinomial`), the first depformer replay 42 ms. The stepper runs both
  over a full batch at bind.
- A captured CUDA graph's first replay uploads it; every graph is now
  replayed once after capture.
- A worker's first touch of the device sets its context up; a worker does
  that before its first batch.

### Calls arriving all over the frame

The spread runs give every call its own phase (a share of a frame apart)
and its microphone and speaker a clock on the same timeline, so frames
arrive all over the 80 ms and the scheduler holds each batch until the
earliest deadline leaves no more than the batch is predicted to take,
plus 8 ms; the calls that arrive meanwhile ride along (`Scheduler::wake`,
plan/DUPLEX.md).

`bench-aligned-7-spread.json`, 64 calls, phases a 1/64 of a frame apart:

| calls | p50 | p90 | p99 | max | late frames | batches a frame time |
|---|---|---|---|---|---|---|
| 64 | 52.5 ms | 69.4 | 73.5 | 175 | 156 of 24 000 (0.65 %) | 1.9 |

The 156 late frames are the first three frame times: the calls' prompts,
held until their deadline left what a prompt chunk takes, ran into frame
0 (the last of them, 18 prompts, took 108 ms and ended 17 ms before the
clock started). From frame 4 on, 371 frame times, **no frame late**; the
worst frame of each is 73 ms in the median and 76 at most, which is the
hold doing what it is for: the earliest call of a batch lands 7 ms
before its deadline and everyone who arrived in the meantime rides along,
1.9 batches a frame time instead of one a call. The run before
(`bench-aligned-6-spread.json`) predicted a prompt chunk as one token's
worth, prefilled every prompt at frame 0 and spent 12 frame times
catching up; the hold now predicts from the rows as made.

### Scaling, earlier code

`bench-aligned.json`, the first run, before the warm-up above and with
the bench pacing the microphones from the thread that ticks the engine.
The tail of every row is the stall at frame 0; the medians stand.

| calls | p50 | p90 | late frames | Mimi encode | model step | Mimi decode |
|---|---|---|---|---|---|---|
| 1 | 22.1 ms | 23.0 | 1.07 % | 1.3 ms | 11.2 ms | 5.5 ms |
| 8 | 23.8 | 24.7 | **0** | 1.4 | 12.3 | 5.5 |
| 16 | 26.1 | 27.3 | 0.27 % | 1.8 | 14.5 | 5.8 |
| 32 | 30.3 | 31.4 | 0.80 % | 2.4 | 18.5 | 6.1 |
| 64 | 37.6 | 39.1 | 1.87 % | 3.4 | 26.7 | 6.9 |
| 96 | 45.3 | 47.9 | 2.93 % | 4.4 | 33.6 | 7.6 |
| 128 | 52.6 | 56.9 | 4.80 % | 5.5 | 41.7 | 8.9 |

## What it is measured against

- vLLM-Omni serves PersonaPlex full duplex now. Its
  [recipe](https://github.com/vllm-project/vllm-omni/blob/448a2381ca4a2423dc74171bf2a11a19c5b21154/recipes/NVIDIA/PersonaPlex.md)
  ships a config of two sessions and keeps 64 of 30 s in real time on a
  141 GB H20-class card with the limits raised. Its fastest published run
  ([vllm-omni#8329](https://github.com/vllm-project/vllm-omni/pull/8329),
  a draft stack on its main, not merged) keeps 80 calls of 30 s on one H100
  with at most 2 stalled, and at 128 is about 2 s late; on its main at the
  time, 16 calls had one stall. Neither publishes a latency to hold
  cesium's p99 against. The two side by side, under random arrivals on
  one H200, are in [goodcall](../goodcall/README.md).
- SGLang-Omni: one session a Mimi encoder, one by default.
- NVIDIA's own full-duplex server (VoiceChat-11B): 4 sessions on an H100
  PCIe (arXiv 2609.21967).

See [plan/FIRST-DEMO.md](../../../plan/FIRST-DEMO.md) for the sources and
[plan/DUPLEX.md](../../../plan/DUPLEX.md) for what the architecture buys.

## What is not in these numbers

- 30 s calls: at that length the KV still grows with the call (0.5 MB a
  frame a call); from 2048 frames (2.7 minutes) on it stops, the pages
  before the window going back (`Manifest.context`, after these runs).
  The reference also re-encodes the system prompt in front of its
  window; cesium does not yet. 128 calls of 30 s fit in the arena with
  8 GiB to spare.
- Admission: a call is admitted while there is memory; no prediction of
  whether everyone stays on time (the seventh step).
- Mimi runs as kyutai ships it, a slot a call, its state in the package's
  objects rather than in pages.
- The same clip for every caller: the model's work does not depend on
  what is said, Mimi's neither, so the numbers hold for any audio; but
  nobody here interrupts anybody.
- One run each. The workers' Python is sensitive to the host's CPU: a run on
  a container short of cores had every Mimi batch three times slower
  (`probe-start-2`, not kept); the kept runs reserve eight.
