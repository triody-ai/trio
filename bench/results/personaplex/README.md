# PersonaPlex-7B, full duplex, on one H100 (the 0.8.0 runs)

These runs measure how many calls one card holds with no frame late, with
the engine in process (not through `cesium serve`), and how cesium's output
compares with NVIDIA's own loop on the same audio. The numbers through the
server, and the comparison with vLLM-Omni, are in
[../ruler/README.md](../ruler/README.md).

Setup for every run: Modal (`scripts/modal_personaplex.py`), one H100 80 GB,
bf16 weights. Every caller's voice is the reference's test clip
(`assets/test/input_assistant.wav`, its first 12 s), with voice NATF2 and
the assistant role prompt.

## Against NVIDIA's loop

`moshi.offline` (NVIDIA's reference), greedy, over the clip: 150 frames,
after 89 frames of system prompt. cesium, greedy, over the same frames
(`check.json`, `reference.json`):

| | Frames | Text equal from the start | Text equal in total | Audio frames |
|---|---|---|---|---|
| cesium against NVIDIA's loop | 150 | 106 | 114 | 150 |

The first 106 frames agree token for token: the model listens (PAD) while
the user speaks and starts its answer with the same word. After that the two
diverge, as two bf16 implementations do once they sample over a long
context; both answer the question about rice. On a tiny random checkpoint in
the release's layout, the pipeline matches a port of the reference's loop
frame for frame, text and codes (`tests/models/test_moshi.py`).

## Calls at once

Every call sends a frame of 1920 samples every 80 ms, in real time, for
30 s: 375 frames, so a context of about 460 frames with the prompt. Its
microphone is appended as each frame comes, and the frame's audio comes back
through Mimi (the codec), the model and Mimi again. A frame is **late** when
its audio comes more than one frame (80 ms) after the microphone gave it,
because the next frame is then already due. Latency is from microphone in to
speaker out, through the whole pipeline. The engine runs on its own thread,
as the server runs it, with the three steppers on two workers (the decoder
on its own).

### 128 calls on one clock

`bench-aligned-7.json`: 128 calls that share the frame clock, as a server
that slices PCM on one clock would give them. The scheduler gets one batch
per stepper per frame, with every call in it.

| Calls | p50 | p90 | p99 | max | Late frames | Mimi encode | Model step | Mimi decode |
|---|---|---|---|---|---|---|---|---|
| 128 | 46.2 ms | 49.0 ms | 50.2 ms | 74.1 ms | **0 of 48 000** | 6.2 ms | 33.9 ms | 5.6 ms |

The last three columns are the wall time of one batch on its worker, with
every call in it. No frame came back after the next one was due. The worst
frame of each frame time was between 42 and 51 ms, and 74 ms for the first.
The run before (`bench-aligned-6.json`) had its first two frame times late
and nothing else; that was before the workers touched the device at start.

The model's step at 128 calls is 34 ms: 22 ms for the graph (the 7B temporal
transformer, with every call's 17 embeddings summed in one lookup), 5 ms for
the depformer (eight codebooks, one captured graph), and the rest Python that
builds and finishes the rows. Up to 128 calls the step grows by 0.2 ms per
call, because the weights are read once per step whatever the batch.

### Where the late frames came from

Earlier runs of the same code (`bench-aligned-5.json`, 64 and 128 calls) had
2.4% and 3.7% of frames late. Every late frame was in the first 9 to 14 frame
times: a stall of 0.7 to 1 s at frame 0, which the next frames spent
catching up on, and then no late frame for 360 frame times. The worst frame
of every frame time (`worst_by_frame_ms` in the results) and a timer over
the parts of the first steps (`steps`) showed it was first-time work landing
on each call's first frame. All of it is now done at bind:

- Mimi reset a call's slot when the call joined: one walk over every
  streaming module per call, a hundred of them at once at frame 0. Freed
  slots are now reset together, once, when one is next taken.
- The first `sample` of the process took 246 ms (torch's first `topk` and
  `multinomial`), and the first depformer replay 42 ms. The stepper now runs
  both over a full batch at bind.
- A captured CUDA graph's first replay uploads it. Every graph is now
  replayed once after capture.
- A worker's first touch of the device sets up its context. A worker now
  does that before its first batch.

### Calls arriving across the frame

In the spread runs each call has its own phase (a fraction of a frame apart),
and its microphone and speaker have a clock on the same timeline, so frames
arrive anywhere in the 80 ms. The scheduler holds each batch until the
earliest deadline leaves only the batch's predicted time plus 8 ms; calls
that arrive in the meantime join the batch (`Scheduler::wake`,
[plan/DUPLEX.md](../../../plan/DUPLEX.md)).

`bench-aligned-7-spread.json`, 64 calls, phases 1/64 of a frame apart:

| Calls | p50 | p90 | p99 | max | Late frames | Batches per frame time |
|---|---|---|---|---|---|---|
| 64 | 52.5 ms | 69.4 ms | 73.5 ms | 175 ms | 156 of 24 000 (0.65%) | 1.9 |

The 156 late frames are in the first three frame times. The calls' prompts,
held until their deadline left only what a prompt chunk takes, ran into
frame 0: the last of them, 18 prompts, took 108 ms and ended 17 ms before
the clock started. From frame 4 on (371 frame times) **no frame was late**.
The worst frame of each frame time is 73 ms in the median and 76 ms at most.
That is the hold working: the earliest call of a batch lands 7 ms before its
deadline, the calls that arrived meanwhile ride along, and there are 1.9
batches per frame time instead of one per call. The run before
(`bench-aligned-6-spread.json`) predicted a prompt chunk as one token's
work, prefilled every prompt at frame 0 and spent 12 frame times catching
up; the hold now predicts from the rows as they are built.

### Scaling, earlier code

`bench-aligned.json` is the first run: before the warm-up above, and with the
bench pacing the microphones from the thread that ticks the engine. The tail
of every row is the stall at frame 0; the medians are still valid.

| Calls | p50 | p90 | Late frames | Mimi encode | Model step | Mimi decode |
|---|---|---|---|---|---|---|
| 1 | 22.1 ms | 23.0 ms | 1.07% | 1.3 ms | 11.2 ms | 5.5 ms |
| 8 | 23.8 ms | 24.7 ms | **0** | 1.4 ms | 12.3 ms | 5.5 ms |
| 16 | 26.1 ms | 27.3 ms | 0.27% | 1.8 ms | 14.5 ms | 5.8 ms |
| 32 | 30.3 ms | 31.4 ms | 0.80% | 2.4 ms | 18.5 ms | 6.1 ms |
| 64 | 37.6 ms | 39.1 ms | 1.87% | 3.4 ms | 26.7 ms | 6.9 ms |
| 96 | 45.3 ms | 47.9 ms | 2.93% | 4.4 ms | 33.6 ms | 7.6 ms |
| 128 | 52.6 ms | 56.9 ms | 4.80% | 5.5 ms | 41.7 ms | 8.9 ms |

The other files (`bench-aligned-2.json` to `-6.json` and their `-spread`
runs) are the intermediate runs of the same work.

## What it was measured against (as of 0.8.0)

These comparisons are from published numbers, not measured here, and the
first is out of date: vLLM-Omni 0.32.0 serves PersonaPlex full duplex, and
the measured comparison on the same card is in
[../ruler/README.md](../ruler/README.md#against-vllm-omni-on-the-same-card-2026-11-10).

- vLLM-Omni, at the time: PersonaPlex ran turn by turn, and full duplex was
  an RFC (vllm-omni#3745). A community PR measured 8 sessions on one H100 at
  a p99 of about 150 ms per frame, with about 4.4 ms added per session. The
  0.8.0 notes read this as cesium holding 16 times the calls at a third of
  the p99, with 0.2 ms per call.
- SGLang-Omni: one Mimi encoder per session, one session by default.
- NVIDIA's own full-duplex server (VoiceChat-11B): 4 sessions on an H100
  PCIe (arXiv 2609.21967).

[plan/FIRST-DEMO.md](../../../plan/FIRST-DEMO.md) has the sources, and
[plan/DUPLEX.md](../../../plan/DUPLEX.md) the design these runs test.

## What these numbers do not cover

- **Calls of 30 s.** At that length the KV still grows with the call (0.5 MB
  per frame per call). Since these runs, it stops growing at 2048 frames
  (2.7 minutes): the pages before the window are freed
  (`Manifest.sliding_window`). The reference also re-encodes the system
  prompt in front of its window; cesium does not. 128 calls of 30 s fit in
  the arena with 8 GiB to spare.
- **Admission.** In these runs a call was admitted while there was memory,
  with no prediction of whether every call would stay on time. The
  scheduler's door now also refuses a call it predicts it cannot keep on
  time (`Refusal::Late`, `core/src/sched/door.rs`).
- **Mimi** runs as kyutai ships it, a slot per call, with its state in the
  package's objects rather than in pages.
- **The same clip for every caller.** The model's work and Mimi's do not
  depend on what is said, so the numbers hold for any audio; but no caller
  interrupts another.
- **One run each.** The workers' Python is sensitive to the host's CPU: a run
  on a container short of cores had every Mimi batch three times slower
  (`probe-start-2`, not kept). The kept runs reserve eight cores.
