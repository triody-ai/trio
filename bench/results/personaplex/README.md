# PersonaPlex-7B, full duplex, on one H100

How many calls one card holds with no frame late, and what omni says
against NVIDIA's own loop on the same audio. Everything here ran on
Modal (`scripts/modal_personaplex.py`), one H100 80 GB, bf16 weights,
the reference's test clip (`assets/test/input_assistant.wav`, the first
12 s) as every caller's voice, voice NATF2 and the assistant role prompt.

## Against the reference

`moshi.offline`, greedy, over the clip: 150 frames, 89 of system prompt
before them. omni, greedy, over the same frames (`check.json`,
`reference.json`):

| | frames | text agrees from the start | equal in all | audio frames |
|---|---|---|---|---|
| omni against NVIDIA's loop | 150 | 106 | 114 | 150 |

The first 106 frames agree token for token: the model listens (PAD)
while the user speaks and opens with the same word. From there the two
part, as two bf16 implementations do once they sample over a long
context; both answer the question about rice. On a tiny random checkpoint
in the release's layout the plan follows a port of the reference's loop
frame for frame, text and codes (`tests/test_moshi.py`).

## Calls at once

Every call: a frame of 1920 samples every 80 ms, in real time, for 30 s
(375 frames, so a context of about 460 frames with the prompt); its
microphone appended as the frame comes; the frame's audio back through
Mimi, the model and Mimi. A frame is **late** when its audio comes more
than a frame (80 ms) after the microphone gave it: the next frame is
already there. Latency is microphone in to speaker out, the whole plan.

Calls share the frame clock (as a server slicing PCM on one clock has
them). The scheduler gets one launch a stepper a frame, with every call
in it; the three steppers run on two lanes (the decoder apart).

`bench-aligned.json`, slots for 128 calls, the bench pacing the microphones from the thread that ticks the engine:

| calls | p50 | p90 | p99 | max | late frames | Mimi encode | model step | Mimi decode |
|---|---|---|---|---|---|---|---|---|
| 1 | 22.1 ms | 23.0 | 50.5 | 282 | 1.07 % | 1.3 ms | 11.2 ms | 5.5 ms |
| 8 | 23.8 | 24.7 | 25.4 | 71 | **0** | 1.4 | 12.3 | 5.5 |
| 16 | 26.1 | 27.3 | 29.0 | 137 | 0.27 % | 1.8 | 14.5 | 5.8 |
| 32 | 30.3 | 31.4 | 39.1 | 242 | 0.80 % | 2.4 | 18.5 | 6.1 |
| 64 | 37.6 | 39.1 | 360 | 560 | 1.87 % | 3.4 | 26.7 | 6.9 |
| 96 | 45.3 | 47.9 | 640 | 860 | 2.93 % | 4.4 | 33.6 | 7.6 |
| 128 | 52.6 | 56.9 | 1082 | 1276 | 4.80 % | 5.5 | 41.7 | 8.9 |

The last three columns are a launch's wall time on its lane (every call in it). The model's step
grows 0.24 ms a call: the weights are read once (about 5 ms of the 11), the rest is the calls' KV
and the Python that feeds and closes the rows. Up to 32 calls the median frame is back in a third of
its 80 ms. The late frames are not the median's: they are spikes (the maxima), a few a run, whose
size grows with the calls; GC was ruled out (a run with it frozen had none and the same spikes). What
they are is the first thing to find.

A later run (`bench-aligned-2.json`) had every session's delay buffer in one table and the engine on
a thread of its own, as the server runs it: 32 calls at a p50 of 35.1 ms, 64 at 41.5, and at 128
the device hung with both lanes waiting on it. The run after (`bench-aligned-3.json`), with the
decoder moved onto the same lane, crawled from the first frame. Neither is understood; the code
is back on two lanes.

The spread runs below give every call its own phase (a share of a frame
apart) and its microphone a clock, so frames arrive all over the 80 ms
and the scheduler holds each launch until the earliest deadline leaves
no more than the launch is predicted to take; the calls that arrive
meanwhile ride along (`Scheduler::wake`).

Not measured yet: the spread runs so far happened in the crawling configuration above
(`bench-aligned-3-spread.json`) and say nothing about the hold.

## What it is measured against

- vLLM-Omni: PersonaPlex runs turn-based; full duplex is an RFC
  (vllm-omni#3745). A community PR measured 8 sessions at a p99 of about
  150 ms per frame on one H100, with a slope of some 4.4 ms a session.
- SGLang-Omni: one session a Mimi encoder, one by default.
- NVIDIA's own full-duplex server (VoiceChat-11B): 4 sessions on an H100
  PCIe (arXiv 2609.21967).

See [docs/FIRST-DEMO.md](../../../docs/FIRST-DEMO.md) for the sources and
[docs/DUPLEX.md](../../../docs/DUPLEX.md) for what the architecture buys.

## What is not in these numbers

- 30 s calls: the KV grows with the call (0.5 MB a frame a call) and
  nothing is evicted yet (DUPLEX.md's fourth change); at 2.5 minutes the
  reference starts sliding its window and pinning the prompt, omni does
  not yet.
- Admission: a call is admitted while there is memory; no prediction of
  whether everyone stays on time (the seventh step).
- Mimi runs as kyutai ships it, a slot a call, its state in the package's
  objects rather than in pages.
