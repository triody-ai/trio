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

RESULTS_ALIGNED

The spread runs below give every call its own phase (a share of a frame
apart) and its microphone a clock, so frames arrive all over the 80 ms
and the scheduler holds each launch until the earliest deadline leaves
no more than the launch is predicted to take; the calls that arrive
meanwhile ride along (`Scheduler::wake`).

RESULTS_SPREAD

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
