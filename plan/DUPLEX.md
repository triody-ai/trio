# Full duplex

2026-11-09 · branch `personaplex`

Two models in one process under one scheduler: PersonaPlex-7B (synchronous, one frame
every 80 ms) and MiniCPM-o 4.5 (decision-based, one beat every second). First make one
session correct, then many. This phase leaves out tool calls, faces, WebRTC and
multiple machines.

## Summary

Full duplex is an input stream that does not close. Everything else in this note
follows from that. A session is not a request; it is a request whose input stays open.
The model does not "answer"; it keeps up. As before, neither model's name appears in
the scheduler.

## Two models, two shapes

| | PersonaPlex | MiniCPM-o 4.5 |
|---|---|---|
| Beat | 80 ms, one step per frame | 1 s per beat; each beat takes in perception first, then speaks |
| Input | 24 kHz microphone | 16 kHz microphone plus camera frames |
| Encoder | Mimi encoder: convolutions plus a small transformer with resident state; 8 codebooks per frame | Whisper-medium plus an MLP, 10 tokens per second; SigLIP2 plus a resampler, 64 tokens per frame |
| Backbone | 7B temporal plus depth transformer; each step reads one user frame and writes one of its own (1 text plus 8 audio) | Qwen3-8B; each beat prefills 74 perception tokens, then samples until the beat's speech is done or `[listen]` |
| Mouth | The backbone emits audio tokens directly | A 0.3B decoder reads the backbone's hidden states and emits S3 tokens per text token |
| Vocoder | Mimi decoder | CosyVoice2 flow matching plus a vocoder |
| Context | 3000 frames (4 minutes), ring buffer | 8192 tokens; the official demo slides the window from 8000 down to 6000, keeping the system prompt and the reference audio |
| Interruption | Learned in the weights; the engine does nothing | `response.cancel`: drop what has not been played, the model goes back to listening |

Both models' outputs are driven by their input: without a new frame or beat there is
no next step. This decides where deadlines must come from (see below).

## Pipelines

```python
def personaplex(enc="mimi_enc", lm="moshi", dec="mimi_dec") -> Pipeline:
    p = Pipeline()
    heard = p.add(enc, p.input("mic"), outputs=("codes",))  # window: 1920 samples a step, resident conv state
    text, said = p.add(lm, heard, outputs=("text", "codes"))  # autoregressive: reads a page a step, makes a frame
    p.output(text, p.add(dec, said, outputs=("pcm",)))  # window, playback clock
    return p


def minicpm_o(perceive="perceive", lm="omni", speech="speech", flow="flow") -> Pipeline:
    p = Pipeline()
    seen = p.add(perceive, p.input("mic"), p.input("cam"), outputs=("tokens",))  # window: 16000 samples a step, two streams
    text, hidden = p.add(lm, seen, outputs=("text", "hidden"))  # autoregressive: an element a beat, samples to a stop
    pcm = p.add(flow, p.add(speech, hidden, outputs=("s3",)), outputs=("pcm",))  # reads pages to a stop; window, playback clock
    p.output(text, pcm)
    return p
```

`cesium explain` should print:

```
inputs    mic, cam
perceive  stride 16000                              <- mic, cam        -> perceive.tokens
omni      autoregressive                            <- perceive.tokens -> omni.text, omni.hidden
speech    autoregressive                            <- omni.hidden     -> speech.s3
flow      stride 25, lookback 72                    <- speech.s3       -> flow.pcm
outputs   omni.text, flow.pcm
```

## Five changes to data

Each change is to a stream, the pipeline or a node's state, not a branch in the
scheduler. Each names its first user, which is also its test.

### 1. Input streams stay open

At the time of writing, a `p.input()` stream was filled at `open` and then closed. The
change: the client keeps calling `append` during the session and calls `close` only
when it is done. Positions are samples (`mic` has rate 24000 or 16000; `cam` has the
frame rate), and an element carries the number of samples it covers. `append` and
`close` target a stream, not a node. The existing special path for "an autoregressive
node's prompt streaming in" becomes one use of this and can be deleted.

First user: PersonaPlex's `mic`.

### 2. Input streams have clocks too: deadlines flow downstream from the input

Until now there was one kind of deadline: an output's playback clock, `start + p / rate`
minus the lead, propagated upstream from the output. That is enough for PersonaPlex
(its output is continuous) but not for MiniCPM-o: it may listen for ten seconds without
speaking, and when it speaks again the next pcm position is long past due by the
playback clock.

Item 1 of STREAMS.md proposed stamping input elements with arrival times and adding a
budget. That is not needed. The microphone is real time: frame p is due at
`start + p / rate` and must be consumed within 80 ms. That is an ordinary `Clock`:
`start` is when frame 0 must have been consumed, `rate` is the frame rate, and `lead`
is as before. If network jitter delays a frame, its deadline does not move, which is
correct: the user's playback timeline does not wait for the network. So input and
output streams use the same `Clock`, with no new type and no timestamps.

Only the direction of inheritance changes. `deadline()` used to search only downstream,
through readers, for an output with a clock. Now it also searches upstream, through
writers, for an input with a clock, mapping an output position back to the input
position it consumes (the inverse of `window_out`; the warmup offset for autoregressive
nodes that read pages already exists), and takes the minimum of the two directions.
This is one function, `due(stream, pos)`, with two recursions, not two code paths. A
position is due at the earliest deadline among what depends on it and what it depends
on.

A request says it like this:

```python
clocks = {"mic": Clock(start=t0 + 0.08, rate=12.5, lead=0.0)}  # PersonaPlex: each frame consumed within 80 ms
clocks = {"mic": Clock(start=t0 + 1.0, rate=1.0, lead=0.0)}  # MiniCPM-o: each beat consumed within 1 s
```

MiniCPM-o's `pcm` gets no clock; all its deadlines are inherited from `mic`.
PersonaPlex's `pcm` can also have a playback clock, and the minimum of the two
directions applies.

First users: both models.

### 3. Autoregressive nodes that read a stream: take an element, sample to a stop, wait for the next

The existing rule for autoregressive nodes that read pages was the talker's: read one
page and sample one token per step. MiniCPM-o's `omni` must take a whole 74-page element
per beat, sample to the beat's end token, then wait for the next beat. `speech` reads a
page of hidden state and samples several S3 tokens up to a boundary.

One rule covers all three: prefill the whole next element of the input stream, sample
until a stop token, then wait for the next element. A node finishes, for both kinds of
node, when it has nothing to read and nothing to say. A node that does not read a
stream has its whole prompt from the start, so the stop token ends it, as before. A
node that reads a stream whose input is still open treats the stop token as "wait for
the next element". The existing path where the talker keeps emitting codes after the
thinker has finished also fits: the input is closed, the last element has been read,
and the node samples until its stop token. Moshi's stepper declares one sample per
element. In `Reading { warmup, consumed }`, `consumed` changes from "pages" to
"elements, plus whether the current element is finished". In `runnable`, the line
"needs the next page, or the input is closed" becomes "if finished, needs the next
element; otherwise keep sampling".

First users: MiniCPM-o's `omni` and `speech`.

### 4. Lookback for autoregressive nodes: bounded KV

An autoregressive node's KV only ever grew. One PersonaPlex session at full context
takes 1.5 GB, and calls lasting tens of minutes would fill the arena; then either a live
call gets preempted or new calls fail. That is the lesson of the Metronome paper.

Window nodes already have the word `lookback`: how much to keep. Give autoregressive
manifests the same word: KV keeps only the prompt and the most recent `lookback`
positions, and pages before that are freed. The prompt (voice, persona, system prompt,
reference audio) is a prefix, which the content index already shares between sessions
with the same persona. Position numbering is the stepper's business: Moshi uses a ring
buffer and keeps counting positions; the official MiniCPM-o demo moves the kept KV in
place. Both live in the stepper.

The consequence is bigger than saving memory: a session's footprint becomes constant.
Admission is then a constant check, a live session can never be unable to grow, and so
it is never preempted. The preemption path disappears for full-duplex sessions.

First user: PersonaPlex, 3000 frames.

### 5. Nodes that read pages can be truncated

`rewindable` rejected nodes that read pages. MiniCPM-o's `response.cancel` needs to
truncate exactly `omni.text`: drop the tokens sampled after that position, and roll back
`speech` and `flow` with it. The pages it read are still in the input stream's lookback,
so rolling back to the middle of an element also works. With this restriction lifted,
`cancel` is the existing `truncate`, with no new code. SGLang-Omni wrote a whole
mechanism for the same thing: drop unsent audio, send `response.done` about a second
later, and delete that beat from the history.

First user: MiniCPM-o.

## Two new things for the scheduler

**Admission.** At `open`, reserve the full KV for `lookback` and the resident state;
then use the cost model to predict whether every live deadline can still be met with
this row added. If either check fails, refuse; the client gets a busy signal. The
existing `t > slack` check in `pack` is this prediction: move it into a function, call
it once at open, and keep calling it while packing. When the cost model has no samples
yet, its prediction is empty and only memory is checked, as before.

**Waiting.** `tick` was greedy: anything runnable was launched at once. Synchronous full
duplex has no future to borrow from: every session's frame falls in the same 80 ms
window, and every batch reads the 16 GB of weights once, so launching in small pieces
wastes the most. When the earliest deadline still has slack, `tick` launches nothing
and returns when it should wake; the engine sleeps until then or until the next element
arrives. It waits only when every runnable candidate has a deadline: if a text request
without a clock is present, the scheduler launches work as soon as it exists, as
before. Existing users are not affected. SGLang-Omni gives its vocoder a hand-tuned
`gather_window_ms` for this; here it follows from the deadline. This is the first time
"being faster than the clock has no value" becomes code.

## Where the architecture shows its advantage

Compared with vLLM-Omni's stages plus connectors plus a duplex plugin per model, and
SGLang-Omni's composable graph plus Stage–Process–GPU:

1. **Two models, one arena.** PersonaPlex's 16 GB and MiniCPM-o's 19 GB of weights are
   resident together, and both kinds of session take KV from the same pool, so memory
   goes to whichever kind of call is busier. The others give each stage a fixed
   `gpu_memory_fraction` at startup, and a different traffic mix needs reconfiguring.
2. **One scheduler sees both clocks.** On one card, PersonaPlex's 80 ms frame deadlines
   are ordered ahead of MiniCPM-o's 1 s beats, and the scheduler cuts MiniCPM-o's
   74-token prefill into small pieces between two PersonaPlex frames (prefill is just a
   step over n tokens, and the chunk size is the scheduler's choice). The others have a
   scheduler per stage, and the stages cannot see each other.
3. **Batching follows from deadlines.** It is not a knob. The SGLang-Omni blog lists
   "batching and overlapping by input rhythm, queued work and playback slack" as future
   work.
4. **Constant sessions, constant admission.** There is no path that preempts a live
   call. The others have `max_sessions`, an integer, and return 503 beyond it.
5. **Interruption is `truncate`.** An existing primitive; downstream rolls back
   automatically.
6. **Persona prefixes share pages.** Sessions with the same voice and persona share the
   KV pages themselves, not cached bytes that are recomputed.
7. **No second stack.** vLLM-Omni's duplex inherits from its turn-based path, with a
   plugin per model; SGLang-Omni has a session variant per model. Here full duplex is
   "the input stream does not close": the same `cesium serve` command, and
   `cesium explain` prints the same kind of graph.

Item 2 can be shown on one card: run both kinds of session at once, and PersonaPlex's
p99 frame time does not change when MiniCPM-o sessions join.

## Estimated gains [est]

All of this is derived, not measured. It is the first thing to check on hardware.

| | vLLM-Omni today | SGLang-Omni today | cesium ceiling [est] |
|---|---|---|---|
| PersonaPlex, one H100, zero late frames | 2 sessions by default; a community PR measured 8 sessions at p99 about 150 ms; its KV partition fits 11 | 1 session by default; Mimi encodes one session at a time | Memory-bound at 40 sessions (4-minute context), 80 with a 2-minute context; compute-bound at about 100 |
| MiniCPM-o, one H200 | Not published | 8 sessions, mean response 2.59 s | 20 to 35 sessions |
| Engine path per frame (PersonaPlex) | 26 ms for 1 session, 57 ms for 8; slope about 4.4 ms per session | Not published | 12 to 15 ms; slope 0.5 ms per session |

Time of one PersonaPlex step for a batch of N sessions:

```
T(N) ≈ 5.3 ms  read the 16 GB of weights once, at 3 TB/s
     + 0.5 N   each session reads its own KV, 3000 frames × 0.5 MB
     + 3       depth transformer, 8 codebooks in sequence
     + 2       Mimi encode and decode, sampling, other
     ≈ 10 + 0.5 N  ms
```

Each 80 ms period launches k batches: GPU time is `k × 10 + 0.5 N ≤ 80`, and the
worst-case wait is `80 / k + T(N / k) ≤ 75`. With k = 2 to 3, N reaches 100; each extra
batch pays the fixed 10 ms again. Memory, `(80 − 16 − 4) / 1.5 GB` = 40 sessions, is
the limit reached first.

Of vLLM-Omni's measured 4.4 ms per session, bandwidth explains only 0.5 ms. The other
3.9 ms comes from launching work as soon as it exists, one Mimi encoder per session run
in sequence, and the full request path for every frame. Extrapolating, it reaches zero
late frames at about 12 sessions, the same place its 11-session KV partition caps it.
SGLang-Omni's 8 MiniCPM-o sessions are not memory-bound (an H200 has 141 GB); they are
limited by latency structure: each beat passes through four queues in sequence plus a
gather window.

What each of the four levers buys:

| Lever | Buys |
|---|---|
| Waiting: no launch while there is slack | Fixed cost from N × 10 ms down to 25 ms; compute ceiling from about 12 to about 100 sessions. The biggest lever and the cheapest: a few dozen lines in `tick` |
| One arena plus lookback | Memory ceiling from 11 to 40 to 80 |
| One scheduler for the whole graph | No queues between stages: vLLM-Omni's connector polls every 10 ms, SGLang-Omni's gather is 22.5 ms; all of that becomes slack |
| Batching per stepper | Mimi encoding goes from N × 1 to 2 ms to 2 ms; at 40 sessions this alone decides whether it works |

Where this could be wrong: the 4.4 ms slope comes from one community PR, and its
16-session client was itself the bottleneck; all of the above assumes the Moshi stepper
has CUDA graphs and fused kernels, which were not written yet; the 80 ms acoustic delay
belongs to the model and nobody can remove it; real traffic spreads frame phases out,
which helps waiting.

## Serving

`/v1/realtime`, the OpenAI Realtime protocol over WebSocket. Both models use the same
endpoint. The pipeline is inferred from the checkpoint's `model_type`, the same way
`DECODERS` picks a stepper; `cesium serve nvidia/personaplex-7b-v1` without any
pipeline argument serves full duplex. The PCM in `input_audio_buffer.append` is
appended directly to `mic`. Camera frames use an extension event that appends to `cam`
with the frame's position on the audio timeline. `response.output_audio.delta` reads
from `pcm`, `response.output_audio_transcript.delta` reads from `text`, and
`response.cancel` is `truncate`. The server knows nothing of beats or frames; it only
moves bytes and times. A refused `open` returns 503.

## Verification

Each layer has its own oracle:

- `mimi_enc`, `moshi`, `mimi_dec`: transformers ships Moshi and Mimi; with tiny random
  configs, tokens and waveforms must match.
- `perceive`, `omni`, `speech`: MiniCPM-o's `trust_remote_code` modeling file contains
  a beat's "vision → audio → output" order and `[listen]`; lay it out the same way and
  match tokens.
- `flow`: the CosyVoice2 reference implementation with fixed noise; waveforms must
  match.
- The scheduler, on CPU:
  - An open input stream whose elements arrive over time; the node keeps up one
    element at a time and finishes after the input closes.
  - An input stream's clock propagates downstream through readers, an output's clock
    upstream, and the minimum applies, in one function, `due()`.
  - Read an element, sample to a stop, wait for the next; with one-page elements and
    one sample each, behavior equals the existing talker.
  - KV pages outside the lookback are freed, the prompt's pages are untouched, and the
    content index still hits.
  - `open` is refused when memory is short or lateness is predicted; existing sessions
    are unaffected and nothing is preempted.
  - Truncating a node that reads pages rolls back downstream, and the input stream's
    pages remain.
  - With slack, `tick` launches nothing and returns when to wake next.

## Order

| | Work | What you can see |
|---|---|---|
| 1 | Core changes 1, 2 and 3, with tests; no new terms | `cargo test` passes · **Done 11-09**: `append` / `close` target a stream, input streams can carry a clock, `due` walks both directions; nodes that read a stream take an element, sample to a stop, and finish only when the input closes; the manifest gains `per_element` (1 = a page per token, the existing talker; 0 = sample to the stop token) |
| 2 | PersonaPlex's three steppers, matched against the reference | Replay a WAV and get text and audio streams that match the moshi reference · **Done 11-09**: `models/moshi.py`; on tiny random weights it matches a port of NVIDIA's loop frame by frame (`tests/models/test_moshi.py`); Mimi uses kyutai's package batched by slot, and its codes match exactly on real weights |
| 3 | `/v1/realtime`, browser page | Speak into the microphone, it answers while listening, and yields when interrupted · **Endpoint and page done 11-09**: WebSocket with the OpenAI Realtime event shapes; `/` was a page with the microphone going up and the answer coming down. Not yet tried on this machine against the real model. (The server has since dropped its page; the browser page is now `playground/`) |
| 4 | Change 4, lookback | Memory does not grow over a half-hour conversation · **Upper bound done 11-09**: `Manifest.context` (since renamed `sliding_window`): a node keeps KV for only its latest `context` positions; whole pages before the window are freed, `row.base` records where the table starts, and positions stay absolute. PersonaPlex uses 2048 frames, like the reference's ring cache; on tiny weights, with a context shorter than the call, it still matches frame by frame (the reference also re-encodes the system prompt in front of the window by default; that is not done) |
| 5 | MiniCPM-o's four steppers, matched against the reference | Same server with a different `model`; it talks while watching the camera |
| 6 | Change 5, `response.cancel` | Press stop and it stops, with no new code |
| 7 | Admission and waiting | Both kinds of session run together and PersonaPlex's p99 does not change; open sessions until refused · **Waiting done 11-09**: when every candidate has a deadline and the earliest still has slack, nothing launches; slack is predicted from the packed rows (a prompt chunk counts as its token count, not 1), and `Scheduler::wake` tells the engine when to wake. 64 sessions with spread phases: zero late frames from frame 4 on, 1.9 launches per frame. Admission not done |
| 8 | `bench/duplex.py` | How many sessions one card holds at zero late frames, against SGLang-Omni and vLLM-Omni on the same card · **Measured 11-09**: `scripts/modal_personaplex.py`, one H100, 30 s calls: 128 sessions with aligned phases, 48,000 frames with zero late, median 46 ms, p99 50 ms; 64 sessions with spread phases, median 53 ms, p99 74 ms, zero late after the first three frames. The tail seen in every earlier run was a single stall at frame 0 (Mimi reset on every new session, the process's first sample at 246 ms, the first graph replay); all of it now happens at bind time. See `bench/results/personaplex/` |

After each step, check that no model name appears in the scheduler (then
`core/src/sched.rs`, now `core/src/sched/`).

## What does not change

- The stepper contract: `manifest`, `bind`, `step`.
- Pipeline: nodes and streams, plus open inputs.
- Page: the arena does not know what is in a page.
- Scheduling: EDF, additive cost, memory as admission. The two additions follow from
  these.

## Since this note

- The scheduler's admission check exists: `admit` in `core/src/sched/door.rs`.
- Steps 5 and 6 (MiniCPM-o) were redesigned and built in `plan/MINICPM-O.md`.
  Perception there is one node, `hear`, whose stepper `Sense` holds both `Hear` and `See`, and `response.cancel` does
  not roll back the backbone: it closes the call's audio stream with `Engine.close`
  (`cancel` in `python/cesium/calls.py`).
