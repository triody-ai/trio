# Chapter 6 The Door, Barge-In and Full Duplex

Chapter 4 put every step in line by its clock, and Chapter 5 gave every step the pages it needs. This chapter covers the three things that are left: what a server promises the outside, what the engine does when the user talks over the model, and how a full-duplex call goes from the microphone to the speaker.

The three share one sentence:

> **On time, or refused.** A session the server lets in is kept on time. A session it could not keep on time is refused at the door, with the reason, and the sessions already inside are not affected.

The sentence is at the top of cesium's `docs/serving/production.md`, and everything in this chapter follows from it.

## 1 Learning objectives

After this chapter you will be able to:

1. Name the door's four reasons for refusing, the order it checks them in, and what a client receives.
2. Explain why a session the world feeds has its memory and time checked at the door, and an answer does not.
3. Use the beat and the round to decide whether the door lets in the next call.
4. Explain how truncation rolls back along a pipeline, and which nodes cannot be truncated.
5. Explain how a model that takes turns is asked to stop (closing a stream), and why a full-duplex model that speaks every frame needs no "cancel the answer" at all.
6. Describe one beat of a PersonaPlex call: how frames are cut, dated by a clock, and put into the same batch.
7. Compare session admission and barge-in in vLLM-Omni, SGLang-Omni and cesium.

## 2 The door

### 2.1 Why a door

For a text answer, late only means slow. For a call, one late frame is a glitch, and not for one call only: the calls on one card share every batch, so each call let in makes every step a little slower, and all calls become late together. An overloaded real-time server does not have "some slow users"; it has every user glitching.

So a real-time server must be able to say no. The previous generation does it with a cap on sessions: vLLM-Omni returns `resource_exhausted` when its full-duplex sessions are full, and SGLang-Omni's PersonaPlex allows 1 session by default and answers further connections with a 503. Someone has to measure that number on every card, every model and every call length. If it is wrong, either the card is wasted or every call glitches.

cesium keeps the cap on sessions, and adds two reasons derived from data: whether there is enough memory (Chapter 5), and whether there is enough time (this section).

### 2.2 Four reasons

`Scheduler::open` passes a session through the door (`admit`) before it opens it, and checks in this order:

| Reason | When | For whom |
|---|---|---|
| `closing` | The server is leaving, and the door is shut | Every session |
| `sessions` | The open sessions have reached `--sessions`, or the slots of the stepper with the fewest | Every session |
| `memory` | The pages all sessions may still take, plus this one's, do not fit in the arena | Sessions the world feeds |
| `late` | With this one, a round no longer fits in a beat | Sessions the world feeds |

The slots are new since the first version of this course. A stepper that keeps a session's state in a slot of its own rather than in pages (a codec's streaming state, a table with a row per call) says how many slots it has (`Manifest.slots`), and the door holds no more sessions than the fewest of them. A session is then refused at the door, not failed at the first step that finds no slot. A server of calls (PersonaPlex, MiniCPM-o) makes its steppers with 64 slots unless `--sessions` says otherwise, so it always has a number.

Outside the door, the server has one more reason, `broken`: the engine's thread or a worker has died, and nothing opens any more.

A refused HTTP request gets a 503 whose body is an OpenAI-style error object, with one of the words above as its `code`:

```json
{"error": {"message": "with another session the ones that are open would be late", "type": "server_error", "code": "late"}}
```

A refused call gets an `error` event, and its WebSocket closes with 1013 (try again later). A refusal is not a failure: the client, or the load balancer in front of it, tries another server, and OpenAI's clients retry a 503 on their own. `/ready` also answers 503 once the door would let nobody else in, so the balancer sends new sessions elsewhere.

### 2.3 Only sessions the world feeds are counted

The last two reasons are checked only for a session **the world feeds**: one with a stream the client gives that is still open, such as a call's microphone.

An answer has all its input from the start. It can wait: once let in, it takes memory as its steps are packed into batches, and if there is none it tries again next round; while it runs it can preempt others or be preempted (Chapter 5). If it starts a few tens of milliseconds late, its first token is a few tens of milliseconds late, and nothing worse happens.

A call cannot wait. When the microphone's frames arrive is decided by the user speaking, and when one arrives there must be a page to put it in and time to compute it. A call's language model reads pages and cannot be preempted. So a call's memory and time must be settled at the door.

### 2.4 The time account: beat and round

The **beat** is the time between steps that the world's clock asks for. For a stream the client gives, with a clock, it is the positions a reader consumes in one step divided by the clock's rate, less the clock's lead:

```text
beat = positions a step / rate - lead
```

A PersonaPlex call's microphone gives 12.5 frames a second, its encoder reads one frame a step, and the lead is 10 ms, so the beat is 80 - 10 = 70 ms. A MiniCPM-o call's microphone gives a position every tenth of a second, its ear (`hear`) reads ten of them a step (a second), and the lead is an eighth of a tenth, 12.5 ms, so its beat is 1000 - 12.5 = 987.5 ms. The door takes the smallest beat among all open sessions. A new call's clock starts only with its first frame (Section 4.2), so at the door the beat comes from the calls already open; the first call on a server has no beat to be checked against.

The **round** is the predicted time for every stepper the new session runs through to take one step, with a row in each step for every open session plus one for the new session. The predictions come from the cost model of Chapter 4. Steppers on one worker take turns, so their steps add up; workers run at the same time, so the round is the longest worker's sum.

The door's test is:

```text
round + 8 ms > beat  →  refused, late
```

The 8 ms is the same margin Chapter 4 uses when it holds a batch. The intuition: every beat, every stepper has to take one step for every session. If a round does not fit in a beat, every beat falls a little further behind, the delay grows, and all sessions fall behind together.

PersonaPlex at 128 calls on one H100 takes about 6, 34 and 6 ms for the encode, language-model and decode steps. The encoder and the language model share a worker, so they add up to about 40 ms; the decoder has a worker of its own and runs at the same time. The round is about 40 ms, well under the 62 ms (70 - 8) it may take.

The door's comment also says what it cannot see. It can foresee "the machine has no time left"; it cannot foresee a step that suddenly stalls; and while the cost model has no samples, it foresees nothing. So a server that has just started lets sessions in by their number and their memory alone until every stepper has enough samples (Chapter 4: 10 batches).

### 2.5 Ringing

A call that has passed the door is connected only once its language model has read the call's prompt (its voice and persona). The server waits at most 5 seconds (`RING_S`). If it found no time to read the prompt in 5 seconds, the server has no capacity left, and the call is still refused with `late`; the calls already talking were not made late for it. Over WebRTC the caller's microphone is on from the start, and what it heard while the line rang is not given to the call: the call's clock would start on it and be behind from the first frame.

## 3 Barge-in

### 3.1 Two kinds of model, two kinds of barge-in

A half-duplex voice assistant talks in turns: the user finishes, the assistant answers. When the user talks over the assistant, the server has to do three things: detect that the user is speaking (VAD), cancel the answer being generated, and cut the conversation history back to what the user actually heard.

A full-duplex model has no turns. PersonaPlex (built on Moshi) is always listening: every 80 ms it reads a frame of the user's voice and says a frame of its own. It has seen people interrupting each other in its training data, and when the user talks over it, it stops by itself: its next frames become silence. There is no "answer" to cancel. On a cesium call to PersonaPlex, `response.cancel` gets an explanation: the model yields on its own when it is spoken over, and there is no response to cancel.

MiniCPM-o 4.5, the other model cesium serves calls of, is in between. It hears the call a second at a time and, of its own accord, either says a second of speech or goes on listening; spoken over, it also stops by itself. But it does take turns: a turn of its speech has an end, and a client can ask it to stop (`response.cancel`). The LiveKit plugin in `integrations/livekit/` does so when LiveKit asks it to interrupt, for a model that can be asked.

cesium has one mechanism for each. A model that takes turns is asked to stop by closing the stream of its voice. A model that speaks every frame needs nothing. And the engine has a third, more general operation, truncation, which rolls a stream back to a position; no server uses it yet.

### 3.2 Stopping a turn: closing a stream

`Engine.close(session, stream)` on a stream the client **reads** means: nothing more of the stretch this stream is in is wanted. A stream may close and open again, and each run between is a **stretch**; MiniCPM-o's voice is one stretch a turn. The writer makes no more of the stretch, its own input's stretch is over by the same wish, and so on up the pipeline, each stream closing where it is. It stops at the node whose second output the stream is, because that node decides where its turns begin and end: the stream closes, the node is told at its next step, ends its turn as if it had ended it itself, and keeps listening.

MiniCPM-o's call pipeline is `mic → hear → omni → speech → flow`, and its voice is `flow.pcm`. When a client sends `response.cancel`, the server closes `flow.pcm`: `flow` and `speech` make no more of the turn, the stream `omni.hidden` closes, and `omni`, the backbone, is told that its turn was cut. Nothing is rolled back: what was made stays made, only nothing more is made. The server answers `response.cancelled`. What was already sent and not yet played is dropped by the server where the wire holds it (the WebRTC audio track lets go of it); over a WebSocket it is the client's to drop.

Which models can be asked is said when the line opens: `session.created` carries `"cancel": true` for MiniCPM-o and `false` for PersonaPlex.

### 3.3 Truncation: rolling a stream back

`Engine.truncate(session, stream, at)` drops a stream from position `at` on, and its writer and every node downstream roll back with it, to make it again:

- **An autoregressive node**: the tokens it said after `at` no longer count, and the KV pages for them go back to the arena; the last kept token is computed once more to get its logits back; then it goes on generating from there. A stepper with recurrent state cannot roll its state back, so it recomputes from the start.
- **A window node**: it goes back to the start of the step that made the kept positions, and reads its input again.
- **Downstream**: each reader turns the upstream truncation point into a position on its own output, by the way it advances, and rolls back recursively.

Take Orpheus (`lm → filter → snac`). Truncating `lm.text` rolls the language model back to the truncation point, the filter and SNAC roll back too, and sound that was computed but not yet played is discarded. What the client has already received but not yet played is for the caller of the truncation to drop; the engine sends no event for a truncation, because the caller knows where it truncated.

Closing a stream and truncating it are different operations. Closing says "nothing more of this"; truncating says "take back everything after this point, and say it again". `docs/NAMING.md` names truncation's use case: rejected speculation.

### 3.4 What cannot be truncated

Before it changes anything, truncation checks the writer and everything downstream; if any of them cannot roll back, the whole truncation is refused and nothing changes:

- **A node that writes more than one stream** cannot be truncated. Qwen3-Omni's thinker writes text and the vectors it hands to the talker; PersonaPlex's language model writes text and the codes of its voice; MiniCPM-o's backbone writes text and what its speech decoder reads. Rolling back today follows a single output down.
- **A node that reads pages** cannot be truncated. The pages it read have gone back to the arena, and rolling back would not bring them back. This is the same reason a node that reads pages cannot be preempted in Chapter 5. The condition in the code is a little wider: no autoregressive node that reads a stream can be truncated (`restartable` in `autoregressive.rs`), and in real pipelines the streams such nodes read are pages.
- **A denoising node** cannot be truncated. It hands over its whole result at its last step, so there is no intermediate position to roll back to.

So what can be truncated today is a pipeline like Orpheus, one language model followed by a chain of windows. Qwen3-Omni's answers cannot be truncated, and nothing in `python/cesium` calls `Engine.truncate`: the server does not expose it in any protocol. Barge-in on a half-duplex omni model such as Qwen3-Omni, which answers with text and speech, is something cesium has not done yet. For comparison, vLLM-Omni declares `supports_barge_in` for Qwen3-Omni and MiniCPM-o and has a design that cuts history back by playback position, and SGLang-Omni has a preemptible `interrupt` control edge and a `turn.interrupted` event.

### 3.5 Full duplex: barge-in without the engine

For PersonaPlex the engine rolls nothing back. A call is a session that stays open: the microphone stream does not close until hang-up, and the language model says one frame for every frame it reads, and what it says is up to the model. When the user talks over it, the model's next frame is its reaction.

This makes a call simple in the scheduler's eyes: three nodes, each taking one step every 80 ms, with no branches, no rollback and no change of phase. The hard part (when to yield, when to take the floor) is in the weights.

## 4 A call

<div align="center">
    <img src="./images/6-1-a-call.svg" alt="A call: the frames, the clock and the batches of one beat" width="800">
<p><em>Figure 1. A call: the frames, the clock and the batches of one beat</em></p>
</div>

### 4.1 The pipeline

```text
mic ─▶ mimi_enc ─▶ mimi_enc.codes ─▶ moshi ─▶ moshi.text
                                          └─▶ moshi.codes ─▶ mimi_dec ─▶ mimi_dec.pcm
```

- `mic`: the stream the client gives; an element is a frame of PCM16 (1,920 samples, 80 ms).
- `mimi_enc`: a window that reads one frame a step, encodes it into 8 codebooks, and writes them into a page for the next node.
- `moshi`: an autoregressive node that reads a page a step and writes two streams: text (mostly a padding token meaning "not speaking") and the 8 codebooks of its voice. It has a sliding window (2,048 frames, 2.7 minutes), so its KV does not grow without bound over a call.
- `mimi_dec`: a window that decodes one frame a step and writes PCM. It runs on a worker of its own, overlapping the language model.

A MiniCPM-o call has four nodes: `hear` (the ear, a second of microphone a step, with the camera's frame of that second if there is one), `omni` (the backbone, which writes `omni.text` and `omni.hidden`), `speech` (codes, 25 a second) and `flow` (the waveform). The rest of this section follows PersonaPlex; where MiniCPM-o differs, it says so.

### 4.2 One beat

All of a server's calls share one beat (`Server.beat`): an asyncio task that wakes every 80 ms, takes one frame from each call's microphone buffer, and gives them to the engine in one call (`append_all`). Whenever each call connected and however its packets arrived, the frames of one beat reach the scheduler together, so each stepper gets one batch with every call in it. For a model that sees, the beat also gives the latest frame the call's camera sent, once a second, together with that moment's microphone.

The server opens a call with a clock that has no start yet: a clock that keeps the world's pace.

```text
Clock(start = None, rate = 1 / period, lead = period / 8)
```

The scheduler starts it when the first frame is given: frame 0 given at `now` is due a period later, so `start = now + period`. Frame f is given to the engine at `now + f × period`, and its reply must reach the client by `now + (f + 1) × period - lead`. Where other calls of the same rate are open, the scheduler puts the new clock's start on their beat, the one nearest to where it would have been; a server gives every call's frames on the beat, so that moves it by next to nothing. The lead is the wire's: delivered is not heard, and a client next to the engine measured 8 ms, so it is an eighth of a frame.

For PersonaPlex the clock is on both `mic` and `mimi_dec.pcm`. On the output, deadlines are inherited upstream: the language model and the encoder must leave time for the decoder. On the input, deadlines are passed downstream: the step that reads frame f cannot be later than frame f's deadline. The inheritance in both directions in Chapter 4 exists for sessions like this, with a clock at each end. A MiniCPM-o call has the clock on `mic` alone (a tenth of a second, lead 12.5 ms): what it says is not a frame for every frame heard, so its voice has no clock of its own and is due when what it was made of is due.

### 4.3 The network keeps no time

Network packets do not arrive on the beat. The microphone buffer (`Mic`) turns packets that keep no time into frames that do:

- **The first beat**: the buffer holds less than a frame, so silence is put in front. From then on every beat has a frame to take: the call is in step with the beat from the start, having waited for nothing.
- **A little short**: at some beat the buffer holds a bit less than a frame, and silence makes up the rest; what arrives late stays in the buffer from then on as a margin.
- **Far short**: with less than half a frame, this beat goes without the call. When its frame arrives, the call's clock is moved a frame later. This is counted as `slipped`: the lateness of the network or the client, not the server's.

If the clock were not moved, every later frame of the call would be past its deadline before it could be computed. The scheduler would take the call as late anyway and stop holding batches for it, and the wire's lateness would be counted as the engine's for the rest of the call. The scheduler moves the clock itself, when the late frame is given (it sees that the frame came a whole beat after the clock says), and tells the server by how many beats; the server adds them to the call's `slipped`.

The server also tells the client how early its frames arrive (`frame_early_ms`): a client that listens delays its sending by that much and is heard that much sooner.

A call comes over one of two wires. A WebSocket (`/v1/realtime`) suits a client next to the server. Across the internet it is TCP, and one lost packet holds back every packet after it until it is sent again, so frames arrive hundreds of milliseconds late all at once. WebRTC (`/v1/realtime/calls`, `rtc.py`) carries Opus over UDP: the server puts the caller's audio where its RTP timestamps say, a lost packet becomes silence in its place, and no packet is held back waiting for a lost one. Either way the audio ends up in the same `Mic`, and the beat is the same.

### 4.4 What on time means

A frame's reply is late if it is handed over after the time its clock gives, `time(p)`. The comparison is with `time(p)`, not the deadline: the deadline is one `lead` earlier than `time(p)`, a margin the scheduler keeps for itself and the wire (10 ms for a PersonaPlex call); the count asks only whether the moment of handing over was past `time(p)`. The scheduler counts every position as it hands it over (`core/src/count.rs`), and `cesium:positions_late_total` in `/metrics` is the number a server should alarm on. When each session ends, the server writes one log line:

```json
{"session": 412, "request": "call-7", "pipeline": "personaplex", "seconds": 184.201, "positions": 4605, "late": 0, "slipped": 0, "ended": "finished"}
```

`late` is the server's lateness and `slipped` the wire's, counted apart.

### 4.5 Results

The PersonaPlex benchmark in the cesium repository (`bench/results/personaplex/`), one H100, bf16, 30 seconds and 375 frames a call, microphone to speaker:

| Calls | p50 | p90 | p99 | Worst | Late frames | Encode | Language model | Decode |
|---|---|---|---|---|---|---|---|---|
| 128 | 46.2 ms | 49.0 ms | 50.2 ms | 74.1 ms | 0 / 48,000 | 6.2 ms | 33.9 ms | 5.6 ms |

From 1 call to 128, the language model's step grows by only about 0.2 ms per call: the 7B weights are read once a step, which is what Part I Chapter 2 says about decode being bound by memory bandwidth, so that a bigger batch costs less per row. Another run, on an H200, held 64 calls for an hour, and none of its 2.88 million frames was handed over late.

Read these numbers with care: every call uses the same audio, no one talks over anyone, and each number is from a single run. For comparison, at the commits this course surveyed, SGLang-Omni's PersonaPlex opens 1 session by default, and vLLM-Omni's documentation says PersonaPlex does not work on vLLM 0.34.

## 5 Comparison

| | vLLM-Omni | SGLang-Omni | cesium |
|---|---|---|---|
| Admission | By capacity: `max_sessions_per_replica`, returns `resource_exhausted` when full | By capacity: `max_sessions` (1 by default for PersonaPlex), 503 when the queue is full; `UMMController` can drop requests an adapter judges unable to meet their deadline | Three accounts: sessions (and slots), memory, time; the time account uses the beat and a round predicted by the cost model |
| What a refusal looks like | A retryable error | 503 | 503 or 1013, with `code` saying why |
| Half-duplex barge-in | Qwen3-Omni and MiniCPM-o declare `supports_barge_in`; history cut back by playback position | `interrupt` control edge, `turn.interrupted` | A model that takes turns (MiniCPM-o) is stopped by closing the stream of its voice (`response.cancel`); the engine also has truncation, with limits, which the server does not expose |
| Full duplex | A common full-duplex framework; PersonaPlex does not work on vLLM 0.34 | Serves PersonaPlex, MiniCPM-o 4.5 and others; the 80 ms budget is shared by all sessions | All calls share one beat, one batch per stepper |
| Counting lateness | Benchmarks, and an SLO red line on RTF | Benchmarks report cadence violations and underrun replies | The scheduler counts every position it hands over; `late` and `slipped` apart |

None of "refusing", "full duplex" or "counting on time" in this table is a concept only cesium has. What is different is where they come from in cesium: the beat is the rate of the microphone's clock, the round is the cost model's prediction, the memory account is the size of windows and buffers, and stopping and truncation are operations on a stream. The door, the stopping, the truncation and the calls have no line of code specific to any model. At the time of writing, no admission that uses a fitted cost model at session open to predict "will this make everyone late" was found in vLLM-Omni (`777dc7a`) or SGLang-Omni (`a385eac`).

## 6 Summary and quiz

### 6.1 Summary

Before opening a session, the door checks `closing`, `sessions`, `memory` and `late`, in that order; the number of sessions is bounded by `--sessions` and by the fewest slots of any stepper, and the last two checks apply only to sessions the world feeds, which can neither wait nor be preempted. A refused request gets a 503, a refused call gets `error` and a close with 1013, and `code` is the reason. The time account compares a round with a beat: the beat is a step's positions divided by the rate, less the lead; the round is the predicted step of every stepper the session runs through, with every session in it, summed over the steppers of a worker and the longest of the workers; if the round plus 8 ms exceeds the beat, the session is refused. A call that passed the door must still have its prompt read within 5 seconds. Barge-in comes in three forms: a model that takes turns (MiniCPM-o) is asked to stop by closing the stream of its voice, which ends the turn up to the backbone and rolls nothing back; a full-duplex model that speaks every frame (PersonaPlex) yields by itself, and the engine rolls nothing back; truncation rolls a stream and everything downstream back, but nodes that write several streams, read pages or denoise cannot be truncated, and no server uses it yet. A PersonaPlex call is a four-part pipeline; all calls share one 80 ms beat; each call's clock is started by the scheduler at its first frame, on the beat of the calls already open, and is on both the microphone and the speaker. The microphone buffer turns packets that keep no time into frames that do; the network's lateness is counted as `slipped`, the server's as `late`.

### 6.2 Quiz

1. An answer and a call arrive at a server whose memory is already tight. What does the door check for each? Why do they differ?
2. A model's microphone clock gives 25 frames a second, its encoder's `stride` is 2, and the lead is 5 ms. What is the beat?
3. PersonaPlex's three steps run on two workers: the encoder and the language model on one, the decoder on its own. What is the round at 128 calls from the table in Section 4.5? If all three ran on one worker, would the door let in more calls or fewer?
4. Why can Orpheus's `lm.text` be truncated, but not Qwen3-Omni's `thinker.text`?
5. A client sends `response.cancel` on a MiniCPM-o call. Which streams close, which node is told, and what happens to the audio already sent? Why is this not a truncation?
6. A call's network suddenly slows down by 200 ms, then recovers. What will its `slipped` be? If its clock were not moved, what would happen?
7. Why do all calls share one beat, instead of each call keeping its own from the moment it connected? (Hint: holding batches in Chapter 4.)
8. PersonaPlex's language model step grows by only 0.2 ms per call from 1 call to 128. Explain the number with the roofline of Part I Chapter 2.

## References

- [cesium `docs/serving/production.md`](https://github.com/justkyriecai/cesium/blob/main/docs/serving/production.md)
- [cesium `docs/cookbook/minicpm-o.md`](https://github.com/justkyriecai/cesium/blob/main/docs/cookbook/minicpm-o.md)
- [cesium `bench/results/personaplex/`](https://github.com/justkyriecai/cesium/tree/main/bench/results/personaplex)
- [Moshi: a speech-text foundation model for real-time dialogue (Défossez et al., 2024)](https://arxiv.org/abs/2410.00037)
- [PersonaPlex: Voice and Role Control for Full Duplex Conversational Speech Models (Roy et al., 2026)](https://arxiv.org/abs/2602.06053)
- [OpenAI Realtime API](https://platform.openai.com/docs/guides/realtime)
- [vLLM-Omni](https://github.com/vllm-project/vllm-omni)
- [SGLang-Omni](https://github.com/sgl-project/sglang-omni)
