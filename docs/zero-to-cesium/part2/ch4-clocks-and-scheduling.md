# Chapter 4 Clocks and Scheduling

cesium's scheduler does one thing: it keeps every clock on time. This chapter explains how.

Every round, for every stepper, the scheduler answers three questions: **who goes first** (ordering), **how many go together** (packing a batch) and **when the batch goes** (holding). Answering them takes two pieces of data: the **deadline** of every step and the **cost** of every batch. Deadlines come from clocks and are inherited along the pipeline; cost is learned from the batches that have run, fitted online. The chapter first explains where these two come from, then how the three questions are answered with them.

## 1 Learning objectives

After this chapter you will be able to:

1. Start from the clock of an output stream and work out the deadline of the next step of every node upstream of it.
2. Explain how an input clock, such as a microphone's, passes deadlines downstream.
3. Explain why ordering by deadline makes a new session's first audio come sooner, and why it cannot create compute that is not there.
4. Say when a batch stops taking new steps.
5. Explain holding a batch: why it waits, until when, and how it differs from a knob like `gather_window_ms`.
6. Describe the cost model's features, how it is fitted, and what it does not answer.

## 2 Where deadlines come from

### 2.1 The deadline of a position

On a stream with a clock, the deadline of position p is:

```text
deadline(p) = start + p / rate - lead
```

For a spoken answer the clock is on `code2wav.audio`: `start` is 0.3 seconds after the request arrives, `rate` is 24,000, and `lead` is 50 milliseconds. Sample 48,000 (the start of the second second) is due 2.25 seconds after the request arrives.

The scheduler does not care about a single sample; it cares about a node's **next step**. A node's next step produces the position at `head` of its main output stream, so the deadline of its next step is `deadline(head)`, if that stream has a clock.

### 2.2 Inheriting upstream

`thinker.text` and `talker.codes` have no clock. But what is downstream of them does: every token the thinker writes is read by the talker, every frame of codes the talker says is decoded by code2wav, and the audio code2wav decodes has a moment it is played. So every step of the thinker has a deadline too; it is worked back from downstream:

```text
deadline for code2wav to make chunk k of audio = deadline of the chunk's first sample
deadline for talker to make frame j of codes   = deadline of the code2wav step that uses frame j - one code2wav step
deadline for thinker to make token i           = deadline of the talker step that reads token i - one talker step
```

Each level upstream takes off one step of the reader below it: the reader has to finish its step before its own deadline, so the input that step uses has to be there before the step starts.

<div align="center">
    <img src="./images/4-1-deadlines-inherited-upstream.svg" alt="Deadlines are inherited upstream along the pipeline" width="800">
<p><em>Figure 1. Deadlines are inherited upstream along the pipeline</em></p>
</div>

The scheduler's `deadline(session, n, pos)` is this recursion. It starts at node n's main output stream: if that stream has a clock, it takes the stream's own deadline first. Then for every reader m it works out which of m's output positions pos goes into (`out_of`), finds recursively the deadline for m to make that position, and takes off one step of m. The earliest of all these is the answer.

Which reader position pos goes into is decided by how the reader advances. A window reader maps pos to the output of the step that contains it. An autoregressive reader that takes one position a step (the talker) maps them one to one, less the offset of the placeholders in its prompt. An autoregressive reader that takes a whole element of its input and then speaks about it (MiniCPM-o's backbone, which hears a second and says a unit) puts it into the output it makes next.

### 2.3 Inheriting downstream

Some clocks are on inputs. Take the `mic` of a full-duplex call: frame k arrives at some moment, and the model's answer to it has to be played one frame later. Here deadlines pass **downstream** from the input stream: if an input position a node reads has a deadline, the step that reads it can be no later than that; if the writer of the input stream has inputs of its own, the walk carries on up from there.

`deadline` inherits in both directions and takes the earlier of the two:

```text
deadline(n, pos) = min(looking downstream: the deadlines its readers ask for,
                       looking upstream: the deadline of the input position this step reads)
```

An answer has a clock only downstream (the player); a call has clocks at both ends (the microphone and the speaker). One scheduler handles both with one function.

### 2.4 Where the length of a step comes from

The "one step of the reader" taken off at each level is the stepper's **period**. It comes from one of two places:

1. `period` in the manifest: the time between steps the stepper promises, a real-time reservation. This is how real-time systems do it: deadlines are worked out from the promised period, not from a measured step time, so that "how long a step takes" and "what is in the batch" do not depend on each other.
2. With no promise, the cost model is asked: how long a step takes with one row for every live session.

None of the models that come with cesium sets `period` today; they all use the second.

### 2.5 Batches still to run

Some nodes need several batches before they produce the next position. A denoising node takes 50 steps before it has an output; a very long prompt is cut into several chunks. For these nodes the deadline belongs to the **last batch**, and what the scheduler is ordering now is the **next batch**. So the next batch's deadline is moved earlier again:

```text
deadline of the next batch = deadline of the output - batches still to run after it × period
```

This is `after_batch`. A 5-second video with 30 denoising steps left, at 1.44 seconds a step, has a next step due 30 × 1.44 = 43.2 seconds before the video is due. An urgent video and one that is not can then be compared on one timetable: what is compared is the moment after which the next step can no longer be on time.

### 2.6 Sessions with no clock

A text-only answer has no clock at all, and none of its steps has a deadline. The scheduler takes its deadline as infinitely far away: it goes after all the work that has deadlines, and among its kind by the order of admission. That does not mean it starves. Work with deadlines goes ahead of it only when that work is nearly due; the rest of the time the GPU works for the sessions with no clock as usual. Section 5 shows that, while some input is still to come from the world (a call), work with a clock is even put off until the last moment it can be.

## 3 Who goes first: earliest deadline first

### 3.1 Ordering

Every round, for one stepper, the scheduler finds all its runnable nodes (the input for the step is there and the streams it writes have room), gives each node the key `(deadline of the next batch, order of admission)`, and sorts by it, smallest first. This is **earliest deadline first** (EDF).

EDF is the classic policy of real-time scheduling. Liu and Layland proved in 1973 that on a single preemptible processor, if any schedule meets every deadline of a set of tasks, EDF finds one. A batch on a GPU cannot be preempted halfway, and one batch serves many sessions at once, so the optimality does not carry over directly. The intuition behind it does: **the most urgent goes first**.

### 3.2 Why EDF beats first-come-first-served

Suppose 16 spoken answers arrive at the same time. A first-come-first-served (FCFS) scheduler gives each session a place by arrival, so the GPU runs the thinkers of the first few answers far ahead while the later answers wait a long time for their first step. Yet the first answers already have seconds of audio buffered for playing, and their next steps are not urgent at all. The later answers have not said a word, and their first chunk of audio has to play in 0.3 seconds.

EDF sees the difference: a session ahead of its playback has its next deadline seconds away; a session that has just started has its deadline right in front of it. The experiment on mini-cesium with fake models (Chapter 7 runs it in full):

| Answers | Policy | First audio | Late frames |
|---:|---|---:|---:|
| 16 | FCFS | 1.39 s | 176 / 640 |
| 16 | EDF | **0.28 s** | **0 / 640** |

The same compute and the same models, with only the order changed. Under EDF the first chunk of every answer comes out before its playing time, and no frame is late after that.

### 3.3 EDF cannot create compute

With 32 answers, the GPU cannot keep up however the work is ordered:

| Answers | Policy | Slowest first audio | Late frames | Latest frame late by |
|---:|---|---:|---:|---:|
| 32 | FCFS | 3.86 s | 816 / 1280 | 3.56 s |
| 32 | EDF | 0.53 s | 1144 / 1280 | 1.77 s |

EDF spreads the lateness out: no answer waits nearly four seconds to speak, and the latest frame is late by half as much. The price is more late frames: every answer chases its own deadline, none catches up, and so everyone has a few frames a little late. Liu and Layland's optimality only holds when a schedule meeting every deadline exists; under overload EDF has no such guarantee. Beyond capacity, ordering only decides who is late and by how much; it cannot make everyone on time. The real remedy is to refuse, at admission, the session that would make everyone late: that is the door of Chapter 6.

There is one more case where EDF does not help: when every session's deadlines come at the same pace. Part I Chapter 5 shows that when identical robots share one GPU, EDF is almost the same as round-robin. EDF's value comes from deadlines that differ: some urgent and some not, some behind and some ahead.

## 4 How many go together: packing a batch

### 4.1 Three limits

Once the candidates are sorted, the scheduler starts from the most urgent and puts steps into the batch one at a time. Three limits stop it:

| Limit | From | Meaning |
|---|---|---|
| `max_batch_size` | manifest | The most rows a batch holds |
| `max_num_batched_tokens` | manifest | The most tokens a batch processes; a long prompt only gets the room that is left, and the rest goes into the next batch |
| `budget` | manifest | The most seconds a batch is predicted to take |

Memory is allocated during packing: every step that goes in takes the pages it needs from the arena. When there are none, a running session (which cannot stop halfway) has the scheduler preempt a session admitted after it and take its pages; a session that has not started waits for the next round. Chapter 5 covers preemption.

### 4.2 Not making an on-time batch late

There is a fourth reason to stop, and it has to do with deadlines. The bigger the batch, the longer it runs. If the steps already in the batch would finish on time, and one more step would make the batch finish after the earliest of their deadlines, that step should not go in: it waits for the next batch, and this batch stays on time.

Waiting has a price too. The step has to run in a batch of its own, and every batch has a fixed cost: reading the weights once, launching a CUDA Graph. If a batch's cost is mostly fixed, 5 rows run about as fast as 128, and leaving the step out makes it much later itself. So the scheduler decides:

> A step is left out only when the batch is on time without it, would be late with it, and waiting costs the step no more than the batch would be late. A batch that is late anyway takes it; splitting would only make the rest later still.

This is `left_out`. It asks the cost model for three numbers: how long the batch takes with the step, how long it takes without, and how long the step takes alone.

## 5 When the batch goes: holding

### 5.1 Early is worth nothing

So far we have said "the most urgent goes first" but not "when". The simplest answer is to run whatever is ready: as soon as the GPU is free, everything runnable is packed into a batch and sent. For work with no clock that is right. For work with a clock it is often a waste.

Picture 64 calls, each sending a frame from its microphone every 80 milliseconds, but started at different moments, so their frames arrive staggered. A scheduler that runs whatever is ready sends a small batch for every frame or two. Every batch pays the fixed cost once; a dozen batches in 80 milliseconds add up to more than 80 milliseconds of fixed cost, and every call starts to fall behind.

If the scheduler knows that the earliest deadline of these frames is 60 milliseconds away and a full batch takes only 30, it can wait, let the frames that arrive meanwhile join the same batch, and serve every call with one batch.

### 5.2 Until when

cesium's rule: when every candidate has a deadline, and steps are still to come from the world (a stream the client gives, that has a clock and is still open, such as a microphone), the batch waits until

```text
latest start = earliest deadline - time the batch is predicted to take - 8 ms
```

before it goes. The 8 milliseconds are a guard for the error of the cost model and of the engine (`HOLD_GUARD_NS`). Before that moment the scheduler does not send the batch; it tells the engine "wake me at this moment". If a new frame arrives before then, the engine schedules another round at once, and the new frame goes into the batch.

<div align="center">
    <img src="./images/4-2-holding-a-batch.svg" alt="Holding a batch: it goes at its latest start" width="800">
<p><em>Figure 2. Holding a batch: it goes at its latest start</em></p>
</div>

In Figure 2, five calls' frames arrive over 20 milliseconds, and a batch costs 24 milliseconds fixed plus 1 millisecond a row. Run at once, the first frame goes alone and the other four go in a second batch: two batches, 53 milliseconds of GPU time. Held, the five frames go in one batch of 29 milliseconds, which starts at 60 − 29 − 8 = 23 milliseconds.

Both conditions are needed:

- **Every candidate has a deadline.** As long as one piece of work with no clock is waiting, the batch goes at once: work with no clock is better done sooner.
- **Steps are still to come from the world.** If every step that can run is already here, waiting brings no more steps; it only leaves the GPU idle.

The steps still to come have deadlines too, and once they arrive they may have to pass through upstream nodes first (a microphone frame passes through the encoder before it reaches moshi). The scheduler works out a latest start for them as well, less the time the nodes upstream take to run (`ahead`). That moment bounds work that is not urgent: a call that has just connected has a system prompt of hundreds of tokens to read, and a chunk of that prompt goes into a batch only if it will be over by that moment; if not it is made shorter, and if even that will not do it waits, so no one already talking is a frame late because of it.

### 5.3 Derived, not a knob

In a stage engine, "how long to wait" is a parameter. SGLang-Omni gives MiniCPM-o's vocoder a `gather_window_ms` of 22.5 milliseconds by default; vLLM-Omni's generation scheduler can be given a longest wait and a smallest batch. These parameters are tuned under one load: with more calls, 22.5 milliseconds may not be enough to fill a batch; with fewer, 22.5 milliseconds is spent waiting for nothing.

In cesium, how long to wait is derived from two things: each candidate's deadline, and the cost model's prediction for the batch. More calls make a bigger batch, a longer prediction and a shorter wait; fewer calls make a smaller batch and a longer wait; no calls, no wait. The experiment on mini-cesium:

| Calls | Run at once | Held |
|---:|---:|---:|
| 8 | 40 / 400 frames late | 0 / 400 |
| 32 | 634 / 1600 | 0 / 1600 |
| 64 | 2539 / 3200 | 0 / 3200 |

## 6 Where cost comes from

### 6.1 An additive resource vector

Inheriting deadlines, `left_out`, holding and the door all ask "how long does this batch take". cesium's answer rests on one observation: a batch's cost is not an arbitrary function of what is in the batch. Each row contributes a small resource vector, and the batch's cost is a function of the sum of those vectors:

| Feature | Meaning |
|---|---|
| constant 1 | The fixed cost of a batch: reading the weights, launching kernels |
| `rows` | Rows: sampling, a small network run once a row |
| `tokens` | Tokens (or patches, samples) processed this step |
| `tokens_ctx` | Tokens times context length: the work of attention |
| `state_bytes` | Bytes of per-session state read: KV cache traffic |

Additivity makes packing a scan: each step that goes in adds its vector to the total, and the new batch's time can be predicted without searching every combination.

### 6.2 Fitting online

The cost function is a linear model: `time = w · features`. Every batch that finishes is one more sample, and the weights are updated by **recursive least squares** (RLS). RLS updates from that one sample alone, with no history kept.

Machines change (temperature, clock speed, other processes), so the fit has to **forget** old samples. Ordinary exponential forgetting fades the information in every direction together: if a server runs batches of one size for an hour, everything it knew about other sizes is forgotten, and when a big batch comes next, the prediction is far off. cesium uses **directional forgetting** (Cao and Schwartz, 2000): it forgets only along the direction of the new sample and keeps the directions it was not shown. The forgetting factor is 0.995.

A cost model predicts only after it has seen at least 10 samples (twice the number of features). Until then holding and the door do nothing: without knowing how long a batch takes, the scheduler neither waits nor refuses. A server first runs a short and a long answer (`Server.warm`), mainly to compile kernels ahead of time, and the cost model gets some samples along the way. A server with no text pipeline (one that only serves full-duplex calls) skips this, and its cost model learns from the first calls.

### 6.3 Staircases

A linear model has a blind spot. Decode on a GPU often runs as a CUDA Graph, and graphs are captured for only a few batch sizes (Part I Chapter 2): a batch runs as the smallest graph that holds it, padded with empty rows. A batch's time is then a **staircase** in its own rows: PersonaPlex on one H200 takes 18 milliseconds a step for 64 calls and 23 for 65, because 65 runs in the next bigger graph.

A straight line cannot fit a staircase. cesium has the stepper say its graph sizes in its manifest (`position_rows`), and the cost model fits on **the rows that actually ran**: 65 rows are recorded as the rows of the next graph. In the rows of the graphs, time is a straight line again.

Prompt chunks are handled the same way. A stepper that runs chunks as programs of fixed sizes (`chunk_rows`, `chunk_tokens`) never puts chunks and single positions in one batch, and how long each program took is recorded on its own. What is recorded is a bound, not a mean: a chunk has to be over before the next frame comes, so what is wanted is "sure to be in time", not "in time on average". The scheduler also multiplies the recorded time by 1.25 as a margin (`PROGRAM_ALLOWANCE`), because a program measured while nothing else runs takes less than it does beside other work.

## 7 One round in full

Put together, one round of one stepper goes like this:

```text
pack(stepper, now):
    if this stepper has a batch running: skip
    candidates = all its runnable nodes, sorted by (deadline of the next batch, order of admission)
    for each candidate:
        max_batch_size or max_num_batched_tokens reached: stop
        make a step for it, taking its pages; none to take: preempt or skip
        putting it in would make an on-time batch late, and waiting is cheaper: stop
        put it in
    if every candidate has a deadline and steps are still to come from the world:
        go = earliest deadline - predicted time - 8 ms
        if go has not come yet: give the pages back, remember go, send nothing this round
    send the batch
```

Not one line of the scheduler mentions the thinker, the talker or code2wav, or speech or video. All it sees are nodes, streams, pages, deadlines and costs.

## 8 Compared: the schedulers before

| | vLLM V1 | SGLang | vLLM-Omni / SGLang-Omni | cesium |
|---|---|---|---|---|
| What is scheduled | One model | One model | One scheduler per stage | Every model, every session |
| Order | FCFS or priority; running before waiting | FCFS, longest prefix match and other policies | Whatever each underlying engine does | Earliest deadline first, deadlines inherited from clocks |
| Budgets | Token budget (`max_num_batched_tokens`), most sequences | Token and request budgets of the same kind | Each stage its own | Tokens, rows, seconds, and deadlines |
| Holding | None | None | Hand-tuned waits (`gather_window_ms`, `_generation_max_wait_s`) | Until the latest start, derived from deadlines and cost |
| Cost | Not modelled | Not modelled | Not found in the code | A linear model fitted online |

vLLM V1's scheduler has a well-known comment: there is no decode phase and no prefill phase in the scheduler; every request has only "tokens computed so far" and "tokens in all", and each step the first catches up with the second. cesium keeps this unified view: a prompt is just a step over n tokens, and how big a chunk is, is the scheduler's choice. On top of it cesium adds clocks: not only "catch up", but "catch up by when".

Scheduling LLM requests by deadline or by a service-level objective (SLO) is not new in research: Andes paces the delivery of tokens by each user's reading speed, and QLM and SLOs-Serve use latency estimators for admission and queueing. cesium differs in what it schedules and where deadlines come from: it orders every step of every node of a multi-model pipeline, and a deadline is not a number a request brings along but is worked out along the pipeline from real clocks, a player's or a microphone's. At the time of writing, no scheduling of GPU work by deadline, and no cost model fitted online, was found in the code of vLLM-Omni (`777dc7a`) or SGLang-Omni (`a385eac`).

## 9 Summary and quiz

### 9.1 Summary

Deadlines come from clocks. A clock on an output stream is inherited upstream along the pipeline, with the reader's period taken off at each level; a clock on an input stream is inherited downstream; the earlier of the two is taken. The period is the `period` the manifest promises, or with no promise the cost model's prediction of a full step; a node that needs several batches before it produces has its next batch due that many periods sooner. Ordering is earliest deadline first: sessions ahead of their playback give way to sessions that have just started, but beyond capacity it can only spread the lateness. Packing is bounded by rows, tokens and seconds; memory is allocated during packing; a step that would make an on-time batch late waits for the next batch when waiting is cheaper. Holding makes a batch with clocks wait until the earliest deadline less its predicted time and 8 milliseconds, so input that arrives from the world meanwhile joins the same batch. The cost model takes a batch's cost as a linear function of the sum of resource vectors, fits it online by recursive least squares with directional forgetting, and removes the staircases of CUDA Graphs by fitting on the size of the program that actually ran.

### 9.2 Quiz

1. An answer's playback clock has `start = 0.3 s`, `rate = 12.5` (12.5 frames a second) and `lead = 0`; a vocoder step takes 8 milliseconds and a talker step 12. What is the deadline for the talker to make frame 0? For the thinker to make token 0?
2. Why is the promised `period` better than a measured step time for inheriting deadlines? With no `period`, how does cesium keep "how long a step takes" and "what is in the batch" from depending on each other?
3. A denoising node has 20 steps left at 1.5 seconds a step, and its video is due in 60 seconds. When is its next step due? Is it urgent?
4. 16 answers of the same length arrive at the same time. In the first round, how do the orders EDF and FCFS give differ? When do they start to differ?
5. What are the two conditions for holding a batch? What would happen without "steps are still to come from the world"?
6. A stepper's graph sizes are 64 and 128. For a batch of 65 rows, how many rows does the cost model record? Why?
7. While the cost model has fewer than 10 samples, what do the door and holding do? What does that mean for a server that has just started?

## References

- [Scheduling Algorithms for Multiprogramming in a Hard-Real-Time Environment (Liu & Layland, 1973)](https://dl.acm.org/doi/10.1145/321738.321743)
- Directional Forgetting Algorithm Based on the Decomposition of the Information Matrix (Cao & Schwartz, Automatica, 2000)
- [Orca: A Distributed Serving System for Transformer-Based Generative Models (Yu et al., OSDI 2022)](https://www.usenix.org/conference/osdi22/presentation/yu)
- [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve (Agrawal et al., 2024)](https://arxiv.org/abs/2403.02310)
- [Andes: Defining and Enhancing Quality-of-Experience in LLM-Based Text Streaming Services (Liu et al., 2024)](https://arxiv.org/abs/2404.16283)
- [Queue Management for SLO-Oriented Large Language Model Serving (QLM, Patke et al., 2024)](https://arxiv.org/abs/2407.00047)
- [SLOs-Serve: Optimized Serving of Multi-SLO LLMs (2025)](https://arxiv.org/abs/2504.08784)
- [vLLM V1: A Major Upgrade to vLLM's Core Architecture (vLLM blog, 2025)](https://vllm.ai/blog/2025-01-27-v1-alpha-release)
- [The Scheduling section of cesium's `docs/DESIGN.md`](https://github.com/justkyriecai/cesium/blob/main/docs/DESIGN.md)
