# Chapter 8 Against vLLM-Omni and SGLang-Omni

The first seven chapters started from one sentence, took cesium apart and put it back together. This chapter returns to the question of Chapter 1: which underlying problems the previous generation of inference engines is stuck on, how cesium solves them, and where today's numbers come from.

First the three systems go into one table, to separate what all of them have from what differs; then the underlying problems, one at a time; then the benchmarks, row by row, saying where each gap comes from; and last, what cesium still lacks.

What this chapter says of vLLM-Omni and SGLang-Omni holds for two snapshots of November 2026: vLLM-Omni `777dc7a` and SGLang-Omni `a385eac` (the MiniCPM-o baseline below ran SGLang-Omni `ae65c7c5`). Why they are designed as they are is taken from their own papers, technical reports and blog posts. Where it says "not found", that is the result of searching these snapshots, not a claim about their future.

## 1 Learning objectives

After this chapter you will be able to:

1. Name the structural differences between vLLM-Omni, SGLang-Omni and cesium in processes, scheduling, memory and data transfer.
2. Tell which capabilities all three have and which are cesium's own.
3. For each underlying problem, give the previous generation's symptom, the data structure cesium solves it with, and the number it shows in.
4. Read the four sets of benchmarks, Qwen3-Omni, PersonaPlex, MiniCPM-o and MiniMax-H3: where each gap comes from, which conditions of a comparison are the same and which are not.
5. Name where cesium is behind today or has nothing yet.

## 2 Three systems, one table

### 2.1 Structure

| | vLLM-Omni | SGLang-Omni | cesium |
|---|---|---|---|
| A model is | a stage: autoregressive, generation or diffusion | a stage | a stepper: autoregressive, window or denoise |
| Processes | an EngineCore subprocess per stage replica, an Orchestrator in front | by default a process per stage, a Coordinator in front | one process; a worker thread per device (or a worker process) |
| Scheduling | a subclass of the vLLM scheduler per stage, first come first served or by priority | a scheduler per stage (`OmniScheduler`, `SimpleScheduler`, `SessionScheduler` and others) | one scheduler, seeing every node of every session |
| Between models | connectors; on one machine shared memory by default, through host memory; RDMA and NIXL connectors move device memory directly | chosen by placement: a reference within a process, CUDA IPC within a machine, Mooncake across machines | streams; on one device a reference to a page, across devices the writer writes straight to the reader's device, one copy |
| Memory | a `gpu_memory_utilization` per stage, fixed at deployment | a `gpu_memory_fraction` per stage | one arena per device; every model's pages come from it |
| Time | full-duplex sessions have admission, backpressure and leases; RTF is a monitored metric, not a scheduling input | session graphs; `max_output_lead_ms` throttles output against wall-clock time; a cascade shares a media clock | streams' clocks; deadlines are inherited along the pipeline, and scheduling orders by them |

### 2.2 What all three have

On a feature list, the three overlap more than they differ:

- **Streaming between models.** vLLM-Omni's `async_chunk` is on by default and pushes the thinker's hidden state to the talker for every token; SGLang-Omni uses `stream_to` and `enable_partial_start` so that the talker starts on the first chunk it receives.
- **The graph is data.** Both configure pipelines as declarative directed graphs.
- **Bounded edges.** An edge of an SGLang-Omni session graph can have a capacity and an overflow policy (block, or drop the oldest), so a full-duplex node "hears the latest audio rather than a backlog".
- **Full duplex and barge-in.** Both serve full duplex on `/v1/realtime`; vLLM-Omni declares barge-in support for Qwen3-Omni and MiniCPM-o, and SGLang-Omni has control edges for interrupting.
- **Several sessions gathered into one beat.** SGLang-Omni's `append_batch` with `gather_window_ms`; vLLM-Omni's code2wav batches across requests.
- **A denoising step as the unit of scheduling.** vLLM-Omni's `StepScheduler` batches diffusion models continuously, one step at a time.
- **Refusal when full.** Both refuse new sessions by session count or replica capacity.
- **The basics of serving language models.** Continuous batching, chunked prefill, prefix caching, CUDA graphs captured per batch size, and preemption by freeing pages and recomputing: all three have them, and cesium's way is closest to vLLM V1's (Chapter 5).

So cesium's advantage is not on the list. These two projects support far more models and deployments than cesium (Section 6). The difference is behind the list: who decides, and by what.

### 2.3 What differs

Four things cesium has were not found in the two snapshots:

1. One scheduler deciding across all models.
2. Deadlines derived from streams' clocks and inherited along the pipeline, used to order work on the GPU.
3. A cost model fitted online, and the batching wait and admission derived from it.
4. Memory in one pool shared by all models and flowing between them as needed (both split memory by stage).

The next section says which of the previous generation's underlying problems each one answers, and adds at the end one more problem, solved not by a data structure but by layering.

## 3 The previous generation's underlying problems, and cesium's answers

### 3.1 Nobody schedules for "when it is heard"

**Symptom.** Each stage's scheduler sees only its own queue. The thinker's scheduler does not know which session on the talker's side is about to run out of audio, and code2wav's scheduler does not know which session on the thinker's side has not made its first sound yet. Stages are coupled only through "has the data arrived"; under load each layer adds a stretch of queueing, and the first sound is the sum of all of them.

vLLM-Omni's architecture document gives its reason for a runtime per stage: no single scheduler or execution strategy suits every component. That is half right. Autoregressive, window and denoising execution really are different, but how a model executes and what is scheduled next are two different things.

**Answer.** cesium separates them. How a model executes stays in the stepper's manifest, as one of three ways to advance; scheduling decisions look only at what has nothing to do with the model: nodes, streams, pages, deadlines (Chapter 2). So one scheduler can see every model, and the scheduler has not one line of model-specific code.

Deadlines come from clocks: the player gives the moment each of code2wav's positions is played; less the duration of a code2wav step, that is the deadline of the talker's matching position; less the duration of a talker step, it is the thinker's (Chapter 4, `deadline.rs`). Each round, for each stepper, the batch is packed in deadline order, and a thinker step and a code2wav step can be compared directly for urgency.

**Where it shows.**

- Qwen3-Omni: from 2 to 32 answers at once, cesium's first audio grows from 0.10 s to 0.36 s and vLLM-Omni's from 0.16 s to 1.49 s; at 32 answers the silence a listener hears is 0.03 s against 0.54 s (Section 4).
- MiniMax-H3: an urgent video behind a long one waits a step (1.8 s), not a video (61 s) (Section 5.3).
- mini-cesium: with the same compute and only the sort key changed, the first audio of 16 answers drops from 1.39 s to 0.28 s (Chapter 7).

### 3.2 Memory is carved up at start

**Symptom.** In vLLM-Omni's official two-GPU deployment the talker takes 0.6 of the second GPU and code2wav 0.1. Both numbers have to be estimated in advance; at run time, when the talker runs short of KV, it cannot borrow what code2wav is not using. Several stage processes on one GPU share it by time slices, and who goes first is the driver's decision, not a matter of who is more urgent. That is why SGLang-Omni, in co-located deployments, moves code2wav into the talker's process on a high-priority CUDA stream, so that it does not wait for its turn.

**Answer.** One arena per device (Chapter 5). Weights are pinned contiguous blocks; KV, recurrent state and the hidden states passed between models are pages, and each page class takes blocks from the pool as it needs them. There is no memory fraction per model. Steppers on the same device are on the same worker and run in the order the scheduler gives, so who uses the GPU first is decided by deadlines.

**Where it shows.** `cesium serve` has no memory option per model, only how much of each device the arena gets (`--gpu-memory-utilization`). On one H100, 128 PersonaPlex calls of 30 s keep all their KV in one arena with 8 GiB to spare; MiniMax-H3's 15 s video fits on the same cards as a whole transformer, with the encoder on the first one as well. MiniCPM-o's flow model once kept a quarter of a gigabyte per turn in tensors of its own; it is now a slot per turn in the arena, and what a call costs is counted whole (Section 5.2).

**Not complete yet.** The fraction of the card the arena takes is still a knob; the state of PersonaPlex's Mimi codec lives in kyutai's objects, not in pages; sharing pages across worker processes (CUDA IPC) is not done yet (Chapter 5).

### 3.3 How long to wait is a knob

**Symptom.** Batching means waiting: wait a little so that more sessions ride in the same batch and a step's fixed cost is paid once. How long to wait is a parameter in stage engines: SGLang-Omni's `gather_window_ms` (22.5 ms by default for MiniCPM-o), vLLM-Omni's generation scheduler's `_generation_max_wait_s` and `_generation_min_batch_size`, and a prefill admission gate in autoregressive stages, off by default. These are tuned under one load and are wrong under another. How long a batch can wait depends on how far each session is from its deadline, and a stage's scheduler cannot see deadlines.

**Answer.** Wait until the earliest deadline less the time this batch is predicted to take, with 8 ms to spare (Chapter 4, `tick.rs`). The prediction comes from the cost model fitted online (`cost.rs`). It is derived, not tuned.

**Where it shows.** On one H100, 64 PersonaPlex calls with their start times spread over a frame, so that frames arrive at any moment of the 80 ms: 1.9 batches a frame time instead of one a call; apart from the first few frames (the calls' prompts ran into frame 0), not one frame was late in 371 frame times. In mini-cesium, with 8 staggered calls, late frames go from 40 to 0 (Chapter 7).

### 3.4 "On time" is not a promise

**Symptom.** Both refuse new sessions when full, but "full" is counted in sessions or replica capacity: SGLang-Omni's PersonaPlex has a default `max_sessions` of 1; vLLM-Omni assigns sessions by a replica's `max_sessions_per_replica`. An integer cannot say "with one more, is everyone still on time": with short calls and a small model it is too cautious, with a large model and long calls it is too optimistic. SGLang-Omni's `UMMController` drops requests that an adapter judges cannot meet their deadline, which is a step in this direction; but each adapter judges for itself, it covers only interleaved understanding and generation requests, and it does not order work on the GPU.

**Answer.** The door (Chapter 6, `door.rs`). A session the world is still feeding is checked twice before it comes in: memory, whether the pages owed to every open session still fit with it added; and time, whether a round with it added still runs within one beat. If either fails, it is refused as `memory` or `late`, and the client gets a 503 that says why. How many positions were handed over and how many came late is counted in the scheduler, and anyone can read it at `/metrics`.

**Where it shows.** On one H200, 64 PersonaPlex calls ran for an hour: of 2,880,000 frames, the server counted none late. On one H200, MiniCPM-o asked for 160 calls: the door let 135 in, refused the rest for memory, and 3 units of 12,150 were late (Section 5.2).

**Not complete yet.** Where the cost model has no samples yet, it predicts nothing, and the door then checks only session count and memory (Chapter 6). The 128-call figures above were measured before the door had the time check.

### 3.5 Optimizations are coupled

**Symptom.** In a stage engine a change often goes through a stage, a connector and the coordinator at once, and verifying it once means running the whole chain. The room for optimization is cut up by the architecture's boundaries, and every change is expensive to verify.

**Answer.** Layers are orthogonal, and each has its own ruler (Part 0.1): kernels against torch references, models token-exact against transformers, the scheduler by unit tests. A change to one layer is checked in that layer only.

**Where it shows.** The Qwen3-Omni notes list seven changes, each within one layer, that took the tail of long prompts on vLLM-Omni's own benchmark from 3 to 5 s to the 1.23 s p99 at 16 streams of today (Section 4.2).

## 4 Reading the Qwen3-Omni table row by row

Two H100s, the same split: the thinker on the first card, the talker and code2wav on the second. vLLM-Omni 0.32.0 runs its official two-GPU deployment (CUDA graphs on, async chunks of 4 frames, then 25). Two clients, each run against both servers.

### 4.1 Short real prompts

cesium's client: two real prompts (a two-sentence answer, a short story), each sent N times at once, so 2N answers are in flight; greedy sampling, one voice. It measures three things: first audio; the real-time factor (RTF, generation time divided by audio length, lower is faster); and **silence**, the gaps heard by a listener who starts playing at the first chunk.

| Answers at once | First audio cesium / vLLM-Omni | RTF | Silence |
|---:|---|---|---|
| 2 | **0.10** / 0.16 s | 0.12 / **0.11** | **0.00** / 0.04 s |
| 8 | **0.13** / 1.00 s | **0.15** / 0.16 | **0.00** / 0.03 s |
| 16 | **0.14** / 1.19 s | **0.18** / 0.20 | **0.00** / 0.18 s |
| 32 | **0.36** / 1.49 s | **0.27** / 0.30 | **0.03** / 0.54 s |

Row by row:

**2 answers.** Nothing has to queue, and the gap between 0.10 s and 0.16 s is mostly in how the models are joined: cesium's talker prefills as the thinker's vectors arrive, and code2wav's first chunk is one frame; vLLM-Omni's official deployment has a first chunk of 4 frames.

**8 answers.** vLLM-Omni's first audio jumps from 0.16 s to 1.00 s, cesium's goes from 0.10 s to 0.13 s. Both RTFs are around 0.15 here: generation is more than six times faster than playback, and the GPU is far from full. The extra 0.87 s is not compute that cannot keep up but waiting: in some stage's queue, or for a chunk of codes to fill. In cesium, the first piece of audio of every answer has a deadline, and every stepper from the thinker to code2wav orders by it; as long as other answers' later steps are not urgent, the steps of a first sound go first.

**32 answers.** Silence is 0.03 s against 0.54 s. First audio looks only at the first position; silence looks at every position after it. A deadline holds for every position, so once playback starts every later piece is also ordered by when it is played, and at 32 answers a listener hears almost no gap.

**The RTF column is nearly the same on both sides.** cesium's lead in this table does not come from computing faster but from choosing what to compute first.

### 4.2 vLLM-Omni's own benchmark

The random workload of `vllm bench serve --omni`: 2500 tokens in, 900 tokens out, text and audio both requested.

| Streams | Mean first audio | Median | p99 | RTF | Audio per wall second |
|---:|---|---|---|---|---|
| 1 | **133** / 523 ms | **132** / 194 | **136** / 1478 | **0.116** / 0.119 | 7.9 / **8.5** s |
| 4 | **244** / 733 ms | **169** / 731 | **457** / 1254 | **0.146** / 0.148 | 22.0 / **23.8** s |
| 8 | **369** / 795 ms | **199** / 1097 | **737** / 1246 | 0.182 / **0.177** | 32.9 / **40.5** s |
| 16 | **523** / 813 ms | **328** / 894 | **1230** / 1241 | 0.249 / **0.229** | 53.8 / **60.3** s |

Read this table with three cautions:

- **1 stream is only 4 requests.** The p99 is nearly the slowest one. vLLM-Omni's median of 194 ms is not far from cesium's 132 ms; 1478 ms is one slow request, and this cell should not be read for much.
- **Answer lengths are random.** In this run, at 4 streams, cesium generated 1247 seconds of audio and vLLM-Omni 1505. At 4 streams and up, differences under 20% are noise, and "audio per wall second" follows how long the answers happened to be.
- **At 16 streams the p99 is level** (1230 against 1241 ms). Here the GPUs are the limit: the thinker's MoE reads nearly every expert each step at about half the H100's bandwidth, and a talker step takes 16 ms. Ordering cannot help any more; what is left is kernels.

The 16-stream p99 came down one layer at a time (Section 3.5). From the largest gain down, the changes are: the thinker built the talker's prompt one vector per token in Python and now does it with one gather, which took the long-prompt tail from 3 to 5 s down to 1.3 s; prompt batches replay from CUDA graphs too; decode attention splits a row's keys over 16 programs, which takes a long answer's frame from 11.6 ms to 9.3 ms; a thinker decode batch takes 4 tokens on the device before the host reads them; the code predictor's layer is 9 batches where it was 19; attention takes 64 keys a step; the MoE tile is chosen by size. Each one is within a single layer.

### 4.3 Where the gaps come from

| Gap | Comes from |
|---|---|
| First audio under light load | How the models are joined: the talker prefills as data arrives, code2wav's first chunk is one frame |
| First audio and silence as load grows | Scheduling the whole graph: deadlines inherited from the playback clock, ordered by deadline |
| The tail of long prompts | Optimizations one layer at a time, each checked on its own |
| Throughput at full load | The GPUs' limit; here vLLM-Omni leads slightly |

The last row needs saying plainly: with long answers at 8 streams and up, vLLM-Omni makes more audio per wall-clock second (23% more at 8 streams, 12% at 16, the latter within noise), and its RTF is a few percent lower. cesium is still behind here.

## 5 Full duplex and video

### 5.1 PersonaPlex

**The engine in process.** On one H100, 128 calls sharing one frame clock: microphone to speaker p50 46.2 ms, p99 50.2 ms, not one late frame in 48,000. At 128 calls a model step takes 33.9 ms, and each call added costs only 0.2 ms more (Chapter 6).

**Through the server.** The same calls over WebSockets to `cesium serve`: 64 calls with no frame late in both of two runs (p50 43 ms, p99 50 to 53 ms). At 96 and 128 calls some frame times run past 80 ms, though at 128 every frame of one run of the two stayed within 160 ms. "128 calls, no frame late" is the engine's number in process; through the server it is 64 today.

**Against vLLM-Omni on the same card.** vLLM-Omni 0.32.0 serves PersonaPlex full duplex on `/v1/realtime?duplex=1`. On the same H100, with its own deployment file (`personaplex.yaml`, set up for 24 calls as its notes say), its own client and the same workload, three runs a level, calls sharing one frame clock:

| | cesium | vLLM-Omni |
|---|---:|---:|
| Calls with every frame within 80 ms | 32 in every run, 64 in one of three | 8, in two runs of three |
| Calls with every frame within 160 ms | 128 | 16 |
| One call alone, lateness p50 | 25 ms | 29 ms |
| What one call added costs | 0.3 ms | 4 ms |

Calls 200 s long, callers picking up at moments of their own, show the same thing at a length where KV matters: cesium at 48 calls had 4 of 120,001 frames past 80 ms and none past 160 ms; vLLM-Omni at 16 calls had 95% of its frames past 80 ms. The vLLM-Omni runs with fewer calls landed on an H200, a faster card, and 8 calls there had 1.4% of frames late; counted as on-time audio a second, that is 48 for cesium against 7.9 for vLLM-Omni.

**The others, as they publish it.** These are not measured on the same machine:

- **SGLang-Omni** serves PersonaPlex full duplex with a Mimi encoder per session and a default `max_sessions` of 1; extra connections get a 503. Its documentation says that each 80 ms of input has to pass through Mimi encoding, the language model and Mimi decoding within 80 ms, and concurrent sessions share that budget.
- **NVIDIA's own full-duplex server** (VoiceChat-11B): cesium's benchmark cites 4 sessions on one H100 PCIe (arXiv 2609.21967).

The slope shows where the difference is: each call added makes cesium's model step only 0.2 ms longer, because every call's frame is one row of the same batch and the 7B weights are read once a step. Three things have to hold at once for that: the server lines every call's frames up on one beat (`Server.beat`); the scheduler packs each stepper's beat into one batch; and Mimi's encoding and decoding are batched across calls too, with a slot per call. There is nothing new in it: it is what continuous batching does for text, moved to frames.

Keep in mind as well: every call uses the same audio clip, nobody interrupts anybody, and every number is one run (three a level for the comparison with vLLM-Omni).

### 5.2 MiniCPM-o

MiniCPM-o 4.5 is a full-duplex model that hears, sees and speaks: it takes a second of microphone at a time (a unit), with a camera frame if that second had one, and answers each second by listening or by saying a second of speech. In cesium it is a pipeline of four nodes: the ear (which also sees), the backbone, the speech decoder, and the flow model with the vocoder that turn codes into a waveform. This is the one comparison against SGLang-Omni on the same card.

**The setup.** One H200, the whole model from microphone to waveform, the flow model in half precision at five Euler steps on both sides (SGLang-Omni's `half` configuration). Each call is 90 s: a question every 15 s, then silence to answer in; the calls open across the first 15 s. A unit is **late** when its answer is whole more than a second after its last audio was sent. The gate is SGLang-Omni's own: a level is held when at most 1% of units are late and no call failed or was refused.

| | SGLang-Omni | cesium |
|---|---:|---:|
| Calls held | 64 (4 of 5,760 units late) | **144** (1 of 12,960 late) |
| Lag of a unit, p50 / p99, at the level held | 88 / 830 ms | 145 / 613 ms |
| One level more | 72 calls: 8.9% of units late | 160 asked: 135 let in, the rest refused for memory, 3 of 12,150 late |
| First sound of an answer, median | 1.76 s | 1.34 s |

With the checkpoint's own ten flow steps, cesium holds 112 calls with no unit late. With a camera on, a frame a second, it kept 32 calls, the most that was asked; SGLang-Omni's baseline was run by voice only, so there is nothing to hold that number against.

Before any of this, cesium was held to the vendor's own loop on the real weights: in float32, microphone to codes is the vendor's token for token (282 text tokens, 50 speech codes), and with a camera too (119 text tokens, 163 codes).

What stops cesium at 144 is the door, and what it counts is real: past 144 a call is refused for memory, which is a call's cost counted whole (472 MB of KV at 3200 positions, 147 MB for the ear, and 106 MB for a turn of the flow). The card was 65 to 72% busy.

The rounds that got it there are a lesson of their own. In the first run, a fifth of the units were late at 8 calls with the card a tenth busy: not a slow engine but a wrong clock. A node that reads an element and says a piece of it had its steps dated by the next element, so the scheduler, for which sooner than the clock is worth nothing, held every step of a spoken unit back. The fix was in the data structure, in `deadline.rs`: what a node says of an element is due when that element is. Late units dropped to none from 8 to 80 calls. Later fixes were the same kind: a batch of whatever is ready instead of waiting for everyone's talk to end, the door adding up a round per worker rather than over all steppers, and the flow's per-turn state moved into the arena.

Keep in mind: every level is one run, and the number the door lets in moves between runs (119 to 144 of 120 to 152 asked); these are calls on the engine, and only one call was made through the server over its socket.

### 5.3 MiniMax-H3

For video there is one comparison against someone else; the rest compares cesium with itself run in another order.

- **Raw speed.** On four H200s, one 5 s video at 50 steps, from prompt to mp4: cesium 73.9 s, against 75.10 s, SGLang's official figure on the same cards. An engine built to schedule the whole graph does not have to give up single-request speed: a denoising step is a step, the transformer runs on a group of four cards, and the scheduler treats it as one stepper.
- **Ordering.** A long video arrives first, and 15 s later an urgent one that wants its mp4 within 90 s. Ordered by deadline one step at a time, the urgent video starts its first step 1.8 s after it arrives and is out 77.8 s after it arrives; run one request to its end before the next, and it waits 61.1 s to start and is out after 137.2 s. The control is the same cesium in request order. vLLM-Omni's `StepScheduler` also batches continuously by denoising step, so the difference is not the step granularity but what the steps are ordered by.
- **Playing while it is made.** For a 15 s video, the first part of the mp4 can play 8.2 s before the whole file is done; vLLM-Omni gives only the whole file.

This set also shows one of cesium's own gaps: each stepper orders its own work, and different steppers on the same cards are not yet ordered together. In the mixed-length experiment, once the short videos' transformer steps were done, the transformer took the long video's next step (4.2 s), and the first short video's last two clips waited behind it for the decoder on the same cards. They were still on time, but a scheduler that ordered a card's work across steppers would have had that video whole 9 s sooner. It is the criticism Chapter 1 made of the stage architecture, in a smaller shape.

## 6 What is still missing

**Breadth.** vLLM-Omni and SGLang-Omni support many more models (Nemotron VoiceChat, π0, π0.5, GR00T, LingBot World, CausVid and others), and have replicas, multi-machine deployment, RDMA connectors, and leases and recovery for sessions. cesium serves 8 pipelines today.

**Not done yet.** Tensor parallelism, multiple machines, speculative decoding, quantization (beyond MiniMax-H3's FP8 and NVFP4 options), and video input to the Qwen omni models; cesium does not serve any VLA model yet either (Chapter 1).

**Throughput.** With long answers at 8 streams and up, vLLM-Omni makes more audio per second (Section 4.3).

**Barge-in.** The engine has truncation, but the omni servers do not use it yet; nodes that write several streams, read pages, or denoise cannot be truncated (Chapter 6).

**Memory.** The arena's fraction is a knob; Mimi's state is not in pages; pages across processes are not done yet.

**Scheduling.** Ordering across steppers on the same cards is not done yet (Section 5.3); where the cost model has no samples, the door checks only session count and memory. PersonaPlex holds 128 calls on time in process but 64 through the server (Section 5.1).

**Engineering.** The Qwen3-Omni notes list moving the HTTP server and tokenizer into a process of their own, since they share an interpreter lock with the engine's workers (for PersonaPlex calls, the journal later found the interpreter was not what limited them); code2wav placed on the thinker's card once stalled 10 of 16 long answers for half an hour, the cause is not understood yet, so for now it stays with the talker.

None of these gaps requires going back to a stage structure. A stepper can already run on a group of cards (H3 runs that way on four), and tensor parallelism can take the same road; ordering across steppers is the scheduler looking at one more dimension; pages across processes are each device's arena exported once (the process model section of `docs/DESIGN.md`). The data structures stay; what is missing is implementation.

## 7 One table to close

| Underlying problem | Previous generation | cesium | Where it shows |
|---|---|---|---|
| Nobody schedules for "when it is heard" | A scheduler per stage, coupled by whether data has arrived | One scheduler; deadlines inherited from clocks, ordered by them | First audio at 32 answers 0.36 against 1.49 s, silence 0.03 against 0.54 s; the urgent video waits a step |
| Memory carved up at start | A memory fraction per stage; processes on one card take turns | One arena per device; pages flow as needed | No memory option per model; 128 calls with 8 GiB to spare |
| How long to wait is a knob | `gather_window_ms`, `_generation_max_wait_s` | Wait until the latest start, derived from deadlines and cost | 64 staggered calls, 1.9 batches a frame time |
| On time is not a promise | Refusal by session count or replica capacity | The door: memory and time checked; lateness counted in the scheduler | An hour, 2.88 million frames, none late; MiniCPM-o: 144 calls on time, beyond that refused for memory |
| Optimizations are coupled | A change crosses stage, connector and coordinator | Orthogonal layers, each with its own ruler | Seven changes, each in one layer, took the long-prompt tail to a 1.23 s p99 at 16 streams |

## 8 Summary and quiz

### 8.1 Summary

vLLM-Omni and SGLang-Omni extend an engine designed for one autoregressive model to several models: a stage per model, each scheduling itself and holding its own share of memory, a coordinator routing requests and connectors passing data. They already have streaming between models, graphs as data, full duplex, barge-in, refusal when full, and batching by denoising step. What they lack is a place: no component sees the whole session and decides from it what the GPU computes next. cesium starts from "the real world is streams with clocks" and fills that place with four data structures: one scheduler sees every model, deadlines are inherited from clocks, the batching wait and admission are derived from a cost model, and memory flows between models. The effect is largest under load: Qwen3-Omni's first audio and silence, the urgent video's wait, the number of calls a card keeps (MiniCPM-o: 144 on one H200 against SGLang-Omni's 64). Raw generation speed is about even, at full load vLLM-Omni still leads slightly in throughput, and cesium supports far fewer models and deployments.

### 8.2 Quiz

1. vLLM-Omni and SGLang-Omni can both start the talker before the thinker has finished. Then why say that "nobody sees the whole session" in them?
2. At 2 answers, cesium's and vLLM-Omni's first audio are 0.10 s and 0.16 s; at 8 answers 0.13 s and 1.00 s, while both RTFs are around 0.15. What are the extra 0.87 s? Why does ordering by deadline remove them?
3. On vLLM-Omni's own benchmark, at 16 streams both p99 first audio figures are nearly the same. Why can scheduling the whole graph not help here? To bring it down further, which layer should change?
4. SGLang-Omni's `UMMController` also refuses requests by deadline. How does it differ from cesium's door?
5. Each PersonaPlex call added makes cesium's model step only 0.2 ms longer. Which three things have to hold at once for that?
6. In MiniCPM-o's first run, a fifth of the units were late at 8 calls with the card a tenth busy. What was wrong, and why was the fix in a data structure rather than a parameter?
7. In MiniMax-H3's mixed-length experiment, cesium has an "each orders its own" problem of its own. What is it? What does it share with the stage architecture's problem, and how does it differ?

## References

- [cesium `bench/results/qwen3-omni/`](https://github.com/justkyriecai/cesium/tree/main/bench/results/qwen3-omni)
- [cesium `bench/results/personaplex/`](https://github.com/justkyriecai/cesium/tree/main/bench/results/personaplex)
- [cesium `bench/results/ruler/`](https://github.com/justkyriecai/cesium/tree/main/bench/results/ruler)
- [cesium `bench/results/minicpm-o/`](https://github.com/justkyriecai/cesium/tree/main/bench/results/minicpm-o)
- [cesium `bench/results/h3/`](https://github.com/justkyriecai/cesium/tree/main/bench/results/h3)
- [cesium `docs/DESIGN.md`](https://github.com/justkyriecai/cesium/blob/main/docs/DESIGN.md)
- [vLLM-Omni](https://github.com/vllm-project/vllm-omni)
- [vLLM-Omni: Fully Disaggregated Serving for Any-to-Any Multimodal Models (Yin et al., 2026)](https://arxiv.org/abs/2602.02204)
- [vLLM-Omni Technical Report: A Unified Serving Runtime for Omni-Modality Generation (2026)](https://arxiv.org/abs/2610.09307)
- [vLLM-Omni's realtime duplex API](https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/realtime_duplex_api/)
- [SGLang-Omni](https://github.com/sgl-project/sglang-omni)
- [Unified Runtime for Full-Duplex Interactive Intelligence with SGLang Omni (SGLang blog, 2026)](https://www.sglang.io/blog/omni-interactive-runtime)
- [SGLang Omni: Serving Multi-Stage Omni Models with Heterogeneous Stage Scheduling (SGLang blog, 2026)](https://www.sglang.io/blog/spg-topology)
- [SGLang's MiniMax-H3 cookbook](https://docs.sglang.io/cookbook/diffusion/MiniMax/MiniMax-H3)
- [vLLM V1: A Major Upgrade to vLLM's Core Architecture (vLLM blog, 2025)](https://vllm.ai/blog/2025-01-27-v1-alpha-release)
