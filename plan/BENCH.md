# Benchmark

2026-11-10 · Design draft. How much of it is built is in "Implementation" at the end.

## Summary

The ruler measures one thing: when each position arrives. Every other number is a
reading of that record.

Only what is measured can be optimized. How far the engine can be optimized, and how
fast it gets there, depends on measurements that are accurate, cheap, and independent
from layer to layer. So the benchmark is part of the engine, not a script beside it.
Like the scheduler, it has data structures, rules and tests.

## State before this design

The ideas already existed, in four places and four shapes:

- `bench/load.py`: TTFT, TPOT and throughput against any OpenAI-compatible server.
- `bench/pipelines.py`: first text, first audio and RTF, over real HTTP.
- `bench/h3/` and `bench/results/personaplex/`: on-time and late positions counted
  against a clock ("128 sessions, not one frame late").
- "Goodput at a latency target" in `plan/ROADMAP.md`: the number of streams a card
  keeps on target.

Each script started its own server, defined its own metrics and wrote its own results.
Numbers were single runs, and differences under 10% were noise. The scheduler had no
replay, so finding which layer the time went to meant reading a trace by hand.

## The record

For every stream it reads, the client writes down the time each position arrives.
Nothing else.

```json
{"session": 17, "stream": "code2wav.audio", "pos": 4800, "t": 1.2731}
```

When one arrival brings several positions (a chunk of audio), the record holds the
first position and adds `"n"`. The first position is the earliest one due in the chunk.

`t` is on the client's clock, in seconds from the session opening. The stream's clock
(`start`, `rate`, `lead`) is in the workload, not in the record, so the same record can
be read against different clocks.

A stream without a clock (text for a person to read) gets one from the workload: a pair
of TTFT and TPOT targets is a clock, with `start` the TTFT target and `rate` the inverse
of the TPOT target. This is what the industry calls goodput (DistServe,
`vllm bench serve --goodput`, MLPerf Server).

## Readings

The same record is read two ways.

**New readings**, in cesium's own terms:

| Reading | Definition |
|---|---|
| Lateness | `t − (start + pos / rate)`, one per position, reported as p50 / p95 / p99 |
| On-time session | A session with no position later than the tolerance |
| Capacity | The largest number of on-time sessions on one machine. **This is the only number published** |

**Old readings**, from the same record, with definitions copied word for word from
`vllm bench serve`:

| Reading | Definition |
|---|---|
| TTFT | `t` of the first position with content |
| ITL | Interval between adjacent positions |
| TPOT | `(last t − TTFT) / (positions − 1)` |
| E2EL | `t` of the last position |
| RTF | Generation time / audio duration |
| First audio | `t` of position 0 of the audio stream |

The old readings stay. They connect cesium to existing tools: someone who runs their
own tool against cesium should get matching numbers. The definitions are copied from
vLLM rather than written anew because these names already mean different things in
different tools (AIPerf's ITL is vLLM's TPOT; GuideLLM's TPOT includes the first
token). Another set of definitions would only add confusion.

The two full-duplex numbers are readings too. Response delay is the time from the user
stopping speaking to the next position of the model's audio. Stop delay is the time
from `truncate` being sent to the last position arriving.

## Layers

The client's clock decides the result; the engine's clock explains it. Each layer has
its own oracle (is the change correct?) and its own ruler (is it faster?), and both run
within that layer.

| Layer | Oracle | Ruler | Needs a GPU |
|---|---|---|---|
| kernel | Matches the torch reference | Milliseconds per call at given shapes | Yes, seconds |
| stepper | Token-exact against transformers (tiny random models) | Cost of one step | Correctness runs on CPU |
| scheduler | Unit tests; changing the schedule does not change outputs on tiny models | Lateness of a replayed trace | No |
| page | A page moved out and back is bit-identical | Lateness of a replay under memory pressure | No |
| end to end | Each pipeline's output checks | Capacity | Yes |

Three things connect the layers. At the time of writing none of them existed.

### Attribution

The engine records, per node, where the time before each position went: waiting for
input, waiting to be scheduled, or computing. There is one scheduler and one clock, so
the pieces should sum to the client's lateness minus the network. vLLM's per-stage
times and its end-to-end times use different clocks and do not add up. Here they must
add up, and a test checks it.

### Replay

Cost is additive per step (`cost.rs`). With a recorded trace (each step's cost, the
streams' arrivals and truncations), the scheduler can replay the run deterministically
on a CPU, in seconds per run.

### Composition error

Predict capacity from the layers' numbers (the step costs fed into a replay), then
compare it with the capacity measured on a GPU. When the difference is small, an
optimization in one layer really does add to optimizations in the others. Layers are
shown to be independent by this number, not by assertion.

## Three kinds of optimization

Every optimization lands in exactly one place. The test is whether it can be described
in terms of the four data structures.

| Kind | What changes | Interface | Examples |
|---|---|---|---|
| Cheaper steps | Cost of a step | Cost model | Kernels, CUDA graphs, operator fusion |
| Better decisions | Order, and what is kept or dropped | Replay | Scheduling policy, page eviction and tiering, multi-machine placement |
| Different shape | Nodes and streams | Pipeline | Speculative decoding, cascades, early exit |

If a change cannot be described this way, the data structures need to change. That is
design work, not optimization, and it does not go through the optimization loop. The
first thing these rules exist to stop is a branch in the scheduler that knows about a
model, added to improve a score.

Techniques that change the output (quantization, distillation, fewer denoising steps)
are none of the three kinds: they change the model. Their results go in a separate,
labeled row, never ranked alongside optimizations that keep the output the same.

## Workloads

A workload is a file. It lists the sessions; for each session, what its input streams
are given and when, where it is truncated, and the clocks of its output streams. It
uses the session's own terms and adds no new concepts.

A technique with no matching workload shows no benefit, so nobody works on it. The
workloads therefore also act as the roadmap:

| Direction to optimize | Workload it needs |
|---|---|
| First audio, RTF | The existing question-and-answer workload (exists) |
| Barge-in | Conversations with `truncate` |
| Page tiering | Many sessions, idle most of the time |
| Speculative decoding | A realistic text distribution (acceptance rates on random tokens are meaningless) |
| Multi-machine placement | Multi-machine arrival traces |

Adding a workload announces a direction. Arrivals are open-loop by default (sessions
arrive on a schedule and do not wait for earlier ones to finish). A closed loop with
fixed concurrency hides queueing.

## Rules that keep the ruler honest

- **The ruler is outside the engine.** Results come only from the times the client
  reads off the bytes on the wire. Numbers the engine reports about itself are used
  only to explain.
- **Scoring uses main's ruler.** A candidate engine is measured with `bench/` from
  main. A change cannot modify both the ruler and what it measures.
- **Default configuration only.** The benchmark does not override the defaults of
  `serve`, so what it measures is what users get.
- **Caches are defeated across sessions and kept within a session.** Pages are indexed
  by content, so a repeated prompt would make a rerun faster for no real reason. The
  first input of each session carries a unique marker. Reuse within a multi-turn
  session is a real benefit and is kept. An extra audit resends the same input; if it
  comes back faster than the tolerance allows, something is wrong.
- **Outputs must match.** Outputs sampled during a performance run must equal the same
  requests run alone. Streaming must be real, ordered increments; buffering everything
  and sending it at once does not count.
- **Budgets are reported, not enforced.** Startup time, peak pages and per-step cost
  are written out with the result. An optimization is a trade-off, and the trade-off
  must be visible.
- **Repeats are optional.** `--repeats N`, default 1; the result records n and each
  run's value. Differences under 10% between single runs are not conclusions. For an
  automated optimization loop, the task sets the number of repeats, and the noise floor
  is measured first by running the same version twice.

## How a contributor works

Example: lowering a model's time to first audio.

1. Run `cesium bench <pipeline>` to get the numbers and the attribution table.
2. The attribution table names the layer; go to that layer.
3. Iterate in that layer with its oracle and its ruler. The scheduler and page layers
   need no GPU.
4. Put the new step cost or the new policy into replay to get a predicted capacity;
   confirm it with one GPU run.
5. A PR touches one layer and includes results from before and after (with commit and
   hardware). Review checks three things: that layer's oracle, that layer's numbers,
   and whether other pipelines regressed.

These five steps for a person are also the task given to an automated optimization
loop: a task is a pipeline, a workload, the reading to move, and the path of the one
layer it may edit.

## What a user sees first

- One number on the first screen of the README, and the one command that reproduces it.
- One entry point: `cesium bench <pipeline>`, next to `cesium explain`, with no
  configuration.
- Output is one line first (model, hardware, capacity), then the attribution table,
  then the old readings.
- The result is one JSON file: the records, the readings, the workload's hash, the
  commit, the hardware and the engine's configuration. Results in this format can be
  compared side by side whoever ran them.
- Every reading is defined in one place (this file), and the code cites it.

## Changes needed first

- **Seed sampling per session.** At the time of writing, autoregressive sampling used
  one generator for the whole batch (`kernels/sample.py`, `qwen3_omni.py`), so which
  other sessions shared the batch changed the draws; `qwen_omni.py` also had an
  unseeded `randn`. H3 already seeded per session, and the rest should follow it.
  Without this, "changing the schedule does not change outputs" cannot be tested even
  on tiny models.
- **A feedback edge for speculative decoding.** The draft model must continue from the
  positions the target accepted. That is a cycle, and `pipeline.rs` rejects cycles;
  truncation can also only come from the client. DESIGN.md says a rejected speculation
  is a truncation; this finishes that idea.
- **A third place for pages.** Today a page is either kept or evicted and recomputed
  later. Tiering moves it to a slower arena; bringing it back costs a copy, and the
  scheduler chooses whichever of recomputing and copying back is cheaper.

The last two are designs of their own and outside this document. They are listed
because until they exist, the workloads that would exercise them are useless.

## Order

1. The record format and its two readings, `cesium bench`, and the four scripts merged
   into it.
2. Per-session seeding, and a test that the schedule does not change outputs on tiny
   models.
3. Attribution, and a test that the pieces sum to the lateness.
4. Scheduler replay.
5. Composition error.
6. Cache defeating and the repeated-input audit.
7. `--repeats`.
8. Workloads with truncation, and the two full-duplex readings.

Only after the first five steps is it worth writing the first task for an automated
optimization loop.

## Implementation

| Step | Where | Status |
|---|---|---|
| 1 Record, two readings, `cesium bench` | `cesium/bench/ruler.py`, `workload.py`, `client.py`, `local.py` | Done. `bench/load.py` and `bench/pipelines.py` were merged into the client, and the cloud comparison scripts use it (not rerun in the cloud since). `pipelines.py image` became the `image` workload (one image is one position). The two scenarios in `bench/h3/` still drive the engine in-process (they show the scheduler a deadline the client hands over; `/v1/videos` has since taken a `deadline` too), but their lateness is the ruler's definition, not their own |
| 2 Per-session seeding | `uniform` in `cesium/batch.py`: a draw is named by (session, position, draw number), with no state | Done; tested in `tests/bench/test_bench.py` |
| 3 Attribution | Recorded by `cesium/journal.py`, read by `cesium/bench/explain.py` | Done. Three columns: waiting for input (what the upstream nodes took), waiting to be scheduled, and computing; the last two sum to the total |
| 4 Replay | `cesium/bench/replay.py` | Done. Pipelines that pass pages between nodes (the thinker's vectors to the talker) replay too, and match position by position on a tiny qwen-omni |
| 5 Composition error | `ruler.composition_error`, reported by every `cesium bench` | Done |
| 6 Cache defeating, repeated-input audit | `Workload.sessions`, `local.audit` | Done |
| 7 `--repeats` | `cesium bench --repeats N` | Done |
| 8 Truncation and the two full-duplex readings | `workloads/barge-in.json`, `workloads/call.json`, `client.call`, `ruler.response_delay`, `ruler.stop_delay` | Done. A call goes over `/v1/realtime`; truncation is the microphone stopping while the line stays open, and the client reads the stop delay. Over HTTP, truncation is closing the connection: the client reads 0, and the journal reports how much longer the engine ran (`explain.stopping`). The model makes sound in every frame (silence is a frame too), so response delay is read at the first voiced frame after the microphone stops (the client classifies frames by amplitude, as the `voice` stream). Both readings have only been tested against a fake realtime server: the microphone is fed background noise, not speech, and a real model needs a recording instead |

The ruler lives in `python/cesium/bench/`, not in the repository's top-level `bench/`,
because `cesium bench` must run from an installed package. `ruler`, `workload` and
`client` do not import the engine, and a test checks that. The directory can be copied
whole to measure another engine (`python -m cesium.bench.client --url ...`).

## Out of scope

- No optimization-loop framework of our own; use an existing open-source one.
- No entry script per model.
- No listening-quality scoring inside the engine. Quality guardrails use existing
  measures (WER and the like), run as a separate stage after generation, so they do not
  compete with the measured engine for the GPU.
- Multiple runs and budget thresholds are not mandatory.

## Decided

- **Official numbers are run by maintainers.** What a contributor runs is evidence,
  not a result. Only results a maintainer runs from this repository go into
  `bench/results/`.
- **Tolerance is in the workload.** How late counts as late differs by stream: for
  audio it is the playback buffer, for text it is reading speed. Each stream's clock
  carries its tolerance, and readings are reported at three tolerances, like
  C50 / C100 / C200.
- **All workloads are public.** This is an open-source repository, and others must be
  able to reproduce every number. The cost is that public workloads can be gamed; the
  defenses are the per-session unique marker, the output-match audit and review, not
  secrecy.

## Open

- **Quality guardrails on real models.** On tiny models the check is equality. On real
  models floating point drifts with batch shape, so the check can only be statistical.
  It will have tiers; the numbers wait for real scenarios.

## References

- MLPerf Inference: the load generator is separate and cannot be modified; the Server
  scenario is the maximum arrival rate under a latency constraint; audit tests catch
  caching, shortcuts in performance mode, and faked token counts.
- `vllm bench serve` and vLLM's `/metrics`: client-side definitions and in-engine
  stage times; `--goodput`; random datasets.
- SGLang-Omni `benchmarks/`: streaming C50 / C100 / C200; audio fed in real time by
  wall clock; generation and scoring in two stages; `--fingerprint`.
- OpenRSI task packages: an allowlist of editable paths; tests not mounted in the
  working container; frozen baselines; a noise floor from running the same version
  twice.
- InferenceX: caches defeated across sessions and kept within one; every point traces
  to a public run.
- DistServe: the definition of goodput.
- Full-Duplex-Bench: response delay and stop delay.
