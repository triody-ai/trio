# AmphionLive 1.0 9B on one A100-SXM4-80GB

For the current process-mode server, see the
[matched A100 comparison](stream/README.md). It includes the upstream
batched server, SGLang-Omni, a different recording per call, a second
arrival seed, a working tool round trip and a four-voice stress test.

See the [36-slot follow-up](a100/README.md) for the optimized server,
shared 45 ms floor, full load grid, audio coverage and reproducible
layer measurements. The results below document earlier commits.

For sustained dialogue, see the [four-voice long-call test](long-calls.md) and the current worker isolation defaults.

## What ran

These measurements used the original experimental QA server. Trio schedules single-step Thinker batches over
the sessions ready at each upstream tick. AmphionLive owns admission, prefill,
the pooled NeMo encoder, GPU buffers, CUDA graphs and Dots speech synthesis.
Only readiness crosses the Trio arena. A receipt follows the Thinker advancing
one microphone frame. A tool step earns no receipt. A receipt says nothing about
how soon the listener hears speech.

Install Trio from this branch and follow the upstream
[model_serving setup](https://github.com/AmphionTeam/AmphionLive/tree/6b43961e2940af7b560a617159b0d342f2df7f7b/model_serving)
at the linked revision. Use its checkpoint layout, NeMo streaming encoder,
Dots at b65ca71, the shared Talker and the unquantized
[9B weights](https://huggingface.co/AmphionLive/AmphionLive-1.0-9B/tree/16d183e7e8d4d45f6e35b52343efc8d55fc02f2d).
From model_serving with Trio installed in that environment, run

```bash
OMP_NUM_THREADS=2 PYTHONPATH="$PWD:${PYTHONPATH:-}" python -m trio_engine.amphionlive \
  --checkpoint weights/amphionlive-9b --port 8765 --max-sessions 8 --max-slots 4096 \
  --talker-procs 1 --talker-mode thread --batched-dots --batched-dit --dit-rows 8 \
  --talker-cache-prefix --ode-steps 10 --coalesce-ms 3 --warmup-patches 128 \
  --no-idle-pause --voice-ref voices/serena_en_ref_16k.wav
```

Use /v1/realtime for the benchmark subset (default prompt, Serena, 16 kHz
mono PCM16 input, 80 ms units, 48 kHz audio output). At end of input a short
packet is padded for inference. Any open response is cut when the last decision
arrives. These historical runs predate instructions, delegation and optional
post-input speech on the [current server](../../../docs/cookbook/amphionlive.md). The upstream binary endpoint is available at /.

## Replay

Use the [SGLang-Omni cookbook](https://github.com/sgl-project/sglang-omni/blob/main/docs/cookbook/amphionlive.md)
with SGLang-Omni at 39d219376, the same checkpoint files and the same Serena
WAV packaged as serena.wav. Serve the exported bundle with
examples/configs/amphionlive_9b.yaml, --enable-realtime and --max_sessions 8.
Run one server at a time. Use user_interruption/1/input.wav from
[Full-Duplex-Bench v1.5](https://huggingface.co/datasets/zhaochenyang20/full-duplex-bench/tree/800e9b2d5493880fdd9e3396e9586344ed707ea8/v1.5).
Use a fresh directory for the following commands, with BENCH pointing here.

```bash
bash "$BENCH/run.sh" trio ws://127.0.0.1:8765/v1/realtime "$MIC"
# Shut down Trio and start SGLang-Omni before continuing.
bash "$BENCH/run.sh" sglang ws://127.0.0.1:8080/v1/realtime "$MIC"
python -m trio_engine.bench.goodcall runs/* --json results.json
```

The first run used the binary endpoint at 04f6803 and a separate loopback
process on 8787 running legacy_proxy.py with amphion_wire.py from 571326f.
This incurred an extra WebSocket hop. It used upstream's default idle pause.
The integrated version at ae42949 disables idle pause and aligns pickup to an
80 ms clock, adding up to one frame of ringing to improve batching.

Each system receives the same 12 serial 10 s calls and one seed per load,
20 s warmup and 50 s measured. Call lengths are lognormal with median 10 s,
clipped to 7–17 s. All calls replay the same clip. This pilot is too small
to establish a 99% population success rate. Erlangs measure offered load.
A fixed number of simultaneous streams is a separate experiment.

## Full-Duplex-Bench v1.5

The [first sweep](sweep-initial.json) at fixed concurrency 2 used the SGLang-Omni
benchmark at 39d219376, profile amphionlive-v1 and four pairs per subset.
Seven clean sessions timed out waiting for decisions. The scorer charges
every unit of a failed session, so 1,187 of 5,176 units missed (22.93%).
The 33.4 / 54.8 / 80.4 ms p50 / p90 / p99 lag covers only 4,031 units
from successful sessions. SGLang-Omni's published run with a two-session
limit had 11.592% misses and no failed sessions. Both missed the 1% target.
The admission limits differ. Response start and end semantics also differ,
so the audio timings should not be compared directly.

To repeat the fixed sweep, run in the SGLang-Omni checkout with FDB set to
the extracted dataset root and REV set to the tested Trio revision.

```bash
python -m benchmarks.eval.benchmark_duplex_serving sweep --dataset v1.5 \
  --concurrency 2 --output /tmp/duplex -- --url ws://127.0.0.1:8765/v1/realtime \
  --profile amphionlive-v1 --dataset-root "$FDB" --max-per-subset 4 \
  --server-revision "$REV" --model AmphionLive/AmphionLive-1.0-9B \
  --model-revision 16d183e7e8d4d45f6e35b52343efc8d55fc02f2d \
  --dataset-revision 800e9b2d5493880fdd9e3396e9586344ed707ea8
```

## GoodCall pilot

Recompute directly from the checked-in, compressed client traces in this
directory with `python -m trio_engine.bench.goodcall runs/*`. The traces
contain timing and sample counts only. Both sides used an eight-session
limit and a single local client worker. Every run passed the client
lateness checks. Serial median per-call p99 was 51.7 ms on Trio and 53.3 ms
on SGLang-Omni, including the latter's first cold call. The common floor
is therefore 51.7 ms. The columns show good calls at each extra budget B.

| System | Erlangs | Median call p99 (ms) | +50 ms | +100 ms | +150 ms | +300 ms | +500 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trio initial | 1 | 124.7 | 2/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| SGLang-Omni | 1 | 89.8 | 4/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| Trio initial | 2 | 66.6 | 4/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| SGLang-Omni | 2 | 77.5 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| Trio initial | 4 | 286.1 | 1/19 | 2/19 | 6/19 | 14/19 | 19/19 |
| SGLang-Omni | 4 | 707.7 | 1/19 | 3/19 | 4/19 | 6/19 | 9/19 |

At +500 ms the reader reports C(B) of **at least 4 Erlangs** for Trio
and **2.0** for SGLang-Omni (interpolated between 2 and 4, rounded to
one decimal). At +100 ms both read 2.0. At +75 ms SGLang-Omni reached
2.0 and Trio fell below 1. Each budget uses the first crossing of 99%,
which makes these short runs particularly sensitive to individual calls.
At load 4 the table peaks at 10 overlapping calls including warmup.
Both systems completed all measured calls. The two Trio refusals occurred
before the measurement window. No call was removed from the measured set.

### Integrated rerun at ae42949

Use `python -m trio_engine.bench.goodcall --floor 51.7 repeat/* runs/sglang-*`
to compare the integrated version with the original SGLang-Omni run.
This reuses the common serial floor from the first experiment. No second
serial run was made. Start the integrated server as above with
--warmup-patches 16 in place of 128. The default prompt, weights, ODE steps,
session limits and arrival tables stayed fixed. All three runs passed the
client pacing checks. Pickup alignment adds up to 80 ms before audio starts.
GoodCall checks the 5 s pickup limit separately from decision latency.

| Erlangs | Median call p99 (ms) | +50 ms | +100 ms | +150 ms | +300 ms | +400 ms | +500 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100.0 | 3/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| 2 | 72.0 | 4/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| 4 | 233.8 | 1/19 | 4/19 | 8/19 | 17/19 | 19/19 | 19/19 |

At +400 ms the integrated run reached the highest tested load of 4 Erlangs.
SGLang-Omni passed 8/19 at that load, crossing 99% at approximately 2.0
Erlangs. At +100 ms both curves cross at approximately 2.0. At +75 ms
SGLang-Omni retains the advantage. The three measured load points and
small sample sizes limit the precision of the interpolated crossings.

Every measured random call on both systems returned actual audio, with
4,234 unit receipts across 30 calls per system. The test does not check
transcripts or how natural the replies sound. Transformers warned about
the Dots tokenizer regex on both Trio runs. The upstream tokenizer was
left unchanged.

The [integrated fixed-concurrency smoke check](sweep-integrated-smoke.json)
used --max-per-subset 1, with one clean/overlap pair from each subset.
All eight calls finished. Of 1,292 units, 92 missed the 80 ms deadline
(7.12%). The p99 was 95.7 ms. This still fails the 1% target. The smaller
sample cannot be compared directly to either full 32-session sweep.
