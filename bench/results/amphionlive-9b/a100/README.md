# AmphionLive 1.0 9B on a single A100-SXM4-80GB

At **4 Erlangs and a 145 ms decision deadline**, packed Trio passed
19/19 measured calls and SGLang-Omni passed 1/19. At 6 Erlangs
neither reached the 99% target. **The 10× capacity target was not
reached.** The results are sensitive to a single missed call and to
the budget. The 36-slot SGO result differs from the earlier 8-slot
pilot, which reached about 2 Erlangs at +400 ms.

| Extra budget | SGO | Trio fast | Trio packed |
|---:|---:|---:|---:|
| 75 ms | <1 | <1 | <1 |
| 100 ms | <1 | 2.127 | 4.024 |
| 150 ms | <1 | 4.036 | 4.034 |
| 200 ms | <1 | 4.040 | 4.040 |
| 300 ms | 1.060 | 4.042 | 4.042 |
| 400 ms | 1.060 | 4.045 | 4.042 |
| 500 ms | 2.054 | 4.055 | 4.055 |
| 750 ms | 2.127 | 4.072 | 4.072 |
| 1000 ms | 2.380 | 6.040 | 4.072 |

Values are interpolated C(B) in offered Erlangs. The extra digits make
the ratios reproducible. They do not indicate statistical precision.
At +400 ms the estimated ratio is 3.82× and at +500 ms it is 1.97×.
Both figures use the best Trio configuration at the stated budget.

This follow-up uses the same [model, upstream revision, voice and input](../README.md)
as the first experiment. Both servers have 36 admission slots and run one
at a time on the same GPU. Each uses unquantized weights, 10 ODE steps,
64 cached DiT patches and 80 ms microphone packets. No microphone features,
model decisions or speech outputs are reused across calls. Both engines can
cache the fixed prompt. The random workload repeats one clip with different
arrival times and lengths. The SGO config trims up to 160 ms of quiet
at the start of a response. The AmphionLive release used by Trio keeps
it. Audio times below count receipt of PCM, including silence. The bridge
cuts unfinished speech once the microphone decisions drain.

## Scope of the measured commits

The A100 runs predate the QA admission fix. Upstream installs
`BatchedLongSessions` even when ASR is off. A guard on the existence
of that manager bypassed Silero batching and its pre-encoder wait in
**all** recorded Trio runs. The 6 ms flag therefore did not impose a
6 ms wait. Batched mel processing uses a separate hook. The layer
timings below benchmark Silero directly and cannot be credited with
the recorded GoodCall improvement.

Current QA admission checks for an active transcriber instead. With
idle pause and ASR disabled, check that `vad_batches` and `vad_rows`
in `/status` increase under overlapping calls. The regression test
uses the upstream engine queue, long-session manager and real Silero
with a stub acoustic encoder. The later [process-mode runs](../stream/README.md) verify both
counters and report absolute deadlines. Use the pinned commits below to
reproduce these historical capacity curves.

## What changed

* Trio collects a cohort before voice activity detection, packs independent
  Silero recurrent states by residual length and runs NeMo mel extraction
  once per eligible group. The 6 ms collection window closes early for
  complete groups or work already due.
* In the second version, pickup waits for a shared 160 ms encoder boundary.
  This can add up to two frame periods to ringing. Clients still send a
  packet every 80 ms. GoodCall checks the 5 s pickup limit separately.
* The Thinker uses an in-place Triton gated delta recurrence. Query and key
  normalization use fp32 intermediates, so BF16 outputs may differ from
  upstream. One graph handles the known reply header and selects its first
  word. Startup checks that word against sequential decoding on a cached
  prompt. The header consumes no microphone frames and earns no receipts.
* The low-priority Talker stream takes one pending frame per session per
  round. The host no longer waits up to 200 ms each round for the Thinker.
  Dots batches the recurrent vocoder front and copies equal-sized audio
  patches back to the host together.
* In the packed version, each DiT layer uses a Triton kernel to attend
  to prior patches and update the cache. The graph is sized by the number
  of live patches instead of the index of the last occupied slot. Both
  guidance branches run for all 10 steps. A test compares the attention
  against dense fp32 on randomly reordered rows and checks every cache
  write, including the final slot.

## Replay

Follow the setup in the parent directory. From AmphionLive's model_serving
directory, with Trio installed, start the optimized server.

```bash
OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONPATH="$PWD:${PYTHONPATH:-}" \
python -m trio_engine.amphionlive --checkpoint weights/amphionlive-9b --port 8765 \
  --max-sessions 36 --max-slots 2048 --no-idle-pause --talker-procs 1 \
  --talker-mode thread --batched-dots --batched-dit --dit-rows 32 --dit-patches 64 \
  --talker-cache-prefix --ode-steps 10 --coalesce-ms 6 --cpu-threads 1 \
  --warmup-patches 16 --voice-ref voices/serena_en_ref_16k.wav
```

This is the `fast` configuration at b0e1506. The measured process included
disabled timing hooks. To run `packed` at f75abce, use the same command
with `TRIO_AMPHION_PACKED_DIT=1`. Restart the server between configurations.

Use SGLang-Omni at 39d219376. The default Talker memory fraction of 0.25
could not start with 36 slots on this A100. [The config](so-budget.yaml)
gives 0.40 to the Talker and 0.50 to the Thinker, retaining 0.10 for
perception. Set BENCH to this directory and BUNDLE to the exported model.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
sgl-omni serve --config "$BENCH/so-budget.yaml" --model-path "$BUNDLE" \
  --enable-realtime --host 127.0.0.1 --port 8080 --max_sessions 36 --dit_patch_capacity 64
```

Run the matching command for each server in a separate shell in the same
fresh working directory. MIC is the Full-Duplex-Bench v1.5 user_interruption/1
PCM16 clip. The WAV used here had SHA-256
`f9227b13c501a1e30363fe170e9ceb376fc747c48f127c127d7fe2a340a8f3a8`.

```bash
bash "$BENCH/run.sh" sglang ws://127.0.0.1:8080/v1/realtime "$MIC" sg36
# Stop SGLang-Omni and start Trio on the same card.
bash "$BENCH/run.sh" trio ws://127.0.0.1:8765/v1/realtime "$MIC" fast
# Restart with packed DiT enabled.
bash "$BENCH/run.sh" trio ws://127.0.0.1:8765/v1/realtime "$MIC" packed
python -m trio_engine.bench.goodcall runs/sg36-* runs/fast-* runs/packed-* --json results.json
python "$BENCH/audit.py" runs/sg36-* runs/fast-* runs/packed-*
```

The last two commands also read the checked-in compressed logs from this
directory. Each uses two caller processes and the same seed-1 arrival
tables with 20 s warmup, a 50 s measured window and durations clipped
to 7–17 s. The three serial runs have 12 ten-second calls each. The caller
rejects runs with send lateness above 5 ms at p99 or 20 ms at p99.9.

## Layer checks

On the same host, `vadbench.py` compares 100 ticks of independent and
batched Silero streams, excluding the first 10 timings. At 32 streams
the medians were 17.714 and 6.005 ms. It checks each probability against
the independent path. This is CPU time.

Run `delta_bench.py` in the model_serving environment before starting
either server. It compares upstream's compiled recurrence with the Triton
kernel on random BF16 inputs and fp32 state. Each time is the median of
seven samples of 100 CUDA graph replays, per layer and per step. Relative
L2 differences are for the first update starting from identical state.

| Rows | Upstream μs | Trio μs | Output relative L2 | State relative L2 |
|---:|---:|---:|---:|---:|
| 1 | 14.31 | 9.36 | 0.001826 | 0.000118 |
| 4 | 22.87 | 11.58 | 0.002030 | 0.000108 |
| 8 | 33.07 | 15.91 | 0.002044 | 0.000108 |
| 16 | 65.29 | 44.60 | 0.002022 | 0.000106 |
| 32 | 135.36 | 89.26 | 0.002001 | 0.000104 |

These checks do not measure multi-turn output quality or end-to-end capacity.

## Incomplete ablation and excluded run

The [first two exploratory loads](ablation) used ec79521, with batched
mel extraction and the upstream Talker, 80 ms pickup alignment and otherwise
the same server settings. At load 4 all 19 measured calls received audio
and passed +400 ms. At 8, all 46 got their unit receipts but **none got
audio**. The median call p99 reached 1,253 ms. A decision-only score can
hide a stalled Talker. These two loads do not define a full curve and are
kept outside the comparison.

The [first SGO load-2 attempt](late/sg36-2) had caller send lateness
of 33.07 ms at p99.9. GoodCall excludes it. The same table was replayed
after load 8 and passed pacing. The comparison retains every measured
call from each included run, including missing receipts and timeouts.

## How to read the comparison

GoodCall here measures microphone decisions. It requires admission within
5 s, no reported error, all expected units answered and a per-call p99
at most the shared floor plus the specified budget. The floor is 45.0 ms,
the minimum serial median of per-call p99 across configurations. Serial
medians were 51.2 ms for SGO, 57.4 ms for fast and 45.0 ms for packed.
SGO's first serial call received 123/125 decisions. Its record remains
in the data. The standard floor calculation uses whole calls only.

The capacity estimate linearly interpolates the first crossing of 99%
on the offered-load grid. Read `below_1` as an unbracketed result. No
ratio can be inferred from that entry. The official reader rounds to
one decimal. `audit.py` also reports the crossing to five decimals.

The small sample makes thresholds unstable. At 2 Erlangs the slowest
SGO call was 451.4 ms against the +400 ms limit of 445 ms. Five of six
passed. At +500 ms all six passed. A single call therefore moves the
crossing by almost one Erlang. Each grid point has fewer than 100
measured calls and even one miss fails the 99% target. These runs are
exploratory and cannot establish a population SLA.

Peak counts in the following table are concurrent calls in the arrival
plan across the entire run, including warmup. Counts of good calls use
the measurement window only.

| Erlangs | Peak | Measured | SGO +100 | fast +100 | packed +100 | SGO +400 | fast +400 | packed +400 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 5 | 1 | 5 | 5 | 5 | 5 | 5 |
| 2 | 7 | 6 | 5 | 6 | 6 | 5 | 6 | 6 |
| 4 | 10 | 19 | 1 | 16 | 19 | 11 | 19 | 19 |
| 6 | 15 | 36 | 0 | 4 | 6 | 0 | 20 | 19 |
| 8 | 16 | 46 | 0 | 0 | 1 | 0 | 18 | 17 |

Every measured random call on all three configurations received some
PCM. That does not establish that playback was continuous or speech
was intelligible. The client records timing and sample counts, with
no waveforms. Median per-call decision p99 uses available receipts,
including partial calls. The success rate penalizes incomplete calls.

| Erlangs | System | Whole | Call p99 ms | Pickup ms | First PCM after pickup ms | PCM duration ms |
|---:|---|---:|---:|---:|---:|---:|
| 4 | SGO | 19/19 | 393.4 | 220.2 | 4862.2 | 2918.0 |
| 4 | fast | 19/19 | 138.5 | 105.3 | 3961.9 | 5280.0 |
| 4 | packed | 19/19 | 127.9 | 96.7 | 3962.8 | 5280.0 |
| 6 | SGO | 17/36 | 5314.8 | 298.2 | 6851.9 | 2606.3 |
| 6 | fast | 36/36 | 201.4 | 108.7 | 4151.3 | 4320.0 |
| 6 | packed | 36/36 | 214.1 | 138.9 | 4039.6 | 5280.0 |
| 8 | SGO | 5/46 | 6647.8 | 325.9 | 8839.4 | 2560.0 |
| 8 | fast | 33/46 | 846.6 | 108.3 | 4742.9 | 3360.0 |
| 8 | packed | 34/46 | 712.6 | 116.7 | 4442.2 | 4480.0 |

All times in the table are medians. First PCM includes time spent
listening to the question. It is not speech-onset latency. At load 8,
timeouts during the five-second drain account for missing receipts on
Trio. Do not interpret the high-load p99 comparison as a speedup of
complete conversations.

## Synchronized Talker experiment

This separate stress test uses the packed model at cc8b6ba with
`TRIO_AMPHION_PATCH_CLOCK=1` and `--talker-run-ahead-ms 0`. Keep the
16-patch warmup. An attempted cold start with zero warmup did not
initialize Dots' recurrent vocoder weights and never served a call.
The experimental scheduler can defer a patch by one 80 ms tick, to
group patches on the 160 ms clock. Interruptions still take precedence.

These runs use the same caller and 45.0 ms common floor. They do not
cover the low-load end of the grid or have their own serial run, so
they are excluded from the primary C(B) comparison. SGO's +400 ms
estimate is 1.06 Erlangs, so 11 Erlangs tests the 10× target directly
on Trio. There is no matching SGO run at 11.

```bash
# Run in the same results directory as the previous commands.
bash "$BENCH/run.sh" trio ws://127.0.0.1:8765/v1/realtime "$MIC" clock 6 8 11 4
python "$BENCH/audit.py" runs/*
```

The replay script writes to runs/clock-*. The checked-in files are
under clock/ to keep the incomplete sweep out of the full curves.
To audit the checked-in data, run `python audit.py runs/* clock/*`
and read the per-load rows for clock.

| Erlangs | Measured | Whole | PCM received | +100 | +400 | Median p99 ms | First PCM ms | PCM duration ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 19 | 19 | 19 | 18 | 19 | 117.5 | 4025.6 | 4320.0 |
| 6 | 36 | 36 | 36 | 16 | 18 | 181.7 | 4138.3 | 4160.0 |
| 8 | 46 | 46 | 46 | 2 | 20 | 606.1 | 4415.1 | 4160.0 |
| 11 | 56 | 21 | 56 | 0 | 0 | 6190.3 | 8186.4 | 2720.0 |

At load 8 synchronization improved completeness from 34/46 to 46/46
but just 20/46 were good at +400 ms. At 6 it reduced median p99 while
adding 99 ms to the median first PCM time and reducing the +400 ms
count from 19 to 18. It remains opt-in. At load 11 all calls received
some audio, but the 99% target was missed by a wide margin.
