# Haru-4B on one H200

The `paged` Trio build passed **414/414** calls at 184 Erlangs and **432/460** at 208.
The stronger vLLM-Omni configuration at a one-frame deadline passed **9/9** at 4 Erlangs
and **15/16** at 6. Interpolating to 99% good calls gives **187.94 vs 4.32 Erlangs**
or about **43.5×**. The **100× target was missed**. This is a short, single-seed estimate
from local measurements of both engines. At the shared 32-Erlang schedule Trio passed
**86/86** and both vLLM-Omni configurations passed **0/86**.

The follow-up `split` build passed **256/256** simultaneous calls. Both 640-slot builds
failed the direct **432 Erlang** challenge at **0/1012**. The 43.5× value is for the
original four-configuration comparison. We have no new capacity estimate for `split`.

## Independent characters and voices

With `--session-prompts` on a single H200, **256/256** calls passed with a different card
and a different speaker reference for every call. Groups of 16 started every 266.67 ms.
All 256 were connected for 12.02 seconds. The worst per-call p99 was 52.4 ms against
133.33 ms. See the [schedule, records and replay instructions](session-prompts/).
This separate test is excluded from the fixed-character comparison and capacity estimates below.

## Follow-up on the 100× target

432 Erlangs is 100 times the stronger interpolated reference capacity. Each test used
one H200 and the same microphone schedule. The follow-up used a second H200 host in the
same data center with the same driver, 700 W power limit and CPU quota. `wide` uses
the original paged code with 640 slots. `split` releases each graph's outputs as soon as
they are ready, caps each scheduling pass at a single replay, applies Trio's garbage
collection policy, fuses the four-tap Qwen convolution and residual normalization steps,
and changes time tile sizes on the 32- and 64-channel codec blocks. The graph buckets
also differ. This test measures the combined change and cannot assign a gain to any
single optimization.

| 432 Erlangs, 640 slots | wide | split |
| --- | ---: | ---: |
| Good / scheduled | 0/1012 | 0/1012 |
| Admitted / refused | 778 / 234 | 810 / 202 |
| Median per-call p99 among admitted calls | 4,180.8 ms | 4,144.8 ms |
| Received audio frames/s during arrival window | 2,094.7 | 2,254.6 |
| Longest gap between arrivals across all streams | 359.3 ms | 48.1 ms |

The follow-up reduced aggregate gaps but remained below the 3,240 frames/s required
to sustain 432 live calls. In separate synchronized cohorts, `split` passed 256/256
(median per-call p99 69.6 ms, worst 107.3 ms) and 0/432 (median 581.3 ms, worst
629.6 ms). Both cohorts admitted every call. Only the 432-Erlang point was run under
Poisson arrivals for this build. Releasing slots after concurrent hang-ups now triggers
one idle collection. That cleanup change was tested locally after these measurements.

## Host packing experiment after the GPU runs

A host-only replay checks the CPU work of assembling one microphone tensor from many
WebSocket frames. On an Apple M2, 972 full batches of 128 frames gave these elapsed
times for the packing operation alone, including time waiting on the interpreter.

| Packing method | Median (ms) | p95 (ms) | p99 (ms) |
| --- | ---: | ---: | ---: |
| NumPy stack | 8.140 | 9.381 | 9.780 |
| Join writable bytes and view them as float32 | 0.303 | 1.864 | 3.176 |

Both packers received the same inputs in each batch. Their tensors matched across
1,795 batches (141,838 frames). With stack first, median times for full batches were
8.435 and 0.228 ms. With the new packer first they were 7.747 and 0.671 ms respectively.
Socket traffic and thread scheduling affect the difference. This change has no H200
measurement. The times cannot be subtracted from the GPU results to predict capacity.

To reproduce, use the 24 kHz WAV prepared below. The probe uses the real WebSocket and
Trio scheduling paths, five caller processes and the 432-Erlang arrival table. It replaces
model work with an artificial delay to create queueing and discards the caller logs.
Only packing time is measured. The run used Python 3.12, NumPy 2.5.5, CPU torch 2.11,
websockets 17.4 and uvloop 0.23.

```sh
python bench/results/haru-4b/host_pack.py --clip jfk.wav
```

## Fixed per-call deadline of 133.33 ms

Counts are good calls over all measured arrivals. Each column is an independent server configuration.
An empty cell means the load was not run on that configuration.

| Offered Erlangs | vLLM-Omni sync | vLLM-Omni async | Trio initial | Trio paged |
| ---: | ---: | ---: | ---: | ---: |
| 2 | | 2/2 | | |
| 4 | 9/9 | 9/9 | | |
| 6 | 15/16 | | | |
| 8 | 23/26 | 12/26 | | |
| 16 | 0/51 | 0/51 | | |
| 32 | 0/86 | 0/86 | 86/86 | 86/86 |
| 96 | | | 197/197 | 197/197 |
| 160 | | | 174/362 | 362/362 |
| 184 | | | | 414/414 |
| 208 | | | 0/460 | 432/460 |
| Interpolated capacity | 4.320 | 4.074 | 97.232 | 187.943 |

## Sensitivity to the latency bound

Trio's standard GoodCall reader uses a common serial floor plus an extra latency budget.
The floor was 12.5 ms. The table uses the better tested configuration at each budget for
each system. Ratios use unrounded values. The extra digits document interpolation only.

| Added budget (ms) | vLLM-Omni (Erlangs) | Trio (Erlangs) | Ratio |
| ---: | ---: | ---: | ---: |
| 25 | <2 | 96.711 | unknown |
| 50 | 2.030 | 185.492 | 91.4× |
| 75 | 2.036 | 187.943 | 92.3× |
| 100 | 4.050 | 187.943 | 46.4× |
| 150 | 6.520 | 187.943 | 28.8× |
| 200 | 8.085 | 187.943 | 23.2× |
| 300–1000 | 8.194 | 188.600 | 23.0× |

The two largest numeric ratios depend on a 2-Erlang baseline with just **two** measured calls.
At +25 ms neither reference configuration passed its lowest measured load. There is no positive
denominator to estimate a ratio there. No measured curve establishes a 100× advantage.

## Where the deadline slips

The caller recorded a **274.5 ms** gap between consecutive audio arrivals across all
sockets at 208 Erlangs, from 44.6371 to 44.9116 seconds into the schedule. At 184 Erlangs
the longest gap was **30.0 ms**. A shared interruption can affect many calls. These
timestamps alone cannot identify which server operation or host event caused the gap.

At 432 Erlangs the callers sent **2,764.3** frames/s but received **2,094.7** frames/s
during the 24-second arrival window. The offered load would require 3,240 frames/s
at steady state. Even the traffic that got through admission outpaced the responses.
Frame rates count all sessions from seconds 12 to 36. Gaps include continuing traffic
until second 50. These diagnostics are separate from the GoodCall score.

## Simultaneous starts

| Calls | vLLM-Omni sync | vLLM-Omni async | Trio initial | Trio paged |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 16/16 | 16/16 | 16/16 | 16/16 |
| 64 | 0/64 | 0/64 | 64/64 | 64/64 |
| 128 | 0/128 | 0/128 | 128/128 | 128/128 |
| 192 | | | | 192/192 |
| 256 | | 0/256 | 0/256 | 235/256 |

At 128 simultaneous starts, the median of Trio's per-call p99s fell from 83.5 ms to 51.8 ms.
At 256 all 256 paged calls kept real time, but 21 missed the p99 bound. Cohorts ran in
ascending order with a short pause, so an overloaded server may still be draining the previous
cohort. These counts do not establish random-load capacity.

## Why the load shapes differ

Steady synchronized calls give the engines natural batches. With Poisson arrivals, microphones
are out of phase and new sessions keep arriving while existing calls generate audio. A system
can handle a burst of 16 aligned calls while missing the same deadline at much lower random load.
At 8 Erlangs the synchronous reference kept all 26 measured calls in real time, but three had
a per-call p99 over one frame. At 6 Erlangs it missed one deadline out of 16 measured calls.
That single call determines the 4–6 Erlang bracket. With only one short schedule per point,
the interpolation is sensitive to individual calls. It does not estimate a production SLA.

At 96 Erlangs the initial and optimized configurations both scored 197/197. The median
per-call p99 fell from 49.6 to 31.3 ms and the worst fell from 69.0 to 36.1 ms.
The optimized path reads just the live KV prefix from each slot using Trio's paged attention,
keeps the delta recurrence in place and uses more CUDA graph batch sizes. It also changes
WebSocket serialization and the batch wait. The runs measure these changes together.
All Trio builds in the original comparison use the same fixed prefix policy. No build shares microphone features,
token decisions or generated audio across calls. The reference accepts a character per session
and runs with token prefix caching disabled as in its Haru deployment.

## Measurement

One H200 (143771 MiB), driver 595.112.13, Python 3.12, torch 2.14.0+cu130, Triton 3.8.0,
transformers 5.22.0, websockets 17.4, uvloop 0.24.0, orjson 3.13.0, pybase64 1.5.4.
Both engines in the main comparison ran separately on one host. Both primary deployments used BF16, 256 slots, 1024 positions,
temperature 0.7, top-k 25, guidance 1.5, no reference, DRY off, and the same English character.
Trio caches that character's deterministic prefix. Both draw fresh noise and tokens.
The load generator and both servers ran on loopback. Startup, model download and graph
capture are outside the measurements. Each call's first silent append and response count
in the five-second ringing gate. After that, 3200 microphone samples every 133.33 ms.
The input is real speech, replayed identically across sessions. These are short timing
tests and cannot establish long-call stability, intelligibility or dialogue quality.

All 43 runs passed the caller timing checks. No measured records were missing out of 7,502.
The maximum caller p99 and p99.9 lateness across runs were 1.5 and 2.0 ms respectively,
under the reader's limits of 5 and 20 ms.

A good call must be admitted, ring within the limit, have no reported error, keep pace
(RTF <= 1.01, absolute drift <= 200 ms, no player starvation, final frame deficit
within the reader's allowance) and meet the per-call p99 bound. All scheduled measured
calls count, including refusals. The fixed bound here is one frame (133.33 ms).
The standard reader additionally reports the serial floor plus each added budget.
Exclude runs whose caller fails its own timing bounds. The reader linearly interpolates
99% attainment across Poisson loads. A load in Erlangs is offered mean concurrency.
Synchronized cohorts are a separate stress test and never enter this curve.

Each positive load uses seed 71, 12 s of warmup arrivals, 24 s of measured arrivals,
and continuing arrivals for 14 s. Calls are lognormal with median 10 s and log-space
sigma 0.25, clamped to 7–14 s. Load 0 is three separate 10 s calls. Negative loads dial
that many simultaneous 10 s calls. Shared loads use the exact same schedule. We concentrated
the other points around the first failure on each engine. The `wide` and `split` tests give
Trio 640 slots. The reader scores each as a separate configuration.

## Reproduction

Install Trio and the speech dependency as in [the cookbook](../../../docs/cookbook/haru.md).
Use a separate environment for the reference. The WAV conversion requires soundfile and scipy.
Download the weights to the same relative path on both runs. The reference uses vLLM 0.34.0
with the vLLM-Omni 0.34.0 entry point and the newer source tree first on PYTHONPATH.
The servers logged `OmniARAsyncScheduler` and `OmniARScheduler` respectively for `main` and `sync`.

```sh
hf download higurashi-ai/Haru-4B --revision 8d6e83bcd3701a76fc27a764965665da1df7da78 \
  --local-dir higurashi-ai/Haru-4B
curl -fLsS https://raw.githubusercontent.com/openai/whisper/main/tests/jfk.flac -o jfk.flac
python - <<'PY'
import soundfile as sf
from scipy.signal import resample_poly
x, rate = sf.read("jfk.flac")
sf.write("jfk.wav", resample_poly(x.mean(1), 24000, rate), 24000, subtype="PCM_16")
PY
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
git clone https://github.com/vllm-project/vllm-omni omni
git -C omni checkout f2fd25ed47e3fff321b753a221d4f2cf4ba28965
uv pip install vllm==0.34.0 transformers==5.22.0 'websockets>=15' uvloop orjson soundfile scipy sphn aiohttp
uv pip install --no-deps vllm-omni==0.34.0
uv pip install -r omni/requirements/common.txt
sed -E 's/async_scheduling: false/async_scheduling: true/;s/(max_sessions|max_num_seqs): 2$/\1: 256/;s/max_model_len: 32768/max_model_len: 1024/;s/kv_cache_memory_bytes: [0-9]+.*/kv_cache_memory_bytes: 68719476736/' \
  omni/vllm_omni/deploy/haru.yaml >bench.yaml
PYTHONPATH="$PWD/omni:$PYTHONPATH" vllm serve higurashi-ai/Haru-4B --omni \
  --deploy-config bench.yaml --host 127.0.0.1 --port 8000
```

Input SHA-256 for the resampled WAV is `21b613691a60bf4154d50c48ab55519f1ae031bbe5776e66776cbfc33b2e6f6b`.

The reference uses the merge of [vLLM-Omni #11685](https://github.com/vllm-project/vllm-omni/pull/11685),
with the batched Haru GPU runtime. The original 4B deployment sets synchronous scheduling.
We tested that setting and the asynchronous variant. Both had increased admission and cache
limits. To reproduce the synchronous version, remove the first substitution in the sed command.
On this host, vLLM-Omni `d446ef106cfe832481ae7a7b6672260849543bda` with
vLLM 0.35.0 failed during server warmup with a lost conversation state, in both scheduling modes.
Neither startup failure is scored. The [published H200 recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/higurashi-ai/Haru-4B-H200.md)
measures lockstep turnaround, which cannot be converted to a GoodCall capacity.

Use the following commands for the Trio runs, one server at a time. For the initial configuration
(`main` in Trio run metadata), use commit `72c8704`. For `paged` and `wide`, use `95196d1`.
For `split`, use `b256c38` with the test fixture correction in `7de7378`.
The earlier driver recorded an unused default voice name in run.json. Neither wire sends it.

```sh
python -m trio_engine.haru --slots 256 --context 1024 --buckets 1 4 8 16 32 64 96 128 \
  --card 'You are Haru, a friendly English speaker.'

python -m trio_engine.haru --slots 256 --context 1024 --wait-ms 0.3 \
  --buckets 1 2 4 8 12 16 20 24 28 32 40 48 56 64 72 80 88 96 104 112 120 128 \
  --card 'You are Haru, a friendly English speaker.'
```

For `wide`, change only `--slots 256` to `--slots 640` on the second command.
For `split`, run the following command with the same working directory.

```sh
python -m trio_engine.haru --slots 640 --context 1024 --wait-ms 0.3 \
  --buckets 1 4 8 16 24 32 40 48 56 64 72 80 88 96 104 112 120 128 \
  --card 'You are Haru, a friendly English speaker.'
```

Before measuring each configuration we checked that a separate call returned 165 PCM frames.
From the directory containing `jfk.wav`, run the matching group in another shell after each
server is ready. This assumes `SWEEP` points to this directory's `sweep.py` and Trio's Python
module and caller dependencies are installed. Use a fresh output directory for each experiment.

```sh
python "$SWEEP" --root rerun --wire vllm-omni-haru --config main 0 -16 -64 -128 -256
sleep 25
python "$SWEEP" --root rerun --wire vllm-omni-haru --config main 8 4 2 16 32
python "$SWEEP" --root rerun --wire vllm-omni-haru --config sync 0 -16 -64 -128 4 8 16 32
sleep 12
python "$SWEEP" --root rerun --wire vllm-omni-haru --config sync 6
python "$SWEEP" --root rerun --wire trio-haru --config main 0 -16 -64 -128 -256 32 96 160 208
python "$SWEEP" --root rerun --wire trio-haru --config paged 0 -16 -64 -128 -192 -256 32 96 160 208 184
python "$SWEEP" --root rerun --wire trio-haru --config wide 432
python "$SWEEP" --root rerun --wire trio-haru --config split 432 -256 -432
```

To rescore the checked-in data from the repository root, run the command below. The archive
preserves run metadata, schedules, event-loop statistics and all worker call records. For each
run the worker logs were concatenated in filename order and gzipped. The reader returned the
same results on both representations.

```sh
python bench/results/haru-4b/sweep.py --root bench/results/haru-4b/runs
```
