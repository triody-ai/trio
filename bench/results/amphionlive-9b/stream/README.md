# AmphionLive 1.0 9B on one A100

**36 of 36 calls** met the 200 ms decision deadline on Trio at 6 Erlangs.
The instrumented AmphionLive batched server passed **10/36** and
SGLang-Omni **0/36**. Clients received audio on 36, 34 and 36 calls
respectively. Median time from pickup to the first PCM packet was
**3.98 s, 4.70 s and 6.56 s**.

Trio and the upstream server returned all decisions on all 36 calls.
Their median per-call p99s were **128.2 ms vs 250.4 ms** (1.95×).
Trio and SGLang-Omni returned all decisions on 18 of the same calls. On those
18, the median per-call p99 was **119.7 ms vs 3917.4 ms**. This 32.7×
latency ratio is specific to an overloaded baseline. At 2 Erlangs both
engines passed every call and their median p99s were 45.3 and 99.6 ms.

These figures describe one repeated input. At the same arrival times with
**36 distinct measured recordings**, Trio passed **10/36 at 200 ms**
and **36/36 at 400 ms**. Upstream passed 4 and 29 respectively,
SGLang-Omni 0 at both deadlines. The p99 ratio vs upstream shrank to
**1.11×** (255.0 vs 283.6 ms) on this mix. On the 16 calls that both
Trio and SGLang-Omni completed, the p99 ratio was **14.31×** (244.3 vs
3494.0 ms). Recordings change when calls speak, the number
of speech patches and how much work can be batched. No capacity estimate
or claim about all types of dialogue follows from these small samples.

## Who got both decisions and audio?

At **8 Erlangs**, Trio returned every decision and at least one audio
packet on **46/46** calls. Upstream returned every decision on 46 calls
but clients received PCM on only **13** before hangup. SGLang-Omni returned PCM
on all 46, with complete decisions on only **10**. Requiring both audio
and a 200 ms pass gives **37/46 vs 0/46 vs 0/46**. At 400 ms the counts
are 46, 11 and 0. These additional checks describe what arrived before
the client hung up. They do not tell us why a call was silent.

## All runs

`trio-full`, `trio-6b`, `trio-mix` and `native` use 499 warmup patches.
The initial Trio grid and its repeat used 16. **Use 499 for live calls.**
See the [failed and successful four-voice replays](../long-calls.md#validation-status).
`native` is the instrumented upstream server. `sg` is SGLang-Omni.
The suffix gives offered Erlangs. `6b` uses a second arrival seed and
`mix` uses the first seed with a different input for every call.
`repeat` replays the same table after the initial grid.

Whole counts calls with all decisions and no errors. PCM counts calls with
any audio. The three deadline columns are pass counts. The next
column requires a 200 ms pass and at least one audio packet. Pickup and decision
p99 are medians in milliseconds, first PCM is a median in seconds.

| Run | Calls | Whole | PCM | ≤145 | ≤200 | ≤400 | ≤200 + PCM | Pickup | p99 | First PCM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| trio-full-6 | 36 | 36 | 36 | 21 | 36 | 36 | 36 | 95.9 | 128.2 | 3.98 |
| native-6 | 36 | 36 | 34 | 3 | 10 | 35 | 10 | 116.4 | 250.4 | 4.70 |
| sg-6 | 36 | 18 | 36 | 0 | 0 | 0 | 0 | 274.3 | 3917.4 | 6.56 |
| trio-6 | 36 | 36 | 36 | 21 | 36 | 36 | 36 | 99.1 | 123.5 | 3.99 |
| trio-6b | 31 | 31 | 31 | 18 | 31 | 31 | 31 | 105.2 | 139.8 | 3.98 |
| native-6b | 31 | 31 | 27 | 2 | 8 | 31 | 8 | 138.6 | 271.3 | 4.82 |
| sg-6b | 31 | 22 | 31 | 1 | 2 | 3 | 2 | 240.1 | 2594.3 | 6.76 |
| trio-mix-6 | 36 | 36 | 36 | 6 | 10 | 36 | 10 | 105.4 | 255.0 | 3.42 |
| native-mix-6 | 36 | 36 | 33 | 2 | 4 | 29 | 4 | 125.3 | 283.6 | 4.11 |
| sg-mix-6 | 36 | 16 | 35 | 0 | 0 | 0 | 0 | 243.3 | 3494.0 | 5.99 |
| trio-full-8 | 46 | 46 | 46 | 24 | 37 | 46 | 37 | 118.8 | 140.2 | 4.03 |
| native-8 | 46 | 46 | 13 | 0 | 1 | 31 | 0 | 103.0 | 310.0 | 7.11 |
| sg-8 | 46 | 10 | 46 | 0 | 0 | 0 | 0 | 340.9 | 3415.8 | 8.13 |
| trio-8 | 46 | 46 | 46 | 24 | 44 | 46 | 44 | 110.2 | 140.0 | 4.03 |
| trio-4 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 109.2 | 100.4 | 3.97 |
| native-4 | 19 | 19 | 19 | 11 | 17 | 19 | 17 | 131.7 | 126.5 | 4.05 |
| sg-4 | 19 | 19 | 19 | 3 | 8 | 12 | 8 | 180.8 | 212.5 | 4.66 |
| trio-repeat-4 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 70.7 | 100.7 | 3.98 |
| sg-repeat-4 | 19 | 19 | 19 | 6 | 10 | 16 | 10 | 153.2 | 172.1 | 4.79 |
| trio-2 | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 50.7 | 45.3 | 3.87 |
| sg-2 | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 88.0 | 99.6 | 4.04 |

## What the numbers measure

We timed both ends of one WebSocket on loopback. Each call streams 16 kHz
mono PCM16 every 80 ms. For each packet we measure from send completion to
the matching model decision on the client. Take the nearest-rank p99 within
each call, then the median across **complete, error-free** measured calls.
For a paired comparison use exactly the same complete call IDs on both
sides. A ratio of medians in overload depends on how deep the queues get
and how long the test lasts. It is not a throughput multiplier.

A pass requires pickup within 5 s, every decision in order, no error and
a per-call p99 within the stated **absolute** deadline. Incomplete calls
stay in the denominator. The caller gives the server up to 5 s to drain.
The [report](report.py) also checks the arrival table, microphone packet
count, receipt IDs, voice, worker exits and send lateness (p99 ≤ 5 ms,
p99.9 ≤ 20 ms). It shows the 80, 145, 200 and 400 ms cutoffs and how many
passes also received PCM. The 145 ms column preserves the earlier 45 ms
floor plus 100 ms. No floor is subtracted in this report.

First PCM is measured from pickup, including the user's speech and any
leading silence. It is conditional on receiving PCM, even on incomplete
calls. The client hangs up after decisions drain, so it can cut speech
short. A correct model may also stay silent. These runs do not score
conversation quality, word accuracy, playback gaps or complete answers.

## How to reproduce

[Raw client traces](runs) contain timing and sample counts only. From the
Trio checkout, in a Python environment with the benchmark dependencies:

```bash
export TRIO_ROOT="$PWD"
export PYTHONPATH="$TRIO_ROOT/python:${PYTHONPATH:-}"
export HERE="$TRIO_ROOT/bench/results/amphionlive-9b/stream"
python "$HERE/report.py"
```

One A100-SXM4-80GB, Intel Xeon Platinum 8470, driver 595.112.13.
Run one server at a time. The 36 admission slots are a ceiling. Offered
load is the Poisson arrival rate times mean call length in seconds.
Use a 20 s warmup and 50 s measurement window with 7–17 s calls, two
caller processes, no persona override, Serena, no idle pause, BF16, 10
ODE steps, a 64-patch DiT cache setting and up to 160 ms of leading trim. The client
does not request post-input silence. The DiT cache size is separate from the total reply length.
The engines can diverge numerically
and choose different replies.

* **Trio** server at `e86bc1d`. Use the [cookbook](../../../../docs/cookbook/amphionlive.md)
  with the [upstream source](https://github.com/AmphionTeam/AmphionLive/tree/6b43961e2940af7b560a617159b0d342f2df7f7b/model_serving),
  Dots `b65ca71`, NeMo Speech `097dfe9e2f`, Python 3.12, torch 2.10.0+cu128,
  Triton 3.6.0, transformers 5.14.1 and silero-vad 6.2.1. Start CUDA MPS
  before launching Trio or the upstream server. Use the same shell
  environment for the MPS daemon and both processes.
* **Upstream** uses [upstream.py](upstream.py) in the same environment.
  Swap `python -m trio_engine.amphionlive` for `python "$HERE/upstream.py"`
  and unset `TRIO_AMPHION_PACKED_DIT`. This is the instrumented AmphionLive
  batched server. It shares the wire, health checks, 160 ms pickup clock
  and microphone lookahead guard. The baseline gets a receipt for each
  upstream step advancing a microphone frame. It uses the upstream
  scheduler, Thinker, encoder and Talker. Its client wire is named
  `trio-amphionlive` in the traces. Identify it by `config=native*`.
* **SGLang-Omni** at [39d219376](https://github.com/sgl-project/sglang-omni/tree/39d219376)
  with sglang 1.0.0 and torch 2.14.1 in its own environment. Use the
  [same bundle and launch command](../a100/README.md#replay) with
  [this config](../a100/so-budget.yaml) and its own MPS setup.

Use these Hugging Face revisions for all three servers:

| Component | Revision |
|---|---|
| Thinker | [16d183e](https://huggingface.co/AmphionLive/AmphionLive-1.0-9B/tree/16d183e7e8d4d45f6e35b52343efc8d55fc02f2d) |
| Talker | `b7f7b77eeeef144090e1f2af59a219a538d3e6e2` |
| Nemotron 3.5 streaming ASR 0.6B | `ea30d66debe3740a08b573244286791d423d6b3e` |

Unzip the four categories in [mix.py](mix.py) from
[Full-Duplex-Bench v1.5](https://huggingface.co/datasets/zhaochenyang20/full-duplex-bench/tree/800e9b2d5493880fdd9e3396e9586344ed707ea8/v1.5)
under `FDB`. The single clip is `user_interruption/1/input.wav` rewritten
as a standard PCM WAV without extra chunks (SHA-256
`f9227b13c501a1e30363fe170e9ceb376fc747c48f127c127d7fe2a340a8f3a8`).
For the mix each call uses a distinct file, cycling categories in table
order. Inputs shorter than a call loop. Use the caller at `4657908` or
later. The single-file option is unchanged.

```bash
# In a fresh results directory, with the benchmark environment active
mkdir tables
cp "$HERE"/../a100/tables/{2,4,6,8}.json "$HERE/6b.json" tables/
python "$HERE/mix.py" "$FDB" mix > mix.txt
diff "$HERE/mix.txt" mix.txt
python - "$FDB" <<'PY'
import sys, wave
with wave.open(sys.argv[1] + "/user_interruption/1/input.wav") as src, wave.open("mic.wav", "wb") as dst:
    dst.setparams(src.getparams())
    dst.writeframes(src.readframes(src.getnframes()))
PY
```

Run the clients in the same directory, with the corresponding server
ready. We used Python 3.12.3, numpy 1.26.4, websockets 17.4, uvloop
0.24.0 and orjson 3.13.0. For an example of the extra MPS step before
starting each group of Trio and upstream servers:

```bash
export CUDA_MPS_PIPE_DIRECTORY=/tmp/amphion-pipe CUDA_MPS_LOG_DIRECTORY=/tmp/amphion-log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d
# After shutting down both servers, stop this daemon before starting SGLang-Omni.
# echo quit | nvidia-cuda-mps-control
# unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
```

```bash
# 1. SGLang-Omni
bash "$HERE/replay.sh" sg grid
bash "$HERE/replay.sh" sg repeat

# 2. Trio, historical short-run configuration only (--warmup-patches 16)
bash "$HERE/replay.sh" trio grid
bash "$HERE/replay.sh" trio repeat
python "$HERE/smoke.py"

# 3. Fresh Trio with full warmup (499, recommended)
bash "$HERE/replay.sh" trio seed2
bash "$HERE/replay.sh" trio mix
python "$TRIO_ROOT/examples/amphionlive.py" mic.wav --out reply.wav --instructions 'Keep each answer to one sentence.'
python "$HERE/../long_calls.py" mic.wav mic.wav mic.wav mic.wav --seconds 90 --redials 2
bash "$HERE/replay.sh" trio full

# 4. Instrumented upstream with full warmup
bash "$HERE/replay.sh" native grid 4 6
bash "$HERE/replay.sh" native mix
bash "$HERE/replay.sh" native grid 8
bash "$HERE/replay.sh" native seed2

# 5. Fresh SGLang-Omni
bash "$HERE/replay.sh" sg mix
bash "$HERE/replay.sh" sg seed2
```

Run `python "$HERE/report.py" runs` on the fresh results. We ran the servers
in this order on one card, without other inference services. We restarted
after the short warmup test and again between engines. [Selected counters](status.jsonl)
show batched VAD rows and the reply header graph active in both Trio runs.

## Functional checks

* [Voice and function checks](smoke.py) with [event counts](smoke.txt).
  A live Serena → Ryan switch returned audio, a transcript and 75/75
  decisions. A typed request triggered `get_weather`. The client returned a
  simulated result. The server reported both inputs read, a single function
  call, two responses, nonzero PCM and 200/200 decisions. The smoke test
  depends on model behavior. Run it with the microphone named `mic.wav`.
* [WAV client](../../../../examples/amphionlive.py). The same input produced
  183 decisions in both trials. With an 8 s tail the last answer was
  incomplete (15.40 s of PCM). With 24 s on the fully warmed server it
  completed (17.49 s of PCM). Extra silence earns zero receipts.
* [Four voices](long.jsonl). On the fully warmed server we got 90 s of
  simultaneous calls, 10 interruptions per voice, two 10 s redials and no
  server errors. The earlier short-warmup failure is documented above.
