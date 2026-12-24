# MOSS-VL-Realtime on one GPU

A stream accepts a frame, a question, both together, or a request for the next token.
An image can arrive between two words. The stream keeps the last sample pending
and consumes it together with the next event. Text and image KV have separate
capacities. Only the marker and later tokens can see the new image.

[Open the live video demo](../../../examples/moss_live/README.md) to watch a clip, change the opening prompt, ask follow-up questions and inspect frame timing.

## Try it

Install Trio from this checkout with a CUDA-enabled torch, the corresponding
torchvision and `transformers==5.12.1`. The following snapshot includes Python
code. Review it before running. The loader enables custom code for local files.

```sh
hf download OpenMOSS-Team/MOSS-VL-Realtime-SGLANG \
    --revision 190e6c8991305e229054d9e61630330e418ed15e --local-dir model
python -m trio_engine.moss model --text 4096 --vision 24576
```

Send one JSON object per line. Replace the path with a local image.

```jsonl
{"system":"Watch the video and stay silent until asked.","question":"Say Red when the square turns red."}
{"frame":"blue.png","timestamp":0.0}
{"frame":"red.png","timestamp":0.1,"prompt":"What color is it now?"}
```

Each line returns one greedy token ID, its tokenizer piece and a silence flag.
Send `{}` for another token while the flag is false. A new event is also legal
during a reply. When silent, wait for input. Send another system/question pair
to reset. For Unicode text, decode accumulated IDs with the checkpoint tokenizer
and `skip_special_tokens=True`. The pieces themselves can be byte fragments.

Use one stream from one thread. Timestamps are nondecreasing seconds. The trained
template rounds to tenths, so frames above 10 Hz can share a timestamp. The order
is preserved. Budget one visual token per merged patch and one separator per
frame. On overflow the stream fails closed. Start a new session to clear history.
There is no history eviction, concurrent batching or web server in this runner.
The first call for a new image grid pays for graph capture. Use `--eager` for debugging.

## Results on A100 SXM

On the 6.5 s square test, **26 FPS on Trio and 10 FPS on SGLang-Omni** were the highest tested rates passing all three runs. Both detected all nine changes at each rate from 5 to 30 FPS. At 1 FPS none of the three red intervals landed on a sampled frame. Both passed the four upstream video tasks with **237/237 identical output token IDs**, including silence.

| Fixed work, mean | Trio | OpenMOSS SGLang-Omni |
|---|---:|---:|
| Extend one 640 × 360 frame, 40 samples | 39.77 ms | 78.56 ms |
| First token after a follow-up question, 5 samples | 41.66 ms | 41.22 ms |
| Decode interval, 315 samples | 16.37 ms | 16.22 ms |

The frame speedup was **1.98×**. Prompt and decode were slightly slower. The 100× single-frame speedup target was missed. For scale, a single read of just the [48 feed-forward layers](https://huggingface.co/OpenMOSS-Team/MOSS-VL-Realtime-SGLANG/blob/190e6c8991305e229054d9e61630330e418ed15e/config.json) requires 48 × 3 × 4096 × 12288 × 2 bytes in BF16. Even at the [2,039 GB/s peak bandwidth](https://www.nvidia.com/en-us/data-center/a100/) that takes about 7.1 ms assuming one dense read from HBM per step. A 100× result would allow 0.79 ms for the entire frame.

### Paced input

Median of the three per-run P95 delays, in milliseconds, from the scheduled frame time through silence. Late frames are summed over the three runs. A run needs all detections, no false positives, at most 5% late frames, and an on-time last frame.

| FPS | Frames | Trio late | SO late | Trio P95 | SO P95 |
|---:|---:|---:|---:|---:|---:|
| 1 | 18 | 0 | 0 | 27.86 | 81.43 |
| 5 | 96 | 0 | 0 | 63.13 | 129.94 |
| 10 | 195 | 0 | 9 | 29.31 | 93.36 |
| 11 | 216 | 0 | 16 | 29.33 | 99.06 |
| 12 | 234 | 0 | 70 | 29.49 | 109.80 |
| 16 | 312 | 0 | 312 | 27.72 | 1938.03 |
| 20 | 390 | 9 | 390 | 28.62 | 3523.12 |
| 24 | 468 | 17 | 468 | 29.83 | 5974.56 |
| 26 | 507 | 21 | 507 | 32.74 | 6913.44 |
| 28 | 546 | 33 | 546 | 37.60 | 7839.22 |
| 30 | 585 | 51 | 585 | 45.54 | 9275.12 |

At 24 FPS, SO accumulated a queue while Trio kept up. That produced a **200× ratio in P95 delay under overload**. The ratio depends on clip length and whether queued frames can be combined. Most frames are silent, so this percentile alone says little about how quickly a viewer gets a correct answer.

### From colour change to completed answer at 24 FPS

The separate 12 s probes use ten new event times and an all-blue negative control. The table covers the ten real events only, measured from colour change through silence after the correct answer, including sampling delay and queueing. Percentiles use linear interpolation over the ten samples (`statistics.quantiles`, inclusive).

| 24 FPS, one stream | Trio | SO |
|---|---:|---:|
| Correct detections | 10/10 | 10/10 |
| Median event latency | 72.04 ms | 5028.80 ms |
| P95 event latency | 97.08 ms | 10854.81 ms |
| Slowest correct answer | 99.04 ms | 11046.09 ms |
| False answers on 288 all-blue frames | 1 | 1 |

P95 was **112× lower under this overloaded input schedule**. The delay includes all unfinished work ahead of the event. These ten events are a small sample and the model made the same false positive on frame index 107 of the control on both backends.

Trio missed 24/288 frame deadlines on the first clip and 11/288 on the second. SO missed all 288 on each. The first clip failed Trio’s 95% timing criterion. Its first timestamp formatted as 10.0 s, at index 239, cost 162 ms as the new marker length entered the graph cache. The second clip reused it. The short sweep does not guarantee a sustained rate for longer sessions.

### What was timed

- One A100-SXM4-80GB, torch 2.11.0+cu130, BF16, greedy, single stream. Same GPU, separate processes. SO uses OpenMOSS’s bundled SGLang-Omni with SGLang 0.5.16, FlashInfer prefill and decode, CUDA graphs enabled, default four available request slots with one occupied, no async decode, pooling or frame eviction. Its default 131,072-token context exceeded the card’s KV pool. Both runners use a 28,672-token budget here, split into 4,096 text and 24,576 vision tokens on Trio.
- Fixed work uses the upstream [performance loop](https://github.com/OpenMOSS/MOSS-VL/blob/ca4768a17e3aa9bc2e2f60f46f31e00b8c377c24/third_party/sglang-omni/deployment/moss_vl_realtime/semantic_engine.py#L284-L341). One warm-up, then five runs of eleven identical 640 × 360 PNGs. Exclude the first three frames each time. Both sides evaluate the logits, force silence between frames, ask the same question and feed back token 1782 for 64 tokens. All runs match on eleven hashes, 2,431 vision tokens and 203 text tokens. Time includes file open, image processing, inference and returning to silence. TTFT ends at the first sampled token. Decode intervals exclude that first token.
- The four semantic cases run separately with unconstrained greedy output. The subtitle case includes simultaneous text and image input. Compare full raw token sequences including silence. These cases are a regression check, too few to estimate general accuracy.
- The paced sweep renders a moving square at 320 × 192 for 6.5 seconds. It turns red for 200 ms at 1.31, 3.47 and 5.79 seconds. Both backends open matching PNGs on a wall clock and receive the same source timestamps. After three warm-up frames for each rate, run three new sessions. Require a separate answer or silence for every frame. No dropping, catch-up coalescing or network. A frame is late if the response through silence finishes after its next scheduled frame, including any wait for the previous response. Each run must detect all three changes once with no false answers, finish at least 95% of frames on time and finish the last frame within budget. A rate passes only if all three runs pass.
- The additional 24 Hz probes use two new 12-second clips with shuffled 100, 150, 200, 300 and 500 ms pulses at jittered times, followed by an all-blue control. Event latency starts at the actual colour change, including time to the first sampled red frame, and ends at the silence after the correct answer. Misses are reported separately.
- Timing is backend-local. Both sides process the full history. SO can combine queued frames under its normal serving policy. This comparison requires independent decisions and serializes events at the client. The speed of text generation, per-frame computation, and delay under overload answer different questions. These short clips do not establish indefinite streaming, multi-user capacity, or video QA quality at high rates.

## Five start lights

[Race the recorded model trials in Chrome](../../../examples/moss_live/README.md#lights-out).
On one A100 SXM 80 GB we ran Trio, then OpenMOSS SGLang-Omni, in separate
processes with the same checkpoint. Five simulated red lights appear one per
second starting at time zero. After the fifth comes on, a variable hold ends
with all five going dark. A sixth trial keeps them lit for 7.5 seconds.
Each trial starts with fresh model history. Neither model gets a blackout
timestamp, a colour detector, a forced reply or an end prompt.

> Say "GO" once when there are no red circles visible. Otherwise stay silent.

Median milliseconds from lights out to GO, five paired trials per row.
Both engines gave exactly one GO in every start and stayed silent in all four
lights-on controls each. Frame counts exclude the control.

| FPS | Frame policy | Trio ms | SO ms | Trio frames | SO frames |
|---:|---|---:|---:|---:|---:|
| 10 | Every | 102.05 | 151.66 | 357/357 | 357/357 |
| 26 | Every | 56.69 | 7,252.22 | 926/926 | 926/926 |
| 10 | Latest | 101.92 | 151.70 | 357/357 | 357/357 |
| 26 | Latest | 56.51 | 119.64 | 926/926 | 477/926 |

At 26 FPS the ratio of median delays was **127.9×** with every frame required
and **2.12×** with stale frames skipped. Queueing accounted for a median
7,136.1 ms on SO in the first case. Processing the triggering image through
GO took 45.6 ms on Trio and 106.3 ms on SO. The large delay ratio depends
on sustained overload. On Trio, the wait for the triggering sample fell
from a median 56.0 ms at 10 FPS to 10.8 ms at 26 FPS.

The timer starts at the scheduled blackout and stops when the first GO token
is ready locally. The timer includes sampling, queueing, image loading and
inference. It excludes model warmup, browser rendering and network transport.
A GO generated from a still-red frame is a false start even if it arrives
after blackout. A run without a GO on the supplied frames is a miss. The
stream offers another 850 ms of video after blackout and drains pending
work. A late answer can therefore take longer than 850 ms.

Both clients wait for silence after each update. Every frame sends every
sample in order. Latest frame selects the most recent available sample
after each decision. The latter changes how much history reaches the model.
The former exposes queue buildup and differs from letting a server combine
updates. All frames use the same six 320 × 192 synthetic images, rendered
before timing. All runs use real video timestamps, with the model's normal
rounding. These trials test one visual condition, not reaction to broadcast
footage or general tracking ability.

Prompt sensitivity mattered. In the [Trio pilot](lights/pilot-trio.json.gz),
asking for GO when all five lights turned off triggered GO at the fifth
light in all 12 runs, including both controls. We tried six prompt variants
on a development sequence, then fixed the wording above and changed the
random seed from 70491 to 91628 for both engines. The five held-out blackout
times were 5.881, 6.720, 5.276, 6.644 and 6.741 seconds. The images stayed
the same. See [stimulus and timer](lights.py), [Trio traces](lights/trio.json.gz)
and [SGLang-Omni traces](lights/so.json.gz).

### OpenMOSS Transformers reference

We ran the [upstream Transformers implementation](https://github.com/OpenMOSS/MOSS-VL/blob/ca4768a17e3aa9bc2e2f60f46f31e00b8c377c24/third_party/sglang-omni/deployment/moss_vl_realtime/semantic_tf.py)
on a second A100 SXM 80 GB using the same BF16 checkpoint, torch version,
five blackout times, controls, prompts and input schedules. We used the
upstream Reference class with its default eager attention. Each sample is
timed when its token ID becomes available on the CPU. These are our
[measurements](lights/hf.json.gz). Upstream's published timings come from
a separate test.

| FPS | Frame policy | Transformers median ms | Frames processed |
|---:|---|---:|---:|
| 10 | Every | 190.39 | 357/357 |
| 26 | Every | 7,692.73 | 926/926 |
| 10 | Latest | 187.72 | 357/357 |
| 26 | Latest | 171.65 | 436/926 |

All 20 starts produced one GO and all four controls stayed silent. On
the separate 640 × 360 fixed workload, the reference averaged **92.77 ms**
per frame across 40 measured updates. The export checks image hashes,
encoder and decoder lengths, and the forced token against the original
Trio run. The 11-rate moving-square sweep above covers Trio and SO only.

## Does one second per frame help?

This checks the [shell game](../../../examples/moss_live/README.md) on a single
A40 in BF16. Chrome captured 219 JPEGs at 320 × 192 with a target of 26 FPS.
The clip ends before the reveal. The cup starts on the left and finishes on
the right. Replaying identical JPEGs offline isolates timestamps from playback
load. These runs measure answer behavior, not live throughput.

| Timestamp shown to the model | Trio | OpenMOSS Transformers | Frame decisions in agreement |
| --- | --- | --- | --- |
| Video time, rounded to tenths | left | left | 214 / 219 |
| Frame number in seconds, starting at 1 | left | left | 215 / 219 |

Both used the original opening question in the [trace](runs/clock.json.gz),
the same snapshot and greedy decoding. The reference uses OpenMOSS's
[`MossVLRealtimeStepper`](https://github.com/OpenMOSS/MOSS-VL/blob/ca4768a17e3aa9bc2e2f60f46f31e00b8c377c24/third_party/sglang-omni/sglang_omni/models/moss_vl_realtime/model_step.py)
with Transformers SDPA. Each backend recorded its next token before committing
silence during playback. At EOF, both selected silence, then produced identical
answer tokens when given a speaking turn. Disabling CUDA graphs on Trio left
all 438 frame decisions and both replies unchanged. The shared wrong answer
does not establish equivalence on other inputs.

The compressed JSON contains frame times and JPEG digest prefixes, not the
video. `response_frames` lists one-based indices where the unforced decision
was to speak. The other frames selected silence. `first` is the raw decision
on the end prompt. `ids` includes the speaking token. Shorter prefixes and
prompt variants are diagnostic probes, not independent trials.

## Reproduce

Use a fresh Python 3.12 environment with CUDA 13 and the OpenMOSS fork at
[ca4768a](https://github.com/OpenMOSS/MOSS-VL/tree/ca4768a17e3aa9bc2e2f60f46f31e00b8c377c24/third_party/sglang-omni).
The two commands below run serially. Both use the same checkpoint and case files.
From the Trio worktree, with the snapshot above in `model`, an activated virtual
environment and `uv`, Rust and maturin available:

```sh
git clone --filter=blob:none --no-checkout https://github.com/OpenMOSS/MOSS-VL.git /tmp/moss-source
git -C /tmp/moss-source sparse-checkout set third_party/sglang-omni
git -C /tmp/moss-source checkout ca4768a17e3aa9bc2e2f60f46f31e00b8c377c24
SO=/tmp/moss-source/third_party/sglang-omni
(
  cd "$SO"
  uv pip sync --require-hashes --build-constraint deployment/repro/build-constraints.txt \
    --index-url https://pypi.org/simple deployment/repro/requirements.lock
  uv pip install --no-build-isolation --no-deps -e .
)
uv tool run maturin build --release --locked -i "$(command -v python)"
unzip -jo target/wheels/trio_engine-*.whl 'trio_engine/_core*.so' -d python/trio_engine
export PYTHONPATH="$PWD/python:$SO"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export REALTIME_FRAME_WINDOW_ENABLED=0 REALTIME_FRAME_POOLING_ENABLED=0
export CUDA_HOME="$(cd "$SO" && python deployment/repro/cuda_toolkit.py)"
export CUDA_PATH="$CUDA_HOME" PATH="$CUDA_HOME/bin:$PATH"
B=bench/results/moss-vl
for backend in so trio; do
  python -u "$B/compare.py" "$backend" "$PWD/model" "$SO" "target/moss/$backend" \
    --fps 1 5 10 11 12 16 20 24 26 28 30 --trials 3
done
for backend in so trio; do
  python -u "$B/compare.py" "$backend" "$PWD/model" "$SO" "target/moss/probe-$backend" --probe
done
for backend in trio so hf; do
  python -u "$B/compare.py" "$backend" "$PWD/model" "$SO" "target/moss/lights-$backend" \
    --lights --fps 10 26 --trials 5 --latest
done
python "$B/report.py" target/moss/so target/moss/trio --archive target/moss/runs
python "$B/report_lights.py" target/moss/lights-trio target/moss/lights-so target/moss/starts.json \
  --hf target/moss/lights-hf --sweep-dir target/moss/runs --archive target/moss/lights
python "$B/report.py" target/moss/probe-so target/moss/probe-trio --archive target/moss/probes
```

To check the included measurements without torch or a GPU:

```sh
cd bench/results/moss-vl
python report.py runs/so.json.gz runs/trio.json.gz
python report.py probes/so.json.gz probes/trio.json.gz
python report_lights.py lights/trio.json.gz lights/so.json.gz /tmp/starts.json --hf lights/hf.json.gz --sweep-dir runs
cmp /tmp/starts.json ../../../examples/moss_live/starts.json
```
