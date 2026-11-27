# Results

This page lists every number cesium claims in public: the README, the
docs, the cookbook and the release notes quote from it. Each row is one
claim, with the file it came from, the card it ran on, and its standing.
Each directory has its own README that says how its runs were made.

A number is from a single run unless the row gives a run count. Differences
under about 10% are noise. Every reading is defined in
[plan/BENCH.md](../../plan/BENCH.md).

| Standing | Meaning |
|---|---|
| **Holds** | Measured the way a user meets it: through `cesium serve` called by a separate client (for video, through `cesium generate`). It can be repeated with the command in the file's README. |
| **Engine-only** | Measured with the engine in process, not through the server. It shows what the scheduler can do, not what a server delivers. |
| **Narrowed** | A later run gives a smaller factor. Quote the later reading. |
| **History** | Superseded, or made with a client or code that has since been replaced. Kept because a release note or cookbook page cites it. |

## PersonaPlex-7B, full duplex

A call sends a microphone frame every 80 ms. A frame of the model's audio is
late when it arrives more than 80 ms (one frame time) after its microphone
frame was complete. Calls are 30 s unless the row says otherwise. Files in
[ruler/](ruler/) are named `personaplex-call-*` (callers in step) and
`personaplex-call-spread-*` (callers at random moments); the row gives the
suffix.

| Claim | Where | Card | Standing |
|---|---|---|---|
| Callers in step: 64 calls, no frame late in 2 runs; p50 43 ms, p99 50 to 53 ms | [ruler/](ruler/) `-nogc-x2.json` | H100 | **Holds**, 2 runs |
| Callers in step: 128 calls, every frame within 160 ms in 3 runs; p99 70 to 78 ms; 99.2% of frames within 80 ms in the first run | [ruler/](ruler/) `-together-128x3.json` | H100 | **Holds**, 3 runs |
| Callers at random moments within 2 s, 20 ms per message: 64 calls, 7 and 15 frames late of 24 000; 128 calls, every frame within 160 ms and 35 to 37% later than 80 ms | [ruler/](ruler/) `-spread-*-quiet-20ms.json` | H100 | **Holds**, 2 runs |
| Calls of 200 s at random moments: 48 calls, 4 frames late of 120 001, none later than 160 ms | [ruler/](ruler/) `-spread-*-long-48.json` | H100 | **Holds**, 1 run |
| vLLM-Omni 0.32.0 with calls of 200 s: 8 calls, 1.4% of frames late (on an H200, about 40% more memory bandwidth); 16 calls on an H100, 95% late. On-time audio per second: cesium 48 against 7.9 at 80 ms, 48 against 15.7 at 160 ms | [ruler/](ruler/) `-spread-vllm-omni-*-long*.json` | H100; vLLM-Omni's 4 and 8 calls on H200 | **Holds**, 1 run each |
| Callers in step, within 80 ms: cesium 32 calls in 3 runs of 3 (64 in 1 of 3), vLLM-Omni 8 in 2 runs of 3. Within 160 ms: 128 against 16 | [ruler/](ruler/) `personaplex-call-*-x3.json`, `personaplex-call-vllm-omni-*-24-x3.json` | H100 | **Holds**, 3 runs. cesium's late counts include the client's own pauses, fixed later (`-nogc-x2` above) |
| Callers at random moments on the server's beat, 20 ms per message: within 80 ms, cesium 32 calls whole and vLLM-Omni none of 8; within 160 ms, 96 against 16 | [ruler/](ruler/) `-spread-*-beat-x2.json`, `-spread-vllm-omni-*-random-x2.json` | H100 | **Holds**, 2 runs |
| One call costs the same on both engines (25 and 29 ms); each added call costs 0.3 ms on cesium and 4 ms on vLLM-Omni | [ruler/](ruler/) `personaplex-call-*-x3.json`, `personaplex-call-vllm-omni-*-24-x3.json` | H100 | **Holds** |
| An hour of 64 calls: the server handed over none of 2 880 000 frames late; callers' latency p50 68 ms, p99 94 ms, max 113 ms; 6 of 64 calls wholly within 80 ms, all within 160 ms. An hour of 48 calls: none of 2 160 000 late, 52 / 67 / 82 ms, 43 of 48 within 80 ms | [cookbook](../../docs/cookbook/personaplex.md), `scripts/accept.py --seconds 3600` | H200 | **Holds**, 1 run each; the run files are not committed |
| Engine in process: 128 calls, no frame late (0 of 48 000), p50 46 ms, p99 50 ms; reproduced at 48 / 53 ms | [personaplex/](personaplex/) `bench-aligned-7.json`, `rerun-in-process.json` | H100 | **Engine-only** |
| cesium against NVIDIA's own loop, greedy: the first 106 of 150 frames equal token for token | [personaplex/](personaplex/) `check.json`, `reference.json` | H100 | **Holds** (a correctness check) |
| 0.8.0's "16 times vLLM-Omni": against a community PR's 8 sessions, when vLLM-Omni ran PersonaPlex turn by turn | [personaplex/](personaplex/) | H100 | **History**: vLLM-Omni 0.32.0 runs it full duplex; the rows above are the comparison |

## Qwen3-Omni-30B-A3B, against vLLM-Omni 0.32.0 on two H100s

Both engines ran on the same two cards with the same split (the thinker on
one, the talker and code2wav on the other); vLLM-Omni in its official
two-GPU deploy.

| Claim | Where | Standing |
|---|---|---|
| Sessions on time on the ruler's clock (first word within 1 s, audio from 2 s and never dry): cesium 64 in 3 runs of 3; vLLM-Omni 16 in 3 of 3 and 32 in 1 of 3, warm | [ruler/](ruler/) `qwen3-omni-compare-HBM3x2-ruler.json`, `-ruler-again.json` | **Holds**: a factor of two to four |
| cesium's limit is between 64 and 96 sessions (96 sessions kept 96, 48 and 62 on time in three runs) | [ruler/](ruler/) `qwen3-omni-compare-HBM3x2-ruler-ceiling*.json` | **Holds** |
| First audio at 16 and 32 spoken answers at once (means): 0.14 s and 0.36 s, against 1.19 s and 1.49 s; silence a listener hears at 32, 0.03 s against 0.54 s | [qwen3-omni/](qwen3-omni/) `H100x2.json` | **Narrowed**: vLLM-Omni is slower in its first rounds after it starts, and this run did not wait that out; warm, its first audio at 32 sessions was 0.76 s (`-ruler-again.json`) |
| vLLM-Omni's own benchmark (2500 tokens in, 900 out): p99 first audio 136 ms against 1478 ms at one stream; median 328 ms against 894 ms at 16 | [qwen3-omni/](qwen3-omni/) `H100x2.json` | **Holds**. At 16 streams the p99 is level, and vLLM-Omni has the lower RTF and makes more audio per second |
| Eight rounds of changes, each in one layer, took the p99 first audio at 16 streams from 4.4 s to 1.23 s | [qwen3-omni/](qwen3-omni/) `H100x2.json` (the 1.23 s) | **Holds** for 1.23 s; the 4.4 s is in `raw/`, which is not committed |

## MiniCPM-o 4.5, full duplex, one H200

A unit is a second of a call; it is late when its answer is whole more than
a second after its audio was sent. A level "holds" by SGLang-Omni's own gate:
at most 1% of units late, and no call failed or refused. Runs on NUS Hopper,
90 s calls. cesium's runs are calls on the engine in process
(`scripts/minicpm_o_calls.py`); SGLang-Omni's are through its server with
its own client.

| Claim | Where | Standing |
|---|---|---|
| The whole model, the flow at five Euler steps in float16 (SGLang-Omni's `half`): cesium holds 144 calls, 1 unit late of 12 960; SGLang-Omni holds 64, 4 late of 5 760, and at 72 has 8.9% late | [minicpm-o/](minicpm-o/) `summary.json` (cesium run 17) | **Engine-only** for cesium |
| Asked for 160 calls, cesium lets in 135 and refuses the rest for memory; 3 units late of 12 150 | [minicpm-o/](minicpm-o/) `summary.json` (run 17) | **Engine-only** |
| At the checkpoint's own ten flow steps: 112 calls, none late of 10 080 | [minicpm-o/](minicpm-o/) `summary.json` (run 18) | **Engine-only** |
| With a camera, a frame a second: 32 calls (the most asked for), 1 unit late of 2 880 at a context of 8192; none late of 2 880 at 3200 with the prompt kept | [minicpm-o/](minicpm-o/) `summary.json` (runs 16 and 19) | **Engine-only**. SGLang-Omni's baseline was by voice only, so there is no comparison |
| A question's first sound, median: 1.34 s on cesium at 144 calls, against 1.76 s on SGLang-Omni | [minicpm-o/](minicpm-o/) `summary.json`, README | **Engine-only** |
| Against the vendor's own loop in float32: 282 text tokens and 50 codes equal; in bfloat16 the text is equal and the codes to the 14th. With a camera, 119 text tokens and 163 codes equal | [minicpm-o/](minicpm-o/) `summary.json` (`against_the_vendors_loop`) | **Holds** (a correctness check) |
| Through `cesium serve`: one call over its WebSocket, no unit late | [minicpm-o/](minicpm-o/) README | **Holds** for one call; how many calls a server keeps was not measured |

## MiniMax-H3, video with sound

| Claim | Where | Card | Standing |
|---|---|---|---|
| Prompt to mp4, a 5 s video at 50 steps: 73.9 s, against SGLang's published 75.10 s | [h3/](h3/) `runs.json` | 4× H200 | **Holds**, through `cesium generate`; SGLang's number is its own, not run here |
| The same video on one H200: 331 s | [h3/](h3/) `runs.json` | H200 | **History**: an earlier build, before the warm-ups and fused passes |
| An urgent video behind a long one starts after 1.75 s, not 61.1 s, and its mp4 is out 1.76 times sooner (77.8 s against 137.2 s) | [h3/](h3/) `urgent.json` | 4× H200 | **Engine-only**. "One request at a time" is computed from a single video's time, not run |
| Two 5 s videos behind a 10 s one start playing after 20.4 s, not 36.1 s, and 3 of 3 videos are on time, not 1; at 6 steps a video | [h3/](h3/) `mixed.json` | 4× H200 | **Engine-only** |
| A 15 s video at 6 steps: first bytes at 39.5 s, the whole mp4 at 47.4 s, so it plays 7.9 s before it is whole. At 50 steps: 389.6 s and 397.8 s | [h3/](h3/) `mixed.json`, `tasks/h200-15s-ref2va.json` | 4× H200 | **Engine-only** |
| fl2va and ref2va at 50 steps: 93.8 s and 134.1 s from prompt to mp4 | [h3/](h3/) `tasks/tasks.json` | 2× B200 | **Engine-only** |
| FastH3, four drafts, one per card: every mp4 out in 16.0 s | [h3/](h3/) `fasth3/four-b200.json` | 4× B200 | **Engine-only** |
| FastH3, one draft on one card: the whole mp4 in 7.92 s with MXFP8, 7.37 s with the opt-in NVFP4 MLP | [h3/](h3/) `fasth3/single-b200-vsa-native.json` | B200 | **Engine-only** |

## Text and the rest

| Claim | Where | Card | Standing |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct, the `chat` clock: 186 sessions on time; the replay predicts 192 | [ruler/](ruler/) `llm-chat-1x-NVIDIA-L4.json` | L4 | **Holds** |
| Qwen2.5-0.5B-Instruct, `chat` at 1, 8, 32 and 64 sessions: all on time at every level | `cesium-L4-Qwen2.5-0.5B-Instruct.json` here (`scripts/modal_bench.py`) | L4 | **Holds** |
| Qwen2.5-Omni-3B does not keep one spoken answer on time: first audio at 3.1 s, 1.1 s late | [ruler/](ruler/) `qwen-omni-spoken-chat-1x-NVIDIA-L4.json` | L4 | **Holds** |
| Qwen2.5-1.5B-Instruct against vLLM 0.32: cesium's throughput is 4.5 to 7.5% lower at 1 to 64 streams | `cesium-NVIDIA-A40-*.json`, `vllm-NVIDIA-A40-*.json` here | A40 | **History**: the client before the ruler; quoted by the llm cookbook page |
| Qwen2.5-Omni against vLLM-Omni, before the ruler | [cesium-compare/](cesium-compare/) | | **History**: the old client's fields |
| Qwen2.5-Omni spoken answers one after another, before token2wav batched across requests: first audio of one answer at 4.5 s | [cesium-voices/](cesium-voices/) `a10g-serial.json` | A10G | **History**; quoted by the qwen-omni cookbook page |

## What is not here

- **Calls across the internet.** A caller in China calling an H200 at NUS
  through a VPN is described in [plan/WEBRTC.md](../../plan/WEBRTC.md) as a
  log, not as a reading. Every number on this page is from a machine in a
  data centre (Modal, or NUS Hopper for MiniCPM-o).
- **SGLang-Omni was run only for MiniCPM-o.** Elsewhere (MiniMax-H3) its
  numbers are its own published ones.
- **`raw/`** holds what produced the Qwen3-Omni rounds: launch logs, probes,
  profiles. It is local only (`.git/info/exclude`), 5 MB.

To measure your own machine, run `cesium bench <pipeline>`, or against any
engine's server, `python -m cesium.bench.client --url ...`
([../README.md](../README.md)).
