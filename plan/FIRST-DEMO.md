# The first demo: which model

2026-11-04 · Five directions surveyed: full-duplex speech, real-time video generation and
digital humans, world models, embodied AI, and real-time audio-video understanding.

Markers: **[ver]** checked against the original source (links at the end). **[2nd]**
second-hand source or an agent's summary only, not rechecked. **[est]** my own estimate,
not measured.

## Conclusion

All five directions show the same fact: the cost of real-time AI is set by "one session
takes one card". Full-duplex speech runs 4 sessions on an H100; a real-time digital
human needs 3 to 8 cards per session; a world model takes one card per user. No one has
published how many sessions one card holds under a clock SLO, because today's engines
are designed around requests and cannot express the question. This is cesium's
premise: being faster than the clock has no value, and the compute saved should go to
the next user.

So the first demo should not compete on speed. It should compete on **how many
sessions one card keeps on time**. Ranked by that:

1. **Main demo: NVIDIA PersonaPlex-7B full-duplex speech.**
   - Pitch: "One H100, 40 simultaneous conversations you can interrupt, not one frame
     late."
   - Comparison: NVIDIA's own published full-duplex model runs 4 sessions on an H100;
     vLLM-Omni says in an RFC that it cannot run full duplex.
   - The hardest clock: one frame every 80 ms, exactly. Commercial license, 150,000
     downloads a month, and behind it the voice-agent market, which charges per line.
2. **A benchmark on the side: Qwen3-TTS.**
   - 1.69 million downloads a month, Apache license, and the same structure as the
     Qwen3-Omni talker cesium already runs.
   - vLLM-Omni's official blog published its own numbers: 451 ms to first packet at 16
     concurrent sessions, 1.13 s at 64. The cheapest to do, and it can be compared
     against their own numbers.
3. **Second demo: a real-time assistant that sees and hears.** First Qwen3-Omni with a
   camera (the first item in ROADMAP), then MiniCPM-o 4.5 full duplex. cesium's data
   structures directly address the video-streaming weaknesses vLLM-Omni's
   documentation lists.
4. **Long-term demo: a real-time digital human in one graph.** LLM → TTS → digital-human
   DiT → VAE in one process under one scheduler, with the audio clock driving video
   deadlines. The most impressive and the most expensive; start with a concurrency
   benchmark on LongLive-1.3B to test the ground.

**Not now**: world models (compute is already saturated, scheduling cannot help, and
open models have few downloads), VLA clusters (the next four months are already full,
and with identical robots EDF is no better than round-robin), any-to-any (50 to 100
times fewer downloads than Qwen3-Omni). H3 has shown that the same scheduler can serve
video by deadline, which supports a second domain, but it is not the first demo; the
reasons are below.

## Criteria

A candidate must meet **all five** criteria to be first:

| | Question |
|---|---|
| Uses the architecture | Does it use what others lack: one scheduler for the whole graph, deadlines from clocks, several models sharing one arena, truncation and rollback? "Bigger batches" alone does not count |
| Demand | Are people paying, or are downloads at the top of the field? In the PULL framework's terms: can it wait? Where do the alternatives get stuck? |
| Competitor numbers | Has a competitor published directly comparable numbers, and are they bad, or missing entirely? |
| Understood at a glance | Does an outsider get it from one look or one listen, or from a single number? |
| Cost | How far is it from the current code, and which changes in STREAMS.md does it force? |

## One fact, five directions

| Direction | Cards per session today | Source |
|---|---|---|
| Full-duplex speech | NemotronLabs VoiceChat-11B: **4 sessions** on one H100 PCIe; each 160 ms chunk takes 118 ms at p95; real-time factor 1.36 | [ver] arXiv 2609.21967 |
| Full-duplex speech | vLLM-Omni RFC #3745: a request whose next chunk has not arrived is moved out of the batch, which "**roughly halves throughput and doubles ITL**"; each token also spends 3 to 5 ms more in the orchestrator, more at higher concurrency | [ver] vllm-omni#3745 |
| Real-time digital human | TalkingMachines: 3 H100s per session; LiveAvatar: 5 cards for 45 FPS; SoulX-FlashTalk: 8 H800s | [2nd] |
| Streaming audio-video generation | TaoMate-H3's validated configuration is 8×H20 (TP+SP), 35 FPS | [ver] |
| World models | "a live session pins its device for its whole lifetime: one user, one GPU". Matrix-Game 2.0 takes 5.32 GB of KV per session; at batch 4, throughput rises only 1.16×, while each step is 3.5× slower | [ver] WorldMove, arXiv 2607.10389 |
| World models | SGLang runs LingBot-World "one session, one chunk at a time", on 4 cards | [2nd] |
| Real-time video understanding | vLLM-Omni's video-streaming API: when the buffer is full it **drops the oldest half at once**; with speech output it skips incremental prefill and rebuilds the prompt every time; "size the deployment to avoid preemption"; no concurrency guidance | [ver] vLLM-Omni docs |
| Scheduling for streaming video generation | TurboServe (2026-06) batches chunks across sessions, but execution is still first-come first-served, with no deadlines | [ver] arXiv 2606.19271 |

Read in reverse, this table is cesium's opportunity: **order work by deadlines from
clocks, so that every session is exactly on time**. Spare compute goes to the next
session, memory moves between models and sessions, and late input does not push a
session out of the batch. The same scheduler and the same data structures move to a
new domain without new branches.

## All candidates

| Candidate | Uses the architecture | Demand | Competitor numbers | At a glance | Cost | Verdict |
|---|---|---|---|---|---|---|
| **PersonaPlex-7B full duplex** | Hard 80 ms clock, frames even in silence; four networks in one graph | Voice agents charge per line; 150,000 downloads/month; commercial | 4 sessions/H100 (NVIDIA's own full-duplex model); vLLM-Omni cannot run full duplex | One number, plus interrupting it live | Medium: open input streams and arrival times (STREAMS 1, 2) | **First** |
| **Qwen3-TTS** | Playback clock; three networks: talker, code predictor, decoder | 1.69 million downloads/month, Apache | vLLM-Omni official: 451 ms first packet at 16 sessions, 1.13 s at 64 | One number | Low: same shape as the Qwen3-Omni talker | **On the side** |
| Qwen3-Omni with a camera | Freshness deadlines, merged reads, whole graph | 550,000 downloads/month; glasses, accessibility | vLLM-Omni's video-streaming weaknesses; no concurrency numbers | Visible | Medium: STREAMS 1, 2, 3 | Second |
| MiniCPM-o 4.5 full duplex | One beat a second, video plus audio, five networks | 200,000 downloads/month, 27,000 stars | vLLM-Omni's default config `max_sessions: 16`; no published numbers | Visible | High: SigLIP2, Whisper and CosyVoice2 are all new models | After the second |
| Real-time digital human in one graph | Two coupled clocks, chunked denoising, four or five networks | Tavus, HeyGen; $0.01 to $0.5 per minute | 3 to 8 cards per session | **Most impressive** | High: STREAMS 4, plus choosing a digital-human model | Long term |
| Matrix-Game 2.0 / 4.0 | Action input stream, frame clock, chunked denoising | Hot funding, but the open 2.0 model has only 422 downloads/month | One card per user | Playable | High: STREAMS 4 | Not now |
| π0.5 / GR00T clusters | Multiple rates (slow VLM, fast action head) | Cloud demand just starting | Robion is already 6.7× vLLM-Omni | A system diagram, not a magic moment | Medium | After the third |
| H3 streaming (TaoMate) | Chunked denoising, joint audio-video | Some use it for "video conversations" | 8×H20 | Visible | Medium | H3 serving by deadline is done; streaming later |
| BAGEL, Janus and other any-to-any | Plans that grow while running (STREAMS 5) | 50 to 100× fewer downloads | — | — | High | No |

## Recommendation 1: PersonaPlex-7B full duplex

### Why this model

- **The hardest clock.** The Mimi codec is 24 kHz at 12.5 Hz, 80 ms per frame [ver]. A
  full-duplex model must produce a frame every 80 ms whether or not the user is
  speaking. This is cesium's model in its purest form: one stream, one clock, one
  deadline, and no "request" at all. Engines that model requests cannot do it;
  vLLM-Omni's RFC is the evidence.
- **The strongest model with the most permissive license.**
  - PersonaPlex was released on 2026-01-15, based on the Moshi architecture. The
    license is the NVIDIA Open Model License, "ready for commercial use"; 151,849
    downloads a month [ver].
  - On Full-Duplex-Bench v1, smooth turn-taking latency is 0.170 s and response
    latency after interruption is 0.240 s. In the same table Moshi is 0.265/0.257,
    GPT-Realtime 1.47/1.50 and Gemini Live 2.0 1.30/1.18 [ver].
- **The competitors' gap is public.**
  - vLLM-Omni runs PersonaPlex only turn by turn; full duplex is still an RFC [2nd].
  - The only public full-duplex concurrency number is NVIDIA's own VoiceChat-11B: 4
    sessions on an H100 [ver].
  - The claim of "3 to 4 Moshi sessions per H100" is derived from a per-session memory
    formula, not a load test [2nd].
- **The money is here, and it is per line.**
  - Vapi and Retell sell concurrency by line: Vapi has tiers of 4, 10 and 30 lines,
    with extra lines at $10 per line per month; Retell starts at 20 lines [2nd].
  - Among closed full-duplex offerings, OpenAI GPT-Live-1 costs $0.05/min [2nd].
  - An H100 costs about $2.9 an hour. At 40 sessions, GPU cost is $0.0012/min [est].

### The pipeline in cesium

```python
p = Pipeline()
mic = p.input("mic")  # the client appends a frame of PCM every 80 ms; the stream stays open
heard = p.add("mimi_enc", mic, outputs=("codes",))  # window: stride 1 per frame
_, said = p.add(
    "moshi", heard, outputs=("text", "codes")
)  # one step per input position: one 7B temporal step, then depth makes 8 codebooks
p.output(p.add("mimi_dec", said, outputs=("pcm",)))  # window, with a playback clock
```

- The temporal transformer's next step reads its own previous frame's 8 codebooks,
  which the depth transformer generated. As two nodes, the graph would have a cycle. So,
  as with Qwen3-Omni, temporal and depth are one stepper: in `qwen3_omni.Talker` the
  talker makes the first codebook and the code predictor fills in the other fifteen, one
  frame per step. The fused code-predictor kernel there can be reused.
- Mimi's convolution state and transformer state are resident pages, like the state of
  Qwen3-Omni's code2wav.
- **The core changes this forces are items 1 and 2 of STREAMS.md**: input streams stay
  open, with an arrival time on each element; deadlines propagate downstream from the
  input (a frame arriving at `t` must be heard before `t + budget`). ROADMAP already
  ranked these two first; PersonaPlex just changes their first user from "video" to
  "microphone", which is simpler: one modality, one rate.
- No model name appears in the scheduler.

### How many sessions [est]

Structure checked against Moshi's `loaders.py` [ver]:
- **Temporal transformer**: width 4096, 32 layers, 32 heads, no GQA, context 3000 frames
  (4 minutes, ring KV).
- **Input per step**: the sum of 17 embeddings: 1 text, 8 of its own audio, 8 of the
  user's audio (`n_q = 16`). So each temporal step reads the next position of the
  microphone stream plus its own previous frame, the same shape as the Qwen3-Omni
  talker reading the next page of `thinker.hidden` each step.
- **Depth transformer**: generates 8 codebooks in sequence per frame (`dep_q = 8`); 6
  layers, width 1024, one set of weights per codebook; codebooks 1 to 7 are delayed by
  one frame.
- **Mimi**: SEANet convolutions plus an 8-layer, 512-wide transformer with context 250;
  small.

So KV per position is 2 × 32 × 4096 × 2 B = 0.5 MB, or 1.5 GB per session at full
context. PersonaPlex's weights require accepting the license before download; its own
config needs checking once the weights are available.

| | H100 80 GB | H200 141 GB |
|---|---|---|
| Memory: beyond about 16 GB of weights | ~40 sessions | ~80 sessions |
| Compute: per frame at 40 sessions | weights read ~5 ms, KV read ~18 ms, depth steps ~1 ms each, total ~30 ms out of 80 ms | more bandwidth |

So 40 sessions per H100 is plausible in both memory and bandwidth: 10 times NVIDIA's
published 4, and the limit is memory, not scheduling.

**What is really cesium's lies at the edges:**
- Sessions may join or leave at any frame.
- Network jitter makes arrivals uneven.
- Admission is no longer "is there memory left?" but "with this session added, is
  everyone still on time?"
- A long session's KV can be LRU-evicted, but a call cannot be preempted mid-call.

**A risk to settle first:** if PersonaPlex reaches 40 sessions just by raising the batch
size, anyone could patch the reference server to do the same, and the story is weak. So
the first step is to load-test both `moshi.server` and SGLang-Omni on the same card and
measure how many sessions they hold with zero late frames. If the gap is under 3×,
choose again.

### What the demo looks like

- **Page**: an 8×5 grid; each cell is a live conversation, driven by a simulated
  caller. Each cell has a counter in its corner: late frames 0. Click any cell to join
  that call and interrupt it live.
- **One line below**: "One H100. 40 calls. Not one frame late." Next to it, the
  reference server's number on the same card.
- **Metrics**:
  - p99 frame lateness per session (a frame must be heard within 80 ms of arriving).
  - Share of late frames over a period.
  - Maximum sessions with late frames under 0.1%.
  - Full-Duplex-Bench at the same time, to show quality did not change (tokens
    identical).

## Recommendation 1.5: a Qwen3-TTS benchmark

- **Top-tier demand.** Qwen3-TTS-12Hz-1.7B-CustomVoice has 1,685,084 downloads a month,
  Apache-2.0, with an official end-to-end first packet as low as 97 ms [ver].
- **The shape already works.** The tokenizer is 12.5 Hz with 16 codebooks, and the
  decoder is "non-DiT" [ver]. That is the same family as cesium's Qwen3-Omni talker
  (first codebook plus a code predictor for the other fifteen) plus Code2Wav [est: check
  the decoder against the config before starting]. If it matches, it is a new pipeline
  plus a weight mapping.
- **The competitor's own numbers.** vLLM-Omni's official blog (2026-06-23), 2×H20, voice
  cloning, streaming [ver]:

  | Concurrency | Mean first packet | Mean end to end |
  |---|---|---|
  | 1 | 71 ms | 0.56 s |
  | 16 | 451 ms | 2.62 s |
  | 64 | 1128 ms | 8.73 s |

- **Metric**: sessions with p99 first packet < 300 ms and zero underruns. Measure with
  their client and their prompts, so nobody can say we picked favorable conditions.
- **A lower ceiling than recommendation 1.** TTS concurrency density is already
  contested: Baseten runs 16 to 24 Orpheus sessions on H100 MIG, and SAIL reaches 216
  sessions with first packet < 1 s [2nd]. So it is a starter, not the main course. Its
  value is a number that beats vLLM-Omni within two weeks, and showing that the
  Qwen3-Omni optimizations carry over to other models.

## Recommendation 2: a real-time assistant that sees and hears

**First Qwen3-Omni with a camera, then MiniCPM-o 4.5.**

- **Demand**:
  - Qwen3-Omni-30B-A3B has 546,836 downloads a month, first among open omni models
    [ver]. Qwen's newer omni models (3.5, 3.8) are API-only, so 30B-A3B is still the
    open flagship [2nd].
  - Meta sold more than 7 million pairs of glasses in 2025 [2nd]. Be My Eyes has 1
    million blind and low-vision users, and its real-time video still relies on human
    volunteers [2nd].
- **The competitor's weaknesses**: the four in vLLM-Omni's video-streaming API (drops
  half when full, no incremental prefill with speech output, advises avoiding
  preemption, answers only when asked) [ver]. cesium's data structures answer each:
  - Frames are a stream with arrival times, and the window is the only flow control.
  - The prompt is an open stream, appended to incrementally.
  - Preemption is freeing pages, and the content index recovers most of the prefix.
  - Speaking unprompted is only a question of when the model samples; the engine does
    not need to manage it.
- **Metric**: how many sessions one card holds with the newest frame an answer is based
  on no older than 500 ms and first packet p95 < 300 ms. No engine has published this
  [ver: neither vLLM-Omni nor SGLang-Omni has]. NVIDIA VSS handles alerting scenarios at
  33 to 51 sessions per H100, but with 3.6 to 4.8 s latency, too slow for conversation
  [ver].
- **Why it is not first**:
  - Qwen3-Omni itself is not full duplex, so the demo can only be "ask it what it sees",
    which Gemini Live demonstrated long ago.
  - Video tokens use a lot of memory: transformers needs 79 GB for a 15-second video
    [ver], so session counts are naturally low.
  - Freshness is a metric we would define ourselves, less convincing than "one frame
    every 80 ms".
  - It forces STREAMS 1, 2 and 3; if PersonaPlex does 1 and 2 first, only merged reads
    remain.
- **MiniCPM-o 4.5**: 9B, Apache, 200,000 downloads a month, 27,000 GitHub stars.
  Omni-Flow puts input and output on one timeline, one beat per second, deciding each
  second whether to speak [ver]. It is already a stream with a clock, and visually the
  closest thing to an open-source Gemini Live. The cost is three new networks: SigLIP2,
  Whisper and CosyVoice2.

## Long term: a real-time digital human in one graph

- **Why it is the most impressive**: a video call with a face is a magic moment anyone
  understands. It is also the longest graph: speech LLM → TTS → digital-human DiT →
  VAE, with two coupled clocks for audio and video. One scheduler for the whole graph
  is worth the most here.
- **Money**:
  - Face-only rendering APIs are already down to $0.005 to $0.02 per minute (Simli about
    $0.01) [2nd].
  - HeyGen LiveAvatar is $0.08 to $0.19 per minute, Tavus CVI $0.24 to $0.37, D-ID $0.50
    [2nd].
  - An H100 costs about $0.04 to $0.05 per minute; selling at $0.01/min, **one card must
    hold at least 4 to 5 sessions to break even** [est]. Only SoulX-FlashHead has
    published a concurrency number: 3 sessions on one 4090 [2nd].
- **Cost**:
  - It needs STREAMS item 4 (chunked denoising: k denoising steps make a chunk, and the
    next chunk is conditioned on the earlier ones).
  - It needs a digital-human model with an acceptable license and image quality.
    Wan-family streaming models at 1.3B are the most realistic; 14B models cannot run in
    real time on one card.
- **Test the ground first**: on LongLive-1.3B (Apache, 20.7 FPS for one session on an
  H100 [ver]), measure concurrent sessions at 480p, against first-come first-served
  cross-session batching like TurboServe. If EDF holds more than twice as many sessions
  with zero stalls, the digital-human line is worth investing in. This step is also the
  first user of STREAMS 4.

## Not now, and why

- **World models.**
  - The hottest funding: World Labs $1B, Decart $300M, Odyssey $310M [2nd]. But open
    models see little use: Matrix-Game 2.0 has only 422 downloads a month [2nd].
  - More importantly, compute is already saturated: MG2 has only 6% headroom on a 5090;
    at batch 4, throughput is 1.16× and each step is 3.5× slower [ver]. A scheduler
    cannot create compute; an H100 probably holds 4 to 5 sessions, with no
    order-of-magnitude story [est].
  - Revisit once Matrix-Game 4.0 (Apache, 2026-10, 60 FPS on consumer cards [2nd]) has
    stabilized and STREAMS 4 is done.
- **VLA clusters.**
  - In four months Armory, ROSA, Robion and a Huawei cluster paper appeared, and
    vLLM-Omni added support for π0.5 and GR00T [2nd].
  - Armory measured EDF against round-robin with identical robots at 62.67 against
    60.00 successes per minute, almost no difference [ver].
  - cesium only has a story in heterogeneous, multi-rate settings (VLM at 5 to 10 Hz,
    action head at 50 to 200 Hz), and that setting shows outsiders a system diagram,
    not a magic moment. It suits a third or fourth demo, to show that the scheduler
    generalizes.
- **Any-to-any.** BAGEL has about 5,000 downloads a month and Janus-Pro about 11,000,
  50 to 100 times fewer than Qwen3-Omni [ver]. The demand is in "understand + speak",
  not unified generation.
- **H3 as the first demo.**
  - H3 already demonstrates clocks: on 4×H200 one 5 s video takes 73.9 s, against
    SGLang's official 75.10 s; a 5 s video queued behind a 10 s video starts playing at
    20.4 s, against 36.1 s in arrival order; with three videos of mixed lengths, all 3
    are on time, against 1 in arrival order (README). This is good supporting evidence:
    the same scheduler serves video with no new branches.
  - But it still measures how long one video waits, in tens of seconds, not 80 ms; its
    license (MiniMax H3 Community License) restricts commercial use [ver]; the
    real-time version, TaoMate-H3, needs 8×H20 [ver].
  - So H3 is evidence for a second domain, not the first demo. The first demo needs a
    millisecond-scale hard clock and a market that pays per line.

## Order, and what each step forces

| Order | Demo | Change it forces | First model to use it |
|---|---|---|---|
| 0 | Qwen3-TTS benchmark | None | — |
| 1 | PersonaPlex full duplex | STREAMS 1 (arrival times and budget), 2 (input streams stay open) | Microphone |
| 2 | Qwen3-Omni with a camera → MiniCPM-o 4.5 | STREAMS 3's `time` (several streams read merged by time; `concat` is already done for H3) | Camera plus microphone |
| 3 | LongLive concurrency → real-time digital human | STREAMS 4 (advance split into three independent fields) | Chunked video generation |
| 4 | Heterogeneous VLA cluster | No new structure; validates multiple rates | Control clock |

After each step, check that no modality name appears in the scheduler (then
`core/src/sched.rs`, now `core/src/sched/`).

## A line for the demo

> Every real-time AI today rents a GPU per conversation. cesium gives one GPU forty, and none of them waits.

(40 is an estimate and must be replaced with a measured number before release.)

## Sources

Full-duplex speech and TTS
- PersonaPlex-7B model card https://huggingface.co/nvidia/personaplex-7b-v1
- NemotronLabs VoiceChat paper (4 sessions/H100, FDB comparison table) https://arxiv.org/html/2609.21967
- vLLM-Omni full-duplex RFC https://github.com/vllm-project/vllm-omni/issues/3745
- Moshi / Mimi https://github.com/kyutai-labs/moshi
- Qwen3-TTS model card https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
- vLLM-Omni TTS blog (Qwen3-TTS concurrency table) https://vllm.ai/blog/2026-06-23-vllm-omni-tts
- vLLM-Omni Qwen3-Omni optimization blog https://vllm.ai/blog/2026-07-01-qwen3-omni-optimization
- Thinking Machines interaction models (200 ms micro-turns, FD-bench latency table) https://thinkingmachines.ai/blog/interaction-models/
- Baseten Orpheus https://www.baseten.co/library/orpheus-tts/
- Voice-agent pricing and latency (second-hand) https://www.forasoft.com/blog/article/vapi-vs-retell-vs-custom

Real-time audio-video understanding
- vLLM-Omni video-streaming API https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/video_stream_api/
- Qwen3-Omni model card https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct
- MiniCPM-o 4.5 https://huggingface.co/openbmb/MiniCPM-o-4_5 · https://arxiv.org/html/2604.27393v1
- NVIDIA VSS RT-VLM https://docs.nvidia.com/vss/3.2.1/performance-rt-vlm.html
- OmniInteract https://arxiv.org/abs/2605.26485

Video generation and digital humans
- TaoMate-H3 https://comfyui-wiki.com/en/news/2026-09-14-taomate-h3
- TurboServe https://arxiv.org/html/2606.19271v1
- LongLive https://github.com/NVlabs/LongLive
- StreamDiffusionV2 https://arxiv.org/html/2511.07399v2
- TalkingMachines https://arxiv.org/html/2506.03099v1
- LiveAvatar https://github.com/Alibaba-Quark/LiveAvatar
- Digital-human API pricing (second-hand) https://talking-avatar.dev/compare/avatar-api-pricing

World models
- WorldMove (one user per GPU, 1.16× from co-batching) https://arxiv.org/html/2607.10389
- Matrix-Game https://github.com/SkyworkAI/Matrix-Game
- SGLang LingBot-World https://docs.sglang.io/cookbook/diffusion/LingBot-World/LingBot-World.md
- Decart pricing https://docs.platform.decart.ai/getting-started/pricing

Embodied
- Armory (EDF against round-robin) https://arxiv.org/html/2608.00337v1
- Robion https://arxiv.org/abs/2609.12075
- openpi https://github.com/Physical-Intelligence/openpi
- vLLM-Omni (robot policy support) https://github.com/vllm-project/vllm-omni
