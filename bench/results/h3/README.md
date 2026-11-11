# MiniMax-H3: one H200, four, videos of every length, and drafts

One t2va video, 1344×768, 124 frames at 24 fps with 32 kHz stereo, the
full 50 steps (49 forwards), the same prompt (`bench/h3/violinist.txt`,
207 tokens) and seed throughout, on Modal:

```bash
modal run scripts/modal_h3.py::main --prompt "$(cat bench/h3/violinist.txt)"            # one H200
modal run scripts/modal_h3.py::main --prompt "$(cat bench/h3/violinist.txt)" --gpus 4   # four
modal run scripts/modal_h3.py::urgent --prompt "$(cat bench/h3/violinist.txt)"          # an urgent one behind a long one
modal run scripts/modal_h3.py::mixed --prompt "$(cat bench/h3/violinist.txt)"           # short ones behind a long one, then 15 s
```

`runs.json` holds every number below, `urgent.json` every batch of the
urgent run, `mixed.json` every clip and batch of the mixed-length runs
and the fifteen-second video.

## 73.9 s on four H200s, against SGLang's 75.10

SGLang's official figure for the same video on the same four cards
(t2va, 1344×768, 124 frames, 50 steps, exact mode) is 75.10 s
([cookbook](https://docs.sglang.io/cookbook/diffusion/MiniMax/MiniMax-H3)).
cesium's, from the prompt in to the mp4 out, is 73.9 s:

| | one H200 | four, at first | four, now | |
|---|---:|---:|---:|---|
| encoder | 3.6 s | 3.2 s | 0.07 s | warmed at bind on a prompt of each length the attention kernel tells apart |
| a step | 6.46 s | 1.76 s | 1.44 s | FlashAttention-3; fused passes; all-to-all under attention |
| the first step | 7.8 s | 5.6 s | 1.61 s | the transformer warms at bind |
| decoder | 9.5 s | 9.6 s | 3.5 s | its tiles shared over the four; warmed on a whole video |
| prompt to mp4 | 331 s | 103 s | **73.9 s** | |
| load | 40.0 s | 53.4 s | 76.7 s | the warm-ups moved here |
| cost of the run | $0.54 | $0.91 | $0.94 | |

Where a four-card step went, kernel time on one card, a profiled step
(about 0.2 s slower than the others):

| | before | after |
|---|---:|---:|
| attention (FlashAttention-3) | 0.739 s | 0.787 s |
| GEMMs | 0.491 s | 0.519 s |
| elementwise passes | 0.216 s | 0.061 s |
| all-to-all (with waiting on the other cards) | 0.118 s | 0.144 s, mostly under attention |
| the step | 1.783 s | 1.683 s |

- **Elementwise, 0.216 → 0.061 s.** Three Triton kernels do in one read
  and one write what diffusers does in a pass an operation: the AdaLN
  norm and modulation, the gated residual, and q and k normed and
  rotated, written with v where NCCL sends them from. They round where
  diffusers' passes write out, on the bits.
- **The all-to-all, under the attention.** A card's 14 heads go in two
  parts of 7. Each block's q, k and v rows are laid out at bind a part
  at a time, so part 1 is projected while part 0's rows travel, part 0
  attends while part 1's do, part 1 attends while part 0's output goes
  back.
- **The decoder, 9.6 → 3.5 s.** Its tiles were already shared out over a
  group; the command bound it to one card.
- Attention and GEMMs came out 6% slower together on the second
  machine, the same 6% on both: another node's clocks, not the work.

The video is the same scene and camera, but not the same pixels: the
four-card cuDNN video and this one differ by 7.81/255 on average (12% of
pixels by more than 16, the audio correlates at 0.93). FlashAttention-3
alone made it 9.52; the fused passes kept it there. Another order of
adding, carried through 49 bfloat16 steps, moves the motion details;
the last two changes moved it by 0.76, less than the video VAE's own
nondeterminism.

## An urgent video behind a long one

A long video comes in; 15 s later an urgent one that wants its mp4
within 90 s (`bench/h3/urgent.py`). cesium's scheduler picks a step at a
time, earliest deadline first, so the urgent video's steps go ahead of
the long one's from the next step on. A server that runs each request
to its end makes it wait out the first:

| | urgent: first step | urgent: mp4 out | urgent: latency | long: mp4 out |
|---|---:|---:|---:|---:|
| cesium, a step at a time | +1.8 s | 92.8 s | **77.8 s** | 151.3 s |
| one request at a time | +61.1 s | 152.2 s | 137.2 s | 76.1 s |

The urgent video waits a step instead of a video, 34 times sooner to
start and 1.76 times sooner out, inside its 90 s; the cards are never
idle, so the long one is out when it would have been had it run second.
"One request at a time" is this build's video alone (76.1 s, before
the warm-ups) twice over. Measured at commit 28a3433, $1.65.

## Short videos behind a long one

A 10 s video comes in, then a 5 s one 5 s later and another 10 s later
(`bench/h3/mixed.py`), on four H200s. Each is wanted within six times
its length: its first clip that long after it came in, each next one a
second later, the clock a deadline gives it. Two runs on one engine:
without deadlines, each stage takes the oldest request's step first, as
a server that serves requests in the order they came does; then with
them. Six steps instead of 50, to fit the budget; a step takes what it
takes at 50, 1.42 s at 5 s and 4.19 s at 10 s.

| | short ones: playing after | short ones: whole after | long: whole after | on time | last mp4 out |
|---|---:|---:|---:|---:|---:|
| in the order they came | 36.1 s | 38.7 s | 41.5 s | 1 of 3 | 47.7 s |
| by deadline, a step at a time | **20.4 s** | 33.0 s | 47.8 s | **3 of 3** | 47.8 s |

- **The short ones play 1.77 times sooner, and on time.** Their
  transformer steps go ahead of the long one's from its next step on
  (4.2 s is the wait). The long one gives up 6.3 s and is still on
  time. The cards are never idle, so the last mp4 is out when it was.
- **Not as soon as they could be.** Each stage keeps its own order:
  once the short ones' steps were done, the transformer took the long
  one's next step (4.2 s) while the first short one's last two clips
  waited behind it on the same cards. They had slack on their clock
  and were on time, but a scheduler that ordered a card's work across
  its stages would have had that video whole 9 s sooner. That is next.

## Fifteen seconds

MiniMax-H3's longest video, as its official default makes it: 345
frames (14.4 s) at 1344×768 with 32 kHz stereo. Twice on four H200s:
first at six steps on the engine above, beside its 5 s and 10 s
videos, then alone at its 50 steps (`tasks/h200-15s-ref2va.json`):

| | 5 s | 10 s | 15 s | 15 s, 50 steps |
|---|---:|---:|---:|---:|
| frames | 124 | 243 | 345 | 345 |
| a step | 1.42 s | 4.19 s | 7.71 s | 7.93 s |
| decoder, every clip | 3.1 s | 6.2 s | 8.7 s | 9.0 s |
| first bytes of the mp4 | | | 39.5 s | **389.6 s** |
| the whole mp4 | | | 47.4 s | **397.8 s** |

- A step is 5.4 times the 5 s one's for 2.8 times the frames: half of
  the 5 s step is attention, which grows with the square.
- It fits beside a whole transformer and, on the first card, the
  encoder: the arena at 0.9 of each card, the activations in the rest.
- The mp4 plays 8.2 s before it is whole.
- Six steps' times said 387 s for fifty; it took 397.8. The later
  machine's steps were 3% slower, the same work: another node's clocks.

The six-step run was measured on the engine of commit 67560e7, $1.29;
its clip times come from the run's batches, which the bench as of
e77bdc8 records itself. The fifty-step run used the same engine code,
started from `modal run scripts/modal_h3.py::tasks --which
t2va-15s,ref2va --steps 50 --ref-steps 6 --gpu H200:4`, with ref2va
below in the same container: $3.33.

## The three tasks

```bash
modal run scripts/modal_h3.py::tasks --video h3-final.mp4   # fl2va and ref2va, conditioned on that video
```

fl2va takes the video's first and last frames as its keyframes; ref2va takes its middle frame as Picture 1 and
its first four seconds of sound as Audio 1, on `transformer_ref`. Four H200s were not free, so two B200s ran
it (no FlashAttention-3 there, cuDNN's attention): `tasks/tasks.json`.

| | prompt tokens | vision | encoder | a step | VAEs, both ways | prompt to mp4 |
|---|---:|---:|---:|---:|---:|---:|
| fl2va, a first and a last keyframe | 2,239 | 0.11 s | 0.13 s | 1.82 s | 3.8 s | 93.8 s |
| ref2va, a picture and a sound | 7,218 | 0.52 s | 0.47 s | 2.60 s | 4.6 s | 134.1 s |

Later four H200s were free, and fl2va and ref2va ran on them at six steps, to fit the budget
(`tasks/fl2va-h200.json`, `tasks/h200-15s-ref2va.json`):

| | a step | vision | encoder | conditioner | decoder | first bytes | whole, 6 steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| fl2va, two B200s, cuDNN | 1.82 s | 0.11 s | 0.13 s | | | | |
| fl2va, four H200s, FlashAttention-3 | **1.70 s** | 0.18 s | 0.22 s | 0.44 s | 3.4 s | 10.0 s | 12.8 s |
| ref2va, two B200s, cuDNN | 2.60 s | 0.52 s | 0.47 s | | | | |
| ref2va, four H200s, FlashAttention-3 | **2.46 s** | 0.74 s | 0.78 s | 1.63 s | 3.6 s | 16.2 s | 19.3 s |

At 50 steps that would be about 87 s from prompt to mp4 for fl2va and 128 s for ref2va, against the B200s'
93.8 and 134.1 (from the step times; not run). The vision tower, the encoder and the conditioner run on one card,
where a B200 is faster than an H200. The six-step fl2va video's first and last frames are still its keyframes, to
4.9/255 and 3.4/255; ref2va's is the same man on the same street. fl2va's run cost $0.74.

fl2va's first and last frames are its keyframes to 4.2/255 and 3.3/255 on average. ref2va's man is the one in
the picture, on the same rain-wet street, a new shot. A reference picture is read at a 2048 short edge, 7,168
tokens and as many condition rows, so ref2va's sequence is 53k rows to fl2va's 43k and t2va's 38k.

## FastH3: four drafts at once

FastH3 is FastVideo's four-step student of the t2va transformer. A draw
is one request with the prompt read once, draw i of seed + i, each its
own mp4 (`cesium generate --fasth3 --draws 4`, or `POST /v1/videos` with
`n`). On B200s, with the student's own weights, at 1344×768, 124 frames
and 32 kHz stereo:

```bash
modal run scripts/modal_h3.py::fasth3 --prompt "$(cat bench/h3/violinist.txt)"       # one B200
modal run scripts/modal_h3.py::fasth3_four --prompt "$(cat bench/h3/violinist.txt)"  # four, a draft a card
```

| | first bytes | every mp4 out |
|---|---:|---:|
| a draft alone, one B200 | 12.6 s | 16.6 s |
| 4 drafts, one B200 | 15.5 s | 66.6 s |
| **4 drafts, four B200s, a draft a card** | **13.2 s** | **16.0 s** |

- A draft is 4 steps of 2.9-3.0 s, 3.4 s of decoding (7 clips of
  0.48 s) and 0.02 s of encoder.
- Four drafts come out when one does. The cards run side by side
  (`--split rows`): each does a draft's steps, decode and mp4, and
  nothing is exchanged in a forward. A step of the four takes 3.0 s,
  against 2.9 s for one.
- That is 16 card-seconds a draft, $0.11 for the four at Modal's $6.25
  a card-hour.
- vLLM-Omni's FastH3 makes one draft at a time, in 4.4-4.6 s on 8×B300.
  Four take it about 18 s on twice the cards: 35 B300-seconds a draft.
- Every seed is a take of its own (`one-b200.json` and
  `four-b200.json` have every number).

What made it:

- **The student's own weights.** The adapter's rank-64 pairs
  approximate them with an error of 0.13-0.65 of the edit; its
  full-rank diffs match to rounding. cesium loads the student where it
  is.
- **The decoder, 4.8 s to 3.4 s a draft** (`decoder-b200.json`). In
  the profile, GEMMs were 23% of a clip and attention 14%; the
  concatenations and float32 passes around the attention were 60%. Two
  changes:
  - A clip's tiles go a row at a time, as one batch of 7.
  - The VAE's attention runs on the DiT's fused pass (`qkv_heads`).

  A clip went from 0.724 s to 0.421 s, its frames within 0.003 of
  diffusers' on a scale of 0.79. x264 writes a clip behind, on a thread
  of its own: 0.12-0.2 s a clip, hidden under the decode.
- **The prefix.** The encoder runs once for the four.
- **A bug the bench caught.** At first a launch took one draw, because
  H3's manifest said a launch is one token. Four cards then made four
  drafts in 60 s on one card's worth of steps
  (`four-b200-one-row-a-launch.json`). The fix let a launch take every
  draw's row, and the test now counts launches.

Not done:

- **Cache-DiT.** Between FastH3's steps, the residual after the first
  four blocks moves 17-24%, where DBCache reuses only below 5-12%, and
  the residual it would reuse moves 57-91%. Four large steps leave
  nothing to reuse.
- **VSA** (the sparse-attention variant) and **FP8**: next.

Measured at commit 7a491e2. This round's sessions cost $3.84: the downloads, two decoder probes, one
B200, and two runs on four.

### One draft at a time, one B200

A viewer watches one draft after another, so what matters is how soon
one plays (`modal_h3.py::single`, `single-b200-*.json`):

| one draft, one B200 | a step | decoder | first bytes | whole mp4 |
|---|---:|---:|---:|---:|
| at first | 2.94 s | 4.8 s | 12.6 s | 16.6 s |
| decoder rows and fused attention, FlashAttention-4, the first clip at once | 2.80 s | 3.4 s | 11.9 s | 14.7 s |
| the VAE's blocks fused | 2.83 s | 2.5-2.7 s | 11.9 s | 13.8-14.1 s |
| GEMMs in FP8 (`--fp8`) | 2.57 s | 2.7 s | 10.9 s | 13.05 s |
| the VSA student, attending sparsely (`--variant vsa-datafree`), bfloat16 | 2.18 s | 2.65 s | 9.32 s | 11.4 s |
| the VSA student and FP8 | 1.91 s | 2.7 s | 8.28 s | 10.38 s |
| and MXFP8 (a scale a block of 32, on Blackwell) | 1.70 s | 2.5 s | 7.31 s | 9.31 s |
| the next block's QK under this one's softmax, the dense queries on FA4, MX written by the passes before the GEMMs | 1.62 s | 2.5 s | 7.01 s | 9.04 s |
| and VSA's top-k in Triton | 1.58 s | 2.5 s | 6.83 s | 8.85 s |
| the MLP's GEMMs in NVFP4 (`--fp4`, a draft's choice) | 1.44 s | 2.5 s | 6.26 s | 8.29 s |
| and the VAE's residuals in one pass: MXFP8 | 1.56 s | 2.4 s | 6.78 s | 8.70 s |
| and the VAE's residuals in one pass: NVFP4 MLP | 1.41 s | 2.5 s | 6.23 s | 8.14 s |
| **the fine pass on FastVideo's native sm_100a kernel: MXFP8** | **1.34 s** | 2.55 s | **5.93 s** | **7.92 s** |
| **the fine pass on FastVideo's native sm_100a kernel: NVFP4 MLP** | **1.20 s** | 2.55 s | **5.41 s** | **7.37 s** |

- **Where a step goes.** A step is 2.83 s in bfloat16: attention
  1.62 s, GEMMs 1.04 s, our fused passes 0.18 s. Attention is 64% of
  the FP8 step.
- **FlashAttention-4** (`flash-attn-4`, on compute capability 10)
  does 1,347 TFLOPS at H3's 38k rows and 56 heads, against cuDNN's
  1,216 and PyTorch's FlashAttention path's 407. Its output is within
  1.6e-5 of cuDNN's.
- **FP8 GEMMs.** Weights are quantized a row at a time at bind, and
  activations a row at a time by a one-pass Triton kernel. The first
  attempt, quantizing with torch ops, made the step slower (2.99 s):
  the GEMMs saved 0.39 s, and the abs, amax, divide, clamp and cast
  passes cost 0.64 s. The fused quantizer costs 52 ms a step, and the
  GEMMs take 0.67 s against 1.04 s.
- **What FP8 changes.** Against bfloat16 on the same seed it is the
  same take: the same scene, framing, camera path and man, with fine
  details moved. That shows up as 25.9/255 mean difference and 16 dB
  PSNR, which pixel metrics count as large. It is opt-in.
- **Not taken: FP8 attention.** FlashAttention-4 takes float8 inputs on
  SM100, but its own notes call that support bring-up, and post-hoc
  FP8 attention is where vLLM measured LPIPS 0.37 for H3.
- **VSA** (`single-b200-vsa.json`). FastVideo's VSA-DataFree student
  was trained to attend in tiles of 64 rows. A video query tile
  attends to the text and audio rows and to the 66 of the video's 660
  tiles that its pooled scores rank highest. A gate per row adds an
  attention over every tile's mean. That is 11.5% of full attention's
  work. cesium puts the rows in tile order once, at the embedding, and
  back at the output heads. Every op in between except attention is
  per row, so nothing is padded or gathered per layer. Against
  FastVideo's backend ported line for line, the order, the picks and a
  whole forward match. The fine pass is Triton, reading tiles by TMA:
  14.7 ms a layer against FlashAttention-4's 34 ms over every row.
  Kept whole, it is full attention to a mean 1.6e-5.
- **Where a VSA and FP8 step goes**: sparse attention 0.89 s, GEMMs
  0.72 s (the gate is a fourth part of the qkv GEMM), everything else
  0.3 s. The fine pass runs at 321 TFLOPS over the work it does,
  against FlashAttention-4's 1,280 over all of it. A kernel at FA4's
  rate would take it to about 0.25 s a step. That is the gap left.
- **What VSA's FP8 changes**: the same take, a man playing the violin
  on a wet street at night, the same push-in. Details such as the
  case's lining and the shop signs move. Against its bfloat16 that is
  37/255 and 13.3 dB, further than the dense student's 25.9/255 and
  16 dB. The top-k is discrete, so small differences pick other tiles.
- **MXFP8** (`single-b200-vsa-mx.json`). On compute capability 10, `--fp8` quantizes
  weights and activations with a power-of-two scale (e8m0) per 32
  along K, in one Triton pass that writes the scales where cuBLAS reads
  them. cuBLAS's block-scaled GEMMs run H3's four shapes at 2.47-2.83
  PFLOPS, against 1.94-2.22 with a scale a row, at the same error.
  A step's GEMMs go from 0.72 s to 0.57 s. The take is the same, and
  closer to bfloat16 than a scale a row (32.2/255, 14.1 dB).
- **Lookahead** (`single-b200-vsa-r3.json`). Compiled for sm100, the
  first kernel ran each block in series: wait for QK, softmax, the
  accumulator's TMEM round trip, PV, then the next QK. The tensor
  cores sat idle under every softmax. Issuing the next block's QK
  before this block's softmax, in one loop over the dense rows and
  the picks, takes the fine pass from 14.7 ms to 12.3 ms at 90%, and
  from 385 to 441 TFLOPS kept whole.
  - Dropped: rescaling the accumulator only when a row's max grows by
    2^8 (FlashAttention-4's), and fixing each row's reference max once.
    The compiler hoists the round trip out of the branch, and without
    the round trip it was no faster: the serial QK → softmax → PV chain
    was what it waited on.
  - Dropped: pipelining the pick → tile start → TMA chain two blocks
    ahead. That came out slower (20.5 ms), because the compiler stopped
    double-buffering K and V. Sorting the picks changed nothing.
- **Dense queries on FlashAttention-4**: the text and audio rows'
  queries attend to every row, and FA4 takes them, heads-first views
  as they are: 52 ms a step.
- **MX written by the passes before the GEMMs**: the modulated norm
  and SwiGLU write MXFP8 themselves, their codes and scales exactly
  what quantizing their output gives. That saved 19 ms a step, less
  than hoped: a row a program is heavy work for them.
- **VSA's top-k in Triton** (`single-b200-vsa-fp4.json`): the 66th
  highest score of each row is found by a binary search on the scores'
  bits, 32 rounds of compare and count, with no sort. That takes
  0.43 ms a layer against torch's 0.85 ms, and picks the same tiles.
- **NVFP4 for the MLP** (`--fp4`; `fp4-quality-b200.json`).
  - cuBLAS's NVFP4 GEMMs (E2M1, an e4m3 scale per 16) run H3's shapes
    at 4.2-6.0 PFLOPS against MXFP8's 2.5-2.8, with error 0.134
    against 0.038 on random data.
  - The same seed with all four GEMMs in NVFP4 stays clean but drifts:
    the coat turns green and the light changes. With only the MLP's
    two GEMMs, the scene, framing and man are MXFP8's, details moved
    (37.5/255 against MXFP8, as far as MXFP8 is from bfloat16), and
    the audio is no noisier. So the MLP alone is the option.
  - The modulated norm and SwiGLU write NVFP4 themselves.
    Activations need no tensor scale: their block scales go to e4m3
    directly, and blocks past 6 x 448 saturate. The weight's tensor
    scale is applied by whoever reads the GEMM's output: ff1's by the
    SwiGLU, ff2's by the residual add. So no pass is added.
  - E2M1 rounding is Blackwell's own `cvt.rn.satfinite.e2m1x2.f32`,
    two values a byte in one instruction. Seven compares a value made
    the SwiGLU 2x slower.
  - A step's GEMMs go from 0.58 s to 0.45 s.
- **The VAE's residuals** (`single-b200-vsa-final.json`): each
  float32 residual update `h + y * scale` was torch's addcmul,
  promoting a bfloat16 y element by element at a fifth of the
  bandwidth (38.8 ms a clip). One Triton pass does it in 10.9 ms, and
  a clip decodes in 0.299 s against 0.316.
- **Tried and not kept**:
  - qkv_heads a tile a program, writing the tiles' means as it goes:
    slower than the two passes it replaced.
  - Gathering 128 keys an iteration by TMA gather4: 31.5 ms against
    12.1.
  - The head dim split over two programs, so that four fit an SM's
    TMEM: 19.9 ms, the QK twice costing more than the occupancy wins.
  - The fine pass writing the o projection's MXFP8 itself: the
    quantize saved, the kernel 5% slower.
  - The VAE's GEMMs in MXFP8: slower at its shapes (0.332 s a clip),
    and 32.4 dB from bfloat16's frames.
- **Where a step goes now** (NVFP4, the native fine pass): GEMMs
  0.46 s, sparse attention 0.41 s, the rest 0.32 s, 1.19 s in all. The
  floor on one B200 is about 0.7 s:
  - the sparse attention's 0.24 PFLOP a step at FA4's rate is 0.19 s;
  - the GEMMs' 1.6 PFLOP is 0.36 s at FP8 peak, and less in NVFP4;
  - the passes over memory are about 0.15 s at bandwidth.

  The fine pass no longer holds most of the gap; what is left is
  spread out. The native kernel runs at about 590 TFLOPS against
  FA4's 1,280: it gathers the picks, and a 64-row tile is half of
  FA4's. The passes are twice their bandwidth time: `_qkv_slots`
  74 ms, the norms 64 ms, SwiGLU 50 ms, the slots' means 36 ms. The
  GEMMs are near peak.
  Before the native kernel, Triton's M = 64 MMAs, two CTAs an SM
  (TMEM) and a serial QK → softmax → PV chain held the fine pass at
  about 400 TFLOPS.
- **The native fine pass** (`single-b200-vsa-native.json`,
  `cesium.kernels.native`). FastVideo ships a Blackwell VSA forward of
  its own (fastvideo-kernel 0.3.5, `block_sparse_sm100a.cu`,
  Apache-2.0): a CTA takes a pair of 64-row query tiles, each over its
  own key tiles, warp-specialized on tcgen05. `build_native_vsa`
  builds it against torch 2.8 into the Volume.
  - At H3's sequence it takes 6.96 ms a layer, dense queries included,
    against 12.87 ms for the Triton pass and FA4's dense rows (mean
    absolute difference 5.1e-5).
  - It reads q, k and v in 64-row slots, heads first, a tile's rows
    from the start of its slot. `qkv_heads`'s pass writes the slots
    directly: scattering them in torch took 4 ms a layer. The tiles'
    means come from the slots, and one pass puts the output back in
    row order and adds the gate times the compressed attention.
  - A step's sparse attention goes from 0.68 s to 0.41 s.
  - The same seed on the native kernel and on Triton's: same scene,
    framing and motion, details moved (15.2 dB). That is as far as
    MXFP8 is from bfloat16 (13-16 dB): four steps carry a 5e-5
    difference into a different sample of the same take.
  - The slots cost 2 GB a layout.
- **Tried and not kept** (on one B200, the fine pass at 90%):
  - by pointers, 64 keys a block: 17.7 ms; 128 keys a block: 26.8 ms;
  - the product transposed, for M = 128 GEMMs: 48 ms;
  - warp-specialized: 17.8 ms;
  - a Triton top-k: 1.7 ms, against torch's 1.0 ms;
  - two query tiles a program, the dense rows' K and V loaded once
    for both: 20.8 ms;
  - two neighbouring query tiles in one 128-row block over their
    picks' union: 501 TFLOPS dense against 385. In a real request,
    neighbours' picks share 38 of 66 tiles (a union of 94 of 132),
    which leaves that at break-even.

