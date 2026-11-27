# MiniMax-H3 benchmarks

These are the benchmark runs of MiniMax-H3 on cesium: one t2va video on one
and on four H200s, an urgent request and short requests behind a long one, a
15-second video, the fl2va and ref2va tasks, and FastH3 drafts on B200s.

Unless a section says otherwise, every run makes the same t2va video:
1344×768, 124 frames at 24 fps with 32 kHz stereo audio, the full 50 steps
(49 transformer forwards), the same prompt (`bench/h3/violinist.txt`, 207
tokens) and the same seed (0). All runs are on Modal:

```bash
modal run scripts/modal_h3.py::main --prompt "$(cat bench/h3/violinist.txt)"            # one H200
modal run scripts/modal_h3.py::main --prompt "$(cat bench/h3/violinist.txt)" --gpus 4   # four H200s
modal run scripts/modal_h3.py::urgent --prompt "$(cat bench/h3/violinist.txt)"          # an urgent video behind a long one
modal run scripts/modal_h3.py::mixed --prompt "$(cat bench/h3/violinist.txt)"           # short videos behind a long one, then a 15 s video
```

| File | What it holds |
|---|---|
| `runs.json` | every number of the one-card and four-card runs, the profiled step, the video comparisons and the urgent run's summary |
| `urgent.json` | every batch of the urgent run |
| `mixed.json` | every clip and batch of the mixed-length runs, and the six-step 15 s video |
| `tasks/` | the fl2va and ref2va runs, and the 50-step 15 s video |
| `fasth3/` | the FastH3 runs |

## Four H200s: 73.9 s, against SGLang's 75.10 s

SGLang's official time for the same video on the same four cards (t2va,
1344×768, 124 frames, 50 steps, exact mode) is 75.10 s
([cookbook](https://docs.sglang.io/cookbook/diffusion/MiniMax/MiniMax-H3)).
cesium takes 73.9 s from the prompt in to the mp4 out.

The table has three runs: one H200, the first four-card run, and the current
four-card run (commit 714f8ca). "A step" is the mean of the 48 steps after the
first; `runs.json`'s `step_s` is the mean of all 49 forwards (6.49 s and
1.84 s for the first two runs).

| | one H200 | four H200s, first run | four H200s, now | what changed |
|---|---:|---:|---:|---|
| encoder | 3.6 s | 3.2 s | 0.07 s | warmed at bind on a prompt of each length the attention kernel distinguishes |
| a step | 6.46 s | 1.76 s | 1.44 s | FlashAttention-3; fused elementwise passes; all-to-all overlapped with attention |
| the first step | 7.8 s | 5.6 s | 1.61 s | the transformer is warmed at bind |
| decoder | 9.5 s | 9.6 s | 3.5 s | its tiles are shared over the four cards; warmed on a whole video |
| prompt to mp4 | 331 s | 103 s | **73.9 s** | |
| load | 40.0 s | 53.4 s | 76.7 s | the warm-ups moved here |
| cost of the run | $0.54 | $0.91 | $0.94 | |

### Where a four-card step goes

Kernel time on one card for one profiled step. A profiled step runs about
0.2 s slower than the others, and the all-to-all time includes waiting for
the other cards.

| | before | after |
|---|---:|---:|
| attention (FlashAttention-3) | 0.739 s | 0.787 s |
| GEMMs | 0.491 s | 0.519 s |
| elementwise passes | 0.216 s | 0.061 s |
| all-to-all | 0.118 s | 0.144 s, mostly overlapped with attention |
| the step | 1.783 s | 1.683 s |

- **Elementwise passes, 0.216 s to 0.061 s.** diffusers runs one pass per
  operation. Three Triton kernels each do the same work in one read and one
  write: the AdaLN norm and modulation; the gated residual; and q and k normed
  and rotated, written together with v into the buffer NCCL sends from. They
  round wherever diffusers' passes write to memory, so the results are
  bit-identical.
- **All-to-all overlapped with attention.** Each card's 14 heads are split
  into two parts of 7. At bind, each block's q, k and v rows are laid out one
  part at a time. Part 1 is projected while part 0's rows are in transit, part
  0 attends while part 1's rows are in transit, and part 1 attends while part
  0's output is sent back.
- **Decoder, 9.6 s to 3.5 s.** The decoder could already share its tiles over
  a group of cards, but the command bound it to one card.
- Attention and GEMMs both came out 6% slower on the second machine. Because
  the slowdown is the same for both, it is the node's clocks, not the work.

### The output against the earlier four-card video

The video shows the same scene and camera as the earlier four-card video
(cuDNN attention), but the pixels differ: by 7.81/255 on average, with 12% of
pixels off by more than 16, and the audio correlates at 0.93. FlashAttention-3
alone made the difference 9.52/255, and the fused passes kept it there. A
different order of additions, carried through 49 bfloat16 steps, moves the
motion details. The last two changes moved the video by 0.76/255, which is
less than the video VAE's own nondeterminism.

The first four-card run against the one-card run: 1.41/255 mean frame
difference, 0.01% of pixels off by more than 16, audio correlation 1.0. The
one-card run against itself differs by 1.30/255.

## An urgent video behind a long one

A long video arrives at 0 s. At 15 s an urgent video arrives that wants its
mp4 within 90 s (`bench/h3/urgent.py`). cesium's scheduler chooses one step at
a time, earliest deadline first, so the urgent video's steps run ahead of the
long video's from the next step on. A server that runs each request to the
end makes the urgent video wait for the whole first video.

| | urgent: first step after | urgent: mp4 out | urgent: latency | long: mp4 out |
|---|---:|---:|---:|---:|
| cesium, one step at a time | 1.8 s | 92.8 s | **77.8 s** | 151.3 s |
| one request at a time | 61.1 s | 152.2 s | 137.2 s | 76.1 s |

- The urgent video waits one step instead of one video. It starts about 35
  times sooner (1.75 s against 61.1 s) and finishes 1.76 times sooner, inside
  its 90 s.
- The cards are never idle, so the long video finishes when it would have if
  it had run second.
- "One request at a time" is computed from this build's single video (76.1 s,
  before the warm-ups moved to load), run twice in sequence.

Measured at commit 28a3433. Cost: $1.65.

## Short videos behind a long one

On four H200s (`bench/h3/mixed.py`), a 10 s video arrives at 0 s, a 5 s video
at 5 s, and another 5 s video at 10 s. Each video wants its first clip within
six times its length of arriving, and each following clip one second after the
previous one; that is the clock its deadline gives it.

Both runs use one engine. In the first, without deadlines, each stage takes
the oldest request's step first, like a server that serves requests in
arrival order. The second run uses deadlines. Both run 6 steps instead of 50
to fit the budget. A step takes the same time it would at 50 steps: 1.42 s
for a 5 s video and 4.19 s for a 10 s video.

| | short videos: start playing | short videos: whole | long video: whole | on time | last mp4 out |
|---|---:|---:|---:|---:|---:|
| arrival order | 36.1 s | 38.7 s | 41.5 s | 1 of 3 | 47.7 s |
| by deadline, one step at a time | **20.4 s** | 33.0 s | 47.8 s | **3 of 3** | 47.8 s |

The short-video columns are means over the two short videos, from their
arrival.

- **The short videos start playing 1.77 times sooner and are on time.**
  Their transformer steps run ahead of the long video's from its next step on
  (the wait is that step, 4.2 s). The long video finishes 6.3 s later and is
  still on time. The cards are never idle, so the last mp4 is out at the same
  time.
- **They are not as early as they could be.** Each stage keeps its own order.
  Once the short videos' transformer steps were done, the transformer ran the
  long video's next step (4.2 s), and the first short video's last two clips
  waited behind it on the same cards. Those clips had slack and were on time,
  but a scheduler that ordered a card's work across stages would have
  finished that video about 9 s sooner. That is the next change.

## Fifteen seconds

The longest video MiniMax-H3 makes with its official defaults is 345 frames
(14.4 s) at 1344×768 with 32 kHz stereo. It ran twice on four H200s: at six
steps on the engine of the previous section, beside the 5 s and 10 s videos
(`mixed.json`), and alone at the full 50 steps (`tasks/h200-15s-ref2va.json`).

| | 5 s | 10 s | 15 s | 15 s, 50 steps |
|---|---:|---:|---:|---:|
| frames | 124 | 243 | 345 | 345 |
| a step | 1.42 s | 4.19 s | 7.71 s | 7.93 s |
| decoder, all clips | 3.1 s | 6.2 s | 8.7 s | 9.0 s |
| first bytes of the mp4 | | | 39.5 s | **389.6 s** |
| the whole mp4 | | | 47.4 s | **397.8 s** |

- A 15 s step takes 5.4 times as long as a 5 s step for 2.8 times the frames.
  Half of the 5 s step is attention, which grows with the square of the
  sequence length.
- The 15 s video fits beside a whole transformer on each card, and the encoder
  on the first card. The arena takes 0.9 of each card and the activations use
  the rest.
- The mp4 starts playing 8.2 s before it is whole.
- The six-step run's step times predicted 387 s for fifty steps; the run took
  397.8 s. The later machine's steps were 3% slower on the same work, which is
  that node's clocks.

The six-step run was measured on the engine of commit 67560e7 and cost $1.29.
Its clip times come from the run's batches, which the bench records itself as
of commit e77bdc8. The fifty-step run used the same engine code. It was
started with `modal run scripts/modal_h3.py::tasks --which t2va-15s,ref2va
--steps 50 --ref-steps 6 --gpu H200:4` and ran ref2va (next section) in the
same container. Cost: $3.33.

## fl2va and ref2va

```bash
modal run scripts/modal_h3.py::tasks --video h3-final.mp4   # fl2va and ref2va, conditioned on that video
```

fl2va uses the video's first and last frames as keyframes. ref2va uses the
video's middle frame as Picture 1 and its first four seconds of sound as
Audio 1, on `transformer_ref`. A reference picture is read at a 2048-pixel
short edge, which gives 7,168 tokens and as many condition rows, so ref2va's
sequence is 53k rows against fl2va's 43k and t2va's 38k.

### Two B200s, 50 steps

Four H200s were not available, so the first run was on two B200s, which have
no FlashAttention-3 and use cuDNN attention (`tasks/tasks.json`).

| | prompt tokens | vision | encoder | a step | VAEs, both ways | prompt to mp4 |
|---|---:|---:|---:|---:|---:|---:|
| fl2va, a first and a last keyframe | 2,239 | 0.11 s | 0.13 s | 1.82 s | 3.8 s | 93.8 s |
| ref2va, a picture and a sound | 7,218 | 0.52 s | 0.47 s | 2.60 s | 4.6 s | 134.1 s |

fl2va's first and last frames match its keyframes to 4.2/255 and 3.3/255 on
average. ref2va shows the man from the picture on the same rain-wet street, in
a new shot.

### Four H200s, 6 steps

Later, four H200s were available, and fl2va and ref2va ran on them at six
steps to fit the budget (`tasks/fl2va-h200.json`,
`tasks/h200-15s-ref2va.json`). The B200 rows are repeated for comparison.

| | a step | vision | encoder | conditioner | decoder | first bytes | whole, 6 steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| fl2va, two B200s, cuDNN | 1.82 s | 0.11 s | 0.13 s | | | | |
| fl2va, four H200s, FlashAttention-3 | **1.70 s** | 0.18 s | 0.22 s | 0.44 s | 3.4 s | 10.0 s | 12.8 s |
| ref2va, two B200s, cuDNN | 2.60 s | 0.52 s | 0.47 s | | | | |
| ref2va, four H200s, FlashAttention-3 | **2.46 s** | 0.74 s | 0.78 s | 1.63 s | 3.6 s | 16.2 s | 19.3 s |

- At 50 steps, the step times give about 87 s from prompt to mp4 for fl2va and
  128 s for ref2va, against the B200s' 93.8 s and 134.1 s. These are
  estimates; the 50-step runs were not made on H200s.
- The vision tower, the encoder and the conditioner run on one card, and a
  B200 is faster than an H200 there.
- The six-step fl2va video's first and last frames still match its keyframes,
  to 4.9/255 and 3.4/255. The six-step ref2va video shows the same man on the
  same street.
- The fl2va run cost $0.74.

## FastH3: four drafts at once

FastH3 is FastVideo's four-step student of the t2va transformer. A request for
several draws reads the prompt once; draw i uses seed + i, and each draw is
its own mp4 (`cesium generate --fasth3 --draws 4`, or `POST /v1/videos` with
`n`). These runs are on B200s, with the student's own weights, at 1344×768,
124 frames and 32 kHz stereo.

```bash
modal run scripts/modal_h3.py::fasth3 --prompt "$(cat bench/h3/violinist.txt)"       # one B200
modal run scripts/modal_h3.py::fasth3_four --prompt "$(cat bench/h3/violinist.txt)"  # four B200s, one draft per card
```

| | first bytes | every mp4 out |
|---|---:|---:|
| one draft, one B200 | 12.6 s | 16.6 s |
| 4 drafts, one B200 | 15.5 s | 66.6 s |
| **4 drafts, four B200s, one draft per card** | **13.2 s** | **16.0 s** |

- A draft is 4 steps of 2.9-3.0 s, 3.4 s of decoding (7 clips of 0.48 s) and
  0.02 s of encoder.
- Four drafts on four cards finish when one does. The cards run side by side
  (`--split rows`): each card runs one draft's steps, decode and mp4, and the
  cards exchange nothing during a forward. A step of the four takes 3.0 s,
  against 2.9 s for one.
- That is 16 card-seconds per draft, or $0.11 for the four at Modal's $6.25
  per card-hour.
- vLLM-Omni's FastH3 makes one draft at a time, in 4.4-4.6 s on 8×B300. Four
  drafts take it about 18 s on twice the cards: 35 B300-seconds per draft.
- Each seed gives a different take. `one-b200.json` and `four-b200.json` have
  every number.

What made it fast:

- **The student's own weights.** The adapter's rank-64 pairs approximate the
  student's weights with an error of 0.13-0.65 of the edit; its full-rank
  diffs match to rounding. cesium loads the student's weights directly.
- **The decoder, 4.8 s to 3.4 s per draft** (`decoder-b200.json`). In the
  profile, GEMMs were 23% of a clip and attention 14%; the concatenations and
  float32 passes around the attention were 60%. Two changes fixed that:
  - A clip's tiles are decoded one row at a time, as one batch of 7.
  - The VAE's attention uses the DiT's fused pass (`qkv_heads`).

  A clip went from 0.724 s to 0.421 s, with frames within 0.003 of diffusers'
  on a scale of 0.79. x264 encodes each clip behind the decoder on its own
  thread, at 0.12-0.2 s a clip, hidden under the decode.
- **The prefix.** The encoder runs once for all four drafts.
- **A bug the bench caught.** At first a launch took only one draw, because
  H3's manifest said a launch is one token. Four cards then made four drafts in
  60 s on one card's worth of steps (`four-b200-one-row-a-launch.json`). The
  fix lets a launch take every draw's row, and the test now counts launches.

Not done:

- **Cache-DiT.** Between FastH3's steps, the residual after the first four
  blocks changes by 17-24%, while DBCache reuses only below 5-12%, and the
  residual it would reuse changes by 57-91%. Four large steps leave nothing to
  reuse.
- **VSA** (the sparse-attention variant) and **FP8**: planned at the time;
  both are now done, in the next section.

Measured at commit 7a491e2. This round's sessions cost $3.84: the downloads,
two decoder probes, one B200 run, and two runs on four B200s.

### One draft at a time on one B200

A viewer watches one draft after another, so what matters is how soon one
draft plays (`modal_h3.py::single`, `single-b200-*.json`). Each row adds a
change to the row above it.

| one draft, one B200 | a step | decoder | first bytes | whole mp4 |
|---|---:|---:|---:|---:|
| at first | 2.94 s | 4.8 s | 12.6 s | 16.6 s |
| decoder rows and fused attention, FlashAttention-4, the first clip at once | 2.80 s | 3.4 s | 11.9 s | 14.7 s |
| the VAE's blocks fused | 2.83 s | 2.5-2.7 s | 11.9 s | 13.8-14.1 s |
| GEMMs in FP8 (`--fp8`) | 2.57 s | 2.7 s | 10.9 s | 13.05 s |
| the VSA student, attending sparsely (`--variant vsa-datafree`), bfloat16 | 2.18 s | 2.65 s | 9.32 s | 11.4 s |
| the VSA student and FP8 | 1.91 s | 2.7 s | 8.28 s | 10.38 s |
| and MXFP8 (one scale per block of 32, on Blackwell) | 1.70 s | 2.5 s | 7.31 s | 9.31 s |
| the next block's QK under this block's softmax, the dense queries on FA4, MX written by the passes before the GEMMs | 1.62 s | 2.5 s | 7.01 s | 9.04 s |
| and VSA's top-k in Triton | 1.58 s | 2.5 s | 6.83 s | 8.85 s |
| the MLP's GEMMs in NVFP4 (`--fp4`, opt-in per draft) | 1.44 s | 2.5 s | 6.26 s | 8.29 s |
| and the VAE's residuals in one pass: MXFP8 | 1.56 s | 2.4 s | 6.78 s | 8.70 s |
| and the VAE's residuals in one pass: NVFP4 MLP | 1.41 s | 2.5 s | 6.23 s | 8.14 s |
| **the fine pass on FastVideo's native sm_100a kernel: MXFP8** | **1.34 s** | 2.55 s | **5.93 s** | **7.92 s** |
| **the fine pass on FastVideo's native sm_100a kernel: NVFP4 MLP** | **1.20 s** | 2.55 s | **5.41 s** | **7.37 s** |

The notes below follow the table's order.

- **Where a bfloat16 step goes.** A step is 2.83 s: attention 1.62 s, GEMMs
  1.04 s, cesium's fused passes 0.18 s. In the FP8 step, attention is 64%.
- **FlashAttention-4** (`flash-attn-4`, on compute capability 10) runs at
  1,347 TFLOPS at H3's 38k rows and 56 heads, against 1,216 for cuDNN and 407
  for PyTorch's FlashAttention path. Its output is within 1.6e-5 of cuDNN's.
- **FP8 GEMMs.** Weights are quantized per row at bind, and activations per
  row by a one-pass Triton kernel. The first attempt quantized with torch ops
  and made the step slower (2.99 s): the GEMMs saved 0.39 s, and the abs,
  amax, divide, clamp and cast passes cost 0.64 s
  (`single-b200-fp8-unfused-quantize.json`). The fused quantizer costs 52 ms a
  step, and the GEMMs take 0.67 s against 1.04 s (`single-b200-fp8.json`).
- **What FP8 changes.** Against bfloat16 on the same seed, it gives the same
  take: the same scene, framing, camera path and man, with fine details moved.
  Pixel metrics count that as a large difference: 25.9/255 mean difference
  and 16 dB PSNR. FP8 is opt-in.
- **Not taken: FP8 attention.** FlashAttention-4 accepts float8 inputs on
  SM100, but its own notes call that support bring-up, and post-hoc FP8
  attention is where vLLM measured LPIPS 0.37 for H3.
- **VSA** (`single-b200-vsa.json`). FastVideo's VSA-DataFree student was
  trained to attend in tiles of 64 rows. A video query tile attends to the
  text and audio rows and to the 66 of the video's 660 tiles that its pooled
  scores rank highest. A per-row gate adds an attention over every tile's
  mean. That is 11.5% of full attention's work. cesium puts the rows in tile
  order once, at the embedding, and back in row order at the output heads.
  Every op in between except attention is per row, so nothing is padded or
  gathered per layer. Against FastVideo's backend ported line for line, the
  order, the picks and a whole forward match. The fine pass is a Triton kernel
  that reads tiles by TMA: 14.7 ms a layer, against 34 ms for
  FlashAttention-4 over every row. With every tile kept, it equals full
  attention to a mean of 1.6e-5.
- **Where a VSA and FP8 step goes**: sparse attention 0.89 s, GEMMs 0.72 s
  (the gate is a fourth part of the qkv GEMM), everything else 0.3 s. The fine
  pass runs at 321 TFLOPS over the work it does, against FlashAttention-4's
  1,280 over all of it. A kernel at FA4's rate would bring the sparse
  attention to about 0.25 s a step; that is the remaining gap.
- **What VSA's FP8 changes**: the same take (a man playing the violin on a wet
  street at night, the same push-in), with details such as the case's lining
  and the shop signs moved. Against its bfloat16 run that is 37/255 and
  13.3 dB, further than the dense student's 25.9/255 and 16 dB. The top-k is
  discrete, so small differences pick other tiles.
- **MXFP8** (`single-b200-vsa-mx.json`). On compute capability 10, `--fp8`
  quantizes weights and activations with a power-of-two scale (e8m0) per 32
  values along K, in one Triton pass that writes the scales where cuBLAS reads
  them. cuBLAS's block-scaled GEMMs run H3's four shapes at 2.47-2.83 PFLOPS,
  against 1.94-2.22 with one scale per row, at the same error. A step's GEMMs
  go from 0.72 s to 0.57 s. The take is the same, and closer to bfloat16 than
  with one scale per row (32.2/255, 14.1 dB).
- **Lookahead** (`single-b200-vsa-r3.json`). Compiled for sm100, the first
  kernel ran each block in series: wait for QK, softmax, the accumulator's
  TMEM round trip, PV, then the next QK. The tensor cores sat idle during
  every softmax. Issuing the next block's QK before this block's softmax, in
  one loop over the dense rows and the picks, takes the fine pass from 14.7 ms
  to 12.3 ms at 90% sparsity, and from 385 to 441 TFLOPS with every tile kept.
  - Dropped: rescaling the accumulator only when a row's max grows by 2^8 (as
    FlashAttention-4 does), and fixing each row's reference max once. The
    compiler hoists the round trip out of the branch, and without the round
    trip it was no faster: the serial QK → softmax → PV chain was the
    bottleneck.
  - Dropped: pipelining the pick → tile start → TMA chain two blocks ahead.
    It was slower (20.5 ms), because the compiler stopped double-buffering K
    and V. Sorting the picks changed nothing.
- **Dense queries on FlashAttention-4**: the text and audio rows' queries
  attend to every row, and FA4 takes them as heads-first views without a
  copy: 52 ms a step.
- **MX written by the passes before the GEMMs**: the modulated norm and
  SwiGLU write MXFP8 directly, with codes and scales identical to quantizing
  their output. That saved 19 ms a step, less than hoped: with one row per
  program, these kernels have a lot of work each.
- **VSA's top-k in Triton** (`single-b200-vsa-fp4.json`): the 66th highest
  score of each row is found by a binary search on the scores' bits, 32
  rounds of compare and count, with no sort. It takes 0.43 ms a layer against
  torch's 0.85 ms and picks the same tiles.
- **NVFP4 for the MLP** (`--fp4`; `fp4-quality-b200.json`).
  - cuBLAS's NVFP4 GEMMs (E2M1, one e4m3 scale per 16 values) run H3's shapes
    at 4.2-6.0 PFLOPS against MXFP8's 2.5-2.8, with an error of 0.134 against
    0.038 on random data.
  - With all four GEMMs in NVFP4, the same seed stays clean but drifts: the
    coat turns green and the light changes. With only the MLP's two GEMMs in
    NVFP4, the scene, framing and man are MXFP8's with details moved
    (37.5/255 against MXFP8, about as far as MXFP8 is from bfloat16), and the
    audio is no noisier. So the option covers the MLP only.
  - The modulated norm and SwiGLU write NVFP4 directly. Activations need no
    tensor scale: their block scales go to e4m3 directly, and blocks past
    6 × 448 saturate. The weight's tensor scale is applied by the kernel that
    reads the GEMM's output: ff1's by the SwiGLU, ff2's by the residual add.
    So no pass is added.
  - E2M1 rounding uses Blackwell's own `cvt.rn.satfinite.e2m1x2.f32`
    instruction, two values per byte in one instruction. Doing it with seven
    compares per value made the SwiGLU 2x slower.
  - A step's GEMMs go from 0.58 s to 0.45 s.
- **The VAE's residuals** (`single-b200-vsa-final.json`): each float32
  residual update `h + y * scale` used torch's addcmul, which promotes a
  bfloat16 y element by element at a fifth of the bandwidth (38.8 ms a clip).
  One Triton pass does it in 10.9 ms, and a clip decodes in 0.299 s against
  0.316 s.
- **Tried and not kept**:
  - `qkv_heads` with one tile per program, writing the tiles' means as it
    goes: slower than the two passes it replaced.
  - Gathering 128 keys per iteration by TMA gather4: 31.5 ms against 12.1 ms.
  - The head dimension split over two programs, so that four programs fit in
    an SM's TMEM: 19.9 ms; computing QK twice cost more than the occupancy
    gained.
  - The fine pass writing the o projection's MXFP8 input itself: the separate
    quantize was saved, but the kernel was 5% slower.
  - The VAE's GEMMs in MXFP8: slower at its shapes (0.332 s a clip), and
    32.4 dB from bfloat16's frames.
- **Where a step goes now** (NVFP4, the native fine pass): GEMMs 0.46 s,
  sparse attention 0.41 s, the rest 0.32 s, 1.19 s in all. The floor on one
  B200 is about 0.7 s:
  - the sparse attention's 0.24 PFLOP a step at FA4's rate is 0.19 s;
  - the GEMMs' 1.6 PFLOP is 0.36 s at FP8 peak, and less in NVFP4;
  - the passes over memory take about 0.15 s at full bandwidth.

  The fine pass no longer holds most of the gap; the rest is spread out. The
  native kernel runs at about 590 TFLOPS against FA4's 1,280: it gathers the
  picks, and its 64-row tile is half of FA4's. The memory passes take twice
  their bandwidth time: `_qkv_slots` 74 ms, the norms 64 ms, SwiGLU 50 ms, the
  slots' means 36 ms. The GEMMs are near peak. Before the native kernel,
  Triton's M = 64 MMAs, two CTAs per SM (limited by TMEM) and the serial QK →
  softmax → PV chain held the fine pass at about 400 TFLOPS.
- **The native fine pass** (`single-b200-vsa-native.json`,
  `cesium.kernels.native`). FastVideo ships its own Blackwell VSA forward
  (fastvideo-kernel 0.3.5, `block_sparse_sm100a.cu`, Apache-2.0): each CTA
  takes a pair of 64-row query tiles, each over its own key tiles,
  warp-specialized on tcgen05. `build_native_vsa` builds it against torch 2.8
  into the Modal Volume.
  - At H3's sequence length it takes 6.96 ms a layer, dense queries included,
    against 12.87 ms for the Triton pass plus FA4's dense rows (mean absolute
    difference 5.1e-5).
  - It reads q, k and v in 64-row slots, heads first, with a tile's rows from
    the start of its slot. The `qkv_heads` pass writes the slots directly;
    scattering them in torch took 4 ms a layer. The tiles' means are computed
    from the slots, and one pass puts the output back in row order and adds
    the gate times the compressed attention.
  - A step's sparse attention goes from 0.68 s to 0.41 s.
  - The same seed on the native kernel and on the Triton kernel gives the
    same scene, framing and motion, with details moved (15.2 dB). That is as
    far as MXFP8 is from bfloat16 (13-16 dB): four steps carry a 5e-5
    difference into a different sample of the same take.
  - The slots cost 2 GB per layout.
- **Tried and not kept in the first VSA round** (commit d03c61a, on one B200,
  the Triton fine pass at 90% sparsity):
  - by pointers, 64 keys a block: 17.7 ms; 128 keys a block: 26.8 ms;
  - the product transposed, for M = 128 GEMMs: 48 ms;
  - warp-specialized: 17.8 ms;
  - a Triton top-k (an earlier one than the binary search above): 1.7 ms,
    against torch's 1.0 ms;
  - two query tiles per program, loading the dense rows' K and V once for
    both: 20.8 ms;
  - two neighbouring query tiles in one 128-row block over the union of their
    picks: 501 TFLOPS dense against 385. In a real request, neighbours' picks
    share 38 of 66 tiles (a union of 94 of 132), which makes that break-even.
