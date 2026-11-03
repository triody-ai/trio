# MiniMax-H3: one H200 and four

One t2va video, 1344×768, 124 frames at 24 fps with 32 kHz stereo, the
full 50 steps (49 forwards), the same prompt (`bench/h3/violinist.txt`,
207 tokens) and seed on both, on Modal:

```bash
modal run scripts/modal_h3.py --prompt "$(cat bench/h3/violinist.txt)"            # one H200
modal run scripts/modal_h3.py --prompt "$(cat bench/h3/violinist.txt)" --gpus 4   # four
```

On four, the transformer is split over all of them (Ulysses: each card a
run of the 38k rows, heads traded around attention); the encoder and the
decoder run once a video, on the first card. `runs.json` holds every
number below.

| | one H200 | four H200s | |
|---|---:|---:|---|
| load | 40.0 s | 53.4 s | four workers and NCCL; the transformer still read from disk once |
| encoder | 3.6 s | 3.2 s | almost all Triton compiling |
| a step, after the first | 6.46 s | 1.76 s | 3.67x, 92% of four |
| the first step | 7.8 s | 5.6 s | cuDNN plans, NCCL communicators |
| decoder | 9.5 s | 9.6 s | on the first card, not split |
| prompt to mp4 | 331 s | 103 s | 3.2x |
| cost of the run | $0.54 | $0.91 | |

The video is the one card's: frames differ by 1.41/255 on average (one
card against itself differs by 1.30, the video VAE's decode is not
deterministic), 0.01% of pixels by more than 16, and the audio's
correlation is 1.0.

A quarter of a one-card step is 1.62 s; the other 0.14 s are the
all-to-all before and after every attention (about 20 GB a card a step
over NVLink) and the broadcast and gather around each step. What is left
of the whole is the decoder, now 9% of it, then overlapping the
all-to-all with compute, then the attention kernel on one card.
