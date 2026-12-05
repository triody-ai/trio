# Self-Forcing

[Self-Forcing](https://github.com/guandeh17/Self-Forcing) is Wan2.1-T2V-1.3B
distilled to make a video three latent frames at a time, each block in
four denoising steps over the keys and values of the blocks before it. A
video can be watched while it is made, and its prompt changed while it
plays. In cesium a block is a step of an autoregressive node, its keys
and values a page, and the video's frames a stream on a clock: every
block is due when it plays, 0.75 s apart at 16 fps.

What that gives a server:

- **A video's first frames come 0.40 s after it is asked for**, and it
  never stalls: the scheduler runs the block due soonest first, across every
  video.
- **Videos are batched** where the card has room: the blocks of several
  videos due at the same time are one step of the generator, side by side.
- **A video the card cannot keep on time is refused** (503, `late`)
  rather than slowing every video that is playing.
- **A new prompt steers the blocks after it**: the encoder makes a page of it,
  and the generator conditions each block on the newest page there is.
- **Memory a video holds is bounded**: the model attends over seven
  blocks, so a video keeps seven pages of keys and values however long
  it plays; the oldest is let go as the next is made.

## What you need

- **A GPU.** One H200 keeps one video at 16 fps, 832×480: its first
  frames come 0.40 s after it is asked for, and over thirty seconds no
  frame came after a player that started at the first would have shown
  it (`cesium bench self-forcing`, three runs). A second video is
  refused; the recipe (`cesium/cookbook/self-forcing/h200.toml`) sets
  one. Smaller cards were not measured.
- **The `self-forcing` extra:**

    ```bash
    pip install 'cesium-engine[self-forcing]'
    ```

- The weights of
  [`gdhe17/Self-Forcing`](https://huggingface.co/gdhe17/Self-Forcing)
  (the generator, 5.7 GB) and of
  [`Wan-AI/Wan2.1-T2V-1.3B-Diffusers`](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers)
  (its text encoder, umT5-XXL, and its VAE), downloaded on first use.

## Serve it

```bash
cesium serve gdhe17/Self-Forcing
```

The server makes one video to time a block before it says it is up: a
video's first block is due that long after it is asked for, and a
block's period more, for whatever round of other videos is under way.
The video plays from when its first block is sent, and every block after
is due by then.

## Use it

**With curl.** Ask for the video, then read its mp4, which plays as it is
made:

```bash
curl http://localhost:8000/v1/videos -H 'Content-Type: application/json' \
  -d '{"prompt": "A lighthouse at dusk, waves below.", "seconds": 10}'
# {"id": "5f0c...", "object": "video", "status": "queued", "progress": 0, "size": "832x480", ...}

curl http://localhost:8000/v1/videos/5f0c.../content -o lighthouse.mp4
```

While it plays, change what it shows:

```bash
curl http://localhost:8000/v1/videos/5f0c.../prompt -H 'Content-Type: application/json' \
  -d '{"prompt": "A lighthouse at night, in a storm."}'
```

**In a player.** The mp4 is fragmented a frame at a time, so a player
opened on the content URL starts with the first block:

```bash
ffplay http://localhost:8000/v1/videos/5f0c.../content
```

## Request parameters

Those of [`POST /v1/videos`](../serving/api.md#post-v1videos), and
[a prompt as it plays](../serving/api.md#self-forcing). What that page
leaves unsaid:

| Field | |
|---|---|
| `seconds` | As long as asked. The model was trained on five, and holds its window of seven blocks after that. |
| `size` | The server's (`cesium serve --size`), 832×480 by default. |
| `seed` | The noise of every block is a function of the seed, the block and the step, so a seed makes one video, alone or beside others. |

## How it was checked

Each stepper is held to diffusers or transformers on tiny random models,
token for token in float32 (`tests/models/test_self_forcing.py`): the
generator against Wan's transformer run over the whole video under the
mask the vendor's loop amounts to, past its window and across a change
of prompt; the decoder against the VAE's decode of the whole video. On
the real weights, `scripts/self_forcing_vendor.py` runs cesium and the
vendor's `CausalInferencePipeline` from the same noise and says how far
apart they are, a block at a time, from the same prompt states. In bf16
they are about as far apart as the vendor is from itself with another
attention kernel (FlashAttention-3 against SDPA): over four prompts the
first block's latents are 3.1% to 5.7% apart (4.4% on average), where the
vendor's two kernels are 2.7% to 4.5% (3.9%), and the seventh block 21% to
44%, where the vendor's are 18% to 48%. In float32 with TF32 off, at
160×96, the first block agrees to 1e-4 (72 dB of PSNR in its frames); the
blocks after it drift from that as any difference in a video made from its
own past does.

## Limits

- **One video an H200.** A block at a full window is 0.44 s of the
  generator and 0.16 s of the decoder, one after the other on the card:
  0.60 s a block for 0.75 s of video. Two videos are 0.76 s of the
  generator and 0.33 s of the decoder a block, 1.09 s: the generator's
  attention and GEMMs and the decoder's convolutions are bound by the
  card's arithmetic (a block is 243 TFLOP, 0.25 s at the H200's peak), so
  a batch saves little over the videos one after the other, and the
  decoder run beside the generator on a worker of its own takes from it
  what it gives. The vendor's own loop on the same card makes a block at
  a full window in 0.52 s and decodes it in 0.25 s: 0.77 s a block,
  slower than it plays.
- **A prompt plays within about a second and a half of being given.** A
  block after the first is made as late as it can be and still play on
  time: the scheduler holds it while the prompt can still change, so it is
  made of the newest prompt there is when it has to start, and its frames
  reach the player about half a second before they play at the median
  (0.94 s at most, over three thirty-second videos). A block already started is made of the prompt before. Until the
  scheduler has measured what it misses a block by (sixteen blocks of a
  server's first video), it holds none, and the blocks run ahead.
- **Prompts given faster than blocks are made are each encoded**, in
  turn, and each steers a block: the encoder does not skip to the newest.
- **One size a server**, `cesium serve --size WIDTHxHEIGHT` (832×480 by
  default, what the model was distilled at; any frame of whole 16-pixel
  patches), always at the model's 16 fps. Only 832×480 is checked against
  the vendor's loop.
