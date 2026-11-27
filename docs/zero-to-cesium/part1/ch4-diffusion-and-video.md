# Chapter 4 Diffusion and Video

Language models and speech models advance a position at a time. Images and video are generated another way: you start from a whole block of noise and denoise it into a picture step by step, and every step works on the whole image or the whole video. The number of steps is fixed in advance, and one step can cost seconds.

This chapter covers the basic principles of diffusion models, from images to video, and then what this way of generating means for an inference system. By the end you will see that diffusion models are very different from autoregressive ones, yet they sit naturally in one scheduler: a denoising step is a step, like a decode step or a vocoder step, and all of them go into the same timetable.

## 1 Learning objectives

After this chapter you will be able to:

1. Explain how a diffusion model generates an image from noise step by step, and what a latent space and a VAE are.
2. Describe the structure of a DiT, and explain why classifier-free guidance doubles the batch.
3. Explain what makes video dearer than images, and why the cost of a step grows faster than linearly with the length of the video.
4. Compare the inference shapes of diffusion and autoregressive models: steps, state and batching.
5. Explain how scheduling by step and playing while decoding shorten the wait for a video.

## 2 Denoising: from noise to an image

### 2.1 The intuition of diffusion

Add Gaussian noise to an image a little at a time, and after enough steps it becomes pure noise. A diffusion model learns the reverse: given a noisy image and the current noise level, it predicts the noise (or the direction from noise towards the image), and so removes a little of the noise. To generate, it starts from pure noise and denoises it over a number of steps until it has an image. [But how do AI images and videos actually work?](https://www.youtube.com/watch?v=iv-5mZ_9CPY), by 3Blue1Brown with Welch Labs, draws this process and is the fastest way to build the intuition.

The number of steps is the knob between quality and speed. The early DDPM took a thousand steps; DDIM brought that down to a few dozen. Flow matching and rectified flow teach the model a path from noise to image that is as straight as possible, and the straighter the path, the fewer steps it takes to travel. Common image and video models today use 30 to 50 steps; models with step distillation can get down to 4 steps or even 1. For the mathematics behind these methods, Lilian Weng's [What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) derives everything from DDPM through DDIM to latent diffusion; Sander Dieleman's [Perspectives on diffusion](https://sander.ai/2023/07/20/perspectives.html) looks at the same model as an autoencoder, an ODE, a flow and several other things, and after it you will see why the steps can be cut like this; Hugging Face's [The Annotated Diffusion Model](https://huggingface.co/blog/annotated-diffusion) writes one in PyTorch line by line.

### 2.2 Latent space and the VAE

Denoising directly in pixels is too dear: a 256×256 colour image has nearly 200,000 numbers. Modern diffusion models first use a **variational autoencoder** (VAE) to compress the image into a **latent space**, 8 times smaller in each of height and width, denoise there, and finally turn the result back into pixels with the VAE's decoder. For DiT-XL/2's 256×256 model, the latent is only 32×32×4 numbers.

So generating an image takes two models: the denoising network runs dozens of steps, and the VAE decoder runs once at the end. In cesium this is a pipeline of two nodes:

```text
dit                      -> dit.latents
vae      <- dit.latents  -> vae.image
outputs  vae.image
```

### 2.3 DiT

The first denoising networks were U-Nets. **DiT** (Diffusion Transformer) cuts the latent into small patches, treats each patch as a token, and processes them with a Transformer. The timestep and the condition (a class or a text) are injected into every layer through adaptive normalization (AdaLN). DiT showed that diffusion models, like language models, get better as they get bigger, and today's image and video models are nearly all variants of it.

Attention in a DiT has no causal mask: every patch looks at every patch. An important difference from a language model follows: **every step processes all the tokens again**, and there is no KV cache to reuse.

Most diffusion models also use **classifier-free guidance** (CFG): every step computes one prediction with the condition and one without, and extrapolates from the two by a coefficient so that the result follows the condition more closely. The price is twice the compute per step, which implementations usually pay by duplicating the batch.

## 3 Video

### 3.1 Spatio-temporal latents

A video is a stack of frames. A video VAE compresses in time as well as height and width, merging several frames into one latent frame. Even so, a video has a startling number of tokens: a few seconds of high-definition video is tens to hundreds of thousands of tokens once cut into patches, and every step's attention compares all of them in pairs, so its cost grows with the square of the number of tokens.

MiniMax-H3 is a video model that generates picture and sound together: 24 fps video with 32 kHz stereo, 5 to 15 seconds long, the latents of picture and sound generated together in one denoising process. cesium's bench gives its measured numbers (1344×768, 50 steps):

| | 5 s (124 frames) | 15 s (345 frames) |
|---|---|---|
| A step, four H200s | 1.44 s | 7.71 s |
| Prompt to mp4, one H200 | 331 s | |
| Prompt to mp4, four H200s | 73.9 s | 397.8 s |

The 15-second video has 2.8 times the frames of the 5-second one, but a step takes 5.4 times as long: half of the time is attention, and attention grows with the square of the length.

At a second or two a step, a model has to be spread over several cards. Video models commonly use **sequence parallelism**: the token sequence is split over several cards, and an all-to-all exchange before and after attention lets each card compute some of the attention heads. This is how cesium spreads H3's transformer and decoder over four cards.

### 3.2 Fewer steps, and streaming

With video this dear, cutting the steps is the most direct remedy. Step distillation distills a 50-step teacher into a 4-step student; FastH3, which FastVideo made for H3, is one such four-step student. Going further, CausVid and Self Forcing make the video model **causal**: it generates a segment at a time, later segments look only at earlier ones, and the earlier ones are kept in a KV cache, so a video can be played while it is generated, like speech. CausVid reports streaming generation at about 9 frames a second on one card.

This line of work brings video generation closer to autoregressive models. But most video models today (H3 among them) are still bidirectional: all the frames are denoised together, and decoding can start only when that is done.

## 4 The shape of diffusion inference

### 4.1 How it differs from autoregression

Put diffusion models next to the language and speech models of the previous chapter:

| | Autoregressive (LLM, talker) | Window (vocoder, codec) | Denoising (DiT, video) |
|---|---|---|---|
| How it advances | A position a step; the sample is the next step's input | A step takes some new positions, with the lookback | A fixed number of steps, each over the whole latent |
| Steps a session takes | Not known in advance: until an end token is sampled | Depends on how long the input is | Known in advance, say 50 |
| State per session | A KV cache that grows with the length | None, or very little | A latent of fixed size |
| When there is output | At every step | At every step | Only at the last step |

The three columns of this table are the only three ways a cesium stepper may advance: **autoregressive, window and denoising**. A stepper must be exactly one of them, and the scheduler advances it that way. Part II, Chapter 2 covers this.

Denoising has a batching property of its own: sessions in one batch can be at different timesteps, one at step 3 and another at step 40, and still be computed together, because each row carries its own timestep. This gives diffusion models continuous batching too: a session leaves when it is done and a new one can join at any time, at the granularity of one denoising step. vLLM-Omni's diffusion scheduler supports this kind of step-level continuous batching.

### 4.2 Scheduling by step

If a server makes one video at a time, and a long 10-second video comes in followed by an urgent short one, the short video has to wait until the long one is finished. Scheduling by step is different: at the end of every step it decides again what to compute next, and the urgent video can go ahead from the next step on.

cesium's bench has this experiment (four H200s, both videos 5 seconds and 50 steps): one video comes in, and 15 seconds later an urgent one that wants its mp4 within 90 seconds.

| | Urgent video's first step | Urgent video's latency | First video's mp4 out |
|---|---|---|---|
| One at a time | 61.1 s after it arrives | 137.2 s | 76.1 s |
| By deadline, a step at a time | 1.8 s after it arrives | 77.8 s | 151.3 s |

<div align="center">
    <img src="./images/4-1-scheduling-by-step.svg" alt="Timelines of one video at a time and of scheduling by step" width="800">
<p><em>Figure 1. Scheduling by step: the urgent video waits a step, not a video</em></p>
</div>

The urgent video waited one step instead of a whole video, and its mp4 was out within 90 seconds. The cards were never idle, so the first video came out when it would have if it had run second. It was late, but it was not urgent.

### 4.3 Playing while decoding

After denoising, the VAE still has to turn the latents into pixels, and decoding a video takes seconds of its own. If the whole video is decoded before it is handed to the client, the user waits those seconds too. cesium makes H3's decoder a window: each step decodes a clip and wraps it as a fragment of an mp4 that is handed over at once, and the client can start playing as soon as it has the first fragment. A 15-second video starts playing 8.2 seconds before it is whole.

This gives video a clock too: the first clip must start playing by some moment, and each clip after it must arrive before the one before it finishes playing. With a clock there are deadlines, and with deadlines the steps of an urgent video and of a long one go on the same timetable, where they can be compared for which goes first.

## 5 What diffusion asks of an inference system

| Requirement | From | What answers it in cesium |
|---|---|---|
| A way to advance by a fixed number of steps | Denoising | The manifest's `num_inference_steps` |
| Per-session state of fixed size, resident in device memory | The latent | State pages in the arena (`state_pages`); at the last step the pages are handed straight to the stream downstream |
| Sessions at different points batched together | Every row carries its own timestep | The scheduler counts steps for every row on its own |
| Reordering at the end of every step | An urgent video should not wait out a long one | Earliest deadline first, scheduled a step at a time |
| Decoding handed over as it goes | Decoding a video takes seconds | The decoder is a window |
| One model across several cards | A video step is too dear for one | The manifest says `parallel="sequence"` |

## 6 Summary and exercises

### 6.1 Summary

A diffusion model starts from noise and denoises over a fixed number of steps, in a latent space compressed by a VAE whose decoder finally turns the result into pixels. A DiT processes the latent's patches with a Transformer whose attention has no causal mask, so every step processes all the tokens; classifier-free guidance doubles each step's compute. Video is compressed in time as well, but its token count is still huge, the cost of a step grows faster than linearly with its length, and it needs sequence parallelism and step distillation. The inference shape of diffusion differs from autoregression: the number of steps is known, the state has a fixed size, only the last step produces output, and sessions at different points can be batched together. Scheduling by step means an urgent video does not wait out a long one, and making the decoder a window lets a video play while it is decoded, which gives video a clock and deadlines too.

### 6.2 Exercises

1. Why do diffusion models denoise in a latent space rather than directly in pixels?
2. Every DiT step processes all the tokens, with no KV cache to reuse. Why? And why can a causal video model (such as CausVid) use a KV cache?
3. A step of a 5-second video takes 1.44 s, and of a 15-second one 7.71 s. If attention is half of the 5-second step, try to explain this ratio.
4. Why can a session at step 3 and one at step 40 go into the same batch?
5. In the scheduling-by-step experiment, the first video's mp4 came out 75 seconds later. Why does that not mean the cards were used less?
6. Why can a bidirectional video model not be played while it is being denoised, yet can be while it is being decoded?

## References

- [Denoising Diffusion Probabilistic Models (Ho et al., 2020)](https://arxiv.org/abs/2006.11239)
- [Denoising Diffusion Implicit Models (Song et al., 2020)](https://arxiv.org/abs/2010.02502)
- [High-Resolution Image Synthesis with Latent Diffusion Models (Rombach et al., 2022)](https://arxiv.org/abs/2112.10752)
- [Classifier-Free Diffusion Guidance (Ho & Salimans, 2022)](https://arxiv.org/abs/2207.12598)
- [Scalable Diffusion Models with Transformers (DiT, Peebles & Xie, 2022)](https://arxiv.org/abs/2212.09748)
- [Flow Matching for Generative Modeling (Lipman et al., 2022)](https://arxiv.org/abs/2210.02747)
- [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow (Liu et al., 2022)](https://arxiv.org/abs/2209.03003)
- [From Slow Bidirectional to Fast Autoregressive Video Diffusion Models (CausVid, Yin et al., 2024)](https://arxiv.org/abs/2412.07772)
- [Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion (Huang et al., 2025)](https://arxiv.org/abs/2506.08009)
- [Fast Video Generation with Sliding Tile Attention (Zhang et al., 2025)](https://arxiv.org/abs/2502.04507)
- [cesium bench: measured results for MiniMax-H3](https://github.com/justkyriecai/cesium/tree/main/bench/results/h3)
- [3Blue1Brown × Welch Labs: But how do AI images and videos actually work? (video)](https://www.youtube.com/watch?v=iv-5mZ_9CPY)
- [Lilian Weng: What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)
- [Sander Dieleman: Perspectives on diffusion](https://sander.ai/2023/07/20/perspectives.html)
- [Hugging Face: The Annotated Diffusion Model](https://huggingface.co/blog/annotated-diffusion)
