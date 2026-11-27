---
title: zero-to-cesium
hide:
  - navigation
  - toc
---

<style>
  .z2c-hero { margin: 48px 0 64px; }
  .z2c-hero h1.z2c-name { margin: 0; font-size: 56px; font-weight: 700; line-height: 64px; letter-spacing: -0.4px; color: #3451b2; }
  .z2c-hero h1.z2c-name .headerlink { display: none; }
  .z2c-hero .z2c-text { margin: 0; font-size: 56px; font-weight: 700; line-height: 64px; letter-spacing: -0.4px; color: #3c3c43; }
  .z2c-hero .z2c-tagline { max-width: 576px; margin: 8px 0 0; padding-top: 12px; font-size: 24px; font-weight: 500; line-height: 36px; color: #67676c; }
  .z2c-hero .z2c-actions { display: flex; flex-wrap: wrap; gap: 12px; padding-top: 32px; }
  .z2c-hero .z2c-actions p { display: contents; }
  .z2c-hero .z2c-button { display: inline-block; padding: 0 20px; border-radius: 20px; line-height: 40px; font-size: 14px; font-weight: 600; background: #ebebef; color: #3c3c43; }
  .z2c-hero .z2c-button.brand { background: #3451b2; color: #fff; }
  .z2c-features { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin: 0 0 64px; }
  .z2c-feature { padding: 24px; border-radius: 12px; background: #f6f6f7; }
  .z2c-feature p { margin: 0; }
  .z2c-feature .z2c-title { font-size: 16px; font-weight: 600; line-height: 24px; color: #3c3c43; }
  .z2c-feature .z2c-details { padding-top: 8px; font-size: 14px; font-weight: 500; line-height: 24px; color: #67676c; }
  [data-md-color-scheme="slate"] .z2c-hero h1.z2c-name { color: #a8b1ff; }
  [data-md-color-scheme="slate"] .z2c-hero .z2c-text, [data-md-color-scheme="slate"] .z2c-feature .z2c-title { color: #dfdfd6; }
  [data-md-color-scheme="slate"] .z2c-hero .z2c-tagline, [data-md-color-scheme="slate"] .z2c-feature .z2c-details { color: #98989f; }
  [data-md-color-scheme="slate"] .z2c-hero .z2c-button { background: #32363f; color: #dfdfd6; }
  [data-md-color-scheme="slate"] .z2c-hero .z2c-button.brand { background: #3e63dd; color: #fff; }
  [data-md-color-scheme="slate"] .z2c-feature { background: #202127; }
  @media (max-width: 640px) { .z2c-hero h1.z2c-name, .z2c-hero .z2c-text { font-size: 32px; line-height: 40px; } .z2c-hero .z2c-tagline { font-size: 18px; line-height: 28px; } }
</style>

<div class="z2c-hero" markdown>

# zero-to-cesium { .z2c-name }

<p class="z2c-text">Build cesium from zero</p>

<p class="z2c-tagline">Start from one sentence, "the real world is streams with clocks": understand real-time inference, build a mini cesium by hand, and see where cesium differs from the engines before it</p>

<div class="z2c-actions" markdown>

[Start the course](part0/ethics-and-open-source.md){ .z2c-button .brand }
[cesium docs](../index.md){ .z2c-button }
[View on GitHub](https://github.com/justkyriecai/cesium){ .z2c-button }

</div>

</div>

<div class="z2c-features">
<div class="z2c-feature"><p class="z2c-title">Real-time inference</p><p class="z2c-details">Beyond prefill, decode and the KV cache there are sample rates, frames, denoising steps and control rates: what the inference of speech, video and embodied models each waits for</p></div>
<div class="z2c-feature"><p class="z2c-title">A design from one sentence</p><p class="z2c-details">Stream, stepper, page and pipeline: how four data structures follow from one sentence, and why the scheduler needs to know no model</p></div>
<div class="z2c-feature"><p class="z2c-title">An engine by hand</p><p class="z2c-details">A mini cesium in the Python standard library alone, which shows on a laptop how earliest-deadline-first differs from first-come-first-served</p></div>
<div class="z2c-feature"><p class="z2c-title">The real engine and the last generation</p><p class="z2c-details">Set beside vLLM-Omni and SGLang-Omni: the problem underneath that holds the last generation back, how cesium solves it, and where the numbers come from</p></div>
</div>

## What this course covers

Inference engines for large language models are mature. Continuous batching, a paged KV cache and prefix caching have been refined in vLLM and SGLang for years. But models no longer only write text. A spoken assistant turns text into sound, and the sound is played at 24 kHz, one sample after another. A full-duplex call hears a frame and speaks a frame every 80 ms. A video plays at its frame rate, and a robot moves at its control rate. These outputs have one thing in common: they have clocks, and a part that arrives late is of no use.

The last generation of engines was designed to finish a piece of text as soon as possible. For several models, it makes each model a stage engine of its own and joins the stages with connectors. cesium starts from somewhere else: the real world is streams with clocks. Four data structures follow from that sentence, and one scheduler sees the whole session and the clock of every stream, and orders the steps of every model by deadline.

This course walks through that idea from the beginning. Part I covers the basics of inference for each kind of model. Part II explains each concept, reads the real code, builds a mini cesium that runs, and finally compares it with the last generation point by point.

## Outline

**Part 0: Before you start**

| Lesson | What it covers |
|---|---|
| [0.1 Coding ethics and open source](part0/ethics-and-open-source.md) | Own your code, test each layer against its own oracle, measure before you change |
| [0.2 Your first cesium server](part0/your-first-cesium-server.md) | Install cesium, start a server, send the first request |

**Part I: Foundations** (concepts only, no GPU needed)

| Chapter | What it covers |
|---|---|
| [1 LLM inference](part1/ch1-llm-inference.md) | The Transformer, autoregression, prefill and decode, the KV cache, batching |
| [2 GPUs](part1/ch2-gpus.md) | Memory and bandwidth, the roofline, kernel launch overhead, CUDA graphs and streams |
| [3 Speech models and real-time speech](part1/ch3-speech-models-and-real-time-speech.md) | Sample rates and frames, neural codecs, TTS, Thinker-Talker, full duplex |
| [4 Diffusion and video](part1/ch4-diffusion-and-video.md) | Denoising steps, DiT, VAE, the time axis of a video |
| [5 Embodied AI and control loops](part1/ch5-embodied-ai-and-control-loops.md) | VLA, action chunks, control rates, loops at several rates |
| [6 Benchmarks](part1/ch6-benchmarks.md) | TTFT, TPOT, RTF, first audio, and "late" and "capacity" |

**Part II: Build a mini cesium** (concepts first, then the code)

| Chapter | What it covers |
|---|---|
| [1 What a real-time engine looks like](part2/ch1-what-a-real-time-engine-looks-like.md) | Where the last generation gets stuck, one sentence and four data structures, a map of the repository |
| [2 Four data structures](part2/ch2-four-data-structures.md) · [code](part2/ch2-four-data-structures-code.md) | Streams and clocks, steppers, pages, pipelines |
| [3 A session's journey](part2/ch3-a-sessions-journey.md) · [code](part2/ch3-a-sessions-journey-code.md) | From an HTTP request to a stretch of sound played out |
| [4 Clocks and scheduling](part2/ch4-clocks-and-scheduling.md) · [code](part2/ch4-clocks-and-scheduling-code.md) | Deadlines inherited upstream, EDF, holding a batch, the cost model |
| [5 Pages and memory](part2/ch5-pages-and-memory.md) · [code](part2/ch5-pages-and-memory-code.md) | One arena for every model, prefix caching, preemption |
| [6 The door, barge-in and full duplex](part2/ch6-the-door-barge-in-and-full-duplex.md) · [code](part2/ch6-the-door-barge-in-and-full-duplex-code.md) | Admission, rolling back on truncation, how a call stays on time |
| [7 Build mini cesium](part2/ch7-build-mini-cesium.md) | Put the parts together and run three experiments |
| [8 Against vLLM-Omni and SGLang-Omni](part2/ch8-against-vllm-omni-and-sglang-omni.md) | The last generation's problems, cesium's answers, and what is still missing |

## How to read it

What you need first: you can read Python, and you know that a neural network is, roughly, matrix multiplications stacked up. You do not need to write Rust; every piece of Rust in Part II is explained as it comes.

Each chapter of Part I can be read on its own. A reader who already knows LLM inference can skip chapters 1 and 2 and start at chapter 3. Part II is read in order: the code of each chapter adds a part to the mini cesium of the chapter before. The code you build is one file, [`mini_cesium.py`](code/mini_cesium.py). It uses only the standard library and runs on Python 3.9 or later. It begins with `from __future__ import annotations`, which is what lets the excerpts in the text write `int | None`; add that line too when you write your own from scratch.

The course is laid out after Datawhale's [zero-to-sglang](https://zero-to-sglang.datawhale.cc/ch/). For LLM inference itself in more detail, such as how continuous batching, a paged KV cache and RadixAttention are implemented, that course is a good companion.

Everything this course says about cesium is held to the code on the `main` branch. Where the code and the text disagree, the code is right, and an issue that points it out is welcome.
