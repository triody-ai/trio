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

<p class="z2c-text">从零手搓 cesium</p>

<p class="z2c-tagline">从「真实世界是带时钟的流」这一句话出发，读懂实时推理，手搓一个 mini-cesium，再看清 cesium 和上一代推理引擎差在哪里</p>

<div class="z2c-actions" markdown>

[开始学习](part0/ethics-and-open-source.md){ .z2c-button .brand }
[cesium 文档](../index.md){ .z2c-button }
[查看 GitHub](https://github.com/justkyriecai/cesium){ .z2c-button }

</div>

</div>

<div class="z2c-features">
<div class="z2c-feature"><p class="z2c-title">读懂实时推理</p><p class="z2c-details">prefill 与 decode、KV cache 之外，还有采样率、帧、去噪步和控制频率：语音、视频、具身模型的推理各自在等什么</p></div>
<div class="z2c-feature"><p class="z2c-title">读懂一句话的设计</p><p class="z2c-details">流、stepper、页、流水线，四个数据结构怎样从一句话推出来，调度器为什么不需要认识任何模型</p></div>
<div class="z2c-feature"><p class="z2c-title">手搓引擎</p><p class="z2c-details">一个只用 Python 标准库的 mini-cesium，在笔记本上跑出截止时间优先和先来先服务的差别</p></div>
<div class="z2c-feature"><p class="z2c-title">看懂真实引擎和上一代</p><p class="z2c-details">对照 vLLM-Omni 与 SGLang-Omni，看上一代引擎卡在哪个底层问题上，cesium 怎么解决，数字从哪里来</p></div>
</div>

## 这门课讲什么

大语言模型的推理引擎已经很成熟：连续批处理、分页的 KV cache、前缀缓存，这些做法在 vLLM 和 SGLang 里打磨了几年。可是模型不再只吐文字了。一个会说话的助手要把文字变成声音，声音要按 24 kHz 一个采样一个采样地播出去；一通全双工电话每 80 ms 就要听一帧、说一帧；视频要按帧率放，机器人要按控制频率动。这些输出有一个共同点：它们有时钟，晚到的部分没有用。

上一代引擎是为「尽快吐完一段文字」设计的，处理多模型时，把每个模型做成一个独立的阶段引擎，再用连接器串起来。cesium 换了一个出发点：真实世界是带时钟的流。从这一句话推出四个数据结构，一个调度器看见整条会话、看见每条流的时钟，按截止时间排所有模型的步。

这门课带你把这个想法从头走一遍。Part I 补齐各类模型推理的基础，Part II 先讲概念、再读真实代码、再亲手写一份能跑的 mini-cesium，最后拿它和上一代引擎逐条对照。

## 课程大纲

**Part 0：开始之前**

| 课 | 内容 |
|---|---|
| [0.1 编码伦理与开源精神](part0/ethics-and-open-source.md) | 对自己的代码负责，每层有每层的尺子，先量再改 |
| [0.2 部署你的第一个 cesium 服务](part0/your-first-cesium-server.md) | 装好 cesium，起一个服务，发第一个请求 |

**Part I：基础**（只讲概念，不需要 GPU）

| 章 | 内容 |
|---|---|
| [第 1 章 LLM 推理入门](part1/ch1-llm-inference.md) | Transformer、自回归、prefill 与 decode、KV cache、批处理 |
| [第 2 章 GPU 入门](part1/ch2-gpus.md) | 显存与带宽、roofline、kernel 启动开销、CUDA Graph 与 stream |
| [第 3 章 语音模型与实时语音推理](part1/ch3-speech-models-and-real-time-speech.md) | 采样率与帧、神经编解码器、TTS、Thinker-Talker、全双工 |
| [第 4 章 扩散模型与视频生成](part1/ch4-diffusion-and-video.md) | 去噪步、DiT、VAE、视频的时间轴 |
| [第 5 章 具身智能与控制回路](part1/ch5-embodied-ai-and-control-loops.md) | VLA、动作块、控制频率、多速率的回路 |
| [第 6 章 Benchmark 入门](part1/ch6-benchmarks.md) | TTFT、TPOT、RTF、首音，以及「迟到」和「容量」 |

**Part II：手搓 mini-cesium**（先概念，后代码走读）

| 章 | 内容 |
|---|---|
| [第 1 章 cesium：实时推理引擎长什么样](part2/ch1-what-a-real-time-engine-looks-like.md) | 上一代引擎卡在哪，一句话和四个数据结构，仓库地图 |
| [第 2 章 四个数据结构](part2/ch2-four-data-structures.md) · [代码](part2/ch2-four-data-structures-code.md) | 流与时钟、stepper、页、流水线 |
| [第 3 章 一个会话的旅程](part2/ch3-a-sessions-journey.md) · [代码](part2/ch3-a-sessions-journey-code.md) | 从一个 HTTP 请求到一段播出去的声音 |
| [第 4 章 时钟与调度](part2/ch4-clocks-and-scheduling.md) · [代码](part2/ch4-clocks-and-scheduling-code.md) | 截止时间的继承、EDF、攒批、代价模型 |
| [第 5 章 页与显存](part2/ch5-pages-and-memory.md) · [代码](part2/ch5-pages-and-memory-code.md) | 一个 arena 装下所有模型、前缀缓存、抢占 |
| [第 6 章 门、打断与全双工](part2/ch6-the-door-barge-in-and-full-duplex.md) · [代码](part2/ch6-the-door-barge-in-and-full-duplex-code.md) | 准入、截断回滚、一通电话怎样准时 |
| [第 7 章 动手：从零手搓 mini-cesium](part2/ch7-build-mini-cesium.md) | 把前面的零件拼起来，跑三个实验 |
| [第 8 章 对照 vLLM-Omni 与 SGLang-Omni](part2/ch8-against-vllm-omni-and-sglang-omni.md) | 上一代的问题，cesium 的回答，还差什么 |

## 怎么读

需要的前置知识：会读 Python，知道神经网络大概是矩阵乘法堆起来的。Rust 不必会写，Part II 里出现的 Rust 代码都会逐段解释。

Part I 的每一章都可以单独读；已经熟悉 LLM 推理的读者可以跳过第 1、2 章，直接从第 3 章读起。Part II 要按顺序读：每一章的代码走读都在上一章的 mini-cesium 上加一块。手搓的代码是一个文件 [`mini_cesium.py`](code/mini_cesium.py)，只用标准库，Python 3.9 以上都能跑（它的开头是 `from __future__ import annotations`，书里节选的 `int | None` 这种写法靠它；自己从头写的时候也加上这一行）。

这门课的结构参照 Datawhale 的 [zero-to-sglang](https://zero-to-sglang.datawhale.cc/ch/)。LLM 推理本身讲得更细的部分，比如连续批处理、分页 KV cache 和 RadixAttention 的实现，那门课是很好的补充。

文中所有关于 cesium 的说法以 `main` 分支的代码为准。代码和文字对不上的地方，以代码为准，也欢迎提 issue 指出来。
