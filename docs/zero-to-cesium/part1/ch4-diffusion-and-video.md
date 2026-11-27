# 第 4 章 扩散模型与视频生成

语言模型和语音模型都是一个位置一个位置往前推的。图像和视频换了一种生成方式：先有一整块噪声，再一步一步把它去噪成画面，每一步处理的都是整张图、整段视频。步数是事先定好的，一步的代价可能是几秒钟。

这一章讲扩散模型的基本原理，从图像讲到视频，再讲这种生成方式对推理系统意味着什么。读完之后你会发现，扩散模型和自回归模型差别很大，但放在一个调度器里并不别扭：去噪的一步就是一步，和 decode 的一步、声码器的一步一样，都可以排进同一张时间表。

## 1 本章学习目标

完成本章学习后，你将能够：

1. 说明扩散模型怎样从噪声一步步生成图像，什么是潜空间和 VAE。
2. 描述 DiT 的结构，解释无分类器引导为什么会让 batch 翻倍。
3. 说明视频生成比图像贵在哪里，一步的代价为什么随视频长度超线性增长。
4. 对比扩散模型和自回归模型的推理形状：步数、状态、批处理。
5. 解释「按步调度」和「边解码边播放」怎样改善一段视频的等待时间。

## 2 去噪：从噪声到图像

### 2.1 扩散的直觉

往一张图上一点点加高斯噪声，加够了步数，它就变成了纯噪声。扩散模型学的是反过来的事：给它一张带噪声的图和当前的噪声强度，它预测出噪声（或者预测从噪声指向图像的方向），从而去掉一点噪声。生成时从纯噪声出发，反复去噪若干步，最后得到一张图。3Blue1Brown 和 Welch Labs 合作的 [But how do AI images and videos actually work?](https://www.youtube.com/watch?v=iv-5mZ_9CPY) 把这个过程画了出来，是建立直觉最快的方式。

步数是生成质量和速度之间的旋钮。早期的 DDPM 要上千步，DDIM 把它降到几十步。流匹配（flow matching）和整流（rectified flow）让模型学习从噪声到图像尽量直的路径，路径越直，少量的步数就能走完。现在常见的图像和视频模型用 30 到 50 步；经过步数蒸馏的模型可以压到 4 步甚至 1 步。想看这些做法背后的数学，Lilian Weng 的 [What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) 从 DDPM 一路推到 DDIM 和潜空间扩散；Sander Dieleman 的 [Perspectives on diffusion](https://sander.ai/2023/07/20/perspectives.html) 把同一个模型看成自编码器、ODE、流等好几种东西，读完会明白为什么步数可以这样省；Hugging Face 的 [The Annotated Diffusion Model](https://huggingface.co/blog/annotated-diffusion) 用 PyTorch 一行一行写了一个。

### 2.2 潜空间与 VAE

直接在像素上去噪太贵：一张 256×256 的彩色图有近 20 万个数。现代扩散模型先用一个**变分自编码器**（VAE）把图像压到**潜空间**，长宽各缩小 8 倍，在那里去噪，最后用 VAE 的解码器还原成像素。DiT-XL/2 的 256×256 模型，潜变量只有 32×32×4 个数。

所以一次图像生成是两个模型：去噪网络跑几十步，VAE 解码器在最后跑一次。在 cesium 里这是一条两个节点的流水线：

```text
dit                      -> dit.latents
vae      <- dit.latents  -> vae.image
outputs  vae.image
```

### 2.3 DiT

去噪网络最早是 U-Net。**DiT**（Diffusion Transformer）把潜变量切成小块（patch），每块当作一个 token，用 Transformer 处理。时间步和条件（类别或者文字）通过自适应归一化（AdaLN）注入每一层。DiT 证明了扩散模型和语言模型一样，规模越大效果越好，现在的图像和视频模型基本都是 DiT 的变体。

DiT 里的 attention 没有因果掩码：每个 patch 看所有 patch。这和语言模型的一个重要区别是，**每一步都要重新处理全部 token**，没有 KV cache 可以复用。

大部分扩散模型还会用**无分类器引导**（classifier-free guidance，CFG）：每一步同时算一次带条件和一次不带条件的预测，按一个系数把两者外推，让结果更贴合条件。代价是每步的计算翻倍，在实现上通常是把 batch 复制一份。

## 3 视频

### 3.1 时空潜变量

视频是一叠帧。视频 VAE 除了在长宽上压缩，也在时间上压缩，几帧合成一帧潜变量。即便如此，一段视频的 token 数也很惊人：几秒钟的高清视频，切成 patch 后是几万到几十万个 token，而每一步的 attention 都要在所有 token 之间两两计算，代价随 token 数的平方增长。

MiniMax-H3 是一个同时生成画面和声音的视频模型：24 fps 的视频加上 32 kHz 的立体声，长度 5 到 15 秒，画面和声音的潜变量在同一个去噪过程里一起生成。cesium 在 bench 里给出了它的实测数字（1344×768，50 步）：

| | 5 秒（124 帧） | 15 秒（345 帧） |
|---|---|---|
| 一步，四张 H200 | 1.44 s | 7.71 s |
| 从提示词到 mp4，一张 H200 | 331 s | |
| 从提示词到 mp4，四张 H200 | 73.9 s | 397.8 s |

15 秒视频的帧数是 5 秒的 2.8 倍，一步的时间却是 5.4 倍：一半的时间花在 attention 上，而 attention 随长度的平方增长。

一步要一两秒，一个模型要放到多张卡上。视频模型常用**序列并行**：把 token 序列切到几张卡上，在 attention 前后用 all-to-all 交换，让每张卡算一部分注意力头。cesium 跑 H3 时就是这样把 transformer 和解码器分到四张卡上的。

### 3.2 少步和流式

视频这么贵，减少步数是最直接的办法。步数蒸馏把 50 步的教师模型蒸馏成 4 步的学生模型，FastVideo 为 H3 做的 FastH3 就是这样一个四步的学生。更进一步，CausVid 和 Self Forcing 把视频模型改成**因果**的：一段一段地生成，后面的段只看前面的段，前面的段用 KV cache 存下来，于是视频可以像语音一样边生成边播放。CausVid 报告在一张卡上以约 9 帧每秒流式生成。

这条路线把视频生成拉近了自回归模型。但目前大部分视频模型（包括 H3）还是双向的：要等所有帧一起去噪完，才能开始解码。

## 4 扩散推理的形状

### 4.1 和自回归的不同

把扩散模型和上一章的语言模型、语音模型放在一起比：

| | 自回归（LLM、talker） | 窗口（声码器、编解码器） | 去噪（DiT、视频） |
|---|---|---|---|
| 怎样前进 | 一步一个位置，采样结果是下一步的输入 | 一步吃若干个新位置，连同左侧上下文 | 固定步数，每步处理整个潜变量 |
| 一个会话要几步 | 事先不知道，采到结束 token 为止 | 取决于输入有多长 | 事先知道，比如 50 步 |
| 每会话的状态 | KV cache，随长度增长 | 无，或者很小 | 潜变量，大小固定 |
| 什么时候有输出 | 每步都有 | 每步都有 | 最后一步才有 |

这张表里的三列，就是 cesium 的 stepper 唯一允许的三种前进方式：**自回归、窗口、去噪**。一个 stepper 必须是其中之一，调度器按这三种方式之一推进它。Part II 第 2 章会讲这件事。

去噪的批处理也有自己的特点：batch 里的几个会话可以处在不同的时间步上，一个在第 3 步，另一个在第 40 步，照样可以放进同一个 batch 一起算，因为每一行都带着自己的时间步。这让扩散模型也能做「连续批处理」：一个会话做完了就退出，新会话随时加入，粒度是一步去噪。vLLM-Omni 的扩散调度器就支持这种按步的连续批处理。

### 4.2 按步调度

如果一个服务一次只做一个视频，一个 10 秒的长视频进来，接着来了一个很急的短视频，短视频就得等长视频全部做完。按步调度不一样：每一步结束都重新决定下一步算谁，急的视频从下一步起就能插到前面。

cesium 的 bench 里有这样一个实验（四张 H200，两段都是 5 秒、50 步的视频）：先来一段，15 秒后来一段要求 90 秒内出片的急视频。

| | 急视频开始第一步 | 急视频出片的延迟 | 先来的视频出片 |
|---|---|---|---|
| 一次做完一个 | 到达后 61.1 s | 137.2 s | 76.1 s |
| 按截止时间，一步一调度 | 到达后 1.8 s | 77.8 s | 151.3 s |

<div align="center">
    <img src="./images/4-1-scheduling-by-step.svg" alt="一次做完一个与按步调度的时间线" width="800">
<p><em>图 1. 按步调度：急视频等一步，不等一个视频</em></p>
</div>

急视频只等了一步，而不是一整段视频，在 90 秒内出了片。卡始终没有闲着，所以先来的那段出片的时间，和它排在后面时一样。它晚了，但它本来就不急。

### 4.3 边解码边播放

去噪完成以后，还要用 VAE 把潜变量解成像素，视频的解码本身也要几秒。如果把整段视频解完再交给客户端，用户又要多等这几秒。cesium 把 H3 的解码器做成一个窗口：每一步解一段，封装成一段分片的 mp4 交出去，客户端拿到第一段就能开始播放。15 秒的视频在完整生成前 8.2 秒就开始播放了。

这样一来，视频也有了时钟：第一段要在某个时刻之前开始播放，之后每段在前一段播完之前到达。有了时钟，就有截止时间；有了截止时间，急视频的步和长视频的步就可以放在同一张时间表上比较谁先。

## 5 扩散对推理系统的要求

| 要求 | 来自 | cesium 里的对应物 |
|---|---|---|
| 固定步数的前进方式 | 去噪 | stepper 的 `num_inference_steps` |
| 大小固定、常驻显存的每会话状态 | 潜变量 | arena 里的状态页（`state_pages`），最后一步直接把页交给下游 |
| 不同进度的会话可以一起批处理 | 每一行带着自己的时间步 | 调度器对每一行单独记步数 |
| 一步结束即可重新排序 | 急视频不该等完整个长视频 | 截止时间优先，一步一调度 |
| 解码边做边交 | 视频解码要几秒 | 解码器是一个窗口 |
| 一个模型跨多张卡 | 视频一步太贵 | stepper 声明 `parallel="sequence"` |

## 6 总结与测试题

### 6.1 课程总结

扩散模型从噪声出发，固定步数地去噪，在 VAE 压缩出的潜空间里进行，最后由 VAE 解码成像素。DiT 用 Transformer 处理潜变量的 patch，attention 没有因果掩码，每一步都要处理全部 token；无分类器引导让每步的计算翻倍。视频在时间上也被压缩，但 token 数依然巨大，一步的代价随长度超线性增长，需要序列并行和少步蒸馏。扩散推理的形状和自回归不同：步数已知，状态大小固定，只有最后一步才有输出，不同进度的会话可以一起批处理。按步调度让急的视频不必等完长视频，把解码器做成窗口让视频边解码边播放，视频也就有了时钟和截止时间。

### 6.2 测试题

1. 为什么扩散模型要在潜空间里去噪，而不是直接在像素上？
2. DiT 的每一步都要处理全部 token，没有 KV cache 可以复用。为什么？因果的视频模型（如 CausVid）为什么又能用 KV cache？
3. 一个 5 秒的视频一步 1.44 s，15 秒的一步 7.71 s。如果 attention 占 5 秒视频一步的一半，试着解释这个比例。
4. 两个会话一个在第 3 步、一个在第 40 步，为什么可以放进同一个 batch？
5. 在「按步调度」的实验里，先来的视频晚出片了 75 秒，为什么说卡的利用率没有下降？
6. 一个双向的视频模型，为什么去噪时不能边生成边播放，解码时却可以？

## 参考资料

- [Denoising Diffusion Probabilistic Models（Ho et al., 2020）](https://arxiv.org/abs/2006.11239)
- [Denoising Diffusion Implicit Models（Song et al., 2020）](https://arxiv.org/abs/2010.02502)
- [High-Resolution Image Synthesis with Latent Diffusion Models（Rombach et al., 2022）](https://arxiv.org/abs/2112.10752)
- [Classifier-Free Diffusion Guidance（Ho & Salimans, 2022）](https://arxiv.org/abs/2207.12598)
- [Scalable Diffusion Models with Transformers（DiT，Peebles & Xie, 2022）](https://arxiv.org/abs/2212.09748)
- [Flow Matching for Generative Modeling（Lipman et al., 2022）](https://arxiv.org/abs/2210.02747)
- [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow（Liu et al., 2022）](https://arxiv.org/abs/2209.03003)
- [From Slow Bidirectional to Fast Autoregressive Video Diffusion Models（CausVid，Yin et al., 2024）](https://arxiv.org/abs/2412.07772)
- [Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion（Huang et al., 2025）](https://arxiv.org/abs/2506.08009)
- [Fast Video Generation with Sliding Tile Attention（Zhang et al., 2025）](https://arxiv.org/abs/2502.04507)
- [cesium bench：MiniMax-H3 的实测结果](https://github.com/justkyriecai/cesium/tree/main/bench/results/h3)
- [3Blue1Brown × Welch Labs：But how do AI images and videos actually work?（视频）](https://www.youtube.com/watch?v=iv-5mZ_9CPY)
- [Lilian Weng：What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)
- [Sander Dieleman：Perspectives on diffusion](https://sander.ai/2023/07/20/perspectives.html)
- [Hugging Face：The Annotated Diffusion Model](https://huggingface.co/blog/annotated-diffusion)
