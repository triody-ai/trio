# 第 3 章 语音模型与实时语音推理

前两章讲的是文字。从这一章开始，输出有了时钟。语音是最先把「准时」变成硬要求的模态：播放器每秒消费固定数量的采样，晚到一点就是一段静音，人耳对这种断续非常敏感。

这一章先讲声音作为数据长什么样，再讲把声音变成 token 的神经编解码器，然后依次看三类模型：直接说 codec token 的语音合成模型（Orpheus）、一边想一边说的 Thinker-Talker 模型（Qwen3-Omni）、一边听一边说的全双工模型（Moshi 与 PersonaPlex）。每一类都会落到同一个问题上：它对推理系统提出了什么要求。这些要求就是 Part II 里 cesium 各个数据结构的来历。

## 1 本章学习目标

完成本章学习后，你将能够：

1. 用采样率和帧换算声音的数据量和时间，说明播放器为什么是一个时钟。
2. 解释神经音频编解码器怎样把声音变成离散 token，说出帧率和码本数的含义。
3. 说明解码器为什么需要左侧上下文，以及「第一块小、后面逐渐变大」的窗口为什么能降低首音延迟。
4. 描述 Orpheus、Qwen3-Omni 和 PersonaPlex 三种语音模型的结构和各自的推理流水线。
5. 列出实时语音对推理系统的要求：时钟、截止时间、多模型、窗口、打断和准入。

## 2 声音是什么样的数据

### 2.1 采样率与帧

麦克风每秒对声压采样若干次，每次得到一个数，这串数就是 PCM 音频。语音模型常用 24 kHz：每秒 24,000 个采样，每个采样用 16 位整数存，一秒的单声道语音是 48 KB。

模型一般不逐个采样地处理声音，而是按**帧**处理：一帧是固定长度的一段采样。本章会反复出现 80 ms 这个数：24 kHz 下 80 ms 是 1,920 个采样，一秒 12.5 帧。

### 2.2 播放器是一个时钟

声音生成出来之后要播放。播放器每 80 ms 取走一帧，节奏不会因为数据没准备好而放慢。数据晚到，播放器只能放静音或者跳过，用户听到的是卡顿；数据早到，就在缓冲区里排队等着被取走。

所以对一条语音输出，每一帧都有一个确定的**截止时间**：它被播放的时刻。如果第一帧在时刻 `start` 开始播放，帧率是 `rate`，第 p 帧的截止时间就是：

```text
第 p 帧的截止时间 = start + p / rate
```

这个式子在 cesium 里原样出现，叫作一条流的**时钟**（clock）。早于截止时间多少都没有额外价值；晚于它，哪怕一毫秒，都会被听到。这和文字完全不同：文字没有播放器，早到总是更好。

客户端通常会先缓冲一小段再开始播放，用一点延迟换取对抖动的容忍。cesium 的服务在打开一个会出声的会话时，把播放的起点定在 0.3 s 之后（`python/cesium/server.py` 里的 `PLAYBACK_S`），这 0.3 s 就是留给第一帧的全部时间。

## 3 神经音频编解码器

### 3.1 把声音变成 token

语言模型擅长预测离散的 token，可声音是连续的。**神经音频编解码器**（neural audio codec）在两者之间架了一座桥：编码器把一帧声音压成一个向量，再用**残差向量量化**（RVQ）把这个向量变成几个整数；解码器把这几个整数还原成声音。

RVQ 的做法是逐级逼近：第一个码本找一个最接近的码字，把差值交给第二个码本，再把剩下的差值交给第三个，依此类推。码本越多，还原得越细。所以一帧声音对应的不是一个 token，而是一组 token，一个码本一个。SoundStream 和 EnCodec 奠定了这个做法，之后的编解码器大多沿用。

描述一个编解码器，最重要的是两个数：**帧率**（每秒几帧）和**每帧的码本数**。cesium 服务的模型用到了三种：

| 编解码器 | 用在 | 帧率 | 每帧的 token | 特点 |
|---|---|---|---|---|
| SNAC（24 kHz） | Orpheus | 约 11.7 帧/s（每帧 2,048 个采样） | 7 个：三层，分别 1、2、4 个 | 多尺度：粗的一层帧率低，细的一层帧率高 |
| Mimi | Moshi / PersonaPlex | 12.5 帧/s（80 ms） | 8 个码本 | 第一个码本蒸馏了语义信息，其余是声学细节 |
| Qwen3-Omni 的 codec | Qwen3-Omni | 12.5 帧/s（80 ms） | 16 个码本 | 解码器 code2wav 是因果卷积网络 |

### 3.2 解码器的窗口

编解码器的解码器里有卷积，有的还有 attention，算一帧的声音要看它之前的若干帧，否则帧与帧的接缝处会有咔嗒声。这些之前的帧叫**左侧上下文**（lookback）。

流式解码因此是一个窗口：每一步取若干新帧，连同它们之前的若干帧一起送进解码器，只保留新帧对应的那段声音。新帧的数量叫**步长**（stride）。步长大，每帧分摊的开销小，但要攒够一个步长才能出声；步长小，出声早，但开销大。

Qwen3-Omni 的 code2wav 在 cesium 里是一个步长 25 帧、左侧上下文 25 帧的窗口，再加一个参数 `first=1`：第一步只解 1 帧，之后的步长随已经解出的帧数增长（1、1、2、4……），直到 25。第一帧的声音不用等 2 秒的帧攒齐，最快就能出来；之后步长逐渐变大，开销降下来。因为它的解码器是因果的，一块声音在右边界处就已经定型，不需要右侧的上下文。

<div align="center">
    <img src="./images/3-1-a-decoders-window.svg" alt="解码器的窗口：步长、左侧上下文和逐渐变大的第一步" width="800">
<p><em>图 1. 解码器的窗口：步长、左侧上下文和逐渐变大的第一步</em></p>
</div>

## 4 语音合成：让 LLM 直接说 codec token

### 4.1 Orpheus

Orpheus 是一个在 Llama 3.2 3B 上继续训练的语音合成模型。它的词表里加入了 SNAC 的码字，给它一段文字，它就像生成文字一样，一个一个地生成 SNAC token，每 7 个 token 组成一帧，交给 SNAC 解码成声音。

这带来了一个文字生成里没有的约束：**速度要求**。一帧是 2,048 个采样，约 85 ms，含 7 个 token。要实时播放，每条流每秒至少要生成约 82 个 token，而且要一直保持这个速度。平均快不够，任何一段落后都会卡顿。Orpheus 的项目页给出的流式首音延迟约 200 ms。

### 4.2 一条流水线

在 cesium 里，Orpheus 是一条三个节点的流水线：

```text
lm                        -> lm.text
filter   <- lm.text       -> filter.codes
snac     <- filter.codes  -> snac.audio
outputs  snac.audio
```

`lm` 是那个 3B 的语言模型；`filter` 从它的输出里挑出 SNAC 码字（模型也会生成别的特殊 token）；`snac` 是一个步长 7 个 token、左侧上下文 21 个 token 的窗口，把码字变成声音。客户端读的是 `snac.audio`，这条流有时钟：每 2,048 个采样一帧，从播放起点开始计时。

## 5 会说话的助手：Thinker-Talker

### 5.1 Qwen3-Omni

一个会说话的助手不只是朗读：它要先想好说什么，再说出来，而且最好一边想一边说。Qwen2.5-Omni 和 Qwen3-Omni 用的是 **Thinker-Talker** 结构：

- **thinker** 是一个大语言模型，读用户的输入，生成回答的文字。Qwen3-Omni 的 thinker 是一个混合专家模型，总参数约 300 亿，每个 token 激活约 30 亿。
- **talker** 是一个小一些的自回归模型，读 thinker 的**隐状态**（而不只是文字），每 80 ms 生成一帧语音编码。Qwen3-Omni 的 talker 每步先采出一帧的第一个码本，再由一个小的码本预测模块依次采出其余 15 个。
- **code2wav** 把一帧帧编码解成 24 kHz 的声音，就是上一节说的窗口。

```text
thinker                      -> thinker.text, thinker.hidden
talker    <- thinker.hidden  -> talker.codes
code2wav  <- talker.codes    -> code2wav.audio
outputs   thinker.text, code2wav.audio
```

talker 读的是 thinker 每生成一个 token 时的隐状态，所以 thinker 写出第一个字，talker 就能开始说。三个模型是同时在跑的：thinker 在写第 30 个字的时候，talker 可能在说第 20 个字对应的那一帧，code2wav 在解第 15 帧。

<div align="center">
    <img src="./images/3-2-thinker-talker-pipeline.svg" alt="Thinker-Talker：三个模型同时在跑" width="800">
<p><em>图 2. Thinker-Talker：三个模型同时在跑</em></p>
</div>

### 5.2 首音

对会说话的助手，用户最先感知到的是**首音**：从请求发出到听见第一个声音的时间。这条路径上要依次完成：thinker 读完提示词（prefill）并生成开头的几个 token，talker 做自己的 prefill 并生成第一帧，code2wav 解出第一帧的声音。三个模型的第一步首尾相接，任何一个排了队，首音就晚了。

Qwen3-Omni 的技术报告给出，冷启动、单路并发时理论上的首包延迟是 234 ms；并发到 6 路时，实测涨到 1,172 ms。模型本身决定了下限，推理系统决定了并发上来以后离这个下限有多远。

### 5.3 实时率

首音之后，声音还要一直跟得上播放。常用的读数是**实时率**（RTF）：生成一段声音所用的时间除以这段声音的时长。RTF 小于 1 才跟得上，但这个数通常是整段的平均值，它会掩盖中间的卡顿：一段 10 秒的回答 RTF 是 0.5，中间仍可能有一秒落后于播放。实时系统真正关心的是每一帧是否在它的截止时间之前到达。第 6 章会把这件事定义成一个读数。

## 6 全双工：一边听一边说

### 6.1 半双工的问题

传统的语音助手是一个级联：语音活动检测（VAD）判断用户说完了，语音识别（ASR）转成文字，语言模型生成回答，TTS 读出来。每一环都要等上一环完成，延迟层层叠加。更根本的问题是它是**半双工**的：同一时刻只有一方在说话。它要猜用户什么时候说完，猜早了会抢话，猜晚了会冷场；用户在它说话时插嘴，它要么听不见，要么得有一套额外的逻辑把已经生成、还没播放的声音撤回来。

人和人对话时，轮流说话之间的间隙平均只有大约 200 ms，而说出一个词本身就要 600 ms 以上：人是一边听一边准备回答的，还会边听边发出「嗯」「对」这样的应和。级联系统很难做到这一点。

### 6.2 Moshi

Moshi 换了一种做法：模型同时建模两条音频流，一条是用户的声音，一条是自己的声音，每 80 ms 一帧。不管有没有人在说话，模型每 80 ms 都读入用户的一帧、输出自己的一帧，自己的那一帧可能是说话，也可能是沉默或者应和。说不说、什么时候插话、被打断时停不停，全由模型自己学会，不需要外部的轮次检测。

Moshi 的主干是一个 7B 的时间方向 Transformer，每帧前进一步；每一步里，一个小的深度方向 Transformer 依次生成这一帧的 8 个 Mimi 码本。它还会先生成一个文字 token 作为「内心独白」，帮助自己组织语言。各条流之间有一两帧的延迟，模型在每一步看到的是用户上一帧和自己上一帧，这让它能一边听一边说。论文给出的理论延迟是 160 ms（一帧 80 ms 加上 80 ms 的声学延迟），在一张 L4 上实测约 200 ms。想听听它实际说话的样子，Kyutai 在 AI Engineer Paris 2025 的演讲 [Scaling real-time voice AI](https://www.youtube.com/watch?v=3z9eWEy207w) 讲了 Moshi 怎样做到全双工，[Moshi 的仓库](https://github.com/kyutai-labs/moshi) 里有可以本地运行的服务端和网页客户端。

### 6.3 PersonaPlex

PersonaPlex 是 NVIDIA 在 Moshi 上训练的全双工模型，加入了声音和角色的控制：通话开始时给一段说话人的声音样本和一段描述角色的文字提示，模型就用这个声音、按这个角色来对话。在 cesium 里，这段提示是会话的提示词，开始时一次性 prefill，之后每 80 ms 前进一步：

```text
inputs    mic
mimi_enc  <- mic             -> mimi_enc.codes
moshi     <- mimi_enc.codes  -> moshi.text, moshi.codes
mimi_dec  <- moshi.codes     -> mimi_dec.pcm
outputs   moshi.text, mimi_dec.pcm
```

### 6.4 全双工对推理系统意味着什么

一通全双工电话是一条没有尽头的流，节拍是死的：每 80 ms，麦克风送来一帧，这一帧的回应必须在 80 ms 内经过 Mimi 编码、模型一步和 Mimi 解码，回到用户耳朵里。几个后果：

- **每一步都有截止时间，而且来自输入**。文字生成的截止时间（如果有的话）来自输出端的播放器；电话的截止时间同样来自麦克风：第 k 帧送来的时刻加上一帧的时间。
- **所有电话的同一拍应该一起跑**。一步的代价有一大块是固定的（第 2 章），64 通电话每拍各跑一次，就要付 64 次固定开销；等这一拍的帧都到齐了一起跑，只付一次。但不能等太久，等过头了就全体迟到。
- **容量是一个硬数字**。一台机器能同时接多少通电话，取决于一拍里所有电话的一步能不能在 80 ms 内跑完。接多了，不是某一通变慢，而是所有通话一起卡。所以系统必须在门口拒绝那一通会让大家都迟到的电话。

PersonaPlex 的打断是模型自己学会的：它一直在听，用户插话，它自己会停下来。对级联式的系统，打断则需要推理系统的支持：已经生成、还没播放的文字和声音要撤回，下游模型的状态要退回到打断的位置。cesium 为此提供了截断（truncate）操作，Part II 第 6 章细讲它能回滚什么、不能回滚什么。

## 7 实时语音对推理系统的要求

把这一章的模型放在一起，可以列出一张清单。后面的章节会看到，cesium 的每个数据结构都对应其中一项：

| 要求 | 来自 | cesium 里的对应物 |
|---|---|---|
| 每条输出流有自己的时钟 | 播放器按采样率消费 | 流的 clock：`start`、`rate`、`lead` |
| 截止时间沿着流水线传给上游的每个模型 | thinker 写慢了，talker 和 code2wav 都赶不上 | 截止时间的继承 |
| 截止时间也可能来自输入 | 全双工的麦克风 | 输入流的 clock |
| 一个会话横跨多个模型 | Thinker-Talker、编码器加主干加解码器 | 流水线：节点和流 |
| 解码器按窗口前进 | 编解码器的左侧上下文和步长 | stepper 的三种前进方式之一：窗口 |
| 模型之间传隐状态，而不只是 token | talker 读 thinker 的隐状态 | 隐状态也是 arena 里的页 |
| 撤回已经生成的部分 | 打断 | 流的截断，连同下游一起回滚 |
| 保证不了准时就拒绝 | 全双工的容量 | 调度器门口的准入 |

## 8 总结与测试题

### 8.1 课程总结

24 kHz 的语音一秒 24,000 个采样，模型按帧处理，80 ms 一帧。播放器是一个时钟，每一帧都有确定的截止时间，早到没有价值，晚到会被听见。神经音频编解码器用残差向量量化把一帧声音变成一组 token，解码器需要左侧上下文，流式解码是一个窗口，第一步小可以降低首音。Orpheus 直接生成 SNAC token，每条流有持续的速度要求；Qwen3-Omni 的 thinker、talker 和 code2wav 三个模型同时在跑，首音是三者第一步首尾相接的结果；Moshi 和 PersonaPlex 每 80 ms 读一帧、说一帧，节拍是死的，容量是硬数字。这些模型共同要求推理系统看得见时钟，看得见整条流水线，能撤回，能拒绝。

### 8.2 测试题

1. 一段 3 秒、24 kHz、16 位单声道的语音有多少字节？按 80 ms 一帧，有多少帧？
2. 为什么说一帧声音在截止时间之前多早到达都没有额外价值？举一个反例：在什么情况下早到是有用的？
3. 一个编解码器 12.5 帧/s、每帧 8 个码本，每个码本 2,048 个码字，它的码率是多少 bit/s？
4. code2wav 如果第一步就解 25 帧，首音会怎样变化？为什么 `first=1` 之后要让步长逐渐变大，而不是一直保持 1？
5. Orpheus 一条流每秒至少要 82 个 token。一张卡上同时跑 32 条流，每步 decode 需要多快？
6. 全双工电话的截止时间来自哪里？它和会说话的助手的截止时间有什么不同？
7. 为什么说全双工的容量超了，「不是某一通变慢，而是所有通话一起卡」？

## 参考资料

- [SoundStream: An End-to-End Neural Audio Codec（Zeghidour et al., 2021）](https://arxiv.org/abs/2107.03312)
- [High Fidelity Neural Audio Compression（EnCodec，Défossez et al., 2022）](https://arxiv.org/abs/2210.13438)
- [SNAC: Multi-Scale Neural Audio Codec（Siuzdak et al., 2024）](https://arxiv.org/abs/2410.14411)
- [Orpheus TTS（Canopy Labs）](https://github.com/canopyai/Orpheus-TTS)
- [Moshi: a speech-text foundation model for real-time dialogue（Défossez et al., 2024）](https://arxiv.org/abs/2410.00037)
- [Moshi 仓库（Kyutai）](https://github.com/kyutai-labs/moshi)
- [Scaling real-time voice AI（Kyutai，AI Engineer Paris 2025，视频）](https://www.youtube.com/watch?v=3z9eWEy207w)
- [PersonaPlex: Voice and Role Control for Full Duplex Conversational Speech Models（Roy et al., 2026）](https://arxiv.org/abs/2602.06053)
- [PersonaPlex-7B（NVIDIA，Hugging Face 模型页）](https://huggingface.co/nvidia/personaplex-7b-v1)
- [Qwen2.5-Omni Technical Report（2025）](https://arxiv.org/abs/2503.20215)
- [Qwen3-Omni Technical Report（2025）](https://arxiv.org/abs/2509.17765)
- [Universals and cultural variation in turn-taking in conversation（Stivers et al., PNAS 2009）](https://www.pnas.org/doi/10.1073/pnas.0903616106)
- [Timing in turn-taking and its implications for processing models of language（Levinson & Torreira, 2015）](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2015.00731/full)
