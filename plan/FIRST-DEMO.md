# 第一个 Demo：选哪个模型

2026-11-04 · 调研了五个方向：全双工语音、实时视频生成和数字人、世界模型、具身大脑、实时音视频理解

标记：**[核]** 我对着原文核过，链接见文末。**[二]** 只有二手来源或 agent 摘要，没复核。**[估]** 是我自己推的，没实测。

## 结论

**五个方向看下来，是同一个事实：实时 AI 的成本被「一个会话占一张卡」锁死了。** 全双工语音一张 H100 跑 4 路，实时数字人一路要 3 到 8 张卡，世界模型一个用户一张卡。没有任何一家公布过「在时钟 SLO 下一张卡能撑几路」，因为现在的引擎都是按请求设计的，表达不了这个问题。这正是 cesium 的那句话：比时钟更快没有价值，省下的算力应该给下一个人。

所以第一个 demo 不该比谁快，而该比**一张卡上同时有多少路会话准时**。按这个标准排：

1. **主 demo：NVIDIA PersonaPlex-7B 全双工语音。**
   - 一句话：「一张 H100，40 路同时能被打断的对话，没有一帧迟到。」
   - 对照：NVIDIA 自己公布的全双工模型一张 H100 跑 4 路；vLLM-Omni 在 RFC 里承认跑不了全双工。
   - 时钟最硬：每 80 ms 一帧，不多不少。商用许可，每月 15 万下载，后面是语音 agent 这个按线路收费的市场。
2. **顺手的跑分：Qwen3-TTS。**
   - 每月 169 万下载，Apache 许可，结构和 cesium 已经跑通的 Qwen3-Omni talker 一样。
   - vLLM-Omni 官方博客自己公布了它在 16 路并发下 451 ms 首包、64 路下 1.13 s。成本最低，可以拿他们自己的数字来比。
3. **第二个 demo：会看会听的实时助手。** 先做 Qwen3-Omni 接摄像头（就是 ROADMAP 第一项），再做 MiniCPM-o 4.5 全双工。vLLM-Omni 文档里列出的视频流短板，cesium 的数据结构都能直接解决。
4. **远景 demo：实时数字人，一张图跑完。** LLM → TTS → 数字人 DiT → VAE 在一个进程、一个调度器里，音频时钟驱动视频截止时间。最惊艳，也最贵；先用 LongLive-1.3B 做一次并发跑分，探探路。

**暂不做**：世界模型（算力已经吃满，调度救不了，开源模型的下载量也很低）、VLA 集群（这四个月已经很挤，而且机器人同构时 EDF 不比轮询好）、any-to-any（下载量比 Qwen3-Omni 低 50 到 100 倍）。H3 已经证明同一个调度器能按截止时间服务视频，是第二个领域的佐证，但不当第一个 demo，原因见后文。

## 怎么评

一个候选必须**同时**满足五条，缺一条都不当第一个：

| | 问的是 |
|---|---|
| 用到架构 | 有没有用上别家没有的东西：整图一个调度器、按时钟排的截止时间、多个模型共用一个 arena、截断回滚。只用到「batch 得更大」的不算 |
| 有需求 | 有人在付钱，或者下载量是头部级别。按 PULL 框架问：现在不做不行吗？替代方案卡在哪？ |
| 有对手的数字 | 对手公布过可以直接对比的数字，而且这个数字很差，或者根本不存在 |
| 一眼能懂 | 外行看一眼、听一下就明白，或者只要一个数字就够 |
| 代价 | 离现在的代码有多远，会逼出 STREAMS.md 里的哪几条改动 |

## 一个事实，五个方向

| 方向 | 今天一个会话要多少卡 | 来源 |
|---|---|---|
| 全双工语音 | NemotronLabs VoiceChat-11B：一张 H100 PCIe 上 **4 路**，每 160 ms 的块 p95 用 118 ms，实时倍数 1.36 | [核] arXiv 2609.21967 |
| 全双工语音 | vLLM-Omni 的 RFC #3745 说：下一块没到的请求会被移出 batch，导致「**吞吐约减半、ITL 翻倍**」，每个 token 经过 orchestrator 还要多花 3 到 5 ms，并发越高越多 | [核] vllm-omni#3745 |
| 实时数字人 | TalkingMachines 每路 3 张 H100；LiveAvatar 45 FPS 要 5 张卡；SoulX-FlashTalk 要 8 张 H800 | [二] |
| 流式音视频生成 | TaoMate-H3 验证过的配置是 8×H20（TP+SP），35 FPS | [核] |
| 世界模型 | 「a live session pins its device for its whole lifetime: one user, one GPU」。Matrix-Game 2.0 每个会话占 5.32 GB KV；batch 开到 4，吞吐只到 1.16 倍，单步却慢 3.5 倍 | [核] WorldMove, arXiv 2607.10389 |
| 世界模型 | SGLang 跑 LingBot-World 时「保持一个会话、一次生成一个 chunk」，占 4 张卡 | [二] |
| 实时视频理解 | vLLM-Omni 的视频流 API：缓冲满了**一次丢掉最旧的一半**；要语音输出时不走增量 prefill，每次重建 prompt；「size the deployment to avoid preemption」；没有并发指导 | [核] vLLM-Omni 文档 |
| 流式视频生成的调度 | TurboServe（2026-06）跨会话 batch 了 chunk，但执行仍然先来先服务，没有截止时间 | [核] arXiv 2606.19271 |

把这张表倒过来读，就是 cesium 的机会：**按时钟的截止时间排序，让每一路会话恰好准时**。富余的算力给下一路用，显存在模型和会话之间流动，晚到的输入不会把会话踢出 batch。同一个调度器、同一套数据结构，换一个领域也不用加分支。

## 候选总表

| 候选 | 用到架构 | 有需求 | 对手数字 | 一眼能懂 | 代价 | 结论 |
|---|---|---|---|---|---|---|
| **PersonaPlex-7B 全双工** | 硬时钟 80 ms，静音时也要出帧；四个网络在一张图里 | 语音 agent 按线路收费；15 万下载/月；商用 | 4 路/H100（NVIDIA 自己的全双工模型）；vLLM-Omni 跑不了全双工 | 一个数字，加上能当场打断它 | 中：要开放的输入流和到达时间（STREAMS 1、2） | **第一个** |
| **Qwen3-TTS** | 播放时钟；talker、code predictor、解码器三个网络 | 169 万下载/月，Apache | vLLM-Omni 官方：16 路 451 ms、64 路 1.13 s 首包 | 一个数字 | 低：形状和 Qwen3-Omni talker 一样 | **顺手做** |
| Qwen3-Omni 接摄像头 | 新鲜度截止时间、合并读取、整图 | 55 万下载/月；眼镜、无障碍 | vLLM-Omni 视频流的那几条短板；没有并发数字 | 看得见 | 中：STREAMS 1、2、3 | 第二个 |
| MiniCPM-o 4.5 全双工 | 每秒一拍，视频加音频，五个网络 | 20 万下载/月，2.7 万星 | vLLM-Omni 的默认配置 `max_sessions: 16`；没有公布数字 | 看得见 | 高：SigLIP2、Whisper、CosyVoice2 都是新模型 | 第二个之后 |
| 实时数字人一体图 | 两个耦合的时钟、分块去噪、四五个网络 | Tavus、HeyGen，每分钟 $0.01 到 $0.5 | 每路 3 到 8 张卡 | **最惊艳** | 高：STREAMS 4，外加挑一个数字人模型 | 远景 |
| Matrix-Game 2.0 / 4.0 | 动作输入流、帧时钟、分块去噪 | 融资很热，开源模型 2.0 只有 422 下载/月 | 一用户一卡 | 能玩 | 高：STREAMS 4 | 暂不做 |
| π0.5 / GR00T 集群 | 多速率（VLM 慢、动作头快） | 刚开始有云端需求 | Robion 已经是 vLLM-Omni 的 6.7 倍 | 是一张系统图，不是魔法时刻 | 中 | 第三个之后 |
| H3 流式（TaoMate） | 分块去噪，音视频联合 | 有人在拿它做「视频对话」 | 8×H20 | 看得见 | 中 | 已做 H3 按截止时间服务，流式以后再说 |
| BAGEL、Janus 等 any-to-any | 计划需要在运行中增长（STREAMS 5） | 下载量低 50 到 100 倍 | — | — | 高 | 不做 |

## 推荐一：PersonaPlex-7B 全双工

### 为什么是它

- **时钟最硬。** Mimi 编解码器是 24 kHz、12.5 Hz，每帧 80 ms [核]。全双工模型不管用户说不说话，每 80 ms 都要吐出一帧。这是 cesium 世界观最纯粹的形状：一条流、一个时钟、一个截止时间，没有「请求」可言。用请求来建模的引擎做不了这件事，vLLM-Omni 的 RFC 就是证据。
- **模型最强、许可最宽。**
  - PersonaPlex 发布于 2026-01-15，基于 Moshi 架构。许可是 NVIDIA Open Model License，「ready for commercial use」，每月 151,849 次下载 [核]。
  - Full-Duplex-Bench v1 上，顺畅接话延迟 0.170 s，被打断后的响应延迟 0.240 s。同一张表里 Moshi 是 0.265/0.257，GPT-Realtime 是 1.47/1.50，Gemini Live 2.0 是 1.30/1.18 [核]。
- **对手的空白是公开的。**
  - vLLM-Omni 只能按回合跑 PersonaPlex，全双工还在 RFC 阶段 [二]。
  - 唯一公开的全双工并发数字，是 NVIDIA 自己的 VoiceChat-11B：一张 H100 跑 4 路 [核]。
  - 「一张 H100 跑 3 到 4 个 Moshi」的说法，是按每个会话的显存公式推出来的，不是压测结果 [二]。
- **钱在这里，而且按线路算。**
  - Vapi 和 Retell 的并发按线路卖：Vapi 有 4、10、30 条线三档，超出部分每条线每月 $10；Retell 是 20 条线起 [二]。
  - 闭源全双工里，OpenAI GPT-Live-1 是 $0.05/min [二]。
  - 一张 H100 每小时约 $2.9。如果撑 40 路，GPU 成本是 $0.0012/min [估]。

### 在 cesium 里是一张什么图

```python
p = Pipeline()
mic = p.input("mic")                                    # 客户端每 80 ms 追加一帧 PCM，流一直开着
heard = p.add("mimi_enc", mic, outputs=("codes",))      # window：每帧 stride 1
_, said = p.add("moshi", heard, outputs=("text", "codes"))  # 每读一个输入位置走一步：temporal 7B 一步，depth 出 8 个 codebook
p.output(p.add("mimi_dec", said, outputs=("pcm",)))     # window，有播放时钟
```

- temporal 下一步要读自己上一帧的 8 个 codebook，而它们是 depth 生成的。拆成两个节点，图里就有环。所以照 Qwen3-Omni 的做法，temporal 和 depth 是一个 stepper：`qwen3_omni.Talker` 里，talker 出第一个 codebook，code predictor 补其余十五个，一步出一帧。那里已经融合好的 code predictor kernel 可以直接搬过来。
- Mimi 的卷积状态和 transformer 状态都是常驻页，和 Qwen3-Omni code2wav 的状态一样。
- **要逼出的 core 改动就是 STREAMS.md 的第 1、2 条**：输入流一直开着，每个元素带上到达时间；截止时间从输入往下游传（帧在 `t` 到达，就该在 `t + 预算` 之前出声）。ROADMAP 本来就把这两条排在第一，PersonaPlex 只是让它们的第一个使用者从「视频」变成了「麦克风」，而麦克风更简单：一种模态、一种速率。
- 调度器里不出现任何模型名字。

### 能撑多少路 [估]

结构按 Moshi 的 `loaders.py` 核过 [核]：
- **temporal transformer**：4096 宽、32 层、32 头，没有 GQA，上下文 3000 帧（4 分钟，环形 KV）。
- **每步的输入**：17 路 embedding 相加，即文本 1 路、自己的音频 8 路、用户的音频 8 路（`n_q = 16`）。所以 temporal 每走一步，读的是麦克风流的下一个位置加上自己上一帧的输出，和 Qwen3-Omni talker 每步读 `thinker.hidden` 的下一页是同一个形状。
- **depth transformer**：每帧逐个生成 8 个 codebook（`dep_q = 8`），6 层、1024 宽、每个 codebook 一套权重，第 1 到 7 个 codebook 延后一帧。
- **Mimi**：SEANet 卷积加 8 层、512 宽的 transformer，上下文 250，很小。

由此，每个位置的 KV 是 2 × 32 × 4096 × 2 B = 0.5 MB，满上下文时每个会话 1.5 GB。PersonaPlex 的权重需要先同意许可才能下载，它自己的 config 要等拿到权重再核一遍。

| | H100 80 GB | H200 141 GB |
|---|---|---|
| 显存：权重约 16 GB 之外 | ~40 路 | ~80 路 |
| 算力：40 路时每帧 | 权重读 ~5 ms，KV 读 ~18 ms，depth 的几步各 ~1 ms，合计 ~30 ms / 80 ms | 带宽更宽 |

所以 40 路/H100 在显存和带宽上都说得通。比 NVIDIA 公布的 4 路高 10 倍，而且约束是显存，不是调度。

**真正属于 cesium 的部分，在这些边上：**
- 会话每一帧都可能加入或离开。
- 网络抖动让到达时间不均匀。
- 准入的问题不再是「还有没有显存」，而是「加了这一路，所有人还能不能准时」。
- 长会话的 KV 会被 LRU 换出，但不能在通话中抢占。

**一个必须先回答的风险：** 如果 PersonaPlex 只要把 batch 开大就能到 40 路，别人改一下参考 server 也能做到，故事就弱了。所以第一步是在同一张卡上把 `moshi.server` 和 SGLang-Omni 都压一遍，量出它们在零迟到条件下的真实路数。差距小于 3 倍，就回头重新选。

### Demo 长什么样

- **页面**：一张 8×5 的格子，每格是一路正在进行的对话，由模拟的来电在说话。每格角上一个计数器：迟到帧 0。点任意一格就接入那一路，当场打断它。
- **底下一行字**：「一张 H100。40 路。没有一帧迟到。」旁边是同一张卡上参考 server 的数字。
- **指标定义**：
  - 每路 p99 帧迟到（帧应在到达后 80 ms 内出声）。
  - 一段时间内迟到帧的占比。
  - 在「迟到帧占比 < 0.1%」条件下的最大路数。
  - 同时用 Full-Duplex-Bench 证明质量没变（token 一致）。

## 推荐一点五：Qwen3-TTS 跑分

- **需求是头部。** Qwen3-TTS-12Hz-1.7B-CustomVoice 每月 1,685,084 次下载，Apache-2.0，官方说端到端首包最低 97 ms [核]。
- **形状已经跑通了。** tokenizer 是 12.5 Hz、16 个 codebook，解码器「non-DiT」[核]。这和 cesium 的 Qwen3-Omni talker（首个 codebook 加 code predictor 补其余十五个）加 Code2Wav 是同一族 [估：开工前对 config 核一遍解码器]。如果对得上，就是一个新的 pipeline 加权重映射。
- **对手自己的数字。** vLLM-Omni 官方博客（2026-06-23），2×H20，声音克隆，流式 [核]：

  | 并发 | 平均首包 | 平均端到端 |
  |---|---|---|
  | 1 | 71 ms | 0.56 s |
  | 16 | 451 ms | 2.62 s |
  | 64 | 1128 ms | 8.73 s |

- **指标**：p99 首包 < 300 ms、零欠载条件下的路数。用他们的客户端、他们的 prompt 来测，别人就没法说我们挑了对自己有利的条件。
- **天花板比推荐一低。** TTS 的并发密度已经有人在拼：Baseten 用 Orpheus 在 H100 MIG 上跑 16 到 24 路，SAIL 在首包 < 1 s 时跑到 216 路 [二]。所以它是开胃菜，不是主菜。价值在于两周内就能拿出一个「碾压 vLLM-Omni」的数字，并且证明 Qwen3-Omni 的那套优化能迁移到别的模型上。

## 推荐二：会看会听的实时助手

**先做 Qwen3-Omni 接摄像头，再做 MiniCPM-o 4.5。**

- **需求**：
  - Qwen3-Omni-30B-A3B 每月 546,836 次下载，是开源 omni 模型里第一 [核]。Qwen 更新的 omni 模型（3.5、3.8）都只开放 API，30B-A3B 还是开源旗舰 [二]。
  - Meta 眼镜 2025 年卖出 700 万副以上 [二]。Be My Eyes 有 100 万视障用户，实时视频至今仍靠人类志愿者 [二]。
- **对手的短板**：vLLM-Omni 视频流 API 的那四条（满了丢一半、语音输出不走增量 prefill、建议别抢占、只有提问才回答）[核]。cesium 的数据结构逐条对得上：
  - 帧是带到达时间的流，窗口是唯一的流控。
  - prompt 是一直开着的流，增量追加。
  - 抢占就是释放页，content index 会把大部分 prefix 找回来。
  - 主动开口只是模型什么时候采样，引擎不用管。
- **指标**：在「回答所依据的最新一帧不超过 500 ms」、首包 p95 < 300 ms 的条件下，一张卡能撑几路。这个指标目前没有任何引擎公布过 [核：vLLM-Omni、SGLang-Omni 都没有]。NVIDIA VSS 做告警类场景，一张 H100 撑 33 到 51 路，但延迟是 3.6 到 4.8 s，不能用来对话 [核]。
- **为什么不当第一个**：
  - Qwen3-Omni 本身不是全双工，demo 只能是「问它看到了什么」，Gemini Live 早就这么演过。
  - 视频 token 很吃显存：transformers 跑 15 秒视频要 79 GB [核]，路数天然少。
  - 新鲜度是一个自己定义的指标，说服力不如「每 80 ms 一帧」。
  - 它会逼出 STREAMS 1、2、3 三条；PersonaPlex 先把 1、2 做掉，再做它就只剩合并读取。
- **MiniCPM-o 4.5**：9B，Apache，每月 20 万下载，GitHub 2.7 万星。Omni-Flow 把输入和输出放在同一条时间线上，每 1 秒一拍，每秒决定一次要不要说话 [核]。它本身就是「带时钟的流」，视觉上也最像开源版的 Gemini Live。代价是 SigLIP2、Whisper 和 CosyVoice2 三个新网络。

## 远景：实时数字人，一张图跑完

- **为什么最惊艳**：和一张脸视频通话，是所有人都看得懂的魔法时刻。而且这张图最长：语音 LLM → TTS → 数字人 DiT → VAE，加上音频和视频两个耦合的时钟。整图一个调度器的价值在这里最大。
- **钱**：
  - 只渲染脸的 API 价格已经被压到每分钟 $0.005 到 $0.02（Simli 约 $0.01）[二]。
  - HeyGen LiveAvatar 每分钟 $0.08 到 $0.19，Tavus CVI $0.24 到 $0.37，D-ID $0.50 [二]。
  - 一张 H100 每分钟约 $0.04 到 $0.05，按 $0.01/min 卖，**一张卡至少要撑 4 到 5 路才不亏** [估]。现在只有 SoulX-FlashHead 公布过并发数字：一张 4090 上 3 路 [二]。
- **代价**：
  - 要做 STREAMS 第 4 条（分块去噪：k 步去噪出一块，再以前面的块为条件出下一块）。
  - 要挑一个许可、画质都过关的数字人模型。1.3B 级别的 Wan 系流式模型最现实；14B 级别的单卡做不到实时。
- **先探路**：在 LongLive-1.3B（Apache，H100 单路 20.7 FPS [核]）上测 480p 的并发路数，对照 TurboServe 那种先来先服务的跨会话 batch。如果 EDF 在零卡顿条件下能多撑一倍以上，数字人这条线就值得投入。这一步也正好是 STREAMS 4 的第一个使用者。

## 暂不做，以及原因

- **世界模型。**
  - 融资最热：World Labs $1B，Decart $300M，Odyssey $310M [二]。但开源模型的使用量很低，Matrix-Game 2.0 每月只有 422 次下载 [二]。
  - 更要紧的是算力已经吃满：MG2 在 5090 上只剩 6% 余量；batch 开到 4，吞吐 1.16 倍，单步慢 3.5 倍 [核]。调度器变不出算力，H100 上大概也就 4 到 5 路，讲不出数量级的故事 [估]。
  - 等 Matrix-Game 4.0（Apache，2026-10，消费级卡 60 FPS [二]）稳定下来，并且 STREAMS 4 做完之后再看。
- **VLA 集群。**
  - 四个月里出了 Armory、ROSA、Robion 和华为的集群论文，vLLM-Omni 也支持了 π0.5 和 GR00T [二]。
  - Armory 测到机器人同构时 EDF 对轮询是 62.67 对 60.00 次成功/分钟，几乎没有差别 [核]。
  - cesium 只有在异构、多速率（VLM 5 到 10 Hz，动作头 50 到 200 Hz）的场景才有故事，而且这个场景给外人看的是一张系统图，不是魔法时刻。适合当第三或第四个 demo，用来证明调度器能泛化。
- **any-to-any。** BAGEL 每月约 5 千次下载，Janus-Pro 约 1.1 万，比 Qwen3-Omni 低 50 到 100 倍 [核]。需求在「理解 + 说话」，不在统一生成。
- **H3 当第一个 demo。**
  - H3 已经在讲时钟了：4×H200 上一条 5 s 视频 73.9 s，SGLang 官方是 75.10 s；一条 5 s 视频排在 10 s 视频后面，20.4 s 就开始播放，按到达顺序要 36.1 s；三条混合长度的视频 3 条全部准时，按到达顺序只有 1 条（README）。这是很好的佐证：同一个调度器，换成视频也不加分支。
  - 但它比的仍然是「一条视频等多久」，等的是几十秒，不是 80 ms；许可（MiniMax H3 Community License）限制商用 [核]；实时版 TaoMate-H3 要 8×H20 [核]。
  - 所以 H3 是第二个领域的证据，不是第一个 demo。第一个 demo 要的是一个毫秒级的硬时钟和一个按线路付钱的市场。

## 顺序，以及每一步逼出什么

| 顺序 | Demo | 逼出的改动 | 第一个用到它的模型 |
|---|---|---|---|
| 0 | Qwen3-TTS 跑分 | 无 | — |
| 1 | PersonaPlex 全双工 | STREAMS 1（到达时间和预算）、2（输入流一直开着） | 麦克风 |
| 2 | Qwen3-Omni 接摄像头 → MiniCPM-o 4.5 | STREAMS 3 的 `time`（多条流按时间合并读取；`concat` 已由 H3 做掉） | 摄像头加麦克风 |
| 3 | LongLive 并发 → 实时数字人 | STREAMS 4（advance 拆成三个独立字段） | 分块视频生成 |
| 4 | 异构 VLA 集群 | 无新结构，验证多速率 | 控制时钟 |

每一步结束都检查一遍：`core/src/sched.rs` 里没有出现任何模态的名字。

## 给 demo 的一句话

> Every real-time AI today rents a GPU per conversation. cesium gives one GPU forty, and none of them waits.

中文：今天的实时 AI 一路对话租一张卡。cesium 让一张卡同时陪四十个人说话，没有人在等。

（40 是估算，发布前必须换成实测数字。）

## 来源

全双工语音和 TTS
- PersonaPlex-7B 模型卡 https://huggingface.co/nvidia/personaplex-7b-v1
- NemotronLabs VoiceChat 论文（4 路/H100，FDB 对比表）https://arxiv.org/html/2609.21967
- vLLM-Omni 全双工 RFC https://github.com/vllm-project/vllm-omni/issues/3745
- Moshi / Mimi https://github.com/kyutai-labs/moshi
- Qwen3-TTS 模型卡 https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
- vLLM-Omni TTS 博客（Qwen3-TTS 并发表）https://vllm.ai/blog/2026-06-23-vllm-omni-tts
- vLLM-Omni Qwen3-Omni 优化博客 https://vllm.ai/blog/2026-07-01-qwen3-omni-optimization
- Thinking Machines interaction models（200 ms 微回合，FD-bench 延迟表）https://thinkingmachines.ai/blog/interaction-models/
- Baseten Orpheus https://www.baseten.co/library/orpheus-tts/
- 语音 agent 定价和延迟（二手）https://www.forasoft.com/blog/article/vapi-vs-retell-vs-custom

实时音视频理解
- vLLM-Omni 视频流 API https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/video_stream_api/
- Qwen3-Omni 模型卡 https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct
- MiniCPM-o 4.5 https://huggingface.co/openbmb/MiniCPM-o-4_5 · https://arxiv.org/html/2604.27393v1
- NVIDIA VSS RT-VLM https://docs.nvidia.com/vss/3.2.1/performance-rt-vlm.html
- OmniInteract https://arxiv.org/abs/2605.26485

视频生成和数字人
- TaoMate-H3 https://comfyui-wiki.com/en/news/2026-09-14-taomate-h3
- TurboServe https://arxiv.org/html/2606.19271v1
- LongLive https://github.com/NVlabs/LongLive
- StreamDiffusionV2 https://arxiv.org/html/2511.07399v2
- TalkingMachines https://arxiv.org/html/2506.03099v1
- LiveAvatar https://github.com/Alibaba-Quark/LiveAvatar
- 数字人 API 价格（二手）https://talking-avatar.dev/compare/avatar-api-pricing

世界模型
- WorldMove（一用户一卡、co-batching 1.16 倍）https://arxiv.org/html/2607.10389
- Matrix-Game https://github.com/SkyworkAI/Matrix-Game
- SGLang LingBot-World https://docs.sglang.io/cookbook/diffusion/LingBot-World/LingBot-World.md
- Decart 定价 https://docs.platform.decart.ai/getting-started/pricing

具身
- Armory（EDF 对轮询）https://arxiv.org/html/2608.00337v1
- Robion https://arxiv.org/abs/2609.12075
- openpi https://github.com/Physical-Intelligence/openpi
- vLLM-Omni（支持机器人策略）https://github.com/vllm-project/vllm-omni
