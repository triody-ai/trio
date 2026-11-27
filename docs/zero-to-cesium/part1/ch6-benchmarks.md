# 第 6 章 Benchmark 入门

前面几章反复说「准时」，这一章把它变成可以量的数。量法决定了优化的方向：一个只报平均吞吐的 benchmark，会奖励让 batch 塞满、让个别会话排长队的调度；一个按截止时间数迟到的 benchmark，奖励的是另一种调度。

这一章先讲 LLM 服务常用的读数：TTFT、TPOT、吞吐和 goodput，以及它们的定义为什么要统一。然后讲实时场景特有的读数：首音、实时率，以及 cesium 用的三个数：迟到、准时的会话、容量。最后讲怎样让一个 benchmark 可信，并读一份真实的结果。Part II 里出现的每个数字，都可以用这一章的定义来读。

## 1 本章学习目标

完成本章学习后，你将能够：

1. 按 `vllm bench serve` 的定义说出 TTFT、ITL、TPOT、E2EL 和 RTF 各量的是什么。
2. 解释为什么要看 p99 而不只是平均值，goodput 和吞吐有什么区别。
3. 用「每个位置什么时候到」这一份记录，算出迟到、准时的会话和容量。
4. 说出一个可信的 benchmark 要注意的几件事：负载、噪声、缓存、分层。
5. 读懂 cesium 的 PersonaPlex 实测表。

## 2 LLM 服务的读数

### 2.1 一个请求的时间线

客户端发出请求，服务端把它排进队列、做 prefill、生成第一个 token、再一个个生成后面的 token，最后结束。客户端看到的是一串带时间戳的 token。常用的读数都从这串时间戳里读：

| 读数 | 定义 | 量的是 |
|---|---|---|
| TTFT | 第一个 token 到达的时间 | 排队加 prefill |
| ITL | 相邻两个 token 的间隔 | 每一步 decode 的节奏 |
| TPOT | （最后一个 token 的时间 − TTFT）÷（token 数 − 1） | 平均每个输出 token 的时间 |
| E2EL | 最后一个 token 到达的时间 | 整个请求 |
| 吞吐 | 单位时间内所有请求生成的 token 总数 | 机器的产能 |

这些名字在不同的工具里意思并不完全一样：有的工具把 TPOT 叫作 ITL，有的把首个 token 算进 TPOT。cesium 的做法是逐字照抄 `vllm bench serve` 的定义，不另起一套，这样别人用自己的工具对着 cesium 跑，数字能对得上。

### 2.2 吞吐和延迟的权衡

batch 越大，每步 decode 摊到每个会话的成本越低，吞吐越高（第 2 章）；但每步的时间也会变长，新请求要排队，延迟随之上升。画出来是一条曲线：负载从低到高，吞吐先近乎线性增长再逐渐饱和，延迟先平稳再急剧上升。一台服务器的「好坏」不是曲线上的一个点，而是整条曲线。

### 2.3 分位数

平均值会掩盖尾部。100 个请求里 99 个 TTFT 是 100 ms、1 个是 10 s，平均值是 199 ms，看起来不错，可有 1% 的用户等了 10 秒。所以延迟要报分位数：p50（中位数）、p90、p99。对实时系统来说，p99 比 p50 重要得多：一通电话 3,000 帧，p99 差意味着每通电话里都有 30 帧卡顿。

### 2.4 goodput

吞吐数的是所有 token，不管它们是否及时。**goodput** 只数满足延迟目标的那部分：比如只计 TTFT 小于 1 s 且 TPOT 小于 50 ms 的请求。DistServe 用它作为优化目标，`vllm bench serve --goodput` 和 MLPerf 的 Server 场景（延迟约束下能承受的最大到达率）都是这个思路。

goodput 已经很接近「准时」了：一对 TTFT 和 TPOT 目标，其实就是给文字定了一个时钟，第一个 token 在 TTFT 目标之前到，之后每个 token 按 TPOT 的节奏到。

## 3 实时的读数

### 3.1 首音与实时率

会说话的模型多了两个读数：

- **首音**：音频流第一个位置到达的时间，对应文字的 TTFT。
- **实时率**（RTF）：生成用时 ÷ 音频时长。小于 1 才跟得上播放。

两者都有盲点。首音只看第一个位置；RTF 是一个比值，一段 10 秒的回答 RTF 是 0.5，中间仍可能有一秒落后于播放。播放器不关心平均值，它在每一帧被播放的那一刻检查这一帧在不在。

<div align="center">
    <img src="./images/6-1-timeline-of-an-answer.svg" alt="一个会说话的回答的时间线" width="800">
<p><em>图 1. 一个会说话的回答：从时间戳里读数</em></p>
</div>

### 3.2 只记一样东西

cesium 的 benchmark 只记一样东西：**客户端读的每条流，每个位置在什么时候到达**。

```json
{"session": 17, "stream": "code2wav.audio", "pos": 4800, "t": 1.2731}
```

`t` 是客户端的钟，从会话打开时算起。流的时钟（`start`、`rate`、`lead`）写在 workload 里，不在记录里，所以同一份记录可以对着不同的时钟读。所有读数，包括上面那些旧的，都从这一份记录里读出来。

### 3.3 迟到、准时的会话、容量

有了记录和时钟，新的读数只有三个：

| 读数 | 定义 |
|---|---|
| 迟到 | 每个位置一个：`t − (start + pos / rate)`，正数就是晚了。报 p50、p95、p99 |
| 准时的会话 | 没有任何一个位置迟到超过容差的会话 |
| 容量 | 一台机器上同时维持的准时会话的最大数目 |

容差写在 workload 里，每条流不一样：音频是播放缓冲的长度，文字是人读的速度。

**容量是 cesium 唯一对外报告的数**。它回答的是部署的人真正关心的问题：这台机器能同时接多少通电话、多少个会说话的回答，而且一个都不卡。`cesium bench <pipeline>` 做的就是这件事：逐步增加同时打开的会话数，找到准时会话的最大数目。

### 3.4 全双工的两个读数

全双工通话还有两个来自 Full-Duplex-Bench 的读数：**响应延迟**是用户停止说话到模型下一段有声的音频到达的时间；**停止延迟**是打断发出到最后一个音频位置到达的时间。

## 4 怎么量才可信

### 4.1 负载是数据

同一个服务在不同负载下的表现可以天差地别：请求是同时到达，还是按泊松过程陆续到达；提示词多长；回答多长；有没有共享的前缀。cesium 把负载写成数据文件（workload），全部公开，任何人都能复现每一个数。

负载里还要防作弊。前缀缓存会让重复的提示词变得极其便宜，所以每个会话要带一个唯一的标记，让缓存在会话之间打散，在会话之内保留。这和 MLPerf 的审计、InferenceX 的做法一致。

### 4.2 噪声

GPU 上的时间有波动：不同的机器、不同的时钟频率、同一台机器的不同时刻。cesium 的 `bench/results/` 里每个数都是单次运行，差别在 10% 以内当作噪声。要更有把握时，用 `cesium bench --repeats N` 多跑几次。

波动的不只是时间，还有输出本身。同一个请求和不同的请求凑进一个 batch，kernel 的归约顺序可能不同，得到的 logits 就有细微差别，温度为 0 也一样。Thinking Machines 的 [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) 讲清了原因：kernel 对 batch 大小不是不变的。所以在负载下比较两个引擎的输出，逐字不同不等于有错；要判断对错，得在固定的输入和 batch 上逐 token 对照，cesium 的模型测试就是这样拿小模型和 transformers 比的。

### 4.3 尺子分层

端到端的数告诉你快没快，不告诉你为什么。cesium 给每一层配了自己的检验（oracle，改对了没有）和自己的尺子（快了没有）：

| 层 | 改对了没有 | 快了没有 | 要不要 GPU |
|---|---|---|---|
| kernel | 和 torch 参考实现比 | 给定形状下每次调用的耗时 | 要 |
| stepper | 和 transformers 在小随机模型上逐 token 相同 | 单步代价 | 正确性在 CPU 上就能测 |
| 调度器 | 单元测试；在小模型上换调度不改变输出 | 在 CPU 上回放一份 trace 的迟到 | 不要 |
| 端到端 | 各流水线的输出检查 | 容量 | 要 |

把各层接起来的是**归因**：引擎按节点记下每个位置的时间花在了哪里，等输入、等调度、在计算。因为整个系统只有一个调度器、一个钟，各段加起来应当等于客户端看到的时间。这一点要靠架构保证：如果每个阶段是一个独立的引擎、各有各的钟，各段的时间就加不起来。

「换调度不改变输出」这一条也值得一提。它要求随机采样不受 batch 里有谁影响：cesium 的每一次采样由（会话、位置、第几次抽样）这三个数决定随机数，不依赖一个整批共享的随机数生成器。这样，同一个会话在 batch 里和谁在一起、被调度了几次，采出来的结果都一样。

### 4.4 拿别人的工具对着跑

cesium 的测量代码不 import 引擎，可以单独拿去量任何 OpenAI 兼容的服务：

```bash
python -m cesium.bench.client --url http://localhost:8000 --model <model>
```

反过来，别人也可以用 `vllm bench serve` 对着 cesium 跑，TTFT、TPOT 的定义是一样的。

## 5 读一份真实的结果

下面是 cesium 在一张 H100 80 GB 上跑 PersonaPlex-7B 的结果（`bench/results/personaplex/`）。每通电话每 80 ms 送来一帧 1,920 个采样，实时地持续 30 秒，也就是 375 帧；128 通电话共享同一个帧时钟。一帧的声音如果比麦克风送来它的时刻晚了一帧以上（80 ms），算作迟到，因为下一帧已经到了。

| 通话数 | p50 | p90 | p99 | 最大 | 迟到的帧 | Mimi 编码 | 模型一步 | Mimi 解码 |
|---|---|---|---|---|---|---|---|---|
| 128 | 46.2 ms | 49.0 ms | 50.2 ms | 74.1 ms | **0 / 48,000** | 6.2 ms | 33.9 ms | 5.6 ms |

逐列读：

- **p50 到最大**是端到端的延迟，从麦克风进到扬声器出，经过整条流水线。最大值 74.1 ms 出现在第一帧，其余每一帧时间里最差的一帧在 42 到 51 ms 之间。
- **迟到的帧**是 0：48,000 帧里没有一帧晚于 80 ms。这是「容量至少 128」的证据。
- **最后三列**是一个 batch 在 worker 上的耗时，batch 里是全部 128 通电话。三者加起来约 46 ms，在 80 ms 的预算以内。模型一步 33.9 ms，而且到 128 通为止，每多一通电话一步只多 0.2 ms：权重每步只读一次，所有电话共享。

这张表的价值在于它同时说明了三件事：一台机器能接多少（容量），每一帧离截止时间还有多少余量（延迟分布），时间花在了哪里（每个 stepper 一步的耗时）。Part II 会讲清楚是什么样的数据结构和调度让这三件事同时成立。

## 6 总结与测试题

### 6.1 课程总结

LLM 服务的常用读数是 TTFT、ITL、TPOT、E2EL 和吞吐，名字容易混淆，cesium 照抄 vLLM 的定义。延迟要看分位数，实时系统尤其要看 p99。goodput 只数满足延迟目标的部分，一对 TTFT、TPOT 目标就是一个时钟。首音和 RTF 各有盲点。cesium 只记「每个位置什么时候到」，从中读出迟到、准时的会话和容量，容量是唯一对外的数。可信的 benchmark 要把负载写成公开的数据、打散缓存、承认 10% 的噪声，并且分层：每层有自己的检验和尺子，归因把各层接起来，前提是整个系统只有一个钟。

### 6.2 测试题

1. 一个请求生成了 101 个 token，第一个在 0.5 s 到达，最后一个在 5.5 s 到达，TPOT 是多少？
2. 为什么一段 RTF 为 0.5 的回答，仍然可能被听到卡顿？
3. 一个音频流的时钟是 `start = 0.3 s`、`rate = 12.5`（帧/s），第 10 帧在 1.15 s 到达。它迟到了吗？迟到多少？
4. 为什么说 goodput 的延迟目标「就是给文字定了一个时钟」？
5. 为什么 benchmark 的负载里要给每个会话加一个唯一标记？
6. 为什么「各段时间之和等于客户端看到的时间」要求整个系统只有一个钟？
7. PersonaPlex 的表里，每多一通电话模型一步只多 0.2 ms。用第 2 章的 roofline 解释这个数。

## 参考资料

- [vLLM benchmark 文档（`vllm bench serve`）](https://docs.vllm.ai/en/latest/contributing/benchmarks.html)
- [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving（OSDI 2024）](https://arxiv.org/abs/2401.09670)
- [Andes: Defining and Enhancing Quality-of-Experience in LLM-Based Text Streaming Services（Liu et al., 2024）](https://arxiv.org/abs/2404.16283)
- [MLPerf Inference Benchmark（Reddi et al., 2019）](https://arxiv.org/abs/1911.02549)
- [Full-Duplex-Bench: A Benchmark to Evaluate Full-duplex Spoken Dialogue Models on Turn-taking Capabilities（Lin et al., 2025）](https://arxiv.org/abs/2503.04721)
- [cesium bench：PersonaPlex 的实测结果](https://github.com/justkyriecai/cesium/tree/main/bench/results/personaplex)
- [zero-to-sglang：Benchmark 入门](https://zero-to-sglang.datawhale.cc/ch/)
- [Thinking Machines：Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
