# 第 1 章 cesium：实时推理引擎长什么样

Part I 的最后一节列出了一句话：输出是一条带时钟的流，每个位置都有截止时间，早到没有价值，晚到有代价。语音、视频、机器人都满足这句话，而且往往不止一个模型参与生成同一条流。

这一章先看上一代引擎怎样服务这样的模型：把每个模型做成一个阶段（stage），每个阶段一个引擎，再把它们串起来。这个做法能跑，而且做得很深，但它有几个调参调不掉的问题。然后看 cesium 的回答：从「真实世界是带时钟的流」这一句话出发，推出四个数据结构和一个调度器。最后给出 cesium 仓库的地图和 Part II 的路线。这一章只讲概念，没有代码走读；从第 2 章起，每章先讲概念，再读代码，再把它写进我们自己的 mini-cesium。

## 1 本章学习目标

完成本章学习后，你将能够：

1. 描述 vLLM-Omni 和 SGLang-Omni 怎样把一个多模型的会话拆成阶段来服务。
2. 说出阶段式架构的三个结构性问题，并解释为什么它们靠调参解决不了。
3. 说出 cesium 的四个数据结构，以及每一个怎样从「真实世界是带时钟的流」推出来。
4. 说明 cesium 的调度器只做的那一件事，以及它看得见、阶段式调度器看不见的东西。
5. 在 cesium 的仓库里找到每个数据结构和调度器各部分的源码。

## 2 上一代引擎怎样服务一个会说话的模型

### 2.1 一个模型一个阶段

以 Qwen3-Omni 为例。它由三个模型组成：thinker 写文字，talker 读 thinker 的隐状态说出语音编码，code2wav 把编码变成声音（Part I 第 3 章）。vLLM 和 SGLang 都是为一个自回归模型设计的，最自然的扩展方式是：每个模型起一个引擎，前面放一个协调者，引擎之间用连接器传数据。

**vLLM-Omni** 把这个思路系统化了。它把模型拆成若干**阶段**，每个阶段声明自己的执行类型（自回归、生成或扩散）和上游的阶段，组成一张有向无环图。Qwen3-Omni 是 thinker、talker、code2wav 三个阶段。每个大语言模型阶段的副本是一个独立的 vLLM EngineCore 进程，运行一个 vLLM 调度器的子类；一个 Orchestrator 负责请求在阶段之间的路由、取消和输出的排序，不做 GPU 上的调度决策；阶段之间的数据经过连接器传递，单机默认走共享内存。每个阶段在部署配置里写明放在哪张卡、最多几个序列、占多少显存：官方的双卡部署把 thinker 放在第一张卡，talker 和 code2wav 放在第二张卡，分别占这张卡显存的 0.6 和 0.1。

**SGLang-Omni** 是一个单独的仓库，结构相似而更细：Qwen3-Omni 的语音流水线有 7 个阶段（预处理、图像编码、音频编码、thinker、解码、talker、code2wav），默认每个阶段一个操作系统进程。一个 Coordinator 负责路由，每个阶段有自己的调度器，按阶段配置显存比例；同一台机器上的阶段之间用 CUDA IPC 直接传张量。

两者都不是简单地「一个跑完再交给下一个」。vLLM-Omni 的 `async_chunk` 让 thinker 每生成一个 token 就把隐状态推给 talker，talker 攒够一块编码（官方部署第一块 4 帧，之后 25 帧）就推给 code2wav；下游的请求在上游请求到达时就预先建好，等着数据。SGLang-Omni 用 `stream_to` 和 `enable_partial_start` 做同样的事。在实时方面，SGLang-Omni 有带容量和溢出策略的会话图边、按墙上时间节流输出的 `max_output_lead_ms`、级联里共享的媒体时钟；两者都有全双工、打断，满载时都会拒绝新会话。

两个项目的作者都讲过自己的设计：vLLM-Omni 团队在 vLLM 香港首次 meetup 上的[项目分享](https://youtu.be/sgwNfsNnR9I)，SGLang 团队的博客 [Unified Runtime for Full-Duplex Interactive Intelligence with SGLang Omni](https://www.sglang.io/blog/omni-interactive-runtime) 和 [SGLang Omni: Serving Multi-Stage Omni Models with Heterogeneous Stage Scheduling](https://www.sglang.io/blog/spg-topology)。读完这一章再去看，更容易看出它们和 cesium 在哪里分开。

所以上一代引擎缺的不是功能。缺的是一个位置：没有任何一个组件能看见整条会话，并据此决定 GPU 下一步算什么。

### 2.2 三个调参调不掉的问题

cesium 的 README 把阶段式架构的问题归成三条：

**没有谁看得见整个会话。** 每个阶段只调度自己。thinker 的调度器不知道 talker 那边的哪个会话快要断音了，code2wav 的调度器不知道 thinker 那边哪个会话刚开始、首音还没出来。阶段之间只通过「数据到了没有」耦合，没有任何一个调度器为「用户什么时候听到」这件事排程。负载上来时，每个阶段都加一层自己的排队，首音的延迟是各层排队之和。

**资源在启动时就切好了。** 每个阶段的显存在启动时固定。在第二张卡上，talker 占 0.6、code2wav 占 0.1，这两个数要事先估好；运行时 talker 的 KV 不够了，也借不到 code2wav 闲着的那部分。同一张卡上的几个阶段进程还要分时共享 GPU：SGLang-Omni 的代码里写着，一张卡上 GPU 在阶段进程之间轮流分时间片，所以它在共置部署里把 code2wav 搬进 talker 的进程，放在一个高优先级的 CUDA stream 上，免得它等自己的轮次。这是一个很聪明的补丁，但它说明了问题：谁先用 GPU 由操作系统和驱动决定，而不是由谁更急决定。

**优化是耦合的。** 一个改动往往要同时穿过阶段、连接器和协调者。优化的空间被架构的边界切碎了，每个改动的验证成本都很高。

还有一个更隐蔽的问题：**等待是旋钮，不是推论。** 批处理要「攒」：等一等，让更多会话搭同一班车，一步的固定开销只付一次（Part I 第 2 章）。可是等多久？在阶段式架构里，这是一个手调的参数：SGLang-Omni 给全双工的声码器留了 `gather_window_ms`（MiniCPM-o 默认 22.5 ms）；vLLM-Omni 的生成调度器可以设一个最长等待和一个最小 batch（`_generation_max_wait_s`、`_generation_min_batch_size`），自回归阶段还有一个默认关闭的 prefill 准入闸门（`ar_prefill_admission_max_wait_ms` 等三个参数）。这些参数在一种负载下调好，换一种负载就不对了，因为「能等多久」本来取决于每个会话离它的截止时间还有多远，而阶段的调度器看不见截止时间。

截至本文写作时（vLLM-Omni `777dc7a`、SGLang-Omni `a385eac`），在两者的代码里都没有找到按截止时间排序 GPU 工作的调度，也没有找到在线拟合的代价模型。这是对两个快照的检索结论，不是对它们未来的断言。

## 3 cesium 的回答：一句话

cesium 不去编排引擎。它从一句话出发：**真实世界是带时钟的流**。

要播放的语音、读者在等的文字、屏幕要显示的帧、电机要执行的动作，都是流；流里的每个位置有一个它被消费的时刻。四个数据结构从这句话推出来，其余的一切名字又从这四个推出来：

| 数据结构 | 它是什么 |
|---|---|
| **流**（Stream） | 世界本身：有界的、按位置编号的、带时钟的数据。时钟说明每个位置什么时候被消费，截止时间从时钟读出，并沿着流水线向上游继承 |
| **Stepper** | 一个模型怎样跟上世界：一次走一步。自回归 decode、一步去噪、一次编码、一个声码器窗口，都是一步 |
| **页**（Page） | stepper 在两步之间保存的状态。每张卡一个 arena，一个分配器管所有 arena；权重、KV cache、潜变量、模型之间传的隐状态都是其中的页 |
| **流水线**（Pipeline） | 一个会话加入哪些流，经过哪些 stepper。它是纯数据：能打印，能比较 |

在这四个数据结构之上，只有一个调度器，它只做一件事：**让每个时钟准时**。

### 3.1 流

流是一串按位置排好的数据，由一个节点写（或者由客户端给），可以被任意多个节点和客户端读。它有一个缓冲区上限：写的一方领先最慢的读者太多，就不再被调度。这是 cesium 里**唯一的流控**。流写完了就关闭。截断一条流，它的写者和下游的一切都跟着退回去：要撤回已经生成、还没播出的内容时，回滚就是这样实现的。

流可以有一个**时钟**：`start`、`rate`、`lead` 三个数，位置 p 在 `start + p / rate` 时被消费，截止时间是这个时刻减去 `lead`。时钟可以挂在输出流上（播放器），也可以挂在输入流上（麦克风）。

### 3.2 Stepper

stepper 是模型唯一要实现的接口，只有三个方法：`manifest` 说明它要什么、怎样前进；`bind` 在启动时一次性从 arena 里拿走权重和状态需要的显存；`step` 把一个 batch 里的每一步往前推一步。前进方式只有三种：**自回归、窗口、去噪**，正是 Part I 第 4 章那张表的三列。

stepper 从不决定跑哪些步、什么时候跑，也从不自己分配显存。名字取自步进电机：步进电机从不决定什么时候转，它等控制器给脉冲。

### 3.3 页

每张卡上一块 arena，所有模型共用。权重是钉住的连续块；KV、潜变量、编解码器的状态、模型之间传递的隐状态是大小各异的页。页有引用计数，可以共享；一个按内容的索引让前缀缓存成为自然的副产品；arena 满了按最近最少使用淘汰。显存在模型之间流动，而不是在启动时切好。抢占也因此变得通用：状态都是页，被抢占的会话就是把页释放掉，以后重算。

### 3.4 流水线

流水线是节点和流组成的纯数据。一个节点说明它用哪个 stepper，读哪条流（最多一条），写哪些流（命名为 `节点.输出`）；没有节点写的流是客户端给的。Part 0.2 里 `cesium explain` 打印的就是流水线。流水线不重复 stepper 的前进方式，那是 stepper 自己在 manifest 里说的。

### 3.5 一个调度器

每一轮，对每个 stepper：收集所有能跑的节点，按它们下一个产出的截止时间排序，最早的在前，没有截止时间的排最后；然后依次装进一个 batch，直到 token 上限、时间上限，或者再装就会让最早的截止时间失守。显存在装的同时分配。截止时间来自时钟：播放器的时钟给出 code2wav 每个位置的截止时间，减去 code2wav 一步的时长，就是 talker 对应位置的截止时间，再减去 talker 一步的时长，就是 thinker 的。

这个调度器看得见阶段式调度器看不见的三样东西：**所有会话的所有节点**、**每条流的时钟**、**每一步的代价**（一个在线拟合的模型）。有了这三样，前面那几个问题都有了自然的答案：

- 谁先用 GPU？截止时间最早的。thinker 的一步和 code2wav 的一步可以直接比较谁更急。
- 等多久再发一个 batch？还有输入要从外界来的时候（比如一通电话的麦克风），等到最早的截止时间减去这个 batch 预计要跑的时间，再留 8 ms 余量；没有输入要来，就不等。它是从截止时间和代价模型推出来的，不是旋钮。
- 显存怎么分？不分，所有模型共用一个 arena。
- 能不能再接一个会话？问代价模型：加上它，一轮还来不来得及。来不及就拒绝。

下面这张图来自 cesium 的 README，左边是阶段式的链条，右边是 cesium：

<div align="center">
    <img src="./images/1-1-stage-engines-and-cesium.svg" alt="阶段式引擎与 cesium" width="800">
<p><em>图 1. 阶段式引擎与 cesium</em></p>
</div>

## 4 先看结果

架构的好坏最终要用数字说话。cesium 在两张 H100 上服务 Qwen3-Omni-30B-A3B，和 vLLM-Omni 0.32.0 的官方双卡部署对比，两边模型的切分方式相同（thinker 在第一张卡，talker 和 code2wav 在第二张卡）：

| | cesium | vLLM-Omni |
|---|---:|---:|
| 首音，同时 16 个会说话的回答 | **0.14 s** | 1.19 s |
| 首音，同时 32 个回答 | **0.36 s** | 1.49 s |
| 听众听到的静音，同时 32 个回答 | **0.03 s** | 0.54 s |
| p99 首音，vLLM-Omni 自己的 benchmark，1 路 | **136 ms** | 1478 ms |
| 首音中位数，vLLM-Omni 自己的 benchmark，16 路 | **328 ms** | 894 ms |

这些数都是单次运行，10% 以内算噪声。同一份结果也说明了 vLLM-Omni 领先的地方：长回答、8 路及以上并发时，它每秒墙上时间产出的音频更多。第 8 章会逐行解读这张表：哪些差距来自整图调度，哪些来自一层一层的优化，cesium 还落后在哪里。

## 5 cesium 不做什么

cesium 的 DESIGN.md 列了几条刻意不做的事：

- 没有阶段这个抽象。只有模型和流。
- token 的路径上没有协调者。
- 调度器里没有任何模型相关的代码。
- 没有张量编译器。kernel 是一个注册表，更快的实现都要和 torch 参考实现比对。

还有一些是现在还没做的：张量并行、多机、投机解码、量化、omni 模型的视频输入。cesium 也还没有服务任何 VLA 模型。

## 6 仓库地图

cesium 的调度器和数据结构是 Rust，通过 pyo3 暴露给 Python，叫 `cesium._core`；模型、kernel、引擎循环和 HTTP 服务是 Python。

```text
cesium/
├── core/src/                Rust：数据结构与调度器（不碰设备）
│   ├── stream.rs            流与时钟
│   ├── page.rs              arena：块、slab、页、引用计数、内容索引
│   ├── pipeline.rs          流水线：节点与流
│   ├── cost.rs              代价模型：可加的资源向量，递推最小二乘
│   ├── count.rs             计数：交付了多少、迟到了多少
│   ├── sched/
│   │   ├── mod.rs           共用的类型：Manifest、Step、Batch、Session……
│   │   ├── door.rs          门：打开、拒绝、追加、关闭
│   │   ├── deadline.rs      截止时间：从时钟继承
│   │   ├── tick.rs          一轮调度：候选、排序、装 batch、攒批
│   │   ├── complete.rs      一个 batch 跑完：写回流、结束会话
│   │   ├── rewind.rs        抢占与截断回滚
│   │   ├── autoregressive.rs  一种前进方式一个文件
│   │   ├── window.rs
│   │   └── denoise.rs
│   └── py.rs                pyo3 边界
├── python/cesium/
│   ├── stepper.py           stepper 的接口：Manifest、Binding、Stepper
│   ├── pipeline.py          流水线的 Python 构造器
│   ├── engine.py            引擎：一个调度器、每张卡一个 worker
│   ├── arena.py             把 arena 的页变成 torch 张量的视图
│   ├── batch.py             把一个 batch 的步变成模型的输入张量
│   ├── graph.py             CUDA Graph 的捕获与回放
│   ├── kernels/             kernel 注册表：Triton 优先，torch 参考实现兜底
│   ├── models/              每个架构一个文件（或一个包）
│   ├── catalog.py           服务什么：一行一条流水线
│   ├── assembly.py          每条流水线怎样组装成 stepper
│   ├── server.py            服务本身：Server、Session
│   ├── api.py               OpenAI 兼容的 HTTP API
│   ├── calls.py             /v1/realtime 上的全双工通话
│   ├── front.py             每个服务都有的部分：拒绝、/health、/metrics
│   └── bench/               尺子：cesium bench
└── tests/                   一层一个目录，每层有自己的 oracle
```

规模上，Rust 核心不算测试约 5,800 行，其中调度器 `sched/` 约 3,200 行；Python 的引擎部分（`stepper.py`、`pipeline.py`、`engine.py`、`arena.py`、`batch.py`、`graph.py`）合起来约 1,600 行。

## 7 Part II 的路线

接下来的章节按这个顺序展开，每章都有概念和代码两篇，代码篇读真实的 cesium，再把对应的部分写进我们自己的 mini-cesium：

| 章 | 讲什么 | mini-cesium 里加了什么 |
|---|---|---|
| 第 2 章 四个数据结构 | 流与时钟、stepper、页、流水线 | `Clock`、`Stream`、`Arena`、`Manifest`、`Stepper`、`Pipeline` |
| 第 3 章 一个会话的旅程 | 从 HTTP 请求到一段播出去的声音 | 一个先来先服务的调度器和引擎循环，跑通第一个会话 |
| 第 4 章 时钟与调度 | 截止时间的继承、EDF、攒批、代价模型 | 截止时间、EDF 排序、hold、`CostModel` |
| 第 5 章 页与显存 | arena、前缀缓存、抢占 | 按步补页、前缀复用（`_resume`、`_publish`） |
| 第 6 章 门、打断与全双工 | 准入、截断回滚、一通电话怎样准时 | 门（`open`、`_round`）、截断回滚（`_rewind`）、全双工流水线 |
| 第 7 章 动手 | 把零件拼起来，跑三个实验 | 完整的 [`mini_cesium.py`](../code/mini_cesium.py) |
| 第 8 章 对照 | 上一代的问题与 cesium 的回答 | |

mini-cesium 只用 Python 标准库，模型是假的，时间是虚拟的：每个 batch 跑多久由假模型的代价函数给出，所以每次运行结果都一样，在笔记本上几秒钟跑完。它刻意保留了真实 cesium 的名字和结构，读完 Part II，你应该能在真实代码里找到它的每一个零件。

## 8 总结与测试题

### 8.1 课程总结

上一代引擎把多模型的会话拆成阶段，每个阶段一个引擎和一个调度器，阶段之间用连接器传数据，由协调者路由。vLLM-Omni 和 SGLang-Omni 都已经做到了阶段之间的流式衔接、全双工、打断和满载拒绝，但这种架构有三个调参调不掉的问题：没有谁看得见整个会话，资源在启动时切好，优化彼此耦合；等多久再发一个 batch 也只能是手调的旋钮。cesium 从「真实世界是带时钟的流」出发，推出流、stepper、页、流水线四个数据结构，加上一个只负责让每个时钟准时的调度器。这个调度器看得见所有会话的所有节点、每条流的时钟和每一步的代价，于是 GPU 先给谁、等多久、显存怎么分、要不要接新会话都有了从数据推出来的答案。

### 8.2 测试题

1. vLLM-Omni 的 Orchestrator 做什么、不做什么？
2. 「阶段之间只通过数据到了没有耦合」会导致什么问题？举一个 thinker 和 code2wav 之间的例子。
3. SGLang-Omni 为什么要把 code2wav 搬进 talker 的进程、放在高优先级的 stream 上？这说明了什么？
4. 为什么说「等多久再发 batch」在阶段式架构里只能是一个旋钮？在 cesium 里它是从什么推出来的？
5. cesium 的四个数据结构各自对应 Part I 第 3 章那张「实时语音的要求」表里的哪几项？
6. 「调度器里没有任何模型相关的代码」这条规则，对一个新模型的接入意味着什么？

## 参考资料

- [cesium README 与 DESIGN.md](https://github.com/justkyriecai/cesium)
- [vLLM-Omni: Fully Disaggregated Serving for Any-to-Any Multimodal Models（Yin et al., 2026）](https://arxiv.org/abs/2602.02204)
- [vLLM-Omni Technical Report（2026）](https://arxiv.org/abs/2610.09307)
- [vLLM-Omni 源码与 async_chunk 设计文档](https://github.com/vllm-project/vllm-omni)
- [SGLang-Omni 源码与文档](https://github.com/sgl-project/sglang-omni)
- [Unified Runtime for Full-Duplex Interactive Intelligence with SGLang Omni（SGLang 博客，2026）](https://www.sglang.io/blog/omni-interactive-runtime)
- [SGLang Omni: Serving Multi-Stage Omni Models with Heterogeneous Stage Scheduling（SGLang 博客，2026）](https://www.sglang.io/blog/spg-topology)
- [vLLM-Omni 项目分享（vLLM 香港首次 meetup，2026，视频）](https://youtu.be/sgwNfsNnR9I)
- [cesium bench：Qwen3-Omni 对 vLLM-Omni 的实测结果](https://github.com/justkyriecai/cesium/tree/main/bench/results/qwen3-omni)
