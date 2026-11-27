# 第 2 章 GPU 入门

上一章说 decode 是访存密集的，所以批处理几乎白来吞吐。这一章把这句话变成可以计算的数字。读完这一章，你应该能拿起一张显卡的参数表和一个模型的配置，估算出它一步 decode 最快要多久、batch 开到多大才开始变慢，以及一张卡的显存够放多少个会话。

推理引擎里很多看似琐碎的工程决定，比如为什么要捕获 CUDA Graph、为什么 batch 大小要取几个固定的档位、为什么声码器要单独开一个线程，都能从这一章的几个数字里推出来。后面讲 cesium 的调度和显存时，会反复用到它们。

## 1 本章学习目标

完成本章学习后，你将能够：

1. 说出 GPU 上算力和显存带宽的数量级，以及它们分别限制了什么。
2. 用 roofline 模型判断一次计算是计算密集还是访存密集，算出 decode 的单步下限。
3. 解释 kernel 启动开销从何而来，CUDA Graph 怎样消除它，代价是什么。
4. 说明 CUDA stream 在一张卡上并行跑多件事的作用。
5. 列出一张卡的显存都花在哪里。

## 2 GPU 的两个关键数字

### 2.1 算力和带宽

GPU 由上百个流式多处理器（SM）组成，每个 SM 里有做矩阵乘法的 Tensor Core 和一小块极快的片上存储（共享内存与寄存器）。SM 外面是几十 MB 的 L2 缓存，再外面是几十 GB 的显存（HBM）。数据从 HBM 读到 SM 里才能参与计算。这些名词第一次见不必记住，Modal 的 [GPU Glossary](https://modal.com/gpu-glossary) 把它们一个词条一个词条地解释了，随用随查。

做推理估算时，只需要记住两个数字。以 H100 SXM 为例：

| 量 | H100 SXM | 含义 |
|---|---|---|
| bf16 稠密算力 | 约 989 TFLOPS | 每秒能做多少次浮点运算 |
| HBM 带宽 | 约 3.35 TB/s | 每秒能从显存读多少字节 |
| 显存 | 80 GB | 权重、KV cache 和一切中间状态都要放下 |

两个数字一比：每从显存读 1 个字节，计算单元能做大约 989 / 3.35 ≈ 295 次运算。一个计算如果每读 1 字节做的运算远少于 295 次，计算单元就会空等数据，瓶颈在带宽；远多于 295 次，瓶颈在算力。

### 2.2 roofline 模型

把上面的比值画成图，就是 **roofline 模型**。横轴是**计算强度**：一次计算的总运算数除以它读写的总字节数。纵轴是能达到的算力。计算强度低时，能达到的算力等于「带宽 × 计算强度」，是一条斜线；高到一定程度，就碰到算力的天花板，变成水平线。两段的拐点在 295 FLOP/字节附近。

<div align="center">
    <img src="./images/2-1-roofline-model.svg" alt="roofline 模型" width="800">
<p><em>图 1. roofline 模型</em></p>
</div>

拿它来看矩阵乘法。一个线性层的权重是 `d_in × d_out` 的矩阵，bf16 下占 `2 × d_in × d_out` 字节。用它处理 b 个位置要做 `2 × b × d_in × d_out` 次运算（每个乘加算 2 次）。只看权重的读取，计算强度约等于 b：

```text
计算强度 ≈ (2 × b × d_in × d_out) / (2 × d_in × d_out) = b   FLOP/字节
```

decode 每步每个会话只有 1 个位置，batch 里有 b 个会话，计算强度就是 b。b 小于两三百时，decode 都落在斜线上，是访存密集的：多加一个会话，权重还是只读一遍，单步时间几乎不变。prefill 一次处理上千个位置，计算强度上千，落在天花板上，是计算密集的。Google DeepMind 的 [How To Scale Your Model](https://jax-ml.github.io/scaling-book/roofline/) 第一章用同样的方法推了一遍矩阵乘法和通信的 roofline，例子更多。

## 3 decode 一步最快要多久

既然 decode 受限于读权重，单步时间的下限就是「权重字节数 ÷ 带宽」：

| 模型 | bf16 权重 | H100 上读一遍的时间 |
|---|---|---|
| Qwen2.5-0.5B | 约 1 GB | 约 0.3 ms |
| 7B 模型 | 约 14 GB | 约 4.2 ms |
| 30B 模型（全部参数） | 约 60 GB | 约 18 ms |

混合专家模型（MoE）每步只激活一部分专家，Qwen3-Omni 的 thinker 总参数约 300 亿，每个 token 只激活约 30 亿。batch 小的时候，只读被选中的专家；batch 大了，几乎所有专家都会被某个会话选中，又回到读全部权重。

真实的单步时间比下限长：KV cache 也要读，而且随上下文增长；还有 attention、采样等访存模式不那么理想的 kernel。但这个下限给出了一个重要的直觉：**一步的代价里，有一大块是固定的**，和 batch 里有几个会话关系不大；剩下的部分随会话数、随每个会话的上下文长度增长。cesium 的代价模型正是这样建的：一步的时间等于一个固定开销，加上分别与行数、token 数、上下文 token 数和要读的状态字节数成正比的几项。Part II 第 4 章会看到这几项是怎么在线拟合出来的。

这个直觉也解释了为什么「攒一攒再跑」有时是对的：如果 10 毫秒后还有一批会话的输入要到，现在为一个会话付一次固定开销，10 毫秒后再为其余的会话付一次，不如等 10 毫秒，让它们一起付一次。前提是等这 10 毫秒不会让任何会话迟到。cesium 的调度器把这件事叫作 hold，Part II 第 4 章细讲。

## 4 kernel 与启动开销

### 4.1 CPU 在给 GPU 派活

GPU 上的每一次计算都是一个 **kernel**：一个矩阵乘法、一次 attention、一次归一化，各是一个 kernel。CPU 把 kernel 一个一个提交给 GPU，每次提交要几微秒。一个 24 层的模型，每层十几个 kernel，一步 decode 就是几百个 kernel，光提交就要一两毫秒。

对 Qwen2.5-0.5B 这样的小模型，GPU 读一遍权重只要 0.3 ms，CPU 提交 kernel 却要一两毫秒，GPU 大部分时间在等 CPU。再加上 Python 解释器自身的开销，小模型的 decode 往往是**开销密集**的，既不受算力限制，也不受带宽限制。计算密集、访存密集、开销密集这三分法，Horace He 的 [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html) 讲得最透；想亲手看到时间花在哪里，GPU MODE 的第一讲 [How to profile CUDA kernels in PyTorch](https://www.youtube.com/watch?v=LuhJEEJQgUM) 演示了怎样用 profiler 找出它们。

### 4.2 CUDA Graph

**CUDA Graph** 的做法是把一整步要提交的 kernel 序列「录」下来，之后每步只提交一次，GPU 按录好的顺序执行。几百次提交变成一次，开销几乎消失。

代价是录下来的图是死的：张量的形状、内存地址都固定了。batch 里有 3 个会话和 5 个会话是两张不同的图。所以引擎会挑几个 batch 大小的档位，每档录一张图；实际 batch 向上补齐到最近的档位，多出来的行做的是无用功。cesium 的档位是 `1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256`（`python/cesium/graph.py`）。

补齐对调度有一个容易忽略的影响：batch 从 32 行变成 33 行，实际跑的是 48 行的图，时间可能一下多出三分之一。如果调度器以为「多一行只多一点点」，它的时间估计就会出错。cesium 让 stepper 在 manifest 里声明它的档位（`position_rows`），调度器按补齐后的大小来估算一步的时间。

## 5 一张卡上并行跑几件事

GPU 上可以有多个 **CUDA stream**，每个 stream 是一条按顺序执行的 kernel 队列，不同 stream 上的 kernel 可以同时跑，各占一部分 SM。

这在多模型的流水线里很有用。Qwen3-Omni 的 code2wav 把语音编码变成声音，一次处理几十帧，一步可能比 talker 的一步长得多；如果它和 talker 排在同一个队列里，talker 的每一步都得等它跑完。cesium 给每张卡一个 worker（一个线程加上每张卡上的 CUDA stream），同一张卡上的 stepper 默认共用这个 worker，按顺序跑；manifest 里声明 `own_worker` 的 stepper 有自己的 worker，和别人并排跑。只有不持有 arena 页的 stepper 才能这样做，原因在 Part II 第 5 章：一页显存可能在一步还没跑完时被释放，另一个 worker 就会拿到它。

## 6 显存都花在哪里

一张卡的显存大致分成这几块：

1. **权重**：bf16 下每个参数 2 字节，7B 模型约 14 GB。
2. **KV cache**：上一章的公式，每个会话随上下文增长。
3. **其他每会话状态**：多模型流水线里，模型之间传递的隐状态、扩散模型的潜变量、循环结构模型的递推状态。
4. **激活与工作区**：一步前向中的临时张量、kernel 的工作区。
5. **CUDA Graph**：每张录下的图都要保留它的静态缓冲区。

推理引擎一般在启动时一次性划走大部分显存，自己管理。vLLM 的参数叫 `gpu_memory_utilization`，SGLang 叫 `mem_fraction_static`。cesium 在每张卡上划出一块 **arena**，默认占第一张卡的 0.9、其余卡的 0.6，用 `--gpu-memory-utilization` 调整。前三项都从 arena 里按页分配；激活、工作区和 CUDA Graph 用的是 arena 之外剩下的那部分。

上一代的多模型引擎还有一种做法：每个模型（每个阶段）各自启动一个引擎，各自划走固定比例的显存。Qwen3-Omni 的三个模型放在两张卡上时，thinker 占一张卡的多少、talker 和 code2wav 各占另一张卡的多少，都要在启动前配好。Part II 会看到，cesium 的「一张卡一个 arena、所有模型共用」是对这种做法的直接回答。

## 7 多张卡

模型放不进一张卡，或者一张卡的速度不够时，就要用多张卡。常见的方式有两种：**张量并行**把每一层的矩阵切开，每张卡算一部分，每层结束时交换结果；**流水线并行**把不同的层放到不同的卡上。

多模型流水线还有一种更自然的方式：不同的模型放在不同的卡上。cesium 服务 Qwen3-Omni 时，把 thinker 放在 `cuda:0`，talker 和 code2wav 放在 `cuda:1`，thinker 的隐状态跨卡传给 talker。视频模型一步太贵，cesium 还会把 MiniMax-H3 的 transformer 按序列切到几张卡上（序列并行，第 4 章）。语言模型的张量并行和多机，cesium 目前都还不支持。

## 8 总结与测试题

### 8.1 课程总结

GPU 的算力和带宽之比在 300 FLOP/字节左右，roofline 模型用这个比值把计算分成访存密集和计算密集两类。decode 的计算强度约等于 batch 大小，在两三百以内都是访存密集的，单步时间的下限是「权重字节数 ÷ 带宽」，一步的代价里有一大块固定开销。小模型还要受 kernel 启动开销的限制，CUDA Graph 用固定形状的录制消除它，代价是 batch 要补齐到档位。CUDA stream 让一张卡上并行跑几件事，长步的 stepper 可以有自己的 worker。显存里放着权重、KV cache、各种每会话状态、激活和图，cesium 用每卡一个 arena 管理前三项。

### 8.2 测试题

1. A100 的 bf16 稠密算力约 312 TFLOPS，HBM 带宽约 2 TB/s。它的 roofline 拐点在多少 FLOP/字节？
2. 一个 7B 模型在 H100 上做 decode，batch 从 1 增加到 64，单步时间大约怎样变化？为什么？
3. 为什么说 MoE 模型在小 batch 和大 batch 下的「权重读取量」不一样？
4. CUDA Graph 的档位如果只有 1、64、256 三档，会有什么问题？
5. 为什么只有不持有 arena 页的 stepper 才能有自己的 worker？（提示：想想一个会话被中途取消时会发生什么。）
6. 一张 80 GB 的卡放 7B 模型，arena 占 0.9，每个会话的 KV 是 112 KiB/token，平均上下文 2,000 token，大约能同时放多少个会话？

## 参考资料

- [NVIDIA H100 Tensor Core GPU Datasheet](https://www.nvidia.com/en-us/data-center/h100/)
- [Roofline: An Insightful Visual Performance Model for Multicore Architectures（Williams et al., 2009）](https://dl.acm.org/doi/10.1145/1498765.1498785)
- [Making Deep Learning Go Brrrr From First Principles（Horace He）](https://horace.io/brrr_intro.html)
- [CUDA Graphs，CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness（Dao et al., 2022）](https://arxiv.org/abs/2205.14135)
- [zero-to-sglang：GPU 入门](https://zero-to-sglang.datawhale.cc/ch/)
- [Modal：GPU Glossary](https://modal.com/gpu-glossary)
- [How To Scale Your Model：All About Rooflines（Google DeepMind）](https://jax-ml.github.io/scaling-book/roofline/)
- [GPU MODE Lecture 1：How to profile CUDA kernels in PyTorch（视频）](https://www.youtube.com/watch?v=LuhJEEJQgUM)
