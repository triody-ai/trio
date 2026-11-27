# 第 1 章 LLM 推理入门

cesium 服务的模型五花八门：会说话的助手、全双工电话、视频生成，但拆开来看，骨架几乎都是自回归的 Transformer。Qwen3-Omni 的 thinker 和 talker 是，PersonaPlex 的主干也是。所以理解实时推理，要先理解一个大语言模型（LLM）是怎样一个 token 一个 token 生成出来的，推理引擎又在其中做了哪些优化。

这一章从 token 和 Transformer 讲起，经过自回归生成、KV cache、prefill 与 decode，再到连续批处理、分页 KV cache 和前缀缓存这些上一代引擎的核心技术。最后一节指出这些技术共同的目标「尽快」，并说明它为什么不够用。这个问题贯穿整门课。

## 1 本章学习目标

完成本章学习后，你将能够：

1. 说出 tokenizer、embedding、attention、MLP 和 logits 在一次前向中各做什么。
2. 解释自回归生成为什么需要 KV cache，并算出一个模型每个 token 的 KV 占多少字节。
3. 区分 prefill 和 decode 两个阶段，说明它们的计算特点为什么不同。
4. 说明连续批处理、分页 KV cache、前缀缓存和分块 prefill 各自解决什么问题。
5. 说清「尽快生成」和「准时交付」是两个不同的目标。

## 2 从文字到 logits

### 2.1 token

模型不直接读文字，它读的是整数。tokenizer 把一段文字切成若干片段，每个片段在词表里有一个编号，这个编号就是 token。Qwen2.5 的词表有 15 万多个 token，常见的英文单词往往是一个 token，中文里常用的字和词也多半是一个 token。

对话模型还多一步：用 chat template 把多轮对话拼成一段文字，在角色之间插入特殊 token，比如 `<|im_start|>user`。模型见到的始终是一串整数。

### 2.2 一次前向

Transformer 把这串整数变成下一个 token 的概率分布，经过的步骤是固定的：

1. **embedding**：用 token 编号查表，每个 token 变成一个向量，长度是模型的隐藏维度，Qwen2.5-0.5B 是 896。
2. **若干层 Transformer 块**，每层两部分：
    - **attention**：每个位置用自己的 query 去和它之前所有位置的 key 比较，按相似度加权它们的 value。这是位置之间唯一交换信息的地方。因为只能看自己和之前的位置，这种 attention 叫因果注意力。
    - **MLP**：每个位置单独过一个两层的前馈网络，不和别的位置交换信息。

    每部分都带残差连接和归一化。Qwen2.5-0.5B 有 24 层。
3. **LM head**：最后一层的输出乘上一个「隐藏维度 × 词表大小」的矩阵，得到每个 token 的分数，叫 logits。

attention 里的 query、key、value 是同一个向量乘上三个不同的权重矩阵得到的。为了省显存，现代模型的 key 和 value 往往比 query 少几个头，几个 query 头共用一组 key/value，这叫分组查询注意力（GQA）。Qwen2.5-0.5B 有 14 个 query 头，只有 2 个 key/value 头。

如果对 attention 还没有直观的印象，3Blue1Brown 的两集动画 [Transformers, the tech behind LLMs](https://www.youtube.com/watch?v=wjZofJX0v4M) 和 [Attention in transformers, step-by-step](https://www.youtube.com/watch?v=eMlx5fFNoYc) 看完再读下面的内容会轻松很多。

### 2.3 采样

logits 经过 softmax 变成概率分布，从中选一个 token，就是采样。最简单的是贪心：直接取概率最大的。更常见的是带温度的随机采样：temperature 越低，分布越尖，输出越稳定；再加上 top-p 或 top-k，只在概率最高的一部分 token 里抽。

随机采样需要随机数。推理引擎要决定这个随机数从哪里来：每次运行都不同，还是给定种子就能复现。这件事看似细节，到了需要回滚重算的时候（Part II 第 6 章）就变得重要：重算出来的 token 应该和第一次一样。

## 3 自回归生成

### 3.1 一次一个 token

模型一次前向只预测下一个 token。生成一段回答的过程是：把提示词送进去，采样出第一个 token；把它接在后面，再前向一次，采样出第二个；如此往复，直到采到结束 token 或者达到长度上限。每个新 token 都依赖之前所有的 token，这就是**自回归**。

这意味着一段 500 个 token 的回答至少要做 500 次前向，而且必须一次接一次，不能并行。生成的速度，归根结底取决于一次前向有多快。

### 3.2 重复的计算

朴素的做法每次都把整段序列重新送进模型。可是因果注意力有一个性质：第 i 个位置的输出只依赖前 i 个位置，后面接上新 token 不会改变它。所以第 i 个位置的 key 和 value 一旦算出来就不会变。每次重算它们是纯粹的浪费，而且序列越长浪费越多：生成第 n 个 token 要重算 n 个位置，总代价随长度平方增长。

## 4 KV cache

### 4.1 把 key 和 value 存起来

解决办法很直接：每个位置的 key 和 value 算出来后存进显存，下一步只为新 token 计算 query、key、value，attention 时把新 token 的 query 和缓存里所有的 key、value 放在一起算。这块存储就是 **KV cache**。有了它，每步只处理一个新位置，代价随长度线性增长。

<div align="center">
    <img src="./images/1-1-autoregressive-decoding-and-kv-cache.svg" alt="自回归生成与 KV cache" width="800">
<p><em>图 1. 自回归生成与 KV cache</em></p>
</div>

代价是显存。KV cache 随序列长度增长，并发的会话越多，它占得越多。在一个 LLM 服务里，权重之外的显存几乎都给了 KV cache，它直接决定能同时服务多少个会话。

### 4.2 KV cache 有多大

每个 token 的 KV cache 大小可以直接算：

```text
每个 token 的 KV 字节数 = 2（K 和 V）× 层数 × KV 头数 × 每头维度 × 每个数的字节数
```

以 Qwen2.5-0.5B 为例，24 层，2 个 KV 头，每头 64 维，bf16 每个数 2 字节：

```text
2 × 24 × 2 × 64 × 2 = 12,288 字节 ≈ 12 KiB / token
```

一段 4,000 token 的对话约 48 MiB。换成 Orpheus-3B（Llama 3.2 3B 的结构，28 层，8 个 KV 头，每头 128 维），每个 token 是 112 KiB，同样长的对话要 440 MiB。GQA 的价值在这里一目了然：KV 头数直接出现在公式里。kipply 的 [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/) 用同样的算法把参数、KV cache 和每一步要读写的字节都算了一遍，是这类估算的好范本。

## 5 prefill 与 decode

### 5.1 两个阶段

有了 KV cache，生成就分成了两个阶段：

- **prefill**：把整段提示词一次送进模型，算出所有位置的 KV 存进缓存，同时得到第一个 token 的 logits。提示词有几百、几千个 token，它们可以在一次前向里并行计算。
- **decode**：之后每步只送一个新 token，读出全部缓存，算出下一个 token。

两个阶段做的是同一种计算，区别只在一次处理多少个位置。cesium 的说法很直白：prefill 只是一步处理 n 个 token 的前向。一段提示词是一步跑完，还是切成几块分几步跑，由调度器决定。

### 5.2 两个阶段的瓶颈不同

一次前向要把模型的全部权重从显存读一遍。prefill 一次处理上千个位置，每读一个权重要做上千次乘加，计算单元是瓶颈，这叫**计算密集**（compute-bound）。decode 每步只有一个位置，读了整个模型的权重却只做很少的计算，大部分时间在等显存把数据送过来，这叫**访存密集**（memory-bound）。

这个区别决定了几乎所有推理优化的方向。decode 既然受限于读权重，那么让很多个会话共用一次权重读取，也就是**批处理**，几乎是白来的吞吐。第 2 章会用 roofline 模型把这件事讲成数字。

## 6 上一代引擎的四个核心技术

### 6.1 连续批处理

最早的批处理是静态的：凑齐一批请求，一起跑完，再凑下一批。问题是同一批里的回答长短不一，先结束的位置只能空等最长的那个，新来的请求也要等整批结束才能进来。

**连续批处理**（continuous batching）把批的粒度从「一批请求」缩小到「一步」：每一步都重新决定 batch 里有谁，结束的会话立刻退出，新会话立刻加入。这个想法来自 Orca 论文提出的「迭代级调度」，现在是所有推理引擎的标配；Anyscale 的 [How continuous batching enables 23x throughput in LLM inference while reducing p50 latency](https://www.anyscale.com/blog/continuous-batching-llm-inference) 用实测数字比较了静态批处理和连续批处理。它也带来一个新角色：每一步都要有人决定下一步跑谁，这就是**调度器**。

<div align="center">
    <img src="./images/1-2-static-and-continuous-batching.svg" alt="静态批处理与连续批处理" width="800">
<p><em>图 2. 静态批处理与连续批处理</em></p>
</div>

### 6.2 分页的 KV cache

连续批处理让会话随时进出，KV cache 的显存管理就成了问题。如果给每个会话预留一段连续的、按最大长度算的显存，大部分会浪费掉：回答多长事先不知道，只能往大了留。

vLLM 的 **PagedAttention** 借用了操作系统的虚拟内存：把 KV cache 切成固定大小的块（页），每页存若干个 token 的 KV；每个会话有一张页表，记录它的第几个块放在哪一页；页按需分配，用完归还。attention kernel 顺着页表去读分散的页。这样浪费只剩每个会话最后一页没填满的部分，同样的显存能容纳多得多的会话。这个设计的来历，vLLM 团队的 [博客](https://blog.vllm.ai/2023/06/20/vllm.html) 和 Anyscale 发布的演讲 [Fast LLM Serving with vLLM and PagedAttention](https://www.youtube.com/watch?v=5ZlavKF_98U) 讲得很清楚。

<div align="center">
    <img src="./images/1-3-paged-kv-cache.svg" alt="分页的 KV cache" width="800">
<p><em>图 3. 分页的 KV cache</em></p>
</div>

### 6.3 前缀缓存

很多请求的开头是一样的：同一段系统提示词，同一份文档，多轮对话里之前的历史。这些前缀的 KV 算一次就够了。**前缀缓存**让新会话直接复用已经算好的页，只计算不同的部分。SGLang 用一棵基数树（RadixAttention，见 LMSYS 的 [Fast and Expressive LLM Inference with RadixAttention and SGLang](https://lmsys.org/blog/2024-01-17-sglang/)）组织这些前缀，vLLM 给每个满页按内容算一个哈希，相同内容的页指向同一份存储。两者做的是同一件事：页可以被多个会话共享，所以需要引用计数；显存不够时，没人在用的缓存页按最近最少使用的顺序淘汰。

### 6.4 分块 prefill

一段很长的提示词做 prefill 时，一步可能要几百毫秒。如果它和别人的 decode 挤在同一步，那些正在生成的会话这一步就要多等几百毫秒，用户看到的是输出突然卡了一下。**分块 prefill**（chunked prefill）把长提示词切成固定大小的块，每步只跑一块，和 decode 混在一起，让每一步的时长保持平稳。这个技术来自 Sarathi-Serve。另一条路是把 prefill 和 decode 放到不同的机器上，叫 PD 分离（DistServe、Mooncake）。

想在一个真实的引擎里把这四件事串起来看，Aleksa Gordić 的长文 [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://www.aleksagordic.com/blog/vllm) 从一个请求讲到调度器、分页、前缀缓存和分块 prefill；Lilian Weng 的 [Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/) 则从模型一侧综述了蒸馏、量化、剪枝、稀疏和更省的 attention。

## 7 「尽快」和「准时」

回头看这四项技术，它们优化的是同一个目标：在显存和算力的限制下，让文字**尽快**生成出来。衡量指标也围绕「快」：第一个 token 多快到（TTFT），之后每个 token 多快到（TPOT），每秒总共生成多少 token（吞吐）。

对一个聊天窗口，这个目标是对的。文字一到就显示，越早越好，读者自己控制阅读的节奏。

声音不一样。一段 24 kHz 的语音，播放器每秒要消费 24,000 个采样，不多不少。第 100 毫秒的声音如果在第 120 毫秒才生成好，播放器在那 20 毫秒里只能放静音；可如果它在第 10 毫秒就生成好了，提前 90 毫秒也没有任何好处，它只会在缓冲区里等着。对声音来说，重要的不是「尽快」，而是「准时」：每一段都在它被播放之前到达，早到多少都没有额外的价值。

一个只会「尽快」的调度器，在有声音的场景下会犯两种错：它会让已经远远领先播放进度的会话继续占着 batch，而让一个快要卡顿的会话排队；它也看不见「这一步晚了就会有人听到静音」，因为它根本不知道有一个播放器在按 24 kHz 消费。接下来几章会把语音、视频和机器人的推理都讲一遍。读者会发现，「准时」是它们共同的需求，这也是 cesium 设计的起点。

## 8 总结与测试题

### 8.1 课程总结

一次前向把 token 变成下一个 token 的分布：embedding、若干层 attention 加 MLP、LM head。自回归生成一次只出一个 token，KV cache 把每个位置的 key 和 value 存下来，避免重复计算，代价是随长度增长的显存。生成分为 prefill 和 decode：前者一次处理整段提示词，是计算密集的；后者每步一个 token，是访存密集的，所以批处理几乎是白来的吞吐。上一代引擎的核心技术是连续批处理、分页 KV cache、前缀缓存和分块 prefill，它们共同优化「尽快」。声音、视频和动作有时钟，它们要的是「准时」，这是下一代引擎要回答的问题。

### 8.2 测试题

1. 因果注意力的哪个性质，使得 KV cache 成立？
2. 一个模型有 32 层、8 个 KV 头、每头 128 维，用 bf16 存 KV，一段 8,000 token 的对话占多少显存？
3. 为什么 decode 阶段做批处理几乎不增加单步的时间，而 prefill 阶段就不是这样？
4. 分页 KV cache 把浪费降到了「每个会话最后一页没填满的部分」。如果页设得很大，会发生什么？设得很小呢？
5. 前缀缓存为什么需要引用计数？
6. 举一个例子，说明「尽快」生成的调度在有声音输出时会出问题。

## 参考资料

- [Attention Is All You Need（Vaswani et al., 2017）](https://arxiv.org/abs/1706.03762)
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints（Ainslie et al., 2023）](https://arxiv.org/abs/2305.13245)
- [Orca: A Distributed Serving System for Transformer-Based Generative Models（OSDI 2022）](https://www.usenix.org/conference/osdi22/presentation/yu)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention（SOSP 2023）](https://arxiv.org/abs/2309.06180)
- [SGLang: Efficient Execution of Structured Language Model Programs（NeurIPS 2024）](https://arxiv.org/abs/2312.07104)
- [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve（OSDI 2024）](https://arxiv.org/abs/2403.02310)
- [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving（OSDI 2024）](https://arxiv.org/abs/2401.09670)
- [zero-to-sglang：LLM 入门、推理入门与 KV Cache 各章](https://zero-to-sglang.datawhale.cc/ch/)
- [3Blue1Brown：Transformers, the tech behind LLMs（视频）](https://www.youtube.com/watch?v=wjZofJX0v4M)
- [3Blue1Brown：Attention in transformers, step-by-step（视频）](https://www.youtube.com/watch?v=eMlx5fFNoYc)
- [kipply：Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/)
- [Anyscale：How continuous batching enables 23x throughput in LLM inference while reducing p50 latency](https://www.anyscale.com/blog/continuous-batching-llm-inference)
- [vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention（vLLM 博客，2023）](https://blog.vllm.ai/2023/06/20/vllm.html)
- [Fast LLM Serving with vLLM and PagedAttention（Anyscale，视频）](https://www.youtube.com/watch?v=5ZlavKF_98U)
- [Fast and Expressive LLM Inference with RadixAttention and SGLang（LMSYS 博客，2024）](https://lmsys.org/blog/2024-01-17-sglang/)
- [Aleksa Gordić：Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://www.aleksagordic.com/blog/vllm)
- [Lilian Weng：Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/)
