# 全双工

2026-11-09 · 分支 `personaplex`

两个模型，一个进程，一个调度器：PersonaPlex-7B（每 80 ms 一帧的同步式）和
MiniCPM-o 4.5（每 1 s 一拍的决策式）。先单路做对，再多路。这一阶段不做工具调用、
不做脸、不做 WebRTC、不跨机。

## 一句话

**全双工就是输入流不关。** 其余全部从这句推出来。一个会话不是一个请求，是一个
输入永远开着的请求；模型不是在「回答」，是在「跟上」。调度器里不出现这两个模型
的名字，和以前一样。

## 两个模型，两种形状

| | PersonaPlex | MiniCPM-o 4.5 |
|---|---|---|
| 节拍 | 80 ms，一帧一步 | 1 s 一拍，一拍先吃感知再出话 |
| 输入 | 24 kHz 麦克风 | 16 kHz 麦克风加摄像头帧 |
| 编码 | Mimi 编码器，卷积加小 transformer 常驻状态，一帧出 8 个 codebook | Whisper-medium 加 MLP，一秒 10 个 token；SigLIP2 加 resampler，一帧 64 个 token |
| 主干 | 7B temporal 加 depth，一步读用户一帧、写自己一帧（文字 1 加音频 8） | Qwen3-8B，一拍 prefill 74 个感知 token，再采样到这一拍说完或 `[listen]` |
| 嘴 | 主干直接出音频 token | 0.3B 解码器读主干 hidden，按文字 token 吐 S3 token |
| 声带 | Mimi 解码器 | CosyVoice2 流匹配加声码器 |
| 上下文 | 3000 帧，4 分钟，环形 | 8192 token，官方 demo 滑窗 8000 降到 6000，保留系统提示和参考音频 |
| 打断 | 学在权重里，引擎不管 | `response.cancel`，丢掉没播的，模型回到听 |

两个模型的输出都是**由输入驱动**的：没有新的一帧或一拍，就没有下一步。这一条
决定了截止日该从哪里来（见下）。

## 图

```python
def personaplex(enc="mimi_enc", lm="moshi", dec="mimi_dec") -> Pipeline:
    p = Pipeline()
    heard = p.add(enc, p.input("mic"), outputs=("codes",))            # 窗：1920 个采样点一步，常驻卷积状态
    text, said = p.add(lm, heard, outputs=("text", "codes"))         # 自回归：一步读一页，出一帧
    p.output(text, p.add(dec, said, outputs=("pcm",)))               # 窗，播放时钟
    return p

def minicpm_o(perceive="perceive", lm="omni", speech="speech", flow="flow") -> Pipeline:
    p = Pipeline()
    seen = p.add(perceive, p.input("mic"), p.input("cam"), outputs=("tokens",))   # 窗：16000 个采样点一步，读两条流
    text, hidden = p.add(lm, seen, outputs=("text", "hidden"))                     # 自回归：一拍读一个元素，采到停
    pcm = p.add(flow, p.add(speech, hidden, outputs=("s3",)), outputs=("pcm",))    # 读页采到停；窗，播放时钟
    p.output(text, pcm)
    return p
```

`cesium explain` 打印出来应该是：

```
inputs    mic, cam
perceive  stride 16000                              <- mic, cam        -> perceive.tokens
cesium      autoregressive                            <- perceive.tokens -> cesium.text, cesium.hidden
speech    autoregressive                            <- cesium.hidden     -> speech.s3
flow      stride 25, lookback 72                    <- speech.s3       -> flow.pcm
outputs   cesium.text, flow.pcm
```

## 要改的数据，五条

每一条都是改 Stream、Pipeline 或节点的状态，不是在 `sched.rs` 里加分支。每条写明第一个
使用者，它也是测试。

### 1. 输入流常开

今天 `p.input()` 的流在 `open` 时填满就关。改成：客户端在会话期间一直 `append`，
说完了才 `close`。位置就是采样点（`mic` 的 rate 是 24000 或 16000，`cam` 的 rate 是
帧率），一个元素带它覆盖的采样点数。`append` 和 `close` 以流为目标，
不再以节点为目标；今天「自回归节点的 prompt 流式进来」那条特殊路径就是它的一个
用法，可以删掉。

第一个使用者：PersonaPlex 的 `mic`。

### 2. 输入流也有时钟：截止日从输入往下游流

今天的截止日只有一种：输出的播放时钟，`start + p / rate` 减 lead，从输出往上游传。
它对 PersonaPlex 够用（输出连续），对 MiniCPM-o 不够：它听的时候十秒不出声，
再开口时 pcm 的下一个位置按播放时钟早就过期了。

STREAMS.md 第 1 条设想给输入元素盖到达时间戳、再加一个预算。**不需要。** 麦克风是
实时的，第 p 帧本来就该在 `start + p / rate` 到，80 ms 之后必须被消费掉。这正是一个
普通的 `Clock`：`start` 是第 0 帧该被消费完的时刻，`rate` 是帧率，`lead` 照旧。网络
抖动让某一帧晚到，截止日不动，这是对的：用户的播放时间线不会等网络。所以**输入流
和输出流用同一个 `Clock`，不加新类型，不盖时间戳。**

变的只有继承的方向：今天 `deadline()` 只顺着读者往下游找有时钟的输出；现在它也
逆着写者往上游找有时钟的输入，把输出位置映射回它消费的输入位置（`window_out` 的
反向，自回归读页的 warmup 偏移已经有了），两个方向取最小。**一个 `due(stream, pos)`
函数，两次递归，不是两套代码。** 一个位置什么时候到期：依赖它的、或它依赖的东西里
最早到期的那个。

请求里这样说：

```python
clocks={"mic": Clock(start=t0 + 0.08, rate=12.5, lead=0.0)}     # PersonaPlex：每帧 80 ms 内消费完
clocks={"mic": Clock(start=t0 + 1.0, rate=1.0, lead=0.0)}       # MiniCPM-o：每拍 1 s 内消费完
```

MiniCPM-o 的 `pcm` 不给时钟，它的截止日全部从 `mic` 继承。PersonaPlex 的 `pcm`
可以再给一个播放时钟，两个方向取最小。

第一个使用者：两个模型都是。

### 3. 读流的自回归节点：取一个元素，采到停，等下一个

今天读页的自回归节点是 talker 的规则：每步读一页、采一个。MiniCPM-o 的 `cesium`
一拍要读一个 74 页的元素整个铺进去，然后采样到这一拍的结束符，然后等下一拍；
`speech` 是读一页 hidden，采若干 S3 token 到边界。

一条规则盖住三个：**取输入流的下一个元素整个 prefill，采样直到停止符，再等下一个
元素。** 节点什么时候结束，用一句话说两种节点：**没有东西可读、也没有话可说的时候。**
不读流的节点 prompt 一开始就是全的，停止符就是结束，和今天一样；读流的节点输入
还开着，停止符只是等下一个元素。今天 talker 在 thinker 说完后「垫着继续出码」的
那条路径也归进来：输入关了，最后一个元素读完，采到停止符为止，就是垫。Moshi 的
stepper 声明每个元素只采一个。`Reading { warmup, consumed }` 里 `consumed` 从「页数」
变成「元素数加当前元素是否说完」，`runnable` 里「需要下一页或输入已关」那一行变成
「说完了就需要下一个元素，没说完就继续采」。

第一个使用者：MiniCPM-o 的 `cesium` 和 `speech`。

### 4. 自回归节点的 lookback：有界 KV

今天自回归节点的 KV 只增不减。一路 PersonaPlex 满上下文 1.5 GB，几十分钟的会话
会把 arena 吃光，然后要么抢占一路活着的通话，要么让新来的失败。Metronome 那篇
的教训就是这个。

window 节点已经有 `lookback` 这个词：保留多少。给自回归 manifest 同一个词：**KV 只
保留 prompt 和最近 `lookback` 个位置，再往前的页释放。** prompt（音色、人设、系统
提示、参考音频）是前缀，本来就在内容索引里被同一人设的会话共享。位置编号是
stepper 的事：Moshi 环形缓冲、位置继续数；MiniCPM-o 官方 demo 是把保留的 KV 原地
搬，两种都在 stepper 里。

后果比省显存大：**一路会话的占用变成常数。** 于是准入是一个常数判断，活着的会话
永远不会「长不动」，也就永远不会被抢占。抢占这条特殊路径对全双工会话自然消失。

第一个使用者：PersonaPlex，3000 帧。

### 5. 读页的节点也能截断

`rewindable` 今天拒绝读页的节点。MiniCPM-o 的 `response.cancel` 恰好要截断 `cesium.text`：
丢掉那个位置之后采样的 token，`speech`、`flow` 随之回滚。它读过的页还在输入流的
lookback 里，所以回到元素中间也成立。放开这一条，`cancel` 就是已有的 `truncate`，
不写新代码。SGLang-Omni 为同一件事写了「丢掉没发的音频、约一秒后 `response.done`、
从历史里删掉那一拍」一整套。

第一个使用者：MiniCPM-o。

## 调度器只多做两件事

**准入。** `open` 时按 `lookback` 预留整段 KV 和常驻状态；再用成本模型预测加上这一行
后每个活着的截止日是否仍赶得上。两者有一个不成立就拒绝，客户端收到忙音。今天
`pack` 里 `t > slack` 的判断就是这个预测，抽成一个函数，开门时调一次，打包时照旧调。
成本模型没有样本时预测为空，这时只看显存，和今天一样。

**等。** 今天 `tick` 贪心：能跑的马上发。同步式全双工没有未来可借：所有会话的帧
都落在同一个 80 ms 里，每次 batch 都读一遍 16 GB 权重，发得越碎越亏。`tick` 在最早
截止日还有余量时不发车，返回该什么时候醒；engine 睡到那一刻或下一个元素到达。
只在**每个可跑的候选都有截止日**时才等：一个没有时钟的文本请求在场，调度器就和
今天一样见活就发。不破坏已有用户。
SGLang-Omni 为此给声码器留了一个手调的 `gather_window_ms`，这里它是截止日的推论。
「比时钟更快没有价值」第一次变成代码。

## 架构优势在哪里显现

对照 vLLM-Omni 的 stage 加 connector 加每模型 duplex plugin，和 SGLang-Omni 的
composable graph 加 Stage–Process–GPU：

1. **两个模型一个 arena。** PersonaPlex 16 GB 和 MiniCPM-o 19 GB 的权重同时常驻，
   两种会话的 KV 从同一个池子拿，哪种通话多显存就流向哪边。它们是每个 stage 启动时
   切一块 `gpu_memory_fraction`，换一种流量比例要重配。
2. **一个调度器看两个钟。** 同一张卡上，PersonaPlex 一帧 80 ms 的截止日排在
   MiniCPM-o 一拍 1 s 的前面；MiniCPM-o 74 个 token 的 prefill 被调度器切成小块塞进
   PersonaPlex 两帧之间（prefill 只是一步 n 个 token，切多大是调度器的事）。它们每个
   stage 自己一个 scheduler，互相看不见。
3. **攒 batch 由截止日推出。** 不是旋钮。SGLang-Omni 博客把「用输入节奏、排队工作量
   和播放余量去 batch 和 overlap」列为 future work。
4. **会话是常数，准入是常数。** 没有「抢占一路活着的通话」这条路径。它们是
   `max_sessions` 一个整数，多了 503。
5. **打断是 `truncate`。** 一条已有的原语，下游自动回滚。
6. **人设前缀共享的是页。** 同一音色、同一人设的会话共享 KV 页本身，不是缓存字节
   再重算。
7. **没有第二个栈。** vLLM-Omni 的 duplex 继承 turn-based，每个模型一个 plugin；
   SGLang-Omni 每个模型一个 session variant。这里全双工是「输入流不关」，`cesium serve`
   同一条命令，`cesium explain` 打印同一种图。

第 2 条是单卡就能演示的：两种会话同时跑，PersonaPlex 的帧 p99 不因为 MiniCPM-o
会话加入而变。

## 收益预估 [估]

全部是推的，没上过机。第一个上机要验的就是它。

| | vLLM-Omni 今天 | SGLang-Omni 今天 | cesium 上限 [估] |
|---|---|---|---|
| PersonaPlex，一张 H100，零迟到 | 默认 2 路；社区 PR 测到 8 路 p99 约 150 ms；KV 分区够 11 路 | 默认 1 路，Mimi 编码一次一路 | 显存限 40 路（4 分钟上下文），2 分钟上下文 80 路；算力限约 100 路 |
| MiniCPM-o，一张 H200 | 没公布 | 8 路，平均响应 2.59 s | 20 到 35 路 |
| 每帧引擎路径（PersonaPlex） | 单路 26 ms，8 路 57 ms，斜率约 4.4 ms 一路 | 没公布 | 12 到 15 ms，斜率 0.5 ms 一路 |

PersonaPlex 一步的时间，N 路一车：

```
T(N) ≈ 5.3 ms  读一遍 16 GB 权重，3 TB/s
     + 0.5 N   每路读自己的 KV，3000 帧 × 0.5 MB
     + 3       depth transformer，8 个 codebook 串行
     + 2       Mimi 编解码、采样、杂项
     ≈ 10 + 0.5 N  ms
```

每 80 ms 一个周期，每周期发 k 车：GPU 时间 `k × 10 + 0.5 N ≤ 80`，最坏等待
`80 / k + T(N / k) ≤ 75`。k = 2 到 3 时 N 到 100；k 每多一，固定的 10 ms 就多付一次。
显存 `(80 − 16 − 4) / 1.5 GB` 是 40 路，先到顶。

vLLM-Omni 实测的 4.4 ms 一路，带宽只解释 0.5 ms；差的 3.9 ms 是见活就发车、
每路一个 Mimi 编码器串行、每帧走一遍请求路径。按它推零迟到约 12 路，和它的 KV
分区 11 路在同一个地方封顶。SGLang-Omni 的 MiniCPM-o 8 路不是显存限的（H200 有
141 GB），是每拍串行过四级队列加 gather 窗口的延迟结构限的。

四根杠杆各买到的：

| 杠杆 | 买到 |
|---|---|
| 等：有余量不发车 | 固定成本从 N × 10 ms 到 25 ms，算力上限约 12 路到约 100 路。最大的一根，也最便宜：几十行 `tick` |
| 一个 arena 加 lookback | 显存上限 11 到 40 到 80 |
| 一个调度器看整图 | 没有 stage 间队列：vo 的 connector 轮询 10 ms，so 的 gather 22.5 ms，省下的全变成余量 |
| 按 stepper 批处理 | Mimi 编码 N × 1 到 2 ms 变成 2 ms；40 路时单独这一项就是能与不能 |

会错在哪里：4.4 ms 斜率来自一个社区 PR，16 路那组客户端自己卡了；以上假设 Moshi
stepper 有 CUDA graph 和融合 kernel，还没写；80 ms 声学延迟是模型的，谁都省不掉；
真实流量帧相位散开，对「等」有利。

## 服务

`/v1/realtime`，OpenAI Realtime 协议，WebSocket。两个模型同一端点，pipeline 从 checkpoint
的 `model_type` 推出来，和 `DECODERS` 选 stepper 一样；`cesium serve nvidia/personaplex-7b-v1`
不带任何 pipeline 参数就是全双工。`input_audio_buffer.append` 的 PCM 直接 `append` 到 `mic`；摄像头帧用一个扩展事件
`append` 到 `cam`，带它在音频时间线上的位置；`response.output_audio.delta` 从 `pcm`
读，`response.output_audio_transcript.delta` 从 `text` 读；`response.cancel` 是
`truncate`。server 不懂拍、不懂帧，只搬字节和时刻。拒绝的 `open` 回 503。

## 验证

每层各自的 oracle：

- `mimi_enc`、`moshi`、`mimi_dec`：transformers 自带 Moshi 和 Mimi，tiny 随机 config，
  token 和波形一致。
- `perceive`、`cesium`、`speech`：MiniCPM-o 的 `trust_remote_code` 建模文件，一拍的
  「视觉 → 音频 → 输出」顺序和 `[listen]` 都在里面，照着铺，token 一致。
- `flow`：CosyVoice2 参考实现，固定噪声，波形一致。
- `sched.rs`，CPU：
  - 一条常开的输入流，元素陆续到，节点一次一个元素地跟上，输入关闭后节点结束。
  - 输入流的时钟沿读者往下游传，和输出时钟往上游传取最小，`due()` 一个函数。
  - 读一个元素、采到停、等下一个；元素只有一页、只采一个时和今天的 talker 一样。
  - lookback 之外的 KV 页被释放，prompt 的页不动，内容索引仍命中。
  - `open` 在显存不够或预测迟到时被拒绝，已有会话不受影响，没有抢占发生。
  - 截断一个读页的节点，下游回滚，输入流的页还在。
  - 有余量时 `tick` 不发车，返回下一次该醒的时刻。

## 顺序

| | 做什么 | 能看到什么 |
|---|---|---|
| 1 | 第 1、2、3 条 core 改动，带测试；新词为零 | `cargo test` 过 · **11-09 做完**：`append` / `close` 以流为目标，输入流可带时钟，`due` 两个方向各走一遍；读流的节点按元素取、采到停、输入关了才结束；manifest 多一个 `per_element`（1 = 页随 token，今天的 talker；0 = 采到停止符） |
| 2 | PersonaPlex 三个 stepper，对拍 | 回放一段 WAV，文字流和音频流出来，和 moshi 参考一致 · **11-09 做完**：`models/moshi.py`，tiny 随机权重上和 NVIDIA 循环的移植逐帧一致（`tests/test_moshi.py`）；Mimi 用 kyutai 的包按槽位批处理，真权重对拍 codes 全等 |
| 3 | `/v1/realtime`，浏览器页 | 对着麦克风说话，它边听边答，插嘴它会让 · **11-09 做了端点和页**：WebSocket，OpenAI Realtime 的事件形状；`/` 是一页，麦克风上行、回答下行；页面只在本机对着真模型试过的那一步还没做 |
| 4 | 第 4 条，lookback | 聊半小时显存不涨 · **11-09 做了上界**：`Manifest.context`，节点只留最近 `context` 个位置的 KV，整页在窗前的释放、`row.base` 记表从哪起、位置仍是绝对的；PersonaPlex 取 2048 帧，和参考的环形 cache 一样，tiny 权重上 context 短于通话时逐帧仍一致（参考默认还会把系统提示重编码到窗口前面，这个没做） |
| 5 | MiniCPM-o 四个 stepper，对拍 | 同一个 server 换 `model`，它看着摄像头说话 |
| 6 | 第 5 条，`response.cancel` | 点停它就停，不用新代码 |
| 7 | 准入和等 | 两种会话同时跑，PersonaPlex 的 p99 不变；多开到拒绝为止 · **11-09 做了「等」**：每个候选都有截止日且最早的那个还有余量时不发车，余量按排好的行预测（prompt 的一块是它的 token 数，不是 1），`Scheduler::wake` 告诉引擎何时醒；64 路相位散开，第 4 帧起零迟到，每帧 1.9 次发车；准入没做 |
| 8 | `bench/duplex.py` | 一张卡在零迟到下撑多少路，和 SGLang-Omni、vLLM-Omni 同卡对照 · **11-09 量到了**：`scripts/modal_personaplex.py`，一张 H100、30 s 通话：128 路相位对齐，48 000 帧零迟到，中位 46 ms、p99 50 ms；64 路相位散开，中位 53 ms、p99 74 ms，前三帧后零迟到。之前每次跑都有的尾巴全是第 0 帧的一次卡顿（Mimi 每路进来都重置一遍、进程第一次 sample 246 ms、图第一次回放），现在都挪到 bind 时付；见 `bench/results/personaplex/` |

每一步结束查一遍：`core/src/sched.rs` 里没有任何模型的名字。

## 不动的东西

- Stepper 契约：`manifest`、`bind`、`step`。
- Pipeline：节点和流，只多了常开的输入。
- Page：arena 不知道页里是什么。
- 调度：EDF、可加成本、显存即准入。多的两件事是它的推论。
