# MiniCPM-o 4.5

2026-11-24 · 分支 `minicpm-o` · 设计稿，接 `plan/DUPLEX.md` 的第 5、6 步

`plan/DUPLEX.md` 把全双工定成「输入流不关」，PersonaPlex 已按它做完；MiniCPM-o 4.5
那一半（四个 stepper、`response.cancel`）没动，`per_element=0`（取一个元素、采到停、
等下一个）在 core 里建好了却没有使用者。这条分支把它接进来：麦克风加摄像头进，文字加
语音出，`/v1/realtime` 同一个端点，`cesium serve openbmb/MiniCPM-o-4_5` 一条命令。
语音通话、`response.cancel`、摄像头一条分支做完；声带（flow + HiFT）在 cesium 里原生
重写，厂商包只当 oracle。动手之前先量 SGLang-Omni 在同一张卡上的路数，冻结成基线。

## 一句话

**一轮话，就是一条流从开到关。** MiniCPM-o 和 PersonaPlex 的差别只有这一条：它有
「轮」。轮末 TTS 清上下文、声带冲掉尾巴并复位、客户端收到 `response.done`、被打断时
这一轮就此结束，四件事是同一件事：流关了，下一轮再开。不加新词，`close` 不再等于
「永远」。

产品上只有一件事：打过去，它看着、听着、自己决定什么时候开口，你插嘴它就停。
官方 PyTorch 是一张卡一路；我们要的数字是一张卡在零迟到下撑多少路。

## 模型的事实（[核]，HF `fb09628e98`，minicpmo-utils 1.0.6）

- 一拍 1 s，一个 unit：`<unit>` [`<image>` 64 `</image>`] [10 个音频向量] 控制符
  (`<|speak|>` / `<|listen|>`) [至多 18 个文字 token] 结束符 `</unit>`。第 19 个位置
  强制 `<|chunk_eos|>`；轮中采到 `<|listen|>` 改写成 `<|tts_bos|>`；`<|turn_eos|>` 结束一轮
  但不结束这一拍。
- 耳：Whisper-medium 编码器，带 KV 流式（约 30 s 复位），MLP 投影，AvgPool 5，10 向量/秒；
  首拍左补零到 1035 ms，每拍 mel 两侧各带 2 帧冗余。16 kHz 进。
- 眼：SigLIP（27 层，1152）加 64 query 的 resampler，双工下 448、不切片，1 帧/秒，64 向量。
- 主干：Qwen3-8B（4096，36 层），`llama.py` 已覆盖这一族。
- 嘴：20 层 768 的 Llama，条件是 `emb_text(token) + normalize(projector_semantic(hidden))`，
  每 unit 末尾加 `audio_bos`；轮中每拍恰好 25 个 S3 token（25 Hz），轮首轮末允许 EOS(6561)
  提前停；停止符不进 KV；`<|turn_eos|>` 后 KV 清空。没有说话人向量。
- 声带：CosyVoice2 流匹配（上采样 Conformer + 16 层 DiT，Euler 10 步，CFG 0.7）加 HiFT，
  24 kHz 出；一次 25 个 token 加 3 个右看（缓冲以 3 个静音码 4218 起头），轮末冲尾并复位。
  音色来自参考音频：S3 prompt token、CAM++ x-vector、prompt mel；同一段参考音频的向量
  也嵌在主干的系统提示里。
- 采样：主干 0.7 / top-k 100 / top-p 0.8 / 重复惩罚 1.05（窗 512，不分正负号），先在原始
  分布上抽一次判 `<|chunk_eos|>`，6965 个禁用 token；嘴 0.8、重复惩罚 1.05（窗 16）。

## 图

```python
def minicpm_o(hear="hear", see="see", lm="omni", speech="speech", flow="flow") -> Pipeline:
    p = Pipeline()
    heard = p.add(hear, p.input("mic"), outputs=("heard",))  # 窗：10 个位置一步，一秒
    seen = p.add(see, p.input("cam"), outputs=("seen",))  # 窗：一帧一步
    text, hidden = p.add(lm, seen, heard, every=1.0, outputs=("text", "hidden"))  # 按时间合并读，一秒一个元素
    pcm = p.add(flow, p.add(speech, hidden, outputs=("s3",)), outputs=("pcm",))
    p.output(text, pcm)
    return p
```

```
inputs  mic, cam
hear    stride 10              <- mic                       -> hear.heard
see     stride 66              <- cam                       -> see.seen
omni    autoregressive         <- see.seen, hear.heard / 1s -> omni.text, omni.hidden
speech  autoregressive         <- omni.hidden               -> speech.s3
flow    stride 25, lookback 3  <- speech.s3                 -> flow.pcm
outputs omni.text, flow.pcm
```

几个决定，各有原因：

- **`mic` 的位置就是音频向量，10 Hz。** server 每 100 ms 给一个元素（1600 个采样点，长 1），
  `Clock(rate=10)`；一秒一拍是 `hear` 的 `stride=10`，不是 server 的事。窗节点「每个新位置
  一页 emit」的规则原样成立。server 仍然不懂拍。
- **`omni` 的停止符是 `<unit>`。** 结束符、`</unit>`、`<unit>` 由 stepper 依次说出（强制
  token），于是这一拍的最后一个 hidden 在这一拍内就交给了 `speech`，下一拍的元素只是
  感知向量本身；提示以 `<unit>` 结尾。代价是每拍两步单 token，跨会话成批，记在 bench 里。
- **stepper 没有会话状态。** 这一拍说到第几个、这一轮结束没有、重复惩罚的窗，全部从
  `r.context` 算出。回滚、抢占、滑窗都不用同步第二份状态。
- **`omni.hidden` 一个 unit 一个元素**：这一拍每个文字 token 一页（768 维，投影和
  `emb_text` 在 `omni` 这边做，和 Qwen3 thinker 写 talker 宽度的向量一样），末尾一页
  `audio_bos`。听的那一拍不写元素，下游整条链不动，静音就是没有数据。
- **`speech` 用 `per_element=0`**，一拍取一个元素、采 25 个或到 EOS、等下一个。
- **`flow` 是窗 `stride=25, lookback=3`**，恰好是厂商的 `stream(buf[:28])`，首步左补 3 个
  静音码；轮末由流的关闭冲尾。`pcm` 不带时钟，截止日全部从 `mic` 继承（DUPLEX 第 2 条）。
- **音色是提示的前缀**：每个音色的参考音频在加载时编码一次（Whisper 向量、S3 prompt、
  x-vector、mel），提示里用索引指向它（Moshi 的做法）。同音色同人设的会话共享 KV 页。

## 要改的数据，四条

### 1. 流可以关了再开

今天 `Stream.closed` 是终点。改成：写者关掉的是**这一段**；读者把关闭前的读完，照今天
的规则收尾（窗带 `last` 冲尾，读流的自回归节点采到停后把输出也关掉、KV 退回到提示），
之后再有位置进来，读者像刚打开一样重新起步（窗从 `first`，自回归从提示）。节点真正
结束的条件不变，只是说全：输入关了，**而且写它的节点已经结束**（或它是客户端给的）。

stepper 怎么说「这一段完了」：`step` 返回的输出可以带关闭（`omni` 采到 `<|turn_eos|>`
那一拍结束时关 `text` 和 `hidden`）；`speech`、`flow` 不用说，规则替它们关。

第一个使用者：`speech` 的轮末清 KV、`flow` 的冲尾复位、`calls.py` 的
`response.created` / `response.done`（每一段一个 response；PersonaPlex 的流从不关，
行为不变）。文件：`core/src/stream.rs`、`sched/{autoregressive,window,complete,mod}.rs`、
`py.rs`。

### 2. 一行什么都不说，就是停了

`speech` 的停止符不进 KV（厂商丢掉第 26 个采样和 EOS）。今天停止符总是下一块的第一个
位置。改成：采样行返回 `None` 即「说完了」，`Reading.stopped` 置位，不追加 token。
`omni` 仍然返回 `<unit>` 这个真 token。第一个使用者：`speech`。文件：
`sched/autoregressive.rs` 的 `say`、`complete.rs`、`py.rs`。

### 3. 一个节点按时间读几条流（STREAMS 第 3 条的 `time`）

`door.rs:197` 今天只许去噪节点读多条。放开给读流的自回归节点：合并规则是节点上的数据
（`every=1.0` 秒），每条输入流带时钟；一个合并窗在「每条还开着的流都盖住它，或已关」时
就绪，就绪后按声明顺序（先 `see.seen` 后 `hear.heard`）拼成一个元素喂给节点。没开摄像头
就是 `cam` 一开始就关着，纯语音通话走同一条路径。摄像头中途开关是第 1 条的又一个用法。
`feed`、`input_reader`、`deadline` 里的 `inputs[0]` 改成遍历。

第一个使用者：`omni`。ROADMAP「Live audio and video in」的 Qwen-Omni 是第二个。

### 4. 截断一条流，上游这一段就此关掉

`response.cancel` = `Engine.truncate(session, "flow.pcm", at=已播放的采样点)`。被截的流
回到 `at`（窗节点的回滚今天就有）；它上游同一段里的流（`speech.s3`、`omni.hidden`、
`omni.text`）在各自的 head 处关闭，**不回滚**。于是读页的节点不需要学会 rewind，
`rewindable` 的那条拒绝原样留着。`omni` 的行上多一位「我写的这一段是否还开着」
（`Step` 的一个字段）；被关而上下文还在轮中时，stepper 先说 `<|turn_eos|>`，再照常走，
和官方 demo 的 `force_listen` 一致。主干上下文里会留下最多一两秒没播出的文字，官方也
如此，写进 Limits。

第一个使用者：`response.cancel`。这替换 DUPLEX 第 5 条的说法（它要回滚主干，需要重读
已消费的感知页，贵且没有必要）。

顺手的两处，不是结构：准入的 `round` 把自回归行算成一步 1 个 token，读元素的节点要算
「一个元素加它说的」；`deadline.rs:23` 假设一个节点的输出齐头并进，`text` 和 `hidden`
不是，按各自的 head 映射。

## 模型代码

`python/cesium/models/minicpm_o/`，一个文件一个部分，从 `cesium.models.minicpm_o` 取名字：

| 文件 | 内容 | 复用 |
|---|---|---|
| `layout.py` | 特殊 token、unit 的文法（从上下文算出这一步该强制什么）、禁用表、厂商的两段式采样 | — |
| `hear.py` | 精确流式 mel、Whisper 编码器带 KV、投影、池化；`Manifest(stride=10, emit=4096·dtype)` | `qwen_omni.Encoder` 的 emit 页写法 |
| `see.py` | SigLIP、resampler，`<image>`/`</image>` 两个向量；`stride=66` | 同上 |
| `omni.py` | Qwen3 主干加 unit 规则加 emit；`autoregressive, per_element=0, sliding_window=context` | `llama.Llama`、`DecodeGraphs`/`PrefillGraphs`、`position_rows`（照 `moshi.Moshi`） |
| `speech.py` | 20 层 Llama，读页，25 个一拍；`per_element=0` | `qwen3_omni.Talker` 的读页与图 |
| `flow.py` | 上采样 Conformer、DiT 估计器、CFM（Euler、CFG、固定噪声缓冲）；窗，`own_worker` | `qwen_omni.Token2Wav`（DiT + 窗）、`dit.py` |
| `hift.py` | HiFT 声码器和它的流式缓存（mel 8 帧、source 3840、交叉淡化） | — |
| `voice.py` | 一个音色：参考音频的 Whisper 向量、S3 prompt、x-vector、prompt mel；提示怎么拼 | `moshi` 的 voices 目录惯例 |

每路的常驻状态（Whisper KV、flow 和 HiFT 的缓存）在 bind 时按槽位取，照 `moshi._Slots`；
`flow` 每一轮开头把槽位复位到该音色的基准缓存。参考音频的 S3 tokenizer 和 CAM++ 是
checkpoint 里的 ONNX，加载音色时用 onnxruntime 在 CPU 上各跑一次（新 extra `minicpm`），
服务路径上没有厂商包。

`pipeline.py` 加 `minicpm_o`；`assembly.py` 加 `minicpm_o(server, model, **told)`；
`catalog.py` 加一行（`"minicpm-o"`，`openbmb/MiniCPM-o-4_5`，`/v1/realtime` 与
`/v1/realtime/calls`，`workload="call"`，`model_types` 取 `config.json` 的值）；
`docs/cookbook/minicpm-o.md` 照 `personaplex.md` 的六节；`mkdocs.yml` 的 nav；
`DECODERS` 不动（它是组装的，不是单个 decoder）。

## 服务

`calls.py` 今天按 Moshi 的样子约定了 `server.duplex` 的六个名字。把约定说全，Moshi 跟着改：

- `duplex.open(voice, instructions) -> (prompts, sampling, conds)`，都按节点名给（今天只能给 `lm`）。
- 听和说两个采样率、一帧多少采样点由 `duplex` 给：`Server.sample_rate` 拆成两个，
  `Ear` 按听的重采样，`Voice` 按说的播；`Mic` 的 `period` 不再有 0.08 的默认。
- `Server.beat` 只给输入流盖时钟；输出要不要时钟由 `duplex` 说（PersonaPlex 要，这里不要）。
- 每一段 `flow.pcm` 一个 response：开时 `response.created`，关时 `response.done`。
- `response.cancel` 从 `NOT_DONE` 里拿掉，变成第 4 条的 `truncate`；`capabilities` 如实改。
- 画面：`input_image_buffer.append`（扩展事件，JPEG）和 WebRTC 的视频轨（`rtc.py` 多收一条
  轨，aiortc 已有）；server 每秒取最新一帧 `append` 到 `cam`，摄像头关了就 `close`。
- 默认音色从 `server.voices` 取第一个，`"NATF2"` 这个字面量删掉。
- `session.created` 带上两个采样率和帧长；`playground/frontend/{call,audio,ask}.js`、
  `playground/room.py`、`bench/client.py` 里的 24000 / 1920 改成读它。playground 的通话页
  加一个摄像头开关和停止键。`integrations/livekit/` 跟着 capabilities 走。

`/v1/chat/completions`（非双工的 `chat()`）这条分支不做。

## 验证

每层各自的 oracle，全部先在 CPU 上：

- **core**（`cargo test`，`pytest tests/core tests/engine`）：流关了再开，窗冲尾后从 `first`
  重来，读流节点 KV 退回提示而节点不结束；采样行返回 `None` 即停、token 不进流；两条带
  时钟的流按 1 s 合并，一条关着时只读另一条，晚到的一条让窗等到截止；截断 `pcm`，上游
  三条流在 head 关闭、KV 页一页不退。PersonaPlex 的全部测试不改就过。
- **models**（`tests/models/test_minicpm_o.py`，`tests/support/minicpm_o.py`）：tiny 随机
  checkpoint；oracle 是厂商双工循环的移植（`prepare` / `streaming_prefill` /
  `streaming_generate` / `generate_chunk`），贪心，照 `test_moshi.py` 的 `Reference`。
  对拍 `omni.text` 和 `speech.s3` 逐 token 相等：听、说、被预算切断、轮末、连着两轮、
  带画面、滑窗、三路并发与前缀共享。`hear`、`see` 的向量对厂商编码器 `atol`。
- **flow / hift**：对 `stepaudio2.Token2wav.stream`，同样的切块、注入同一个噪声缓冲，波形
  `atol`；厂商包和真权重在场才跑（`-m model`，照 `CESIUM_MIMI` 那条）。
- **kernels**：不新增 kernel；若 DiT 或 HiFT 要快的，先有 torch 参考和对比测试。
- **serving**（`tests/serving/test_realtime.py`）：tiny MiniCPM-o 加不做数学的 `flow`，
  在 CPU 上走完整通话：每段一个 response、`response.cancel` 之后不再有这一轮的音频、
  画面事件进 `cam`、两个采样率、容量满时拒绝。`test_catalog.py` 守住文档的表。
- **GPU**（真权重，H200）：一段录音回放，贪心下 text 和 S3 与厂商代码逐 token 相等；对着
  麦克风和摄像头打一通；`cesium bench minicpm-o` 量零迟到路数，结果进
  `bench/results/minicpm-o/`。
- 每一步结束：`pre-commit run --all-files`，`core/src/sched/` 里没有任何模型的名字，
  `mkdocs build --strict`。

## 顺序

| | 做什么 | 能看到什么 |
|---|---|---|
| 0 | worktree、分支、`plan/MINICPM-O.md` | 这份稿在仓库里 |
| 1 | 第 1、2 条 core 改动，带测试 | `cargo test` 过，PersonaPlex 不变 |
| 2 | `layout`、`hear`、`omni`、`speech`，tiny 对拍；`pipeline.minicpm_o`（先只有 `mic`） | `cesium explain minicpm-o`；text 与 S3 和参考逐 token 一致 |
| 3 | `flow`、`hift`、`voice`，对拍厂商 | 一段 S3 出一段波形，和参考一致 |
| 4 | 服务：`duplex` 的约定、两个采样率、每段一个 response、assembly、catalog、cookbook、playground | 浏览器里打一通语音电话 |
| 5 | GPU：真权重对拍、CUDA graph、bench | 一张卡的零迟到路数 |
| 6 | 第 4 条和 `response.cancel` | 点停它就停 |
| 7 | 第 3 条、`see`、画面事件、视频轨、摄像头开关 | 它看着摄像头说话 |

提交一条一件事，`subsystem: what changed`，例如 `core: a stream closes and opens again`、
`sched: a row that says nothing has stopped`、`minicpm_o: the backbone speaks a unit a second`、
`calls: a response is a stretch of the output`。

## 风险

- 厂商循环的细节（轮首的 `force_flush` 切块、参考音频的 mel 归一化随流式处理器状态变）
  只读到调用点；第 2、3 步对拍时以源码为准，本稿相应处照实改。
- Whisper 的流式 KV 每路约 150 MB（30 s 封顶），64 路近 10 GB；做成按需取的状态页，
  不按槽位预留。
- 每拍两步强制 token 的代价、`mic` 继承来的截止日是否就是用户听到的迟到，第 5 步上机才知道。
- 上下文：Qwen3 位置上限 40960，说话时每秒约 33 个 token，约 20 分钟一通；`sliding_window`
  今天只留后缀，会丢系统提示和参考音频。这条分支用 `max_session_seconds` 封顶。

## 不做

长通话（提示加滑窗，ROADMAP「Long calls」）、高刷新的叠帧、`/v1/chat/completions` 与
半双工流式、上传自定义音色、PersonaPlex 与 MiniCPM-o 同进程、工具调用。

## 第一轮（2026-11-24 至 25，H200）

数字和读法在 `bench/results/minicpm-o/README.md`，这里只记结论和下一步。

**量到的。** 同一通 90 秒的电话（每 15 秒一个问题），按 SGLang-Omni 自己的门槛（迟到单元不超过 1%）：

| | 守得住的路数 | 备注 |
|---|---|---|
| SGLang-Omni，文档默认 / 它自己记录里的内存配方 / 加 torch.compile | 48 | 64 路迟到 1.4% 到 2.0% |
| SGLang-Omni，再加声码半精度（它列出的最强一档） | 64 | 72 路迟到 8.9%，80 路 15.9% |
| cesium，主干加 speech decoder（没有耳朵和声带） | 104 | 96 路零迟到，112 路迟到 1.4% |

真权重第一次加载，fp32 贪心下 `omni.text` 282 个、`speech.s3` 50 个与厂商的 `MiniCPMODuplex`
逐 token 相等；bf16 下文字全等，码在第 14 个分叉。

**不能说的。** 两列不是同一件事：它是整个模型，我们少 Whisper 和 flow + HiFT。它自己的分阶段
计时里，说话的一拍声码 39 ms、感知 8 ms，这些都还没进我们的数。104 是今天这份代码装上两端
之后的上界，不是结论。

**沿路的四处。** 都是结构上的，前三处在这通电话之前没有使用者：

1. `pipeline.minicpm_o` 让主干的输出用默认缓冲，门给一通电话的第二输出预留一个缓冲的页，
   于是每通电话都因 `memory` 被拒；分支自己的测试过不了。缓冲改成 8192。
2. `deadline.rs` 的 `in_of`：读一个元素、说一段的节点（`per_element=0`），它正在说的这一段被
   标成下一个元素的截止日，调度器「早于时钟没有价值」把说话那一拍的每一步都扣住，8 路就有
   五分之一迟到而卡只有一成忙。改成按它上一次读的元素。
3. `window.rs` 的 `runnable`：emit 页的窗节点只要一个空位就跑，一步却推一个 stride 的页，
   读者落后时会话以 `output window full` 结束。改成等一步的空位，缓冲才是流控。
4. 测试的覆盖守卫假设随机小模型「不会自己停」，不成立，只是从没跑到那一行。

**上限在哪。** 112 路时卡只有四成忙，停在一个 device 一条 worker 线程上：96 路时 90 秒里主干
的 batch 占 40 秒、speech 占 17 秒，一共一万五千个 batch，speech 平均每个只有 3.5 行（一步一个
码，一拍 26 步，各路说话的时刻错开）。

**下一轮，按顺序。**

1. `speech` 用 `decode_steps`：一拍的 25 个码在卡上连着采，batch 数少一个量级；或者给它
   `own_worker`。先量再选。
2. 主干每拍两步强制 token（`</unit>`、`<unit>`）并进下一拍的 chunk，听的一拍从三步变一步。
3. 门的 `round`：读元素的节点一个 beat 里是「一个元素加它说的」，不是一步。现在门会放进
   引擎守不住的电话；过了上限以后有几路饿死、单元晚一分钟才答，也要查。
4. 本稿第 3 步起：`hear`、`flow`、`hift`、`voice`。装上之后重跑这张表，两列才是同一件事。
5. 基线不重跑。64 到 72 之间它停在哪、我们 104 到 112 之间停在哪，都没量。

## 第三轮：整个模型（2026-11-25，H200）

数字和读法在 `bench/results/minicpm-o/README.md` 的 "The third round"，这里只记结论和下一步。

**装上了。** `hear`（第二轮）、`flow.py`、`hift.py`、`voice.py`、`wave.py`：一通电话是麦克风进、
波形出。每一段都在真权重上对厂商：flow 的 mel 7e-6，HiFT 的波形 6e-4，`Wave` 交出的每一拍
1e-3；麦克风到码仍然逐 token 相等。厂商的录音要关掉 TF32 才能在 CPU 上对得上（HiFT 把基频
累成相位，十一位的卷积会让同一段声音变成另一条波形）。

**量到的。** 同一通电话，flow 半精度、5 步（就是它 `half` 档跑的）：

| | 守得住的路数 | 备注 |
|---|---|---|
| SGLang-Omni（最强一档） | 64 | 4/5760 迟到，中位 88 ms、第 99 百分位 830 ms；72 路迟到 8.9% |
| cesium，整个模型 | 112 | 0/10080 迟到，138 / 576 ms；要更多时接入 119 到 144 路，全部准时，其余拒绝 |
| cesium，检查点自己的 10 步 | 96 | 11/8640 迟到，132 / 726 ms |

提问到第一声：cesium 中位 1.30 到 1.35 秒，它 1.76 秒。

**沿路的六处。**

1. flow 只把「走得一样远、码一样多」的 turn 合成一批，电话又不同时开始：卡上每个 turn 自成
   一批、120 ms，门只放进 8 路。改成任意进度、任意长度的行补齐成一批，卷积只读身后、注意力
   带掩码，四个互不相同的 turn 合跑与各自单跑差 1e-4。
2. 求解器一个 chunk 五千次 Python 发射，120 ms 与行数无关。抓成 CUDA graph（按批大小一张，
   共用一组静态张量），单行 45 ms、64 行 230 ms。
3. 门把每个 stepper 的一步串行相加，可 flow 在自己的 worker 上。调度器现在知道谁和谁共用
   worker（`Manifest::worker`），一轮取最长的那个 worker。
4. 首单元不足 5 个码时厂商这一秒不出声，节点什么都不交，bench 把它记成晚一秒：第 9 轮的迟到
   全是这个。改成交一秒静音。
5. HiFT 双向卷积，只有等长的帧能成批，turn 的首尾 chunk 长度任意：每个 turn 多一次三百个
   kernel 的调用。按长度各抓一张图；`torch.istft` 会停下来看窗函数，图里跑不了，两个变换
   写开了。
6. bench 按最大档位建一台服务器跑所有档位，耳朵每路预留 147 MB：128 路因显存被拒 4 路。
   改成每档一台自己大小的服务器（`EACH=1`）。

**现在停在哪。** 门。门按「所有电话同一拍都在说话」算一轮，flow 的 worker 每多一路约 6 ms
（HiFT 除整拍外一行一行跑；turn 的状态拷进批里再拷回），124 路就是 0.8 秒一拍。它放进来的
每一档都准时。再往上是显存：context 3200 时每路 472 MB 的 KV 加耳朵 147 MB，约 146 路。

**下一轮，按顺序。**

1. HiFT 任意长度成批：每个卷积前按行掩码，STFT 的右端镜像按行取，ISTFT 的窗和按行算
   （两个变换已经写开，正是为此）。之后一张图一个批大小，flow worker 每行 2 到 3 ms。
2. turn 的 flow 状态进 arena 的槽，原地写（估计器的注意力没有位置，键是集合，顺序无所谓），
   不再拷贝；同一音色的前 302 帧所有 turn 共用。现在它是 torch 自己的显存，bench 只能给
   arena 0.75 到 0.82。
3. 门的 `round`：读元素的节点一拍是「一个元素加它说的」；说话的比例是量得到的。两头都
   该是量出来的，不是一步、也不是全体。
4. 说话那一拍 250 ms 花在「麦克风到文字」上：主干一个 token 一步、每步等一轮调度。强制
   token 并进 chunk，或 `decode_steps`。
5. `see`、服务（`assembly.py`、`catalog.py`、`calls.py` 的双工契约、`response.cancel`）、cookbook。

## 第四轮：眼睛和服务端（2026-11-25）

**眼睛接法改了，没有按本稿第 3 条做。** 本稿原来要主干按时钟读两条流（`cam` 和 `mic`）。实际
做法：摄像头不是一条流。一帧属于它到达的那一秒，跟着那一秒的麦克风进来：server 每拍给的那
一片麦克风（100 ms）后面带上这一拍之前摄像头送来的最新一帧。于是「有帧的一秒」和「没帧的
一秒」是同一条流上同样的十个位置，感知节点（`Sense` = `Hear` + `See`）对前者多交 66 个向量
（`<image>`、64、`</image>`），排在听到的十个之前，正是厂商 unit 的顺序。

- 调度器只多了一个数：`Manifest::emit_beside`，窗节点一步可以在「一个位置一页」之外多交的页。
- 帧属于哪一秒由它到达的位置决定，不需要第二个时钟；摄像头开关就是「帧来或不来」，不需要关流
  再开；一秒里来两帧，看后一帧。
- 仓库里 Qwen-Omni 的 `media` 流已经是这个形状（一条客户端流、一个编码节点）。
- 代价：两个网络在一个 stepper 里，成本模型看到的是有帧/没帧的混合；`See` 仍是一个独立的
  stepper（窗 66，读一条帧流），以后别的模型要单独的 `cam` 流时可以直接用。
- 第 3 条（节点按时间读几条流）没有做，Qwen-Omni 的直播视频需要时再做。

微型权重上：`See` 对厂商的移植 1.4e-6；一通带帧的电话（关、开、关，一秒两帧）与 `Reference`
逐 token 相等。

**服务端。** `calls.py` 的约定说全了（PersonaPlex 跟着改）：`duplex.open(voice, instructions)`
按 stepper 给 prompts / sampling / conds，由 pipeline 对到节点；`duplex.words()` 给一个逐 token
出字的读者（多 token 的汉字不再被拆开）；`duplex.paced` 说它的音频是否跟着麦克风的钟（PersonaPlex
是，MiniCPM-o 不是，它的输出不带钟）；`Server.heard_rate` 与 `sample_rate` 分开，`session.created`
带两个采样率和帧长。`input_image_buffer.append`（JPEG/PNG）在线程池里解码缩放，beat 每秒把最新
一帧附在麦克风片上。目录多一行 `minicpm-o`，`assembly.minicpm_o`，cookbook 一页，
`tests/serving/test_realtime_minicpm_o.py` 在 CPU 上用微型权重和不做数学的声带打一通电话。

**没做的。** `response.cancel`（第 4 条的截断）；WebRTC 的视频轨；playground 通话页、LiveKit 插件、
`bench/client.py` 还按 24 kHz / 1920 收发，没有读 `session.created`；`cesium bench minicpm-o`
没有 workload；一个音色第一次被点到时在事件循环上加载（几秒，一次）。

**第四轮量到的。**（数字和读法在 `bench/results/minicpm-o/README.md` 的 "The fourth round"。）

| | 守得住的路数 | 备注 |
|---|---|---|
| SGLang-Omni（最强一档，音频） | 64 | 冻结的基线 |
| cesium，音频，声码器任意长度成批 | 144 | 3/12960 迟到，150 / 640 ms；要 160 路时接入 149 路，全部准时 |
| cesium，带摄像头（每秒一帧，context 8192） | 32 | 1/2880 迟到，154 / 592 ms；没有再往上要 |

真权重上：带帧的 30 秒电话与厂商逐 token 相等（文字 119、码 163）；`cesium serve` 起来后用
`examples/realtime.py` 走 WebSocket 打了一通，30 秒麦克风上行、9.3 秒语音下行、零迟到。

**这一轮才看见的两件事。**

1. 通话长度受 context 限制：窗口滑过去以后系统提示不在了，模型就开始胡言乱语（context 3200
   的带帧电话半分钟后如此）。厂商在滑窗时保留提示。要做的是「钉住提示的页，中间的丢掉」：
   KV 页本来就不要求位置连续，但 `base` 和页表要分成两段，核和批的假设都要查。这是服务端
   上线前必须做的一件。
2. flow 的状态进了 arena（一个 turn 一个槽，bind 时按最长音色预留），抓图的静态张量也是；
   每个 chunk 仍然把状态拷进批里再拷回，原地写还没做。

**下一轮，按顺序。** 钉住提示的滑窗；`response.cancel`；WebRTC 视频轨；playground 和 LiveKit
读 `session.created` 的采样率；带摄像头的上限在哪（32 路时 device 线程 73% 忙，眼睛每批
25 到 45 ms，是逐算子跑的，可以抓图、可以给它自己的 worker）；门的 `round`。

**同一天的后续。** 钉住提示的滑窗做了（`Manifest::keep_prompt`，`sched/autoregressive.rs` 的
`release`）：提示的页留在页表最前，窗口的页接在后面，`base` 从提示数起；核按页表的相对序号取键，
不用改。微型模型上，一通十倍于 context 的电话答到最后一秒。flow 状态进 arena 之后重跑音频：
5 步 144 路（1/12960 迟到），10 步 112 路（零迟到），再往上因显存被拒。
