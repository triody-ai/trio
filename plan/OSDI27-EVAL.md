# OSDI '27 评估：十美元 RunPod 能买到的实验

2026-12-02 · 计划，还没跑。对着论文中文稿 `life-os/research/osdi27-paper/zh/`（life-os `cba2544`）
和 cesium `main` 的 `ed5bcb6` 写。分支 `osdi27-eval`。

## 一句话

**GPU 的钱只花在 CPU 给不出的数上。** 十美元是 H100 的 137 分钟，上次一轮同卡对比
（`limits/`）就用了 3.28。所以消融在 CPU 上回放 journal，GPU 只跑三样：同一张卡同一天的基线、
回放要对的那几个真值点、回放模型里没有的东西（长通话的内存、真实到达）。

## 论文现在欠什么

中文稿里的红字和蓝字，按审稿人会不会拿它拒稿排：

| # | 审稿人的问题 | 论文里的位置 | 现在有什么 | 谁来答 |
|---|---|---|---|---|
| 1 | 基线的攒批窗口调过没有？调到最好还差多少 | §6.1「vLLM-Omni（gather）」、图 19a、`\qThreeGather` | 没有 | E2c |
| 2 | 赢在扣住，还是赢在 Rust 和 CUDA graph | 「\sys-greedy」、图 12 (d)–(f)、图 15、`\qThreeHold` | 没有 | E2b |
| 3 | 128 对 64 是不是只在半分钟的通话上成立 | §6.2 长通话那句红字；`numbers.tex` 的 CAVEAT | 旧栈（0.32.0）上 48 对 16 | E5 |
| 4 | 每个数只跑了一次 | §6.1 设置 | 膝盖上各 1 到 2 次 | E2a、E2d |
| 5 | 所有通话同一瞬间开始、放同一段音频 | 图 11、图 12b、「未知的相位和时长」 | 旧栈上的 `call-spread` | E4 |
| 6 | 式 1 的 a、b 是 H200 上量的，容量是 H100 上量的 | 图 1 左、§3、`\qFourSys` | H200 逐档 | E1 |
| 7 | 一个周期里 GPU 时间到底花在哪 | 图 2、图 3、图 13、`\pTimeRows`、`\pSpaceUsed` | cesium 有 journal 摘要；vLLM-Omni 只有 `/metrics` | C3、E2 的采样 |
| 8 | 8 ms 的保护余量是拍脑袋的吗；预测错了会怎样 | 图 18b、`\qEightErr` | 没有 | C2、E3 |
| 9 | 调度器自己花多少 CPU | 图 18a、`\qNineTick` | 没有 | C1 |
| 10 | 扣住改没改输出 | §6.1「模型输出」 | MiniCPM-o 对厂商循环 | E3 顺带 |

十美元**答不了**的，在「不在这十美元里」一节，每条写了去处。

## 先说三件会改论文的事

跑之前就该知道，这三件的结果可能要改正文的说法，不只是填数。

1. **长通话可能把「两倍」变小。** `limits/` 里 cesium 的门按 60 秒一路的 KV 记账
   （`--max-session-seconds 60`），vLLM-Omni 的 KV 边打边分、上限 3000 个 token（4 分钟）。
   一路 PersonaPlex 满窗口约 1 GB，H100 上按内存准入约 50 路。通话长到窗口填满时，cesium 被内存卡在
   50 路上下，不是被时间卡在 128。那时对方撑多少没量过（旧栈上是 16）。E5 量它。如果对方也撑 48，
   正文要写成「短通话两倍，长通话受内存限制，两者接近」；这是事实，瞒不住。
2. **Fisher 和 Switchboard 是 LDC 的付费语料。** 图 11 写的「从对话语料合成」拿不到数据。
   而且 PersonaPlex 每帧都算，静音也是一帧，一路通话的代价和说什么无关；决定容量的是相位、到达和
   时长。E4 用公开语音加合成的到达过程，正文按这个写。CANDOR 可以申请，拿到了只换时长分布的参数。
3. **Kyutai TTS 和 Self-Forcing 不在 catalog 里。** 现在有的是 Orpheus（TTS）和 MiniMax-H3（视频）。
   表 1 和图 16 要么换成这两个，要么先写模型；后者不是十美元的事。

## 预算

RunPod 安全云 H100 SXM，$4.39 每小时，一分钟 7.3 美分（2026-12-02 查的；账户余额 $140.62，
这份计划只用其中 10）。和 `limits/` 同一种机器：26 个 vCPU，能设 `uclamp_min`。社区云便宜
（$2.69），但只给 8 个 vCPU，128 路的驱动进程会先于服务器倒下，不用。

| 段 | 内容 | 分钟 | 美元 |
|---|---|---|---|
| 预演 | A40（$0.59 每小时）上把整条脚本用 1、2、4 路走一遍；筛 vLLM-Omni 攒批旋钮的方向 | 60 | 0.59 |
| A | H100 开机、装环境、下权重；E1 | 13 | 0.95 |
| B | cesium：E2a、E2b、E3 | 30 | 2.20 |
| C | vLLM-Omni：E2d、E2c | 30 | 2.20 |
| D | E5 长通话，两边 | 17 | 1.24 |
| E | E4 真实到达，两边 | 19 | 1.39 |
| 合计 | | 109 + 60 | **8.57** |
| 留着 | 重跑一档、多等一次启动 | | 1.43 |

守预算的三条：

- 脚本带 `DEADLINE`（上次的脚本就有）：开机后 112 分钟起不再开新的一档；118 分钟时不管跑到哪都
  关机。段按 A 到 E 的顺序跑，时间不够时先丢 E 再丢 D 的第二档。
- 开机前和关机后各读一次 `list-billing`，两个数写进 `MANIFEST.json`。
- H100 上不调试。脚本的每一步先在 A40 上跑通；H100 上出错的那一段跳过、记下来、继续下一段。

一档的时间按 65 秒算（30 秒音频、20 秒排空、驱动起停），cesium 启动 2 分钟，vLLM-Omni 启动
3 分钟：这三个是估的，预演时量准，量出来超了就从 E 往回砍。

## 不要 GPU 的准备（先做完）

| | 做什么 | 在哪 | 怎么知道做对了 |
|---|---|---|---|
| P0 | 把 `sideproj/cesium` 里没提交的对比脚本和数据并进这个分支：`scripts/pod_personaplex_vs_vllm_omni.sh`、`personaplex_load.py`、`personaplex_compare.py`、`bench/results/personaplex-vs-vllm-omni/`、`server.py` 的节拍修正 | 那是 Kyrie 的工作副本，要他提交或点头 | 分支上 `scripts/check` 过 |
| P1 | 调度策略是一个值：`hold`（现在的）、`greedy`（有就发）、`window(w)`（第一个候选就绪后等 w 毫秒）；保护余量 g 从常数 `HOLD_GUARD_NS` 变成这个值的一部分。默认不变。服务器开着的时候能换，省掉重启 | `core/src/sched/` | 每种策略一个单测；默认策略下 `tests/bench -k kept` 一个位置不变 |
| P2 | 回放收同一个策略值，另收「预测乘一个系数」和「输入到达加抖动」 | `bench/replay.py` | 默认参数下和现在逐位置相同 |
| P3 | 服务器把整份 journal 写到盘上（现在 `/journal` 只给摘要，回放要整份） | `api.py`、`journal.py` | 存下来的能 `Journal.load` 再回放 |
| P4 | 驱动：每个驱动进程在一拍里随机的相位开始；泊松到达；每路通话的时长从文件读 | `scripts/personaplex_load.py` | 假服务器上到达间隔和时长的直方图对得上 |
| P5 | 采样：每秒读一次两边的 `/metrics`（vLLM-Omni 按 stage 的 `iteration_tokens_total` 和 KV 占用） | 对比脚本 | 预演时文件里有数 |
| P6 | 在 `e9f3873` 的源码里把 PersonaPlex 路径上真正起作用的攒批旋钮找全。本地的 vLLM-Omni 里看到三处：生成阶段的 `generation_min_batch_size` 加最长等待、AR 阶段的 `ar_prefill_admission_min_batch` 加 `ar_prefill_admission_max_wait_ms`、connector 的 `codec_chunk_frames`（现在是 5，一帧要等凑满五帧）。哪些在双工路径上生效要对着那个 commit 读 | 读源码 | 每个旋钮写下：在哪个文件、默认值、双工路径读不读它 |
| P7 | 逐档量单步耗时的脚本：每个 stepper、每个图的档位、短上下文和满窗口各量 | 新脚本，照 `plan/PRODUCTION.md`「多一路可能多一档」 | A40 上跑出一张表 |
| P8 | 一条总脚本：按段跑、每档一个目录、写 `MANIFEST.json`、带 `--dry`（1、2、4 路） | `scripts/` | 预演 |

P1 是这里唯一动调度器的改动。它不认识任何模型，是调度器自己的一个参数，守得住「调度器里没有模型
名」。P6 如果发现双工路径上一个等待窗口都不读，论文里「两个系统都提供收集窗口」那句要改，
E2c 改成只扫 `codec_chunk_frames`，并在正文里说清楚。

## GPU 上的实验

所有实验同一个 pod、同一天、同一段音频（NVIDIA 的测试片段前 30 秒，sha256 记下来）、同一个驱动
（vLLM-Omni `e9f3873` 自己的 `personaplex_realtime_duplex.py`，每 24 路一个驱动进程）。
准时的标准照 `limits/`：流的 RTF 不超过 1.01、漂移不超过 200 ms、120 ms 缓冲的播放器不断流。
每档同时留 cesium 尺子的读数（帧延迟对 80 ms 和 160 ms），论文两种口径都能报。

### E1 单步耗时，H100（段 A，3 分钟）

- **答**：式 1 的 a 和 b 在跑容量的这张卡上是多少；解析上界 `(P − k·a) / b` 是多少路。
- **setup**：进程内，不经过服务器。`mimi_enc`、`moshi`、`mimi_dec` 三个 stepper，图的档位
  1、2、4、8、16、24、32、48、64、96、128、192，每档 200 步，丢掉前 20 步。上下文两种：
  刚开始的通话，和 2048 帧窗口填满的通话。
- **收**：每个 stepper 每档的 p50、p99、最大值（ms）；最小二乘的 a、b 和每档的残差；GPU 型号和
  驱动版本。
- **进论文**：图 1 左；`\ppFixedCost`、`\ppPerRow`、`\ppBatchCostSessions` 的 H100 版；
  和 E2a 的实测容量一比就是 `\qFourSys`。

### E2 准时的通话比例随通话数（段 B、C，连启动共约 53 分钟）

四条曲线，同一组做法：N 路同一拍开始，30 秒音频，20 秒排空。

| | 系统 | 档位 | 次数 |
|---|---|---|---|
| E2a | cesium，默认 | 32、48、64、96、112、128、144 | 128 和 144 各三次，其余一次 |
| E2b | cesium，`greedy` | 16、32、48、64、80、96，往上爬到撑不住 | 撑住的最高一档三次 |
| E2c | vLLM-Omni，调好的配置上再扫攒批旋钮 | 每组 72、88；最好的一组再加两档 | 最多三组（A40 上先筛方向） |
| E2d | vLLM-Omni，调好的配置（`limits/` 那份 yaml） | 48、64、72、80 | 64 和 72 各三次 |

- **答**：(a) 128 和 64 重复得出来吗，噪声多大；节拍修正之后 32 和 48 路那两档「多一帧」还在不在；
  (b) 同一份代码关掉扣住还剩多少路；(c) 对方的攒批调到最好能追回多少；(d) 同 (a)，对方。
- **setup**：cesium `--sessions 160 --max-session-seconds 60 --gpu-memory-utilization 0.87`；
  vLLM-Omni 用 `limits/` 的 yaml（上限 160，stage 0 占 0.76，stage 1 占 0.12）；两边都
  `uclamp_min=1024`、线程池 4。E2b 不重启，换策略值。E2c 每组重启一次。
- **收**，每档一个目录：
  - 驱动的每路一行（`sessions.json`）和每个包（`raw.tgz`）；
  - GPU 每 200 ms 一行（利用率、显存、功耗）；服务器按线程的 CPU 秒；
  - `/metrics` 开始、结束、中间每秒；
  - cesium：整份 journal（P3）和它的摘要；
  - 服务器日志、启动命令、yaml。
- **读出来的数**：每档准时的路数、被拒的路数、断流的路数；帧延迟 p50、p90、p99；首包时间；
  每个周期每个 stepper（或 stage）发了几批、一批几行；GPU 忙的比例；三次之间的差。
- **进论文**：图 12a、图 1 右、图 13、图 15（a 对 b 每个周期少发的批）；`\limSys`、`\limVllm`、
  `\limRatio`、`\qThreeHold`、`\qThreeGather`、`\pTimeRows`、`\pSpaceUsed`。
- **什么结果要改正文**：E2c 最好的一组到了 cesium 的九成以上，「固定窗口不实用」就立不住，
  贡献要改成「不用调的窗口」；E2b 的 greedy 和默认差不到一成（10% 以内算噪声），
  容量就不是扣住带来的，要回去看 E1 的 a 在这张卡上是不是太小。

### E3 机制消融的真值点（段 B，7 分钟）

- **答**：回放（C2）画出来的曲线，在真卡上对不对。
- **setup**：cesium 服务器不重启，N = 112（容量下面一档，差别最容易看出来），排空缩到 5 秒。
  九个点：`window` 的 w 取 10、20、40、60 ms；`hold` 的 g 取 0、2、4、16、32 ms
  （g = 8 是 E2a 已经有的）。
- **收**：同 E2 一档的全部文件。另外从 journal 里取每路通话 `moshi.text` 和 `mimi_dec.pcm`
  流上写了什么。
- **读出来的数**：迟到帧的比例、帧延迟 p99、每周期批数；回放对同一个点预测的迟到比例，两者的差
  （`ruler.composition_error`）。九个点加 E2a、E2b 之间，各路通话写出的 token 是否逐个相同。
- **进论文**：图 18b 和图 19a 上的实心点（回放是线）；`\qFourErr`；§6.1「模型输出」里
  PersonaPlex 的那一句（`\qTenAgree`）。

### E5 长通话（段 D，17 分钟）

- **答**：窗口填满、内存说了算的时候，一张 H100 上两边各撑多少路。
- **setup**：每路通话 200 秒（2048 帧窗口在 164 秒填满），音频是 E4 的拼接语音。
  cesium `--max-session-seconds 200`，要 64 路，看门放进几路；vLLM-Omni 调好的配置，32 路和 48 路
  各一次。各一次运行，写明。
- **收**：同 E2；另外每秒的显存和 KV 占用，一步耗时随通话进行的变化（journal）。
- **读出来的数**：放进来的路数、被拒的原因；准时的路数；迟到帧随时间的曲线；窗口填满前后
  一步的耗时；对方有没有抢占或 OOM。
- **进论文**：§6.2 长通话一段的红字；`\cmpLongSys`、`\cmpLongVllm` 换成同一个栈上的数；
  「先说三件事」第 1 条的结论。

### E4 真实的到达（段 E，19 分钟）

- **答**：通话一路一路来、相位各不相同、时长不一、有来有走的时候，结论还在不在；超过容量时
  已经放进来的通话还准不准时。
- **数据**：
  - 语音：LibriSpeech `test-clean`（CC BY 4.0，346 MB），按说话人拼成 15 到 120 秒的片段，
    重采样到 24 kHz。片段表和每段的 sha256 存下来。
  - 到达：泊松过程；时长取对数正态，中位数 40 秒，截在 15 到 120 秒；随机种子固定。
    这是把真实通话按时间压缩过的，正文照实写。生成的到达表（每路的开始时刻、相位、时长、片段）
    是一个文件，两边用同一份。
- **setup**：每次 3 分钟。四次：cesium 在容量的 0.9 倍和 1.3 倍，vLLM-Omni 在它自己容量的
  0.9 倍和 1.3 倍（容量取 E2a 和 E2d 的）。每 8 路一个驱动进程，各自随机相位（P4）。
- **收**：同 E2；另外每路通话被准入还是被拒、拒的原因、开始和结束的时刻。
- **读出来的数**：随时间在线的路数；准时的路数；被拒的比例；被准入的通话里迟到帧的比例；
  帧延迟 p99。
- **进论文**：图 11（到达表自己的分布）、图 12b；`\qOneCapPP`、`\qSevenLate`。

## 不花 RunPod 钱的实验

| | 答什么 | 怎么做 | 进论文 |
|---|---|---|---|
| C1 | 调度器一个 tick 花多少 CPU | E2a 的 journal 回放到 128、256、512、1000、2000 路，量每个 tick 的时间，`hold` 和 `greedy` 各一遍；H100 跑完以后在一台 x86 的 CPU pod 上跑（几美分，从留着的钱里出），记下 CPU 型号 | 图 18a、`\qNineTick` |
| C2 | 容量随窗口和保护余量怎么变；预测偏了、网络抖了会怎样 | E2a 的 journal 回放：w 从 0 到 80 ms 每 5 ms 一个点，g 从 0 到 32 ms；预测乘 0.7、0.9、1.1、1.3；到达加 0、5、10、20 ms 的抖动。每个点从 16 路到 192 路找容量。E3 的九个点是它的真值 | 图 18b、图 19a、`\qEightErr` |
| C3 | 一个周期的 GPU 时间花在哪 | cesium：journal 里每一步的起止、行数、截止时间，分成会话自己的计算（b 乘行数）、重复的固定代价（批数减一再乘 a）、早于截止时间完成的量、空闲。vLLM-Omni：每个 stage 每周期的迭代数取自 `/metrics`，a 和 b 用各档的迭代数和 GPU 忙的时间回归；回归的残差一起报。如果 P6 读源码时发现它有每步的计时日志就直接用日志 | 图 2、图 3 的数、`\motivEarlyShare` |
| C4 | 现成的数据里已经有的 | `limits/` 每档的 `metrics-before.txt` 和 `metrics.txt` 里有按 stage 的 `iteration_tokens_total`，相减就是这一档每个 stage 发了几批、一批几个 token。今天就能算，不用等 GPU | 图 13 的 vLLM-Omni 那几根柱、`\pTimeRows` |
| C5 | 声音坏没坏 | E2 的 `raw.tgz` 里有每个包，把每档两路通话的输出还原成 wav，CPU 上跑 Whisper 和 UTMOS | `\qTenWER` |

## 不在这十美元里

| 论文里的东西 | 为什么不在 | 去处 |
|---|---|---|
| MiniCPM-o 上的消融（图 18b、19a 的第二条线、图 15a） | 要 H200，RunPod 上 $5.29 每小时 | NUS Hopper，不要钱。SGLang-Omni 的基线已经冻结在 `summary.json`，只跑 cesium 的 `greedy`、`window`、g 的那几档，留 journal |
| PersonaPlex 在 H200 上的曲线（图 12c） | 同上 | Hopper，E2a 的脚本原样跑 |
| 混合负载（图 17、`\qFiveDelta`、`\qTextGap`） | 要 H200；一个进程同时服务两个 pipeline 加文本，要先确认 `cesium serve` 现在做不做得到 | 先读代码；做得到就上 Hopper |
| Qwen3-Omni 重跑三次 | 两张 H100，$8.78 每小时 | 现有的单次数字先用着，标明单次 |
| Kyutai TTS、Self-Forcing（表 1、图 16） | 模型还没写 | 见「先说三件事」第 3 条 |
| 打断（`\qSixStop`） | 截断在服务路径上没接通（论文 README 第四版的待办 1） | 接通以后再排 |
| 每 stepper 各自 FIFO、固定内存划分（图 19b 后两根柱） | PersonaPlex 上所有帧同一种截止时间，FIFO 和按截止时间排没有差别，量了也是零 | 放到混合负载或 H3 上 |

## 数据怎么留

一条规矩：**论文里每个数都能从仓库里的一个文件用一条命令重新算出来。**

```
bench/results/osdi27/
  README.md              每个实验一节：做法、读数表、数落在 numbers.tex 的哪个宏
  MANIFEST.json          每个实验：目录、cesium 的 commit、基线的 commit、pod 的 id 和机型、
                         起止时间、花的钱、每个大文件的 sha256
  env/                   nvidia-smi、lscpu、两个 venv 的 pip freeze、uclamp、
                         音频和到达表的 sha256
  workload/              E4 的到达表、片段表、生成它们的脚本和种子
  e1-step-cost/          table.json
  e2a-cesium/n128-r1/    sessions.json gpu.csv cpu.json metrics-before.txt metrics.txt
                         metrics-1s.jsonl journal.json run.journal.zst driver.err
  e2b-cesium-greedy/     同上
  e2c-vllm-omni-gather/<配置名>/n72-r1/ …，每个配置带它的 yaml
  e2d-vllm-omni/ e3-points/ e4-arrivals/ e5-long/
  c1-tick/ c2-replay/ c3-waste/      回放和分析的输出；输入是上面的 journal
  figures/               每张图一个脚本和它读的那几个文件的清单
```

- **进 git 的**：上面除了 `raw.tgz` 的全部。一份 journal 压缩后估计几 MB，预演时量；超过 5 MB
  的照 `raw.tgz` 处理。
- **不进 git 的**：`raw.tgz`（每个包）和服务器的完整日志。sha256 记在 `MANIFEST.json`。
  它们现在只在笔记本上，`limits/` 的 79 MB 也是。放哪要定：建议作为 cesium 私有仓库的一个
  release 附件，和 commit 绑在一起。
- **pod 是会没的**。每一段跑完就把这一段的目录 rsync 回来；关机之前在本地对一遍 sha256，
  对不上不关机。
- **读数和原始数据分开**。`scripts/personaplex_compare.py` 从原始文件重新算出每张表；
  `numbers.tex` 的每个宏在注释里写它来自哪个目录的哪个读数。改了读法就重算，不重跑。
- **失败的运行也留**。目录名加 `-failed`，`MANIFEST.json` 里写原因。哪些档位被读、哪些没被读，
  和 MiniCPM-o 那份 `undersized_and_not_read` 一样写明。

## 顺序

1. P0 到 P8，C4（都不要 GPU）。
2. 预演：A40，一小时。
3. H100：段 A 到 E，不到两小时，一次跑完。
4. C1、C2、C3、C5；写 `bench/results/osdi27/README.md`；把数填进 `numbers.tex`。
5. Hopper 上的那几项，另排。
