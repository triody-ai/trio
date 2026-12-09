# 决策路径上的每一个数，和它从哪来

设计哲学的死线：**core 里没有旋钮。** 生产里旋钮可以有，但它是每个模型、每张卡自己的菜谱里的数据
（`plan/COOKBOOK.md`，`trio_engine/recipe.py`）：上线前压测调好，上线后固定；改一份菜谱不动别的模型、别的卡
（`core/src/sched/isolation_tests.rs`）。决策路径（调度、准入、成批、定时、显存、缓冲）上的每一个数，必须是
下面五类之一，并且写在这张表里：

- **推**：从模型自己声明的东西推出来（帧周期、每步位置数、窗口、stepper 的 manifest），或者从结构推出来
  （单位、特征个数、对齐）。**core 里只许有这一类。**
- **量**：开机或运行时在这台机器上量出来。
- **钮**：每个 stepper 的旋钮（`Knobs`），值在菜谱里，`trio tune` 调，core 只按名字读。
- **扫**：和模型、卡无关的统计或工程选择，用回放或上卡扫 ×0.5、×2，容量变不到一成，才留下，扫的读数写在
  「证据」里。只许在 core 以外。
- **协**：对客户端的约定（超时、关闭码），不影响容量。

**调**（调出来的）不许留。表里还标「调」的，是要改的，「改成」一栏写怎么改。
`tests/ci/test_constants.py` 读这张表：决策路径上的模块里一个具名常数不在表里，测试就失败；core（Rust）
里的具名常数不是「推」，也失败。新加的数要么在表里写清楚出处，要么不进代码。行内的魔数一样要起名字、进表。

## 已经改掉的

| 原来 | 值 | 改成 | 提交 |
|---|---|---|---|
| `graph.BUCKETS`、`moshi.SLOT_SIZES` | 手写档位，160、224 为 PersonaPlex/H200 加 | `graph.ladder`：相邻档比例 `RATIO` | 2371a55 |
| `Mic.WINDOW` | 64 拍 | `Mic.WINDOW_S` 秒，按模型的帧周期换算 | 2371a55 |
| `Policy.guard_ns` 默认 | 8 ms | 量：代价模型误差的 p99 加批次开跑前等待的 p99 | b17b12f |
| `PROGRAM_ALLOWANCE` | 1.25 | 量：同一个保护余量 | 5ea79df |
| `Policy`（release、guard、scale、admit_late） | 整个调度器一份 | 钮：每个 stepper 一份 `Knobs`，注册时必须给全，core 里没有默认值 | recipe |
| `MISSED` | 256 批 | 钮 `samples` | recipe |
| 抖动的最少样本 | 16 | 钮 `least` | recipe |
| 抖动和等待的分位 | p99 | 钮 `quantile` | recipe |
| `ran` 的截断 | 2 倍预测 | 钮 `clamp` | recipe |
| `bound` 的衰减 | 0.1 | 钮 `settle` | recipe |
| RLS 遗忘因子 | 0.995 | 钮 `forget` | recipe |
| `Scheduler.hold` / `--sessions` 的门 | 整个调度器一个上限 | 钮 `sessions`：每个 stepper 按经过它的路数算，菜谱里是 tune 验证过的路数 | recipe |

## 调度器（core/src）

core 里剩下的数。「调」的两行是下一步：

| 名字 | 位置 | 值 | 管什么 | 类 | 改成 / 证据 |
|---|---|---|---|---|---|
| RLS 先验 | cost.rs | 1e-3 | 早期权重 | 调 | 改成按特征的运行时尺度归一，先验与量级无关 |
| 特征尺度 | cost.rs | tokens /1e2、ctx /1e5、state /1e8 | 数值条件 | 调 | 量：每个特征用见过的样本的尺度归一 |
| 预测的最少样本 | cost.rs | 2·DIM | 之前不预测 | 推 | 未知数个数的两倍，结构 |
| `DIM` | cost.rs | 5 | 代价模型的特征数 | 推 | 行、token、上下文、状态、常数项，结构 |
| `MB` | page.rs | 1 << 20 | 显存的单位换算 | 推 | 单位 |
| `SamplingParams::default` max_new | sched/mod.rs | 16 | 欠的显存 | 调 | 推：没有上限的会话按窗口记账 |
| 中位数 | sched/mod.rs `jitter` | 0.5 | 抖动从哪量起 | 推 | 抖动是分位减中位，定义 |

## 服务器和引擎（python/trio_engine）

| 名字 | 位置 | 值 | 管什么 | 类 | 改成 / 证据 |
|---|---|---|---|---|---|
| 时钟提前量 | calls.py `Clock(lead=period/8)` | 帧周期的 1/8 | 门的一拍、每个截止时间 | 调 | 量：服务器把一帧交到网线上的耗时（发送到写完 socket）的 p99 |
| `Mic.JITTER` | calls.py | 5 ms | 第一拍的余量初值 | 调 | 量：初值取这一路前几个包的到达间隔抖动；之后本来就按每路量 |
| `Mic.WINDOW_S` | calls.py | 5 s | 多久看一次多攒的音频 | 扫 | 扫 2、20 s |
| 建议的拍数 | calls.py `advice` | 8 拍、8 ms | 何时告诉客户端晚点发 | 协 | 只影响客户端提示，不影响容量 |
| 半帧 | calls.py `take` | frame // 2 | 少于半帧算没来 | 推 | 四舍五入到最近的一帧，结构 |
| 拍的相位 | server.py `beat` | 半个周期 | 第一路之后拍落在哪 | 推 | 离任何到达最远的点，结构 |
| `RING_S` | server.py | 5 s | 读不完提示的通话被拒 | 协 | 客户端等接起的上限 |
| `LAG_S` | calls.py | 2 s | 客户端落后多少帧被关 | 协 | 客户端的缓冲 |
| `SHOWN_S` | server.py | 1 s | 摄像头多久给模型一帧 | 调 | 推：从模型的视觉单元（MiniCPM-o 一秒一帧）读 |
| `GRACE` | front.py | 2 s | 退出前的余量 | 协 | |
| 显存份额 | cli.py `--memory` | 0.9 | arena 多大 | 调 | 量：权重和图捕获以后的空闲显存，减量出来的非 arena 峰值 |
| `Row.sessions` | catalog.py | 64 | 没有菜谱时起点的路数：门、图的最高档、Mimi / 耳朵 / flow 的 slot | 钮 | 菜谱的 `sessions`；有菜谱时是 tune 验证过的路数。`--sessions` 只为测量 |
| `max_num_batched_tokens` | stepper / 各模型 | 4096、8192 | 一批多少 token | 调 | 推：由门的时间预算定，一批不超过一拍 |
| `PREFILL_BUCKETS` | graph.py | 手写 | 提示的图 | 调 | `graph.ladder` 同一比例 |
| `PREFILL_ROWS` | models/moshi.py | 16 | 一批几路的提示 | 调 | 推：一拍的空档放得下几路 |
| `RATIO` | graph.py | 1.2 | 图的档位 | 扫 | 扫 1.1、1.4 |
| 阶梯底 | graph.py | 1、2、4、8，8 的倍数 | 小档 | 扫 | 同上 |
| `BUFFER` | pipeline.py | 1 << 20 | 流的缓冲 | 推 | 按模型的帧计：几秒的帧 |
| 流的缓冲 | pipeline.py | 64 帧、64 个 0.1 s、8192 | 门欠的显存 | 调 | 推：按秒和模型的帧周期算 |
| `PLAYBACK_S`、播放提前量 | assembly.py | 0.3 s、50 ms | Orpheus 的第一个截止 | 调 | 同时钟提前量 |
| Wave 的 slot | assembly.py | min(路数, 32) | MiniCPM-o 声码器一批上限 | 调 | 同 `--sessions` |
| `TOLD` | assembly.py | 256 个 token | Realtime-Venus 一秒能读进的任务结果；耳朵每路多欠的页 | 协 | 对客户端的约定：一次告诉的结果多长。厂商的 harness 限三句话（百来个 token）。多欠的页每路 4 MB，每路 KV（8192 位置）1.2 GB，差两个数量级，不动容量 |
| arena 块大小 | engine.py | 2 MiB | 每个类的浪费 | 扫 | |
| `ALIGN` | arena.py | 256 字节 | 张量起点对齐 | 推 | 设备的对齐要求 |
| 切换间隔 | engine.py `setswitchinterval` | 0.5 ms | GIL 交接 | 扫 | |
| 开机计时的次数 | models/moshi.py `timed` | 5 次取中位 | 门的初始预测 | 扫 | |

## 模型内部（models/）

模型结构的数（隐层、码本、延迟、窗口、参考实现的语义）是「推」，不进表。各 stepper 的
`max_batch_size`、`max_num_batched_tokens`、`decode_steps`、slot、图的档位，和上面服务器那张表里标「调」的
（显存份额、时钟提前量、`PREFILL_ROWS`、流的缓冲……），下一步都进菜谱，成为「钮」：stepper 的 manifest 只声明
模型是什么，怎么跑它由菜谱说。kernel 的块大小（`kernels/*`）只管一步多快、不管调度，按卡量（autotune），
不在这张表里。
