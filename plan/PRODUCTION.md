# Production

2026-11-12 · 分支 `production` · 设计稿。做成了什么、和稿子不一样在哪，见文末「实现」

对标 vLLM 和 SGLang：一个推理引擎凭什么敢接真实流量。先说清引擎的边界，再框定
要做的事。调研是读四个仓库当天的 HEAD 得来的，没有跑过它们的服务；出处在文末。

## 一句话

**准时，否则说不。**

调度器的工作是「没有东西迟到」。它今天只对已经进门的会话负责；门口没有人。多来
一路，所有人一起迟到，而外面没有任何办法知道。生产就是把这句话补完：

- 进了门的会话准时。
- 守不住的会话在门口被拒绝，带着理由，别人不受影响。
- 迟到被数出来，外面看得见。
- 引擎要走的时候先关门，再等里面的人说完。

其余全部从这句推出来。本文不引入第五个数据结构，也不往 `sched.rs` 里加任何模型
的名字。

## 边界

vLLM 和 SGLang 被叫作生产级，不是因为功能多，是因为它们对外层守住了同一份契约，
并且只守这一份：

| 契约 | vLLM / SGLang | cesium 今天 |
|---|---|---|
| 看得见 | `/metrics`、请求日志、OTel | 没有。journal 只在 `CESIUM_JOURNAL` 下给 bench 用 |
| 不说谎 | 就绪和存活分开；引擎死了进程退出 | `/health` 永远回 `ok`，不看引擎线程 |
| 过载有界 | 上限，满了 503，外层换一个副本重试 | PersonaPlex 有槽位数；其余无界 |
| 走得干净 | SIGTERM 排空，带超时；断开即取消 | 断开即取消有（`Server.generate`）；排空没有 |
| 给外层信号 | 负载、余量，供路由和扩缩容读 | 没有 |
| 接口稳定 | 弃用策略、发版前性能回归 | 没有成文 |

划线的规则只有一条：

> **要知道会话的状态和时钟才能做的事，归引擎。要知道身份、机群或网络才能做的事，
> 归外层。**

照这条规则：

| | 归谁 | 为什么 |
|---|---|---|
| 准入、指标、健康、排空、会话的界 | 引擎 | 只有调度器知道谁会迟到 |
| realtime 会话：状态、打断、能力 | 引擎 | 会话就在这个进程里。两个 Omni 项目也都放在 worker 里 |
| 工具调用的解析和约束解码 | 引擎，随模型 | 是模型输出的读法。PersonaPlex 不会调工具，所以现在没有这件事 |
| 工具的执行 | 外层 | 引擎不知道工具是什么 |
| 限流、租户、配额、计费 | 网关 | 要知道是谁。引擎给出 `usage` 和指标就够了 |
| 真正的鉴权 | 网关 | 引擎只做一把静态钥匙，和两家一样 |
| 跨副本路由、扩缩容 | 路由层 | 要知道机群。引擎只把自己做成可被路由 |
| WebRTC、SIP、Opus、G.711、重采样 | 语音框架 | 要知道网络。四个项目和两个参考服务没有一个在引擎里做 |

## 要做的，七件

每件写明它是哪句话的推论，和第一个使用者。

### 1. 门：`open` 可以被拒绝

今天 `open` 总是成功，显存不够时靠抢占最后进来的那一路。`DUPLEX.md` 已经定了
方案，只做了「等」，没做「拒」。现在做完：

```
open(session) -> 会话，或拒绝(理由)

理由 = closing | broken | sessions | memory | late
```

- `closing`、`broken`：引擎在走，或已经坏了。
- `sessions`：到了 `--sessions`。这个参数今天只对 PersonaPlex 有意义，改成对所有
  pipeline 都是同一个意思：同时开着的会话数。不给就不限。
- `memory`：按 manifest 预留不下。全双工会话的占用是常数（`context` 已经做了），
  所以这是一次比较，不是预测。
- `late`：成本模型预测加上这一路之后，有一个活着的截止日赶不上。`pack` 里
  拿预测的时间和余量相比的那个判断（`sched.rs` 的 `late = t - slack`）抽成一个函数，开门时调一次，打包时照旧。成本模型没有样本时
  不预测，只看前四条。

**没有等待队列这个词。** 对有时钟的会话，排队就是迟到的另一个名字。没有时钟的
会话没有被许诺过什么，只受 `sessions` 和 `memory` 约束，和今天一样。

拒绝对外只有一种形状：

| 入口 | 拒绝 |
|---|---|
| HTTP | 503，OpenAI 的错误形状，`type: "server_error"`，`code` 是理由 |
| `/v1/realtime` | `error` 事件，`code` 是理由，`retryable: true`；然后以 1013 关闭 |

今天满了回的是 `invalid_request_error`：那是在怪客户端。改掉。

这是 cesium 有而别人没有的东西。vLLM 和 SGLang 的准入是一个整数；vLLM-Omni 的
文档写着「`/health` 回 200 不保证有准入容量」。它们没有截止日，所以只能数人头。

第一个使用者：PersonaPlex 的第 65 路。

### 2. 数：迟到看得见

`cesium bench` 从客户端量每个位置什么时候到。服务端量同一样东西的另一半：每个
位置什么时候交给了连接，离它的截止日多远。`GET /metrics`，Prometheus 格式：

| 指标 | 说的是 |
|---|---|
| `cesium:sessions` | 现在开着的会话 |
| `cesium:sessions_free` | 还能开几路；没有上限时不导出 |
| `cesium:sessions_opened_total` | |
| `cesium:sessions_refused_total{reason}` | 门拒绝了多少，按理由 |
| `cesium:sessions_closed_total{how}` | `finished`、`aborted`、`failed`、`idle`、`slow`、`shutdown` |
| `cesium:positions_total{stream}` | 交出去的位置 |
| `cesium:positions_late_total{stream}` | 其中过了截止日的。**报警只该看这一个** |
| `cesium:lateness_seconds{stream}` | 直方图，离截止日多远 |
| `cesium:first_position_seconds{stream}` | 直方图，开门到第一个位置：首字、首音 |
| `cesium:step_seconds{stepper}`、`cesium:batch_size{stepper}` | 直方图 |
| `cesium:arena_bytes{device}`、`cesium:arena_used_bytes{device}` | |
| `cesium:preemptions_total` | 全双工会话上它应当恒为零 |

两条规矩：

- **数记在 Rust 里，抓取时读一次。** 热路径上不多一个 Python 对象。经过
  `cesium serve` 的零迟到容量今天是 64 路，引擎里是 128 路，差的就是解释器。
  这件事不许让它更差。
- **不发明第二套读数。** 定义逐字照 `BENCH.md`；文字会话另外用 vLLM 的名字导出
  TTFT 和 ITL，已有的看板不用改。

日志：每路会话结束时一行，JSON：id、pipeline、时长、位置数、迟到数、怎么结束的。
请求带 `X-Request-Id` 就原样带回，不带就用会话 id。

OpenTelemetry 现在不做。一路会话的时间花在哪一层，journal 已经答得比 span 细。

第一个使用者：`cesium bench --url` 跑着的时候抓 `/metrics`，服务端数到的迟到不多于
客户端数到的。

### 3. 不说谎：`/health` 和 `/ready`

| | 200 的意思 | 给谁 |
|---|---|---|
| `/health` | 引擎线程活着，没有 `broken` | 存活探针 |
| `/ready` | 门开着：不在 `closing`，会话数没到上限 | 就绪探针、负载均衡 |

引擎线程死了，进程退出，退出码非零。今天它写一行 `engine loop died` 然后进程留
着，`/health` 继续回 `ok`：这是最坏的一种失败。两家都是崩掉而不是当僵尸。

`/ready` 说的是门开没开，不保证某一路进得来；进不进得来，`open` 时说。

### 4. 走得干净：先关门，再等

SIGTERM 之后：

1. 引擎进入 `closing`。`open` 一律拒绝，`/ready` 回 503。
2. 每路通话收到一次通知，还剩多少毫秒。
3. 等会话自己结束，最多 `--shutdown-timeout` 秒，默认 30（Kubernetes 的默认宽限期）。
4. 还开着的会话收到 `error`，连接以 1001 关闭，进程退出。

排空不是一个新机制：它是理由为 `closing` 的门，加一个计时器。

会话恢复不做。超时到了通话就断；要通话不断，把超时调长。

第一个使用者：`cesium bench` 跑着的时候 `kill -TERM`，超时内结束的会话没有一帧
迟到。

### 5. 界：一路会话不能拖住别人

三个界，都用流的话说，没有新概念：

| 参数 | 默认 | 说的是 |
|---|---|---|
| `--idle-timeout` | 300 s | 输入流这么久没有 `append`，会话结束 |
| `--max-session-seconds` | 不限 | 开了这么久，输入流被关闭，模型说完就结束 |
| （不设参数） | 2 s 的输出 | 输出没人读，积到这么多，会话结束 |

第三条今天是一个没有上界的 `asyncio.Queue`：一个不读的客户端能把进程的内存吃光。
流的缓冲本来就是唯一的流量控制，这只是把它用到最后一段上。

### 6. realtime：说实话的协议

LiveKit 对一个 realtime 后端的要求是一张能力表，不是整套协议；它自带的
PersonaPlex 插件除了「出音频」全填否。所以完整不是目标，诚实是：

- 连上就发 `session.created`，带 `capabilities`：这个模型能做什么。今天 PersonaPlex
  的答案是出音频、出自己说话的文字，别的都不能。
- 做不到的事要说，不许静默。第二次 `session.update` 和 `response.cancel` 今天被
  默默吞掉；改成回一个不致命的 `error`，`code: "not_supported"`，通话继续。
- `error` 一律带 `code` 和 `retryable`。
- 排空的通知不加新事件。`session.updated` 已经在带建议（`audio_start_ms`、
  `frame_early_ms`），多一个 `closing_ms`。
- 线上只有一种编码：PCM16，24 kHz，单声道，base64。不加第二种。

随模型再加，现在不做：文本注入（`conversation.item.create`）、工具、用户一侧的
转写、服务端的轮次检测。哪个模型第一次需要，哪个模型就是它的测试。

**接入就是一个插件。** `integrations/livekit/`，和 playground 一样是一个自己的
程序：不 import cesium，不进 wheel，只通过 API 够到服务器。重采样和 WebRTC 是
LiveKit 的。验收：一个 LiveKit 房间里的人和 PersonaPlex 通一次话，能插嘴。

### 7. 一把钥匙

照两家做最小的，不多一步：

- `--api-key`：一个静态的 bearer。只管 `/v1`；`/health`、`/ready`、`/metrics` 不管。
- `--ssl-keyfile`、`--ssl-certfile`：原样交给 uvicorn。
- playground 加 `--api-key`，替页面带上。

参数名照 vLLM。租户、限流、轮换，都是网关的。

## 多副本：做成可被路由的

不写路由器。一路通话是一条 WebSocket，天然钉在一个副本上，一个按最少连接分发
的负载均衡就够了。引擎要给的已经在上面：

- `/ready`：满了或者在走，就不再接新的。
- `cesium:sessions_free`：扩缩容读它。
- 503 和 1013：客户端或网关换一个副本重试。

`docs/serving/deploy.md` 加一段 Kubernetes：存活探针指 `/health`，就绪探针指
`/ready`，宽限期比 `--shutdown-timeout` 长一点，按 `sessions_free` 扩容。不带 Helm
chart。

`ROADMAP.md` 的「Across machines」是另一件事：一条 pipeline 拆到几台机器上。它
不是上线的前提。

## 发版的门

README 上的数必须对发出去的那个版本成立。

- 每次发版前跑 `cesium bench personaplex`，容量掉了 10% 以上不发。
- 一次浸泡：64 路，一小时，零迟到，arena 的占用是平的。今天最长的一次是 200 秒。
- 对外的面是四样：HTTP API、命令行参数、指标名、realtime 事件。改其中一样，
  旧的留一个小版本并警告，写进 CHANGELOG。

## 不做的

和要做的一样重要。

| | 为什么 |
|---|---|
| 限流、租户、配额、计费 | 网关的 |
| 路由器、服务发现、Helm chart | 路由层的 |
| WebRTC、SIP、Opus、G.711 | 语音框架的 |
| 工具的执行 | 外层的 |
| 会话恢复 | 先用超时等待 |
| OpenTelemetry | journal 已经更细 |
| 量化、LoRA 热加载 | 成本，之后 |

## 暂缓的

**长通话。** 显存已经有界（KV 只留最近 2048 帧），缺的是人设：2.7 分钟后系统提示
滑出窗口。记下调研到的，回来时从这里接：

- NVIDIA 的参考实现在 2026-11-05 改了做法（`NVIDIA/personaplex` 16419a2）。不是重新
  编码提示，是把提示的 KV 钉住，每一步按窗口滑过的量重新旋转这些 key 的 RoPE，
  让提示永远贴在窗口最老的一帧之前。和 `DUPLEX.md` 第 4 条的设计是同一件事。
- 一个要先想清的问题：这里同一人设的提示页是跨会话共享的，而每路通话滑过的量
  不同，不能原地改写。偏移要在注意力 kernel 里按行给。
- 「无限稳定」只是它 README 的说法，没有数据。模型训练时最长就是 2048 帧。先要有
  一个长通话的评测，才知道做对了没有。

**随模型的。** 流式 ASR、可克隆的 TTS、Qwen3-Omni 的音频输入、工具调用的解析。
每一样在 `ROADMAP.md` 里跟着它的第一个模型走。

**前端出进程。** `ROADMAP.md` 已列。它把经过服务器的容量从 64 路推向 128 路，
比本文任何一项都更值钱，但它是性能，不是契约。本文每一项都要守一条：不往引擎
线程上加 Python 的活。

## 验证

每件事有自己的 oracle，和别的层一样。

- `sched.rs`，CPU：
  - 显存不够时 `open` 被拒绝，理由是 `memory`，没有抢占发生。
  - 预测会迟到时被拒绝，理由是 `late`；活着的会话的截止日不动。
  - `closing` 之后每个 `open` 被拒绝；已有的会话照常跑完。
  - 计数：位置数、迟到数和回放同一份 journal 读出来的一致。
- `tests/test_server.py`，CPU：
  - 503 的形状；realtime 的 `error` 带 `code`，以 1013 关闭。
  - 引擎线程死了，`/health` 是 503，进程退出。
  - SIGTERM：`/ready` 立刻 503，会话跑完，超时后进程退出。
  - 不读的客户端被关掉，别的会话不受影响。
  - 没有钥匙的请求是 401；`/health` 不要钥匙。
- GPU，`scripts/modal_personaplex.py`：
  - 开到被拒绝为止：进了门的每一路零迟到。**这是整份文档的验收。**
  - 开着 `/metrics` 抓取，64 路的中位数和 p99 不变。

## 顺序

| | 做什么 | 能看到什么 |
|---|---|---|
| 1 | 门：`open` 的五个理由，两种拒绝的形状 | 第 65 路被拒绝，前 64 路一帧不迟 |
| 2 | `/health`、`/ready`，引擎死了进程退出 | 杀掉引擎线程，探针立刻知道 |
| 3 | SIGTERM：关门、通知、等、退出 | 滚动发布不掐断超时内说完的通话 |
| 4 | `/metrics` 和会话日志 | 看板上一条线：迟到数，恒为零 |
| 5 | 三个界 | 一个不读的客户端拖不住任何人 |
| 6 | realtime：能力、`not_supported`、`closing_ms` | 协议里没有一件静默的事 |
| 7 | `integrations/livekit/` | 在 LiveKit 房间里和它通话 |
| 8 | `--api-key`、TLS | |
| 9 | 部署文档、浸泡、发版的门 | 一小时，64 路，零迟到 |

门排第一：别的每一件都要用它。排空是它的一个理由，就绪是它的一次读数，
`sessions_free` 是它的余量。

每一步结束查一遍：`core/src/sched.rs` 里没有任何模型的名字，也没有 HTTP 的名字。

## 出处

2026-11-12 各仓库的 HEAD，读代码和仓库里的文档，没有运行。

| | 引擎自己做 | 留给外层 |
|---|---|---|
| vLLM（94febce） | `/metrics`（`vllm/v1/metrics/loggers.py`）；`/health` 在引擎死时 503，看门狗让进程退出；`--shutdown-timeout`；`--max-num-queued-reqs` 满了 503；`--api-key`、TLS；工具解析 | `docs/usage/security.md`：鉴权、限流在反向代理；「不提供租户隔离」。路由和扩缩容在 production-stack、AIBrix |
| SGLang（a8ff994） | `--enable-metrics`；`/ready` 和 `/health` 分开；子进程看门狗；SIGTERM 等在途请求清零；`--max-queued-requests` 满了 503；`--api-key`、TLS；工具解析 | 限流、JWT、多模型、缓存感知路由在它自己的 Rust 网关里，是另一个二进制 |
| vLLM-Omni（7979211） | realtime 会话、能力协商、`max_sessions`、慢消费者上限（2 MiB / 512 个事件）、`session.resume` | 没有自己的路由器；服务器里没有 WebRTC |
| SGLang-Omni（dace4cd） | realtime 会话、每级的运行和排队上限、空闲超时 300 s | 自己的路由器把会话钉在一个 worker 上，明确不重试；没有 WebRTC |
| LiveKit Agents（b7c9e2d） | | 后端的契约是能力表（`llm/realtime.py`）；重采样、Opus 在插件里；自带的 PersonaPlex 插件只声明出音频 |

没有核实的：四个服务的实际运行行为；PersonaPlex「无限稳定对话」的任何数据；
OpenAI 更新的 realtime 协议（只在 LiveKit 的类型文件里见过）。

## 实现

2026-11-12，分支 `production`，从 `usability` 开出。上面是设计稿，没有回头改；这里记做
成了什么、和稿子不一样在哪、还没验的是什么。对外的说法在 `docs/serving/production.md`。

| | 做了什么 | 在哪 |
|---|---|---|
| 1 门 | `open` 被拒绝是一个返回值（`NotOpened::Refused(Refusal)`），不是错误；`hold`、`shut`、`room`；四个理由各有测试 | `core/src/sched.rs` 的 `admit`、`owed`、`beat`、`round` |
| 2 探针 | `/health` 看引擎坏没坏，`/ready` 看门开没开；引擎线程或 worker 线程死了，引擎是 `broken`，进程以非零状态退出 | `engine.py`、`front.py` |
| 3 离开 | 第一次信号关门、通知、等；第二次立刻走。借 uvicorn 每 0.1 秒一次的 tick，不起线程 | `front.Leaving` |
| 4 数 | 计数在 `count.rs`，一次 `counts()` 读出；`/metrics`；每路会话一行日志；每个请求有名字（`X-Request-Id`） | `core/src/count.rs`、`front.exposition`、`server.Session.close` |
| 5 界 | 空闲 300 s、未读 2 s、最长时长（可选） | `server.py` 的 `watch`、`Session.hear` |
| 6 协议 | `session.created` 带模型自己说的能力；做不到的事回 `not_supported`；每个 `error` 带 `code` 和 `retryable` | `server.py`、`models/moshi.py` 的 `capabilities` |
| 7 插件 | LiveKit 的 realtime 模型，一个自己的程序 | `integrations/livekit/` |
| 8 钥匙 | `--api-key`（或 `CESIUM_API_KEY`）、`--ssl-keyfile`、`--ssl-certfile`；playground 和 bench 会带 | `front._Keyed` |
| 9 文档和发版 | `docs/serving/production.md`（含 Kubernetes 一段）；`CONTRIBUTING.md` 的发版前两条命令；`call-hour` 负载 | |

服务器从此是一个东西持有一路会话（`server.Session`）：开门、读事件、放手都在这一处。
它替掉了 `Server.generate`、通话处理函数手里的那个队列，和三处各写一遍的清理。

### 和稿子不一样的

- **`memory` 和 `late` 只对「世界还在喂」的会话判断。** 稿子写的是所有会话受
  `memory` 约束。做的时候清楚了：输入是完整的会话（一个 prompt）可以等内存，和今天
  一样边跑边拿、没有就等一轮；等不了的是麦克风还开着的会话，一帧来了就是来了。所以
  划线的不是「有没有时钟」（通话在第一帧之前也没有时钟），是「有没有一条客户端给的流
  还开着」，这是调度器本来就有的话（`fed`）。
- **内存不是预留，是门口的一次算术。** 每路开着的会话按 manifest 的界（KV 的窗口、常驻
  状态、一条页流的缓冲）减去它手里已有的，加起来，加上新来的，问 arena 放不放得下
  （`Arena::fits`）。没有新的状态要维护；不为这个答案驱逐或回收任何东西，所以它错的
  时候是往「拒绝」错。
- **`late` 是「机器没时间了」，不是「不会有人迟到」。** 一拍（世界的时钟两步之间）里每
  个 stepper 要带着所有会话的行跑一遍；成本模型预测加上这一路之后一轮放不进一拍，就
  拒绝。它预见不到一步卡住（GC、别的进程抢核），也不知道散开的相位会让一拍发几车。
  在量出来的容量和这条线之间，帧还是会迟。所以 `--sessions` 仍然要按 `cesium bench`
  量的数来设，`late` 是它下面的那张网。成本模型没有样本时什么也不预测。
- **迟到在两处数，两处的意思不同，是故意的。** `/metrics` 的迟到是引擎交出元素的那一刻
  对着时钟判的，和 journal 记输出是同一刻；日志里一路会话的 `late` 是读者拿到的那一刻
  判的。两者的差是服务器自己加的（事件循环和引擎线程共用一把解释器锁），这正是
  `ROADMAP.md` 说的 64 路和 128 路之差，现在看得见了。
- **没有用 vLLM 的名字另导一份 TTFT 和 ITL。** `cesium:first_position_seconds` 就是
  首字、首音；同一个数两个名字是多出来的。
- **没有名字的请求由服务器起一个，不是用会话 id。** 一个请求可以开几路会话（`n` 张图），
  而名字要在开会话之前就有。
- **修了两处顺路撞见的。** 一步的成本把一路通话算过的每个位置都算作它读的状态，而它
  只读窗口里的：通话越长，预测越偏。一个既有测试没等它起的服务器线程退出，解释器走的
  时候那个事件循环还在转，偶发段错误。

### 在 GPU 上验了什么

2026-11-12 到 13，NUS Hopper 的一张 H200（140 GiB，arena 125.3 GiB，12 核，客户端和服务器同机），
真的 PersonaPlex-7B，`scripts/accept.py`。每一项是单次运行，同一项前后几次之间的差别是噪声。

| | 结果 |
|---|---|
| 和 `usability` 比 | 同一节点先后起两个服务，64 路：引擎自己「拿到帧到出声」的中位数 30.9 ms 对 31.4 ms，没有回归 |
| 门：`sessions` | `--sessions 64`，80 路来电：64 路进、16 路被拒；进了门的 24 000 帧，服务器数到的迟到是 0。再跑 64 路、再边跑边每秒抓 5 次 `/metrics`，都是 0 |
| 门：`memory` | `--sessions 192`、不限时长，192 路来电：110 路进、82 路被拒，抢占 0 次，27 508 帧迟到 0 |
| 门：`late` | `--sessions 192 --max-session-seconds 60`，64 路在说话时再来 128 路：进 87 到 92 路，其余被拒 |
| 开着的通话听不到新来的 | 上面那一项里，说着话的 64 路：约 48 000 帧里迟到 64 帧，每路一帧，都不到 20 ms，一次。改之前是 576 到 1 152 帧，最多迟 0.64 秒 |
| 离开 | 16 路说着话时 SIGTERM：`/ready` 说 `closing`，16 路说完，27 到 28 秒后退出码 0 |
| 槽位在 arena 之外占的显存 | 64 槽 5 GiB，128 槽 8，192 槽 10，256 槽 14；默认的 arena 留 14.5，所以 256 槽的服务器把通话放进来再让它们 OOM |

**客户端听到的和服务器数到的不是一个数。** 服务器的迟到是引擎交出一帧的那一刻对着时钟判的；
客户端的尺子从麦克风给出这一帧算起，多出等节拍的时间（每 20 ms 发一条时最多 20 ms）和线路。
64 路时客户端的中位数在各次运行里是 42 到 71 ms，十二个波次里有一个波次 64 路中 29 路有帧过了
80 ms（最差 104 ms），而服务器那边一帧不迟。110 路时客户端 110 路里 99 路全程在 80 ms 内；
137 到 156 路（`late` 放进来的上限附近）中位数 67 到 91 ms，全在 160 ms 内。所以稿子里那句话照旧：
`--sessions` 按量出来的容量设，两扇靠算的门是它下面的网。

### 验收逼出来的，稿子里没有

验收第一次跑就不过，原因有三层，从外到里：

- **尺子自己不准**（`bench`、`scripts/accept.py`）。基准客户端在计时开始之后才逐个样本地造每一路的
  麦克风，64 路要几十秒，吃掉了接通前的 15 秒，于是每路一开线就开口；第二波在同一个事件循环里
  造麦克风，把第一波的握手卡到超时。麦克风现在在计时之前造好；验收的来电共用一个房间，每 20 ms
  发一条。
- **`late` 拒得太早**。它把每一行都按整个窗口的上下文算，限时一分钟的通话最多只有 750 帧。
  内存那扇门早就按「它最多会留多少」算了，现在两扇门读同一个量（`kept`）。
- **说着话的时候来了新电话，说着话的人会迟到**。这是最大的一处，也是稿子完全没想到的。
  读新电话的 prompt 和走帧在同一个 stepper 上，而一批跑起来不能打断。原来调度器要么把等着的
  prompt 打成一大批（三分之一秒），要么把它们塞进帧的那一批（PersonaPlex 的一批里只要有一行
  prompt，整批都走慢路径）。

第三处先是照「让成本模型更聪明」的路改的：一步多记一个「行」，prompt 批单独一个回归，调缩放，
服务器启动时自己打电话教它。每一次回放都过，每一次上 GPU 都不过，一共五次，每次都是一个
stepper 自己知道、回归从外面猜不出来的事实。最后换了做法（`sched: a batch of chunks is bounded
by what its program was seen to take`）：

- **stepper 说它把 prompt 块当成什么来跑**：最多几行，哪几种 token 尺寸的程序（`Manifest.chunks`）。
  PersonaPlex 说的就是它捕获的 prefill 图。调度器对这样的 stepper 一批只装一种东西。
- **调度器不预测，只记**：每个程序跑完记下花了多久，变长了马上信，变短了慢慢信。要给帧让路
  的 prompt 批，拿到「能在下一帧必须开工之前跑完的最大程序」，装满它。没跑过的程序按跑过的
  小一号的按 token 放大来算；一个都没跑过时放最小的。
- **等到什么时候为止**：等到那一帧自己的截止时间过了。帧永远不来（对方掉线）时 prompt 不会
  饿死。
- **建会话的开销不在批里**：音色的嵌入每个音色只搬上显卡一次（原来每路约 5 ms，在第一步里）。

回归还在，只用在它一直准的地方：一行一个 token 的帧批（`late` 的那一轮、批要不要等）。
同时到达的 64 路的 prompt 也因此从两批（0.32 秒和 0.19 秒）变成四批、每批 16 行约 57 ms。

### 还没验的、还没做的

- **一小时、64 路的浸泡**：作业已提交，结果补在这里。
- **剩下的那 64 帧**。同一个程序没人说话时量到 58 ms，64 路说着话时跑了 68 ms，超过 8 ms 的余量。
  量过一次之后就知道了，所以是每台服务器一次。要消掉它得让程序在有人说话的条件下先被量到，
  还没做。
- **新电话一接通就说话**。基准客户端等 15 秒才开口，真的客户端不等：它的第一帧到的时候 prompt
  还没读完，这时它的 prompt 有了截止时间，不再让路。一路没事；二十路同时这样会让别人迟一拍。
  没测过。
- **容量附近读不进 prompt**。136 路说着话时，两帧之间的空隙放不下最小的程序，新来的电话要等。
  `late` 只算稳态的一轮，没算读 prompt 的那一下：在量出来的容量（64）以内不是问题。
- **音色和人设的前缀缓存**。一通电话的 prompt 约 100 个位置里 90 个是音色，每通都一样；算一次
  共享，新电话的 prompt 就接近没有。要改核心里「读流、两个输出的节点不进前缀索引」这一条，
  是下一步。
- 256 槽那样「放进来再 OOM」的情况，门不知道：它只数 arena 里的页。现在只写进了
  `docs/serving/troubleshooting.md`。
- LiveKit 插件对着服务器的协议和一个真的 `AgentSession` 的启动都验了，没有在一个有人的
  房间里、后面是 GPU 上的 PersonaPlex 时验过（这台机器上起不了 `livekit-server`）。
- TLS 用自签证书验过握手（`tests/test_front.py`），没有拿 CA 签的证书起过。
