# cesium-magic：Mac 上的 Live Intelligence

2026-11-25 · 分支 `demo` · 只有设计，还没有代码

标记：**[核]** 对着原文或代码核过。**[估]** 自己推的，没实测。**[未核]** 没查过。

## 一句话

按一下键，跟你的 Mac 说话。它看得见你的屏幕和你指的地方，用声音回答，你可以随时打断。

## 为什么做

cesium 发布时有两类人要打动，各要一样东西：

| 谁 | 要什么 | 靠什么 |
|---|---|---|
| 专业用户，在生产上背书 | 一张卡上多少路会话准时 | benchmark（`plan/FIRST-DEMO.md`、`plan/BENCH.md`） |
| 普通开发者、产品爱好者，给 star | 亲手感到 Live Intelligence 是什么 | cesium-magic |

cesium-magic 不证明并发，只证明 Live Intelligence 这件事。

对产品的要求来自一篇文章里的三个词：Less Prompt（输入更少、更不像提示词）、More Results（结果的信息量够大）、More Connect（结果和我有关）。落到这里就是：用户不写提示词，屏幕上的东西和他指的地方就是上下文。

## 发布版做什么

只做一个通用能力，不切场景。面试、讲图表、读论文、看视频时提问，都是用户拿它去做的事，放进演示视频当镜头，不做成功能。

这个能力分三级，发布版做第一级：

| 级别 | 它能做什么 | 什么时候 |
|---|---|---|
| 说 | 看着屏幕，和你实时语音对话 | 发布版 |
| 指 | 一边说，一边在屏幕上指给你看 | 之后。要模型能输出位置 [未核] |
| 做 | 一边听你说，一边替你操作 Mac，做错了一句话打断 | 最后。实时操作界面的模型还不可靠 [估] |

### 和 Voxt 的区别

Voxt 在 sglang-omni 仓库的 `Voxt/` 里，是一个独立的 Mac app [核]：听写、翻译、改写（选中文字后说「explain this」，答案在卡片里）、笔记、会议。它的动作是「按一下、说、再按一下」，结果是一段文字。

cesium-magic 的结果是一场对话：它出声，能被打断，看得见屏幕。领域有重叠，东西不是同一种。听写不是主打，不在那里拼。

## 交互

- 按一下键开始，再按一下或 Esc 结束。中间麦克风一直开着。
- 不用「按住说话」：那是对讲机，全双工的好处（随口应一声、直接开口打断）就没了。
- 代价是隐私感弱，所以岛上的状态必须一眼看得见。

### 岛

岛只放有实时状态的东西，思路照苹果的灵动岛。

| 时刻 | 岛上是什么 |
|---|---|
| 空闲 | 什么都没有，刘海就是刘海 |
| 接通中 | 从刘海展开一小条，很轻的呼吸动画 |
| 通话中 | 两段波形，左边是你，右边是它 |
| 它在看屏幕 | 多一个小标记：画面正在被送出去 |
| 被拒绝或断线 | 一行字说明原因，几秒后收回 |
| 结束 | 收回刘海 |

鼠标移上去再展开一层：连的是哪台服务器、它的运行状态（`/ready`、`/metrics`）、通话时长、有没有迟到的帧。用量放设置页。

「被拒绝」是 cesium 特有的：服务器的承诺是准时，否则拒绝（`plan/PRODUCTION.md`）。岛上老实说出来。

### 观感

乔布斯的标准。颜色极少；Apple Intelligence 那种光只在通话的那一刻出现，只围着指针或选区。光效不由插件驱动：外壳根据流的状态自己画（麦克风开着是一种，扬声器在出声是另一种），所以每个功能的观感天然一致。

## 架构

设计理念：**功能之间解耦；有一层公共的模型能力；每个功能只是对能力的组装；全部可热插拔。** 热插拔是为了以后的 build 模式：在实时对话里创建新的交互模式。

### 放在哪

仓库里的 `magic/`，一个独立的程序，和 `playground/`、`integrations/livekit/` 一样：不 import cesium，只通过 API 连服务器。

### 两个进程

| | 是什么 | 管什么 |
|---|---|---|
| 外壳 | 原生 Swift | 必须跟设备时钟走的事：采集、回声消除、带缓冲的播放、画面编码；以及按键、指针、岛、光效 |
| 内核 | Cordis，跑在不带界面的 Node 里 | 服务和插件，热重载 |

- 不用 Electron：新的玻璃材质、跟着指针的光、刘海的几何、常驻时的内存都做不好 [估]，而读选区、检测按键、屏幕采集无论如何要写原生。
- 不建在 DeepSeek Harness 上：它的核心抽象是回合（一次请求、几次工具调用、写进会话日志）[核]，全双工通话没有回合。但两边都是 Cordis，以后做 build 模式时可以把 dsh 当一个插件接进来，提供写代码的 agent。
- 两头之间的字节可以经过内核，插件读得到也写得到。24 kHz 单声道每秒 48 KB，在 Node 里过一道估计多几毫秒 [估]。

### Cordis 给了什么

读的是 dsh 的 `docs/cordis-primer.md` 和 `docs/architecture.md` [核]；Cordis 的源码和论文没读 [未核]。

| 要的 | Cordis 里是什么 |
|---|---|
| 公共模型层 | 服务：按名字挂在上下文里，用的人不 import 具体实现 |
| 功能是组装 | 插件：`inject` 声明要哪几个服务，`apply(ctx)` 里接起来 |
| 热插拔 | 注册都是可撤销的副作用，卸载时自动回滚 |

`inject` 的服务不存在时插件不启动，所以「服务器能 serve 什么，对应的功能才亮」不用另写代码。

### 流

所有服务之间只传一种东西，谁都能接谁。功能因此写得短，agent 也能可靠地生成。定义和引擎里的 Stream 是同一个：装的是什么、时钟、五个动作。

```ts
type Chunk = { at: number; data: Uint8Array | string }

interface Stream {
  kind: 'audio' | 'image' | 'text'
  rate?: number
  read(): AsyncIterable<Chunk>
  append(chunk: Chunk): void
  close(): void
  truncate(at: number): void
}
```

- **每个元素都带时间，全 app 一个时钟。** 音频有固定速率，画面和选区没有；让每个元素都带时间，固定速率只是时间恰好均匀的一种流，不用分两种。时间由外壳在采集的那一刻盖上。音频是每一小块带一个起始时间，不是每个采样。「说『这个』的时候指着哪」就是比较两个数。
- **每种东西只有一种格式，一共三种。** 音频是 24 kHz 单声道 PCM（`/v1/realtime` 现在收的），画面是 JPEG，文字是 UTF-8。不做格式协商；要转换就在边缘做，放在提供者或 `rtc` 里，功能看不到。
- **一次性的值也是流**：只有一个元素、已经关闭的流。选区和麦克风是同一个类型，而且选区在通话中本来就会变。
- **truncate 按时间砍**：被打断时，把那一刻之后还没播的部分去掉。
- **流不吞掉一切。** 模型读或写的东西才是流；按键这种驱动插件的东西是 Cordis 的事件。

现在只定到这么多，标成不稳定。等第一个功能和两个提供者（`cesium`、`cascade`）都用它写出来，再冻结；冻结之后不破坏已有的插件。

### 三种角色（照 dsh 的 seam）

| 角色 | 是什么 | 例子 |
|---|---|---|
| 能力定义 | 一个接口，自己也是插件 | `realtime`：一场通话，流进流出 |
| 提供者 | 实现接口的插件，可以有多个 | `cesium`、`openai-realtime`、`cascade` |
| 使用者 | 功能插件 | 「实时对话」 |

三种都能热插拔，build 模式能创建的也是这三种。

`cascade` 是这套设计的试金石：它用 `transcribe`、`chat`、`speak` 拼出一场通话，是 `realtime` 的另一个提供者。全双工模型和 VAD + ASR + TTS 是同一个接口的两个实现，功能分不出来。

### 身体（外壳提供的服务）

唯一不能热插拔的一层：新的感官要 Swift 代码，只能随外壳发版。所以要一开始给足，而且这份清单是长期的 API，不能随便改。

| 服务 | 是什么 | 发布版 |
|---|---|---|
| `hotkey` | 按键的按下和松开 | 要 |
| `mic` | 麦克风的音频流，已做回声消除 | 要 |
| `speaker` | 接收音频流并播放，能立刻清空（被打断时） | 要 |
| `screen` | 屏幕画面的流 | 要 |
| `selection` | 选中的文字，一条文字流 | 要 |
| `island` | 显示一项正在进行的活动 | 要 |
| `rtc` | 一条 WebRTC 连接：提供者用 TS 写信令，流交给外壳去传 | 要（连云端时） |
| `caret` | 往光标处写字 | 以后 |
| `system-audio` | 系统正在播放的声音 | 以后 |
| `camera` | 摄像头画面的流 | 以后 |
| `overlay` | 在屏幕上画：高亮、第二个指针 | 以后（「指」那一级） |

指针没有自己的服务：截屏时把光标一起截进去，模型像人一样在画面里看见你指着哪。

`rtc` 必须有：跨公网的音频不能走 WebSocket，`plan/WEBRTC.md` 实测过，丢一个包后面全堵。WebSocket 只用在服务器就在本机或同一个局域网的时候。

### 模型层（能力）

不出现模型名。和 `python/cesium/catalog.py` 是同一张表：`cesium` 提供者拿着 URL 去问对方 serve 什么，有哪个端点就注册哪个能力。

| 能力 | 是什么 | cesium 的端点 |
|---|---|---|
| `realtime` | 一场通话：几条流进，几条流出 | `/v1/realtime`（WebSocket）、`/v1/realtime/calls`（WebRTC） |
| `transcribe` | 音频流变文字流 | 还没有 |
| `speak` | 文字变音频流 | `/v1/audio/speech` |
| `chat` | 文字和图片进，文字流出 | `/v1/chat/completions` |

发布版只需要 `realtime`。用量不做成服务，做成事件：通话开始和结束时带上计数，设置页自己监听。

### 第一个功能

只是形状，名字没定：

```ts
export const inject = ['hotkey', 'mic', 'screen', 'selection', 'speaker', 'realtime']

export function apply(ctx) {
  ctx.hotkey.tap('right-option', () =>
    ctx.realtime.call({ hear: [ctx.mic, ctx.screen], about: ctx.selection, say: ctx.speaker }))
}
```

检验：这个功能必须是一个没有特权的普通插件。它要走后门才能写出来，说明服务切错了。

### 设置页

三样：功能（哪些插件开着）、服务器（提供者的 URL 和 key）、用量。

## 端侧

接口先写上，本地的服务器由用户自己跑：`cesium` 提供者的 URL 填 `http://127.0.0.1:<port>`，app 不负责启动和管理引擎。

现状 [核]：cesium 在 Apple silicon 上走 torch 的参考 kernel，安装文档写的是「够试一个小文本模型和做开发」。在 M2 16 GB 上粗测过一次 Orpheus-3B，约 1 tok/s（只生成了 6 个 token，含预热，机器在换页）；实时出声要 80 tok/s 左右 [估]。要在 Mac 本地实时，引擎需要一条 Apple silicon 的快路径加量化权重，这是另一条线。Voxt 的本地语音走的也是另写的一套原生 MLX runtime（`sglang_omni_mlx/native`）[核]。

在测出来能实时之前，「在你的 Mac 上本地运行」不写进宣传。

## 引擎这边要补的

没 serve 的可以加，下面是这个 app 会逼出来的：

- **`realtime` 收画面和开场文字。** 现在 `/v1/realtime` 只有音频，通话的 `session.update` 只在开场时带 `voice` 和 `instructions` [核]。屏幕流和选区要能进通话。这就是 ROADMAP 第一项「Live audio and video in」，这个 app 是它缺的客户端。
- **一个能看、能听、够聪明的模型。** PersonaPlex 看不见屏幕、只会英文。候选：Qwen2.5-Omni（现在就吃语音和图片、出语音，走 `/v1/chat/completions`）、MiniCPM-o 4.5（`plan/DUPLEX.md`）、WeMM-Video 接 TTS（只出文本，是否流式 [未核]）。
- **流式 ASR**，给 `transcribe` 和 `cascade`。

## 还开着的

- **流的类型什么时候冻结。** 形状定了（见「流」），还没有被真实的插件用过。
- **回声消除和 WebRTC 在 Swift 里怎么做。** 外壳里最大的一块；Electron 这两样是现成的，原生要自己解决。
- **模型够不够聪明、够不够快。** 决定成败：300 毫秒内说对是魔法，两秒后说错是玩具。可以在写 app 之前用 playground 加一张云端的卡验证，还没做。
- **首次启动。** 麦克风、辅助功能、屏幕录制三个权限；签名和公证要 Apple 开发者账号。
- **Cordis 的 API 不稳定**（它自己的 README 写的），要锁版本或 vendor。app 里要带一个 Node 运行时。
- **热加载的插件有全部权限。** 语音生成的插件能读屏幕、麦克风、API key，加载前要有一步人工确认。
- **按哪个键。**

## 来源

- Voxt：https://github.com/sgl-project/sglang-omni/tree/main/Voxt
- Cordis：https://github.com/cordiverse/cordis
- DeepSeek Harness：https://github.com/deepseek-ai/deepseek-harness ，`docs/cordis-primer.md`、`docs/architecture.md`
- WeMM-Video：https://github.com/Tencent/WeMM-Video
