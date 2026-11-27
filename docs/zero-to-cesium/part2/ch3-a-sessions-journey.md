# 第 3 章 一个会话的旅程

上一章的四个数据结构是静止的。这一章让它们动起来：跟着一个请求，从客户端发出 HTTP 请求开始，到最后一段声音送回客户端为止，看它经过哪些组件，每一站做了什么决定。

我们跟的是一个会说话的回答：客户端请 Qwen3-Omni 回答一个问题，要文字，也要语音，以流式返回。这是 cesium 服务的会话里路径最长的一种，三个模型都要经过。一通全双工电话走的路有所不同，第 6 章再讲。

## 1 本章学习目标

完成本章学习后，你将能够：

1. 说出一个会说话的回答从请求到结束经过的七站，以及每一站在哪个线程上。
2. 说明一个 chat 请求怎样被翻译成流水线、提示词、采样参数和时钟。
3. 解释为什么会话要在回答开始之前打开，被拒绝的会话为什么什么都不会留下。
4. 描述一个 batch 从被调度、在 worker 上运行到完成的过程，说明「worker 跑完就自己调度下一轮」的含义。
5. 说明引擎的事件怎样变成客户端收到的 SSE。
6. 对比 vLLM-Omni 服务同一个回答时，请求要跨过几个进程和几个调度器。

## 2 全景

一个会说话的回答经过七站：

| 站 | 在哪里 | 做什么 |
|---|---|---|
| 1 HTTP | `api.py`，事件循环线程 | 解析请求，把对话变成 token，翻译成一个会话 |
| 2 门 | `server.py` → `engine.py` → `sched/door.rs` | 打开会话，或者拒绝它 |
| 3 调度 | `sched/tick.rs`，引擎线程或 worker 线程 | 每个 stepper 装一个 batch |
| 4 运行 | `engine.py` 的 `Worker`，每张卡一个线程 | 在 GPU 上跑 stepper 的 `step` |
| 5 完成 | `sched/complete.rs` | 把输出写回流，学习这一步花了多久，产生事件 |
| 6 交付 | `server.py` → `api.py` | 事件回到事件循环，变成 SSE 发给客户端 |
| 7 结束 | `server.py` 的 `Session.close` | 会话结束，归还一切，留下一行日志 |

第 3 到第 5 站会循环很多次：thinker 每生成一个 token、talker 每生成一帧编码、code2wav 每解一段声音，都是一圈。

<div align="center">
    <img src="./images/3-1-a-sessions-journey.svg" alt="一个会说话的回答经过的七站" width="800">
<p><em>图 1. 一个会说话的回答经过的七站</em></p>
</div>

cesium 是**一个进程**。（只有一个例外：MiniMax-H3 跨几张卡做序列并行时，每张卡一个 worker 进程，见 `python/cesium/worker.py`；调度器仍然在主进程里，仍然只有一个。）进程里有三类线程：

- **事件循环线程**：Starlette 和 asyncio，处理所有 HTTP 和 WebSocket 连接。它不碰 GPU，也不做调度决定。
- **引擎线程**：`Engine.run` 的循环。没有 batch 在跑的时候，由它调用调度器。
- **worker 线程**：每张卡一个，每个线程在每张卡上有自己的 CUDA stream。声码器这样声明了 `own_worker` 的 stepper 另有一个自己的 worker。worker 跑完一个 batch，会自己调用一次调度器。

调度器本身是 Rust 里的一个对象，所有线程调用它时都持有同一把锁。所以只有一个调度器，它在任何时刻看到的都是所有会话的完整状态。

## 3 第一站：把请求翻译成会话

客户端发来的是一个 OpenAI 格式的 chat 请求：

```json
{
  "messages": [{"role": "user", "content": "讲一个关于时钟的故事"}],
  "modalities": ["text", "audio"],
  "audio": {"voice": "Ethan", "format": "wav"},
  "stream": true
}
```

`api.py` 的 `chat` 先做 HTTP 层的事：检查这个模型会不会说话、音色在不在、格式对不对；用模型的对话模板把消息拼成一段文字，再用分词器变成 token。任何一项不对，直接返回 400，引擎什么都没看到。

然后它把请求翻译成一个会话要的六样东西，也就是上一章说的「会话按名字说话」：

| 东西 | Qwen3-Omni 的回答里是什么 |
|---|---|
| 流水线 | `qwen3_omni()`：thinker → talker → code2wav |
| 提示词（按节点） | thinker：对话的 token；talker：一串 `-1`，每个 `-1` 等 `thinker.hidden` 里的一页 |
| 采样参数（按节点） | thinker：温度、最多多少个 token；talker：它自己的采样参数 |
| 时钟（按流） | `code2wav.audio`：播放器的时钟 |
| 条件（按节点） | talker：音色；thinker：用户那几轮对话在 prompt 里的位置，也就是 talker 要听的部分 |
| 输入（按流） | 有音频或图片输入时才有 |

talker 的提示词全是占位符，这一点值得注意。talker 要「听」用户说了什么，听的是 thinker 读用户那几轮对话时的隐状态。这些隐状态 thinker 还没算，所以 talker 的提示词里只写 `-1`，等 thinker 算完 prompt，把隐状态一页一页写进 `thinker.hidden`，talker 才能开始。两个模型之间的依赖，完全由流来表达。

时钟只有一个，挂在 `code2wav.audio` 上：

```python
#: When a spoken answer's playback is taken to start, after its session; every sample is due
#: then plus its place in the speech, and the deadline is inherited up the graph.
PLAYBACK_S = 0.3


def playback(self) -> Clock:
    return Clock(start=time.monotonic() + PLAYBACK_S, rate=self.sample_rate, lead=0.05)
```

意思是：这段语音的第一个采样点在 0.3 秒后开始播放，之后每秒播 24,000 个采样点，每个采样点要提前 50 毫秒准备好。从这一刻起，这个会话的每一个音频位置都有了截止时间，而且这个截止时间会沿着流水线传给 code2wav、talker 和 thinker（第 4 章）。

0.3 秒是 cesium 替客户端做的一个假设：播放器拿到第一段声音以后马上开始播。`PLAYBACK_S` 越小，首音要求得越急；它也决定了调度器的优先次序：快要断音的会话和刚开始、还没出声的会话排在最前面。

## 4 第二站：门

翻译好的六样东西交给 `Session`：

```python
opened = Session(server, *submission)
```

`Session` 是服务器这一侧对一个会话的持有：它在构造时就调用 `engine.open` 打开会话，此后读它的事件，最后放开它。会话在回答开始**之前**打开，是有意的：如果门拒绝了它，这时客户端还什么都没收到，拒绝本身就可以作为回答，一个 503。

`engine.open` 把流水线转成字典，连同提示词、采样参数、时钟一起交给 Rust 的 `Scheduler::open`。`open` 做两件事：

1. **建**（`build`）：检查流水线，按每个节点的 stepper 把它变成对应的节点状态（上一章的 `NodeState`），挂上时钟，放进客户端给的输入。哪里不对，就是一个 `ValueError`，说明会话本身有问题，返回 400。
2. **准入**（`admit`）：这个会话能不能和已经打开的会话一起跑。

一个会说话的回答，它的输入在打开时就已经完整（对话就是全部的输入），门只问两件事：服务器是不是在关门（`closing`），打开的会话数是不是到了上限（`sessions`）。它不需要现在就拿到显存：显存在它的步被装进 batch 时才分配，不够了就等，或者抢占别人。

一个**世界还在喂**的会话（比如全双工电话，麦克风一直在送帧）就不一样了。麦克风的帧什么时候来，不由服务器决定；帧来了却没有显存，或者算不过来，这通电话就会断。所以对这种会话，门还要问：它将来要的页现在够不够（`memory`），加上它以后一轮还来不来得及（`late`）。这是第 6 章的内容。

被拒绝的会话什么都不会留下：不在引擎里，不在调度器里，也不在供重放的 journal 里。拒绝到了 HTTP 层，变成一个 503，正文是 OpenAI 格式的错误对象：

```json
{"error": {"message": "the server holds as many sessions as it was told to, and all are taken (cesium serve --sessions)",
           "type": "server_error", "code": "sessions"}}
```

`code` 说明为什么被拒，客户端或负载均衡可以据此换一台服务器重试。

## 5 第三站：一轮调度

会话打开以后，引擎线程被唤醒，调用 `Scheduler::schedule(now)`。这就是一**轮**（tick）。一轮做的事：

1. 清理：输入已经关闭、却等不到提示词的节点，让它的会话失败；输入已经读完、话也说完了的节点，让它结束。
2. 喂：读流的自回归节点，如果上一段话已经说完，就从输入流里取下一个元素。
3. 装 batch：对**每个 stepper**，找出所有能跑的节点，按它们下一个产出的截止时间排序，依次装进一个 batch，同时分配显存。装不下、显存不够、再装就会让 batch 迟到，就停。

每个 stepper 同一时刻最多只有一个 batch 在跑（`busy`）。一轮结束，调度器返回一组 batch，每个 stepper 至多一个。

第一轮里，这个回答只有 thinker 能跑：talker 在等 `thinker.hidden`，code2wav 在等 `talker.codes`。所以第一轮的 batch 里，thinker 处理这个会话的 prompt。prompt 太长时，调度器会把它切成几段，每段不超过 `max_num_batched_tokens`，和别的会话的 decode 放在一起（chunked prefill）。

排序和装 batch 是 cesium 的核心，第 4 章会逐行读。这里只需要知道：一轮决定的是**每个 stepper 下一步算谁**，决定的依据是截止时间。

## 6 第四站：worker 上的一步

调度器返回的 batch 交给对应的 worker：

| stepper | 双卡部署时的 worker |
|---|---|
| thinker | `cuda:0` 的 worker |
| talker | `cuda:1` 的 worker |
| code2wav | 它自己的 worker（`own_worker`），也在 `cuda:1` 上 |

worker 是一个线程，带一个 batch 队列。它取出 batch，在自己的 CUDA stream 上调用 stepper 的 `step`，然后等这个 stream 同步，记下这一步花了多少秒。

同一张卡上的 stepper 共用一个 worker，它们的 batch 按顺序跑。这是为了安全：一个会话被中止时，它的页会被释放；如果同一张卡上另一个 worker 正好拿到这些页，而第一个 batch 还在用它们，就会出错。所以只有**不持有任何 arena 页**的 stepper 才可以有自己的 worker，code2wav 就是这样：它的输入是编码 token，输出是字节，不读写页。它在自己的 stream 上跑，一个 25 帧的窗口不会挡住同一张卡上 talker 的 decode。

在 CPU 上没有 worker，引擎线程自己跑每一个 batch。

## 7 第五站：完成

`step` 返回以后，worker 把输出和耗时交给 `Scheduler::complete`。这是调度器知道「刚才发生了什么」的唯一途径：

- **学习**：这个 batch 有多少行、多少 token、多少上下文，花了多少秒，代价模型据此更新（第 4 章）。
- **写回**：每一步的输出写进对应的流。thinker 的一步写一个 token 进 `thinker.text`，写一页隐状态进 `thinker.hidden`；talker 的一步写一帧编码进 `talker.codes`；code2wav 的一步写一段 PCM 字节进 `code2wav.audio`。
- **推进与归还**：读流的节点推进它在输入流上的游标；所有读者都不再需要的元素被丢弃，它们的页还给 arena。
- **产生事件**：客户端读的流（`thinker.text` 和 `code2wav.audio`）上新写的元素，变成 `Output` 事件。所有节点都结束了，再加一个 `Finished`。

然后，worker 不回去睡觉，而是**马上自己调用一次调度器**，把这一步释放出来的工作排出去：thinker 刚写了一页隐状态，talker 就可能有了可跑的一步；talker 刚写了一帧编码，code2wav 就可能有了可解的窗口。没有一个中心循环每隔几毫秒醒来看看，下一轮由刚落地的 batch 立刻触发。

## 8 第六站：事件回到客户端

事件在 worker 线程上产生，客户端连接在事件循环线程上。中间只有一次跨线程：

```text
Scheduler 的事件
  → Engine 的 on_events（worker 线程，持锁）
  → loop.call_soon_threadsafe（一轮一次，不是一个 token 一次）
  → Session.hear：放进这个会话的 asyncio 队列（事件循环线程）
  → api._run 里的 async for：取出事件
  → SSE 的一个 chunk
```

一轮里所有会话的所有事件，打包成一次 `call_soon_threadsafe`：一百个会话各出一个 token，事件循环只被唤醒一次。

`_run` 区分两种事件：`thinker.text` 上的 token 经过增量解码变成文字，作为语音的转写（`transcript`）发出；`code2wav.audio` 上的字节是 PCM，格式是 `wav` 时每段前面加一个 wav 头，base64 编码后发出。每个 chunk 带一个 `modality` 字段，标明它装的是文字还是声音，和 vLLM-Omni 的服务端一致，它们的 benchmark 客户端可以直接测 cesium。

`Session` 在交出每个输出事件时还做一件事：拿这个位置的时钟时间和现在比，晚了就记一笔。会话结束时，这个数字写进日志。

## 9 第七站：结束

thinker 采到结束 token，它的节点结束，`thinker.text` 关闭；talker 读完 thinker 的隐状态、说完最后一帧，结束，`talker.codes` 关闭；code2wav 读到关闭的流，把剩下的帧解完，结束。三个节点都结束，调度器发出 `Finished`，把会话从自己的表里删掉，所有页归还 arena。

`Session` 读到 `Finished`，放开会话，在日志里留下一行（数值是示意）：

```json
{"session": 3, "request": "...", "pipeline": "qwen3-omni", "seconds": 2.481,
 "positions": 61, "late": 0, "slipped": 0, "ended": "finished"}
```

客户端中途断开，走的是另一条路：`_run` 发现连接断了，`Session.close("aborted")` 调用 `engine.abort`，调度器把会话的页全部释放；如果它还有一步在某个 worker 上跑，那一步的输出回来时没有归宿，直接丢掉，它要写的页也一并归还。各个 stepper 在下一个 batch 之前收到 `end(session)`，丢掉为这个会话留的东西。

`Session` 还有一个兜底：服务器只用弱引用持有会话，没有人再读一个会话时，它被回收，回收时也会放开它。一个没人听的会话不会一直占着 GPU。

## 10 沿途的时间

把这个回答画在时间轴上，大致是这样：

1. 第 0 毫秒：请求到达，会话打开，播放时钟定为 300 毫秒以后开始。
2. thinker 处理 prompt。prompt 越长，这一步越久。
3. thinker 写出第一个 token 和第一页隐状态。第一个文字 chunk 发出。
4. talker 读到它需要的隐状态，处理自己的 prompt，开始一帧一帧生成编码。
5. code2wav 拿到第一帧编码，用 `first=1` 的短窗口解出第一段声音。第一个音频 chunk 发出：这是**首音**。
6. 此后三个模型交替前进，文字领先，声音跟在后面，每段声音都要在播放器播到它之前送达。

在 CPU 上用一个随机初始化的小模型跑一遍（本章代码篇的「跑一跑」），整个回答在几十毫秒内走完，可以清楚地看到文字先出、声音随后、声音的段落由短变长。在两张 H100 上服务真实的 Qwen3-Omni，16 个回答同时进来时，cesium 的首音是 0.14 秒，在 0.3 秒的播放时钟之内。

## 11 对照：vLLM-Omni 和 SGLang-Omni 里的同一个回答

在 vLLM-Omni 里，同一个回答要经过更多的边界：

1. API 服务器把请求交给 `AsyncOmniEngine`，由 Orchestrator 负责它在各个阶段之间的路由。
2. Orchestrator 把请求提交给 thinker 阶段。thinker 是一个独立的 EngineCore **进程**，通过 ZMQ 收发，进程里跑一个 vLLM 调度器的子类。
3. 开启 `async_chunk` 时，Orchestrator 在请求到达时就给 talker 和 code2wav 阶段各提交一个占位请求，状态是 `WAITING_FOR_CHUNK`，不进入它们的调度器。
4. thinker 每 decode 一步，就把隐状态经连接器送给 talker 阶段；单机默认的连接器经过共享内存，数据从显存到内存再到显存。
5. talker 阶段的调度器看到 chunk 到了，才把请求放进自己的队列；talker 攒够一块编码，再经连接器送给 code2wav 阶段。
6. 三个阶段的输出经 Orchestrator 排好序，回到 API 服务器。

SGLang-Omni 的形状相近：一个 Coordinator 负责路由，Qwen3-Omni 的语音流水线默认是 7 个阶段，每个阶段一个进程、一个调度器；同一台机器上的阶段之间用 CUDA IPC 直接传张量，不经过内存。

两者都做到了阶段之间的流式衔接，一个回答不必等上一个模型说完。不同在于决策的位置：一个回答在 vLLM-Omni 里经过三个调度器，每个调度器只看自己阶段的队列，它们之间通过「chunk 到了没有」耦合；在 cesium 里，三个模型的每一步都由同一个调度器决定，它在决定 thinker 下一步算谁的时候，看得见 code2wav 那边哪个会话的声音快要断了。

| | vLLM-Omni | SGLang-Omni | cesium |
|---|---|---|---|
| 进程 | API、Orchestrator、每个阶段一个 EngineCore | Coordinator、每个阶段一个进程（可合并） | 一个进程 |
| 调度器 | 每个阶段一个 | 每个阶段一个 | 一个 |
| 模型之间的数据 | 连接器（单机默认共享内存） | 按位置选路，同机 CUDA IPC | 流里的页号，同一个 arena |
| 下游何时开始 | chunk 到达，占位请求进入调度 | 部分启动（`enable_partial_start`） | 输入流上有了它要的位置 |
| 截止时间 | 无 | 输出节流到墙上时间（`max_output_lead_ms`），调度不按截止时间 | 时钟给出，沿流水线继承 |

## 12 总结与测试题

### 12.1 课程总结

一个会说话的回答经过七站：HTTP 层把对话变成 token，翻译成流水线、提示词、采样参数、时钟和条件；`Session` 在回答开始前打开会话，门要么放行，要么以 503 拒绝且不留痕迹；调度器每一轮为每个 stepper 按截止时间装一个 batch；worker 在自己的 CUDA stream 上跑 `step`；`complete` 学习耗时、写回流、归还页、产生事件，然后由 worker 立刻触发下一轮；事件每轮一次跨回事件循环，变成 SSE；所有节点结束后会话结束，留下一行日志。talker 的提示词是等待 thinker 隐状态的占位符，播放器的时钟在请求到达时就定下，从此每个音频位置都有截止时间。和阶段式引擎相比，cesium 的一个回答只在一个进程里、由一个调度器决定每一步。

### 12.2 测试题

1. 为什么 `Session` 要在回答开始之前打开会话？如果先返回 200、再发现会话被拒绝，会怎样？
2. 一个会说话的回答和一通全双工电话，门对它们的检查有什么不同？为什么？
3. talker 的提示词为什么全是 `-1`？它什么时候才能开始第一步？
4. code2wav 为什么可以有自己的 worker，而 talker 不行？
5. 「worker 跑完一个 batch 就自己调用调度器」和「一个中心循环每隔 1 毫秒调度一次」相比，好在哪里？
6. 一百个会话在同一轮里各出一个 token，事件循环被唤醒几次？为什么要这样设计？
7. 在 vLLM-Omni 里，一个会说话的回答经过几个调度器？code2wav 阶段的调度器知道这个回答的播放时钟吗？

## 参考资料

- [cesium `python/cesium/api.py`、`server.py`、`engine.py`](https://github.com/justkyriecai/cesium/tree/main/python/cesium)
- [cesium `docs/serving/production.md`：服务器对外承诺什么](https://github.com/justkyriecai/cesium/blob/main/docs/serving/production.md)
- [vLLM-Omni `docs/design/feature/async_chunk.md`：阶段之间的流式衔接](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/async_chunk.md)
- [SGLang-Omni `docs/developer_reference/pipeline.md`：Coordinator 与阶段](https://github.com/sgl-project/sglang-omni/blob/main/docs/developer_reference/pipeline.md)
- [OpenAI Chat Completions API：音频输出](https://platform.openai.com/docs/guides/audio)
