# OSDI '27 评测的读数

计划在 `plan/OSDI27-EVAL.md`。这里每一级一节：做法、读数、门过没过、数落在 `numbers.tex` 的哪个宏。
每次运行一行在 `a/MANIFEST.jsonl`（线 B 的在各自结果文件里）；每个包的原始记录、journal 和每秒指标在
`/scratch/Projects/CFP-05/CFP05-SF-183/kyriecai/osdi27-raw/`，sha256 记在 MANIFEST。

一次运行的目录（`a/<级>/<系统>/n<路数>-r<第几次>/`）：`summary.json` 是读数，`sessions.json` 是每路一行；
两者都由 `scripts/osdi27_level.py` 从驱动的 `load-result.json` 算出来，改了读法就重算，不重跑。

## 和计划不一样的地方

1. **线 A 在 H200 上跑，不在 H100 上。** Hopper 的 4 个 H100 节点排满了，H200 有 40 个。H100 变成计划里
   「换一张卡」那一级（`card`），cesium 在那里的路数按显存降。
2. **P7（逐档量单步耗时）不单独跑。** 单步耗时的 a、b 从 L1 的 journal 里拟合：journal 记了每一步的路数和
   耗时，覆盖的档比 P7 扫得全。整窗的单步耗时从 L2 长通话里读。
3. **P6：计划里写的 vLLM-Omni 旋钮有两个不存在。** `generation_min_batch_size` 和
   `ar_prefill_admission_*` 在 e9f3873 的 vllm_omni 里一处都没有。真生效的收集旋钮是 connector 的
   `codec_chunk_frames`（默认 25，调好的配置用 5）和第 0 级的 `max_num_batched_tokens`。L2 扫的是
   `codec_chunk_frames` 1/2/5/10 和 `max_num_batched_tokens` 2048（配置在 `a/l2gather/` 各自的 env 里）。
   论文里「两个系统都提供收集窗口」那句要改成：vLLM-Omni 收的是码字块，不是请求。
   线 B 的 SGLang-Omni：`--speech.gather_window_ms` 生效；`max_batch_wait_ms` 让服务起不来，不扫。
4. **L0 第一次没过门，修了 cesium 再跑。** 作业 745779：64 路里 7 路掉帧或少答三帧，128 路 107 路实时。
   原因两处：服务的节拍定在第一路音频到后四分之一帧，64 路同时接起时事件循环读完它们超过四分之一帧，
   最后读到的几路落在 `Mic.JITTER` 以内，被压一帧；多个驱动进程各自开始，起点相差到 20 ms。
   修法：节拍改到半帧（cesium 95f4246），驱动进程对齐到同一时刻开始（f0a91d7）。
   没过门的那次原样留在 `a/l0-beat-quarter/`，不删。
5. **L0 第二次也没过门，是驱动的突发尾巴。** 作业 745789（修了节拍以后）：64、128 路全部实时、没有掉帧，
   但驱动滞后 p99 在 128 路是 5.8 ms（64 路 4.8）。所有路对齐到同一时刻以后，每个驱动进程每 80 ms 要把它
   带的 24 路的帧一个接一个发出去，最后一帧晚 5 ms 左右；滞后 p50 只有 2.6 ms。修法：每个驱动进程带
   12 路（cesium 22a0c44），两个系统一样。这次留在 `a/l0-per-driver-24/`。
6. **线 B：修了一个门多算显存的 bug。** run 17 之后 20557d8 让上下文窗口移过去时保留 prompt，但门把 prompt
   算在窗口之外，每路要 3200 个位置再加 prompt 的 KV，贵了约六分之一：144、160 路都只放进 123，其余以
   memory 拒绝（留在 `b/l1-prompt-beside/`；同一份代码 120 路三次全部准时、没有拒绝，`b/l1/cesium/n120*`）。
   修法（cesium 4788a8c）：留下的 prompt 算在窗口里，一路最多占它的上下文，和 run 17、和 SGLang-Omni 一个
   slot 3200 个位置一样；比窗口短的通话（这里全是）输出不变。
7. **线 B：服务按每一级的路数开。** 耳朵（Whisper 编码器 30 秒的 KV，每个 slot 147 MB）和一轮语音的 flow
   （106 MB）按 `sessions` 个 slot 在启动时留出。一个服务跑所有级时按最高一级留，低的级用不上的 slot 白占显存。
   改成每级一个服务（`EACH=1`），slot 数等于这一级的路数，这是运维会怎么配。
8. **线 A：L0 第三次（745811）在 128 路时服务停了。** 开始 3 秒后再没有一步，卡空着，事件循环还在回
   `/metrics`；同一份 journal 在 CPU 上回放能跑完，说明调度逻辑没问题，是某个线程在等。当时没有办法看
   栈：加了 SIGUSR1 打所有线程的栈、journal 存下没回来的 batch（cesium 44b0eeb），作业在通话结束后还有
   session 开着时自动打栈。留在 `a/l0-stall/`。
9. **线 A：745829 撞了端口。** 节点上别人的服务占着 8000，回了我们的 `/ready`。改成每个作业挑空端口。
10. **线 B 的 L1 读数（当前代码，H200，每级一个服务）。** cesium hold：136 路三次里第一次全部准时、没有拒绝
    （`b/l1/cesium/n136*`）；144 路放进 135，其余以 memory 拒绝。cesium greedy：128 路两次全部准时，144 路同样
    放进 135、以 memory 拒绝（`b/l1/cesium-greedy/`）。SGLang-Omni `half`：64 路三次 0.24–0.49% 迟到（过门），
    72 路三次 4–6% 迟到（不过）（`b/l1/sglang-omni/half/`）。头条：**136 对 64，2.1 倍**。
11. **线 B 上 L1 的门不过：greedy 和 hold 一样多。** 这个模型在这张卡上先撞的是显存，卡在 144 路时只有 70%
    忙；两种发法都撑到显存放得下的路数，都没有迟到。计划里「容量是扣住带来的」在线 B 不成立：cesium 对
    SGLang-Omni 的倍数来自显存的管法（按页的 KV、门按一路最多占多少放人），不是来自扣住。论文里线 B 的
    归因要改；线 A（PersonaPlex，卡先忙满）的 hold 对 greedy 还要等 L1 量。
12. **线 A：128 路卡死的根因和修法。** 原生栈（`a/l0x-shared-capture/l0x/cesium/n128-r1/stacks.txt`）：设备 worker
    卡在 `cudaStreamSynchronize`，卡 100% 忙。所有 CUDA graph 都在同一条 capture stream 上录，录进去的 GEMM 用这条
    stream 的 cuBLAS workspace 和 split-K 信号量；Mimi 解码器在自己的 worker 上回放，和编码器、LM 的 graph 同时跑，
    两个 kernel 抢同一块信号量，一个永远等下去。修法（cesium 60f4b41）：每个 worker 的 graph 在它自己的 capture
    stream 上录。修后 128 路三次全部实时（`a/l0x-capture-fixed/`），修前四次卡三次。
13. **线 A：驱动滞后。** 集群一张卡只给 12 核（申请 24 核被改回 12）。worker 等 GPU 时原来空转各占一核，改成睡在
    阻塞事件上（cesium 5bd…，见 git log「engine: a worker waits for its stream asleep」）；每个驱动进程带 24 路还是 12 路
    按 `a/l0x-p24/`、`a/l0x-p12/` 的实测选。
