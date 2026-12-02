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
14. **线 A/B：Mimi 的 slot 漏了。** 一路在某一步发出之后、跑之前挂断，这一步仍把它的行交给 stepper，Mimi 给它
    重新开了 slot，之后再没人关（`a/l3-slot-leak/`、`a/l4-slot-leak/`）。修法（b2015d0）：引擎记下每路结束时
    最后发出的 batch，之后发出的 batch 不再把这一路交给 stepper；有回归测试。
15. **线 A：长通话超了服务的通话上限。** l2long 的通话 200 秒，服务按 45 秒开（`a/l2long-session-cap/`）。改成
    l2long 的服务开 240 秒、l4 开 260 秒。
16. **线 A：vLLM-Omni 的预热有一路不过就退出了整个作业。** 预热只为编译 kernel，改成不过也继续。
17. **线 A：冷启动的门拒了能接的通话（cesium 的 bug，没修，测量上绕开）。** 门按每个 stepper 在线拟合的单步
    耗时判断再放一路会不会让已开的通话迟到。服务刚起来时只跑过两路预热，拟合只见过一两行的 batch，外推到
    四十行偏大：`a/real-cold-cesium/n128-r1` 前 3 秒到的 35 路被拒（`late`），r2、r3 一路没拒。knee 因此从 128
    往下走，再没试过 128 以上。测量上的处理（2849b3c）：每个服务起来后先跑一轮不计入的稳态负载（cesium 128 路，
    vLLM-Omni 64 路），再测。产品上的修法要让门只在见过的 batch 范围附近相信预测（文档本来就是这么写的：
    「where it has no samples it foresees nothing」），另做。
18. **线 A：长通话的「全部卡顿」是压测客户端自己的 GC。** `a/l2long-driver-gc/cesium/n96`：96 路 RTF 都是
    1.000，服务端 journal 里没有一步超过 60 ms，也没有空转；但每个驱动进程在各自的某一时刻整体停约 400 ms
    （发送延迟 p99 411 ms），它带的 24 路一起被判卡顿。是驱动进程的全量 GC：每路留下的事件随通话变长。修法
    （0f89b98）：驱动运行时不收循环垃圾。30 秒的通话不受影响（发送延迟最大 12 ms 以内），l2long 和 l4 重跑。
19. **线 A：真实负载下 greedy 的拒绝是容量门在起作用。** `a/real/cesium-greedy/n176`、`n192`：拒绝都落在爬坡
    最后 3 秒（已开约 140–150 路），不是冷启动。
20. **线 B：arena 0.94 在绑定时 OOM。** arena 之外 torch 常驻约 5.2 GB（flow 3.6 GB、omni 1.5 GB），加上预热的
    瞬时占用，0.94 放不下（745991）。下一步用 ROWS=32 压 flow 的瞬时占用，配 0.92（746204）。
21. **线 A：真实负载下限制 cesium 的是门，不是卡。** `a/phase/*/n224`：拒绝全是 `late`，hold 放进 128 或 167 路，
    卡只忙了约三分之二；greedy 放进的和 hold 一样多。门的一轮按「每拍每个 stepper 一步」算，不知道 greedy 会把
    batch 拆碎。机制读数（20 秒稳态，相位分散 40 ms）：hold 每个 stepper 每帧 1.00–1.04 个 batch、行数满；greedy
    moshi 每帧 1.37 个，Mimi 的步长翻倍（每步跑所有 slot），每帧的 step 总耗时 101 ms 对 hold 的 67 ms。为了量出
    各策略自己在哪落后，加了只用于测量的 `admit_late`（22dcd3b）和 `nodoor` 阶段。
22. **线 A：hold 的打包按一行权衡切不切，切下来的却是剩下全部（cesium 的 bug；15bb8af 的修法不成立，见下）。**
    `a/nodoor/cesium-p40/n192`：门关掉后 hold 卡顿 31 路、greedy 1 路。journal 里 moshi 每帧被切成 128 + 63 行：
    192 的程序比 128 的贵 12 ms，单独一行 10 ms，于是稍迟就切；切下的 63 行跑 64 的程序，又是 20 ms。改成先收齐
    整批再定切点，按剩下全部的成本权衡。修后重跑在 `a/nodoor-cut/`（746266）：**修了反而更差，不能单独上。**
    每档 12 个 run（两种策略 × 三种相位 × 两遍），整体崩溃（实时不到四分之一）的个数，修前 → 修后：192 路
    0 → 3，224 路 0 → 7，256 路 0 → 7，288 路 1 → 9。放进来的路数差不多（修前平均 160–181，修后 175–188），
    192 路时修前放进 191 路也能全部实时（greedy-p0 r1），修后放进 170–192 路就有 3 次崩。修后没崩的 run 都是
    Python 那道 5 秒 prompt 门拒掉了 80–160 路、只放进 130–145 路的。两种策略都一样，所以问题不在切点，在
    「一过容量，多出来的 batch 让每帧成本超过 80 ms，回不来」（见 21），要从 batch 的形状和门两头修。
23. **线 A：vLLM-Omni 在 L4 的过载下自己崩了。** l4 mean64 时 stage 0 报 `PersonaPlex scheduler prompt reservation
    mismatch: reserved=1, prepared=64`，replica 退出，之后 mean96 的 620 路全部 `failed_precondition`
    （`env/746199*/vllm-omni-server.log`）。它在 L4 的数字只有 mean48 可读。
24. **线 B：746204 一档没跑。** HOLD 的档位要用短横线分隔（`144-144-160-…`），传了空格。重交为 746269。
25. **线 A：hold 在对齐的入口之后只有害处（da045cc 不成立，c195e1a 修）。** 服务器把每路的帧放在同一拍上（`Server.beat`），
    批次层面没有可等的东西。`a/nodoor-one`（单 worker，Mimi 按活 slot）192 路：greedy 6/6 全实时，到达到出声 p99 70 ms；hold
    卡顿 3–34 路，切批把约 10% 的帧留到下一拍（wait_enc p90 98 ms），留下的每拍带着新帧回来，成了永久的第二批。224 路一拍算
    75–80 ms，超过卡的算力，任何发车规则都撑不住，要靠门。c195e1a：含世界按拍喂的步的批次一律不切，迟到的批也不再等。
26. **线 B：b-slots 不是只改了 SLOTS 的对照。** 它跑在 da045cc 之后：「迟到也等齐一拍」对 MiniCPM-o（一步 10 个位置，一拍约
    0.9 s）让每批 hear 最多多等半秒，hear 每批 14 → 69 行，迟到 0 → 9%，lag p50 150 → 440 ms。放进来的路数 131 → 145 是 SLOTS
    的作用。用 c195e1a 重跑为 `b-fix`。
27. **线 A：一路挂断时多答一帧（c411390 修）。** 补在开头和迟到帧前面的静音把这一路的帧往后推，挂断时剩下的音频
    多凑出一帧，比客户端发的多一帧。vLLM-Omni 的驱动按帧数对账，判这一路失败（输入 375、输出 376）：160 路时
    约十二分之一（`a/real-fix`），L4 起的读数都受影响。挂断时剩下的现在扣掉补进去的静音。
28. **构建目录按源码树分开（173a0e3）。** cargo 按修改时间判断源码有没有变，快照保留原树的时间。所有快照共用一个
    构建目录时，比上次构建旧的快照会被当成已经编好，跑的是别的改动的核心。查过已有的作业：都是按提交顺序跑的，
    没有受影响，但没有东西保证这一点。现在每棵树一个构建目录，快照的核心拷出后就删掉。
29. **归因阶梯前两次没有读数。** 第一次 arrival 全部失败：`Mic.whole()` 和属性 `whole` 同名，每路一开口就
    TypeError（`a/ablate-arrival-shadowed/`），改名 `Mic.arrived`。第二次（746637）路数有效，但录制没开：脚本只给
    名字以 cesium 开头的系统开新的 journal 页，消融的变体不叫这个名字，结束时存不下（`a/ablate-arrival-nojournal/`：
    arrival-greedy 16 路 10 路实时、32 路 13 路实时）。5b88e6c 改成和存 journal 同一个判断，重交为 746641。
    `a/ablate/beat-*` 是修之前跑的，只有路数；beat-hold、beat-greedy 每拍的拆解用 `a/real-cost` 的 journal。
    beat-hold-open 的 224 路第一次被服务的 `--sessions 192` 封顶（`a/ablate-open-capped/`），用 320 重跑。
30. **线 B 的归因改正：基线是时间先到，cesium 是显存先到。** 偏差 11 说「倍数来自显存的管法」，不对。`b-fix`
    （c195e1a）：cesium 放进 145–146 路，0 迟到，其余以 memory 拒绝，卡 73% 忙、139.8 GB。SGLang-Omni `half`
    64 路 0.49% 迟到，72 路 6.4% 迟到，卡 67% 忙、104 GB：它显存没满，是每帧的时间先不够。所以 B 上倍数
    （145 对 64）来自时间这边（每帧怎么成批），cesium 自己的上限才是显存。论文线 B 照这个写。
