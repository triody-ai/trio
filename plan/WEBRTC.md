# 浏览器的电话走 WebRTC

2026-11-17 · 分支 `realtime-webrtc`

## 为什么

11-17 晚上在 Hopper 的 H200 上录 PersonaPlex 的 demo，人在国内，走 NUS VPN，经 SSH 隧道打开 playground。GPU 一帧都没迟到（`late` 0），但这通电话 76 秒漏了 676 拍（`slipped`），换成单独的隧道后 39 秒还是漏了 95 拍；同一时刻 room 里在 GPU 旁边跑的 28 路，一拍都没漏。听起来就是卡顿卡顿的。

ping 稳定在 107 ms，抖动 2.8 ms，所以不是带宽也不是平均延迟，是 TCP：音频走 WebSocket，WebSocket 走 TCP，TCP 再套 SSH、套 VPN，跨境链路上丢一个包，后面的包就全部堵着等一次重传（队头阻塞），几百毫秒的麦克风音频一下子全都晚到。服务器给麦克风留的余量最多一帧（80 ms），扛不住；浏览器播放只留了 80 ms，也扛不住。

数据中心里两台机器之间这么走没问题，`/v1/realtime` 本来也是照这个设计的（基准、LiveKit agent 都在服务器旁边）。但浏览器到服务器隔着公网，这一段不能走 TCP。OpenAI 的 Realtime API 也是这么分的：浏览器走 WebRTC，WebSocket 留给服务器之间。

## 做什么

服务器自己说 WebRTC，接口和 OpenAI 一样：`POST /v1/realtime/calls`，请求体是浏览器的 SDP offer，回 SDP answer。音频两个方向都是 Opus 的 RTP 流（UDP），事件是数据通道上的 JSON，和 `/v1/realtime` 的事件一字不差。一个照着 OpenAI 写的 WebRTC 客户端，把地址换成 cesium，就能打这通电话。

不经过 LiveKit 这类 SFU：多一跳、多一个服务、多一个账号。LiveKit 集成留着，是给电话线路（SIP）和已经在用 LiveKit 的人的。

## 怎么分层

- **一通电话不管线路是什么。** `calls.Line` 原来绑死在 WebSocket 上。改成只认两件事：一个能 `send_text` 和 `close(code)` 的线路（WebSocket 本来就是），和一个把模型的声音送出去的函数（WebSocket 是 `response.output_audio.delta`，WebRTC 是一条音轨）。麦克风从哪来也一样：WebSocket 是 base64 的 `append`，WebRTC 是解码后的 PCM，都进同一个 `Mic`。
- **丢包和迟到分开。** 丢的包按 RTP 时间戳补静音，这一拍不短，电话不往后挪；晚到的包照原样交给 `Mic`，由它已有的余量去吸收。aiortc 自带的音频抖动缓冲遇到一个丢包会等到攒满 16 个包（320 ms）才放行，正是我们要去掉的那种停顿，所以换成一个来一个放一个的缓冲：比已放行的旧的包丢掉，其余立刻交出去。它在 aiortc 里是一个私有属性，换的地方只有一处，版本变了就大声报错。
- **下行由浏览器的 NetEQ 去扛。** 服务器按自己的时钟每 20 ms 发一帧，没有就发静音；抖动缓冲、丢包补偿、回声消除都在浏览器里，WebRTC 本来就有。
- **playground 先打 WebRTC，打不通退回 WebSocket**，并且在页面上说是哪一种、为什么。读数改成 WebRTC 自己的统计：往返时间、抖动缓冲、丢包率。

## 连不连得上（部署的事）

WebRTC 要 UDP 通。云上有公网 IP、放开 UDP 的机器直接通。RunPod 的 pod 不支持 UDP；SSH 隧道只转 TCP。这些地方要一个 TURN 中继：`cesium serve --ice-server 'turn:user:pass@host:3478?transport=tcp'`，服务器到中继走 TCP（数据中心里的一段，不怕），浏览器到中继走 UDP（公网那段，要紧的就是这段）。浏览器需要一个 STUN 拿到自己的公网地址，playground 默认用 Cloudflare 的。

## 怎么验

- CPU：tests/serving 里用一个 aiortc 客户端在本机打一通 WebRTC 电话（UDP 回环），断言和 WebSocket 的那些一样：接通、逐帧应答、事件、挂断后服务器放手、满了被拒。丢包补静音、乱序丢弃、缓冲不等，单独测。
- GPU：Hopper 上起真的 PersonaPlex，从 Mac 打，看 `slipped` 和浏览器的 getStats。
