# README 的 demo 视频：脚本

2026-12-04 · 放在 README 标语下面，1 分 30 秒以内。

## 一句话

先让人看见很多路 AI 同时在说话，再让人听见其中一路有多快，最后告诉他这只是开始。
标语的两半各有一段动画来证明：More concurrency 证明「一张卡能撑多少路」，Low latency 证明「每一路有多快」。

## 原则

- **静音也看得懂。** GitHub 上的视频默认静音，所以每一段的意思都写在屏幕上，旁白和声音只是加分。
- **数字都是测出来的。** 屏幕上的每个数字都来自 `bench/results/` 或 cookbook，出处列在文末。动画里的波形和计数尽量从真实 bench 记录生成，不手画。
- **现在和以后分开画。** 已经能跑的模型画成实心，还没做的画成空心或虚线，不让人误以为都已经支持。
- **第一帧就是封面。** 第一帧要好看，不能是黑屏。

## 镜头表

| # | 时间 | 画面 | 屏幕上的字 | 声音 |
|---|---|---|---|---|
| 1 | 0:00–0:06 | 黑底，一条细波形按 80 ms 的节拍跳。字打出来。 | **cesium**<br>The first realtime-native inference engine for live models | 每 80 ms 一声很轻的 tick |
| 2 | 0:06–0:20 | 镜头拉开：一格变成 128 格，每格一路 PersonaPlex 通话，波形各自在跳，两两成对在聊。 | Live models don't take turns. | 一片人声，压得很低，像走进一间很多人在打电话的屋子 |
| 3 | 0:20–0:32 | **More concurrency 动画。** 一个计数从 1 跳到 128，背景是一张 H100 的轮廓慢慢被格子填满。最后打出三行数字。 | **More concurrency**<br>128 full-duplex calls · 1 H100<br>0 late frames of 48,000 | 人声渐弱 |
| 4 | 0:32–0:50 | 镜头推进到其中一格，这一格放大成 playground 的通话界面。真实录屏：你和它说话，它说到一半你打断它，它马上停下来接你的话。 | 字幕跟着对话走，打断那一刻标出 *interrupting mid-sentence* | 真实通话的声音，这一段声音最重要 |
| 5 | 0:50–1:02 | **Low latency 动画。** 一条时间轴：麦克风这一帧进来，扬声器这一帧出去，中间 46 ms，旁边画出 80 ms 一帧的预算条。再切一张对比条：首段音频 cesium 0.14 s，vLLM-Omni 1.19 s。 | **Less latency**<br>46 ms mic to speaker<br>First audio 8.5× sooner than vLLM-Omni | tick 回来，和第 1 段呼应 |
| 6 | 1:02–1:15 | **Live intelligence 的世界。** 通话那一格缩回去，四周长出别的格子：会看摄像头的 MiniCPM-o、开口回答的 Qwen3-Omni、带声音的视频 MiniMax-H3（实心，已经支持）；边看边被操控的视频生成、看着摄像头行动的机器人（空心，接下来）。所有格子连到中间同一个 cesium。 | **Live intelligence**<br>One engine for every live model | 音乐起 |
| 7 | 1:15–1:27 | **One more thing。** 切到 Mac 屏幕录屏：刘海里的 taco 听你说一件事，卡片出现，按 Tab 交给 Claude Code，做完刘海亮起，taco 告诉你结果。 | One more thing<br>**taco**, a voice in your notch, powered by cesium | taco 的真实声音 |
| 8 | 1:27–1:30 | 收尾卡片。 | **cesium**<br>More concurrency, less latency, same hardware.<br>`pip install cesium-engine` · github.com/justkyriecai/cesium | tick 停 |

一共 1 分 30 秒。哪里超时就先砍第 6 段的时长，第 4 段的真实通话不动。

## 旁白（可选）

只在第 1、3、5、6 段配一句，其余时间让真实声音自己说话。每一句都和屏幕上的字说同一件事，静音的人不会漏掉什么。

| # | 旁白 |
|---|---|
| 1 | cesium is the first realtime-native inference engine for live models. |
| 3 | A hundred and twenty-eight full-duplex calls, on one H100, and not one frame late. |
| 5 | Forty-six milliseconds from your voice to its answer. |
| 6 | Voices today. Video and robots next. One engine for all of them. |

## 要做的素材

| 素材 | 怎么来 | 状态 |
|---|---|---|
| 128 格通话（第 2、3 段） | 用 `cesium bench` 跑一次 PersonaPlex：通话两两配对，各自听对方说话，存下每路的音频和每一帧的时间。用 manim 按记录画出波形和计数，不录屏。 | 要确认 bench 能不能存每路音频 |
| 一路真实通话（第 4 段） | playground 录屏，录屏幕加系统声音。多录几遍，挑打断最干脆的一遍。 | 待录 |
| 延迟和对比（第 5 段） | 只用已有的数字，用 manim 画。 | 数字已有 |
| 模型世界（第 6 段） | manim 画，模型名和「现在/以后」照 README 的 Models 表和 About。 | 待画 |
| taco（第 7 段） | Mac 录屏加系统声音，在 `island` 分支的 app 上录。 | 待录 |
| 工具链 | 复用 `island` 工作区里没跟踪的 `docs/video/`：manim 画面、ElevenLabs 旁白、按画面打点对齐声音。那是旧名字 omni 时期写的，台词和配色要换。 | 待改 |

导出：1920×1080 的 mp4，压到 10 MB 以内。拖进任意一个 GitHub issue 拿到 `user-attachments` 链接，贴进 README 标语下面的占位注释。

## 数字的出处

| 屏幕上的数字 | 出处 |
|---|---|
| 128 路，1 张 H100，48,000 帧里 0 帧迟到，46 ms | `docs/cookbook/personaplex.md`「How many sessions」：引擎进程内，30 s 的通话 |
| 首段音频 0.14 s 对 1.19 s，快 8.5 倍 | `bench/results/qwen3-omni/`：Qwen3-Omni-30B-A3B，两张 H100，16 路同时，vLLM-Omni 0.32.0 官方两卡部署 |
| 每帧 80 ms | PersonaPlex 的帧长，`docs/cookbook/personaplex.md` 开头 |

注意三点：

- taco 现在的声音接的是 MOSS-Live，不是 cesium（`plan/ISLAND.md`：先做闭源版，跑通再换成 cesium 上的模型）。第 7 段的「powered by cesium」要等换成 cesium 上的 MiniCPM-o 再录，在那之前只能写「built for cesium」或者不写。

- 128 路是引擎进程内测的；经过 `cesium serve` 和 WebSocket，准时的是 64 路。屏幕上只写 128 的话，片尾或 README 链接里要能查到这个区别。
- 第 5 段的 8.5 倍是 Qwen3-Omni 的数字，不是 PersonaPlex 的。画面上要标清是哪个模型，不能接在 PersonaPlex 的镜头后面让人以为是同一个。
