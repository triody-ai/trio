# Part 0.2 部署你的第一个 cesium 服务

本课用 cesium 跑起 Qwen2.5-0.5B-Instruct，发出第一个请求，再看一眼 cesium 怎样把一个模型看成一条流水线。这个模型权重约 1 GB，在 NVIDIA 显卡、Apple Silicon 甚至纯 CPU 上都能回答，适合作为第一个服务。本课最后会介绍怎样起一个会说话的模型和一通全双工电话，它们需要数据中心级的显卡，没有条件的读者看一眼即可，不影响后面的学习。

## 本地部署 cesium

### 环境要求

- **系统**：Linux 加 NVIDIA 显卡是正式支持的环境，快速 kernel 和 CUDA Graph 只在 CUDA 上有。macOS（Apple Silicon）和纯 CPU 也能跑小的文本模型，足够完成本课和开发调试。
- **Python**：3.10 或更新。
- **C 编译器**：快速 kernel 用 Triton 写成，第一次启动服务时在本机编译，需要 `gcc` 或 `clang`。Ubuntu 上用 `sudo apt install build-essential` 安装。
- **NVIDIA 驱动**（有 N 卡时）：用下面的命令确认：

```bash
nvidia-smi
```

能显示显卡信息就可以。CUDA Toolkit 不需要单独安装，PyTorch 的 Linux wheel 自带 CUDA 运行时。

### Python 环境

建议在独立的环境里安装：

```bash
python3 -m venv ~/cesium-env
source ~/cesium-env/bin/activate
```

用 conda 效果相同：

```bash
conda create -n cesium python=3.12 -y
conda activate cesium
```

后面所有命令都在这个环境里执行，新开的终端要重新 activate。

### 安装 cesium

```bash
pip install --upgrade pip
pip install cesium-engine
```

wheel 里带着已经编译好的 Rust 调度器，不需要装 Rust 工具链；PyTorch 会作为依赖一起装上。验证：

```bash
cesium --version
```

能打印出版本号（例如 `cesium 0.9.0`）就说明装好了。

有的模型需要额外的库，cesium 默认不装，用 extra 按需加上：

| extra | 给谁用 | 加了什么 |
|---|---|---|
| `cesium-engine[duplex]` | PersonaPlex（全双工） | Mimi 编解码器（kyutai 的 `moshi`） |
| `cesium-engine[tts]` | Orpheus（语音合成） | SNAC 编解码器 |
| `cesium-engine[h3]` | MiniMax-H3（视频） | 文本编码器和 mp4 封装（`diffusers`、`av`） |

`duplex` 和 `h3` 不能装进同一个环境，`moshi` 锁定的 `huggingface_hub` 比 `diffusers` 要的旧。需要两个都用时，各建一个环境，或者直接用 Docker 镜像。本课只用到基础安装。

### 模型下载加速（国内用户）

权重在 Hugging Face 上，第一次启动服务时自动下载。国内直连很慢，可以用 hf-mirror 镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

`export` 只对当前终端有效，必须在启动服务的那个终端里设置。想让它一直生效：

```bash
echo 'export HF_ENDPOINT=https://hf-mirror.com' >> ~/.bashrc
```

### 看看 cesium 能服务什么

```bash
cesium models
```

输出是一张表，每一行是一种**流水线**（pipeline）：

```text
| Pipeline      | A session is                                      | Try it with                        | Serves                                     |
|---------------|---------------------------------------------------|------------------------------------|--------------------------------------------|
| `personaplex` | Full-duplex speech: a call, both sides at once    | `nvidia/personaplex-7b-v1`         | `/v1/realtime`                             |
| `qwen3-omni`  | Text in; text and speech out                      | `Qwen/Qwen3-Omni-30B-A3B-Instruct` | `/v1/chat/completions`                     |
| `qwen-omni`   | Text, speech and pictures in; text and speech out | `Qwen/Qwen2.5-Omni-3B`             | `/v1/chat/completions`                     |
| `llm`         | Text: chat and completions                        | `Qwen/Qwen2.5-0.5B-Instruct`       | `/v1/chat/completions`, `/v1/completions`  |
| `orpheus`     | Speech from text                                  | `unsloth/orpheus-3b-0.1-ft`        | `/v1/audio/speech`, `/v1/chat/completions` |
| `dit`         | Images, from an ImageNet class                    | `facebook/DiT-XL-2-256`            | `/v1/images/generations`                   |
| `h3`          | Video with sound, 5 to 15 s                       | `MiniMaxAI/MiniMax-H3`             | `/v1/videos`                               |
```

第二列说明在这条流水线上，一个**会话**（session）是什么：一段对话、一段会出声的回答、一通电话、一段视频。这张表本身来自代码里的一个文件 `python/cesium/catalog.py`，命令行的选项、服务启动时打印的提示、文档里的表格都从它读出来。

### 启动服务

```bash
cesium serve Qwen/Qwen2.5-0.5B-Instruct
```

参数是一个 Hugging Face 仓库名或者本地目录，别的都不用说：cesium 从 checkpoint 里读出它是什么模型、该用哪条流水线，然后用机器上有的设备来跑。有 CUDA 用 CUDA，没有就退到 Apple 的 MPS，再退到 CPU。第一行日志会告诉你它的判断，形如 `cesium: <model> as llm on cuda:0`。

它会下载权重、加载、预热，然后打印：

```text
  cesium 0.9.0 · Qwen/Qwen2.5-0.5B-Instruct
  Text: chat and completions · ready in 14 s · arena 20.3 GiB

  serves   http://localhost:8000/v1/chat/completions, http://localhost:8000/v1/completions
  try      curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
  play     python playground/app.py --api-base http://localhost:8000
  measure  cesium bench llm Qwen/Qwen2.5-0.5B-Instruct --url http://localhost:8000
  docs     https://justkyriecai.github.io/cesium/cookbook/llm/
```

有两处值得留意。「预热」不是可有可无的步骤：服务在开始监听之前，会让一个短提示词和一个长提示词各走一遍流水线，把 Triton kernel 按要用到的块大小编译好（CUDA Graph 在加载模型时就已经捕获），这样第一个真实请求不用为编译买单。`arena 20.3 GiB` 是 cesium 在这张卡上一次性划下的显存，权重、KV cache、各种中间状态都从这一块里按页分配，Part II 第 5 章会细讲。

这个终端关掉，服务就停了。保持它运行，后面的操作在新终端里做。

### 发请求

确认服务活着：

```bash
curl http://localhost:8000/health
```

返回 `{"status":"ok","sessions":0}`，`sessions` 是此刻打开着的会话数。

发第一个对话请求：

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "用一句话介绍一下你自己。"}],
    "max_tokens": 128
  }'
```

返回的 JSON 里有模型的回答，就成功了。服务只加载了一个模型，所以请求里可以不写 `model`。

cesium 的接口和 OpenAI 的 API 兼容，用 OpenAI 的 Python 客户端就能调（`pip install openai`）。下面用流式输出，一边生成一边打印：

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
model = client.models.list().data[0].id
stream = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "天空为什么是蓝色的？"}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

如果手边有一份 cesium 的源码，还可以在另一个终端起 playground，用浏览器和服务对话：

```bash
python playground/app.py --api-base http://localhost:8000
```

打开 <http://localhost:7860>。playground 是一个独立的程序，不 import cesium，只通过 API 和服务说话，和任何客户端一样。页面会按模型变化：文本模型是一段对话，会说话的模型是一段出声的对话，全双工模型是一通电话。

### 看一眼流水线

cesium 把每个模型都看成一条**流水线**：若干个节点，节点之间是流。`cesium explain` 不加载任何权重，只把流水线打印出来：

```bash
cesium explain llm
```

```text
lm       -> lm.text
outputs  lm.text
```

文本模型只有一个节点 `lm`，它写一条流 `lm.text`，客户端读这条流。再看一个会说话的模型：

```bash
cesium explain qwen3-omni
```

```text
thinker                      -> thinker.text, thinker.hidden
talker    <- thinker.hidden  -> talker.codes
code2wav  <- talker.codes    -> code2wav.audio
outputs   thinker.text, code2wav.audio
```

三个模型，三个节点：thinker 写文字，也写自己的隐状态；talker 读隐状态，写语音编码；code2wav 读编码，写声音。客户端同时读文字和声音。一通全双工电话是这样的：

```bash
cesium explain personaplex
```

```text
inputs    mic
mimi_enc  <- mic             -> mimi_enc.codes
moshi     <- mimi_enc.codes  -> moshi.text, moshi.codes
mimi_dec  <- moshi.codes     -> mimi_dec.pcm
outputs   moshi.text, mimi_dec.pcm
```

多了一行 `inputs mic`：麦克风这条流没有节点写它，是客户端在通话期间一帧一帧送进来的。

记住这三张图。Part II 的全部内容，就是讲清楚这些节点和流在 cesium 里是什么数据结构、谁来决定下一步跑哪个节点，以及为什么这样设计能让声音准时。

### 量一量

```bash
cesium bench llm Qwen/Qwen2.5-0.5B-Instruct --url http://localhost:8000
```

它向服务施加越来越多的并发会话，报告这台机器**准时**维持住的最多会话数，以及首个 token 之前的时间都花在了哪里，同时给出 TTFT、TPOT 这些熟悉的读数。Part I 第 6 章会讲每个读数的定义。去掉 `--url`，它会自己起一个服务来量。

### 再起两个模型（可选）

下面两个需要数据中心级的显卡，读者有条件可以试，没有条件看看即可。

**会说话的模型**。Qwen3-Omni-30B-A3B 实测用的是两张 H100 80 GB，thinker 在第一张卡，talker 和 code2wav 在第二张：

```bash
cesium serve Qwen/Qwen3-Omni-30B-A3B-Instruct
```

请求里加上 `"modalities": ["text", "audio"]`，回答就会同时以文字和声音流回来。

**一通全双工电话**。PersonaPlex-7B 实测用的是一张 H100 80 GB，需要 `duplex` extra。权重是 gated 的，要先在它的 Hugging Face 页面上接受协议，再在机器上登录：

```bash
pip install 'cesium-engine[duplex]'
hf auth login
cesium serve nvidia/personaplex-7b-v1
```

电话走的是 `/v1/realtime` 这个 WebSocket，用 playground 打开就能直接通话。

### 常见问题

**启动后发现跑在 `cpu` 或 `mps` 上**：第一行日志说明了设备。机器有 N 卡却跑到了 CPU 上，说明 torch 看不到 GPU：

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

`False` 加一个 CUDA 版本号是驱动的问题；`None` 说明装成了只支持 CPU 的 torch。

**`N GiB of weights do not fit ...`**：arena 默认占第一张卡的 0.9、其余卡的 0.6，模型比它大。先试 `--gpu-memory-utilization 0.95`；两张卡时可以写 `0.9,0.9`。cesium 目前不做量化，也不把一个语言模型拆到多张卡上。

**启动时 `CUDA out of memory`**：arena 是一次性申请的，卡上没有那么多空闲显存，通常是别的进程占着。用 `nvidia-smi` 看看，或者换一张卡（`CUDA_VISIBLE_DEVICES=1`），或者把 `--gpu-memory-utilization` 调小。

**等了好几分钟才 ready**：第一次要下载权重，之后还要加载：捕获 CUDA Graph，再预热、编译 Triton kernel。ready 信息里写了总耗时。没有 C 编译器时 Triton 编译会失败。

**返回 503**：请求本身没问题，是服务满了，`error.code` 说明了原因：`sessions` 是会话数到了上限，`memory` 是显存放不下，`late` 是再多一个会话，已经打开的会话就要迟到。cesium 宁可拒绝，也不接一个保证不了准时的会话。这一点 Part II 第 6 章会细讲。

**`address already in use`**：8000 端口被占了，换一个：`cesium serve ... --port 8001`，请求里的端口也一起改。

**模型的回答看起来不对**：让所有 kernel 换成 torch 参考实现再试一次：

```bash
CESIUM_REFERENCE_KERNELS=1 cesium serve Qwen/Qwen2.5-0.5B-Instruct
```

对了，问题在 kernel；还是错，问题在模型。

**其他问题**：提 issue 时附上你运行的命令、cesium 打印的第一行（`cesium: <model> as <pipeline> on <devices>`）和完整的报错文本。服务端的常见问题在官方文档的 [When it does not work](../../serving/troubleshooting.md) 一页。

### 没有 NVIDIA 显卡

本课在 Mac 或 CPU 上就能完成。Part I 只讲概念，Part II 手搓的 mini-cesium 只用 Python 标准库，都不需要 GPU。只有本课最后两个可选的模型和 Part II 里引用的 benchmark 数字需要数据中心级的显卡，想亲手复现时，可以按小时租一张 H100。
