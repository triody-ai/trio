# Haru-4B

Experimental single-GPU WebSocket server for [Haru-4B](https://huggingface.co/higurashi-ai/Haru-4B).
Use a Linux CUDA host with Python 3.12 and a BF16 GPU. Install Trio with its Rust extension first.
Pin the speech package because the frame graph uses its underlying VibeVoice Triton layers.

```sh
git clone https://github.com/higurashi-ai/Haru /tmp/haru-speech
git -C /tmp/haru-speech checkout 91b2450779f1afdf1a877d7e3ff08c519ab50995
uv pip install /tmp/haru-speech/haru transformers==5.22.0 'websockets>=15' uvloop orjson pybase64
python -m trio_engine.haru --port 9000 --slots 128 --context 1024 \
  --card 'You are Haru, a friendly English speaker.'
```

The server runs one fixed character per process. Send a `session.update` with the same instructions
and wait for `session.created`. Send a silent opening `input_audio_buffer.append` to get frame zero.
Each subsequent append supplies 3,200 normalized mono float32 samples at 24 kHz, little endian,
base64 encoded in `audio`. Each `response.output_audio.delta` returns 3,200 PCM16 samples in
`delta` and the sampled text token ID. Send `session.close` or disconnect to release the slot.

The context includes the character prompt and one position per 133.33 ms. Reaching the limit ends
the call with an explicit error. This server has no voice reference, DRY penalty, arbitrary sampling
options, WebRTC, or context rollover. Sampling uses temperature 0.7, top-k 25 and guidance 1.5.
The first microphone packet is discarded on both engines. Its turnaround counts towards the
five-second ringing limit. The call clock starts once frame zero arrives.

The server hands at most the largest `--buckets` size to the scheduler per pass. When calls
queue up, the next replay can overlap with WebSocket delivery of the previous batch. Each
batch replays a graph
covering audio encoding, Qwen3.5, text sampling, MeanFlow and audio decoding. The session owns a
fixed row. Changing batches never copies a full recurrent state between sessions. The prefix of
the configured card is computed at startup. Only its last position and subsequent positions run
per call. Slots reserve device memory up front, so reduce `--slots`, context and buckets together
on smaller GPUs. During serving, the engine defers cyclic garbage collection until the
last slot returns. The server should run in a dedicated process.

Use `trio-haru` and `vllm-omni-haru` with the same table, 24 kHz mono PCM16 WAV, and
`--persona` matching the card. The benchmark uses the same sampling parameters and disables DRY
on both engines. See `python -m trio_engine.bench.caller --help` and
`python -m trio_engine.bench.goodcall --help`.

The [H200 measurements and replay instructions](https://github.com/triody-ai/trio-engine/tree/main/bench/results/haru-4b)
include the single-frame deadline and the full GoodCall curve.
