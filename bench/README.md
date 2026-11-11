# Benchmarks

`cesium bench <pipeline>` is the ruler: how many sessions one machine keeps on
time, where the first position's time went, and TTFT / TPOT / E2EL / RTF read
from the same records.  [docs/BENCH.md](../docs/BENCH.md) defines every
reading; the code is `python/cesium/bench/`.  Against a server that is already
running, any engine's: `python -m cesium.bench.client --url ... --model ...`.

`scripts/pod_cesium_compare.sh` serves Qwen2.5-Omni with vLLM-Omni (as
shipped, then with CUDA graphs on) and with cesium on the same box and
drives each with the client and the `spoken-chat` workload; results go to
`results/cesium-compare/`. Results written before the ruler came from
`load.py` and `pipelines.py`, which it replaced, and keep their old fields.

`h3/` holds the video scenarios (an urgent video behind a long one, short
ones behind a long one). They run the engine in process, because what they
show is a deadline the client gives the scheduler, and `/v1/videos` carries
none yet. A clip is a position, and whether one was late is the ruler's
reading (`ruler.on_time`), not a definition of their own.

`scripts/modal_bench.py` runs the client against cesium and against vLLM on the same
Modal GPU with the same model and the same load, and writes the numbers to
`results/`.

```bash
modal run scripts/modal_bench.py --engine cesium --gpu L4 --model Qwen/Qwen2.5-0.5B-Instruct
modal run scripts/modal_bench.py --engine vllm --gpu L4 --model Qwen/Qwen2.5-0.5B-Instruct
```

Settings: the `chat` workload (128 output tokens, greedy, `ignore_eos`) at
1, 8, 32 and 64 sessions, a short warm-up first. Numbers are from one
run each; treat differences under 10% as noise.
