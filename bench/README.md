# Benchmarks

`omni bench <pipeline>` is the ruler: how many sessions one machine keeps on
time, where the first position's time went, and TTFT / TPOT / E2EL / RTF read
from the same records.  [docs/BENCH.md](../docs/BENCH.md) defines every
reading; the code is `python/omni/bench/`.  Against a server that is already
running, any engine's: `python -m omni.bench.client --url ... --model ...`.

The scripts below came first and are still what the comparisons in
`results/` were made with.

`load.py` drives any OpenAI-compatible server with streaming completions
and reports time to first token, time per output token and output
throughput at a fixed concurrency.

`pipelines.py` runs the speech, image and omni pipelines through a real
HTTP server on this machine and reports when the first words and the
first audio arrive, the audio length and the real-time factor.

`scripts/pod_omni_compare.sh` serves Qwen2.5-Omni with vLLM-Omni (as
shipped, then with CUDA graphs on) and with omni on the same box and
drives each with `pipelines.py omni --url`, same prompts and sampling;
results go to `results/omni-compare/`.

`scripts/modal_bench.py` runs it against omni and against vLLM on the same
Modal GPU with the same model and the same load, and writes the numbers to
`results/`.

```bash
modal run scripts/modal_bench.py --engine omni --gpu L4 --model Qwen/Qwen2.5-0.5B-Instruct
modal run scripts/modal_bench.py --engine vllm --gpu L4 --model Qwen/Qwen2.5-0.5B-Instruct
```

Settings: 128-word prompts, 128 output tokens, greedy, `ignore_eos`, four
concurrencies (1, 8, 32, 64), a short warm-up first. Numbers are from one
run each; treat differences under 10% as noise.
