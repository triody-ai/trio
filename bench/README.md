# Benchmarks

`load.py` drives any OpenAI-compatible server with streaming completions
and reports time to first token, time per output token and output
throughput at a fixed concurrency.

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
