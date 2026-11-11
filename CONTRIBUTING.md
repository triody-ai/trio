# Contributing

## Layout

- `core/` — Rust: arena, streams, pipelines, cost model, scheduler. No device code.
- `python/cesium/` — Python: engine loop, steppers, kernels, server.
- `tests/` — pytest. `-m gpu` needs CUDA; `-m model` downloads weights.
- `scripts/` — Modal scripts for GPU runs and benchmarks.

## Rules

- A stepper never allocates device memory for weights or per-session
  state; it takes pages from the arena at bind time.
- The scheduler contains no model-specific code. If a model needs
  something the scheduler cannot express, change the data structures, do
  not add a branch.
- Every fast kernel has a torch reference and a test comparing the two.
- Correctness tests compare against transformers on tiny random models.
  Add a case there before changing anything in a model file.
- Commits are small and build on their own. The subject line names the
  subsystem; the body says why.

## Checks

```bash
cargo fmt --check && cargo clippy --all-targets --all-features -- -D warnings && cargo test
maturin develop --release && pytest -m "not gpu and not model"
modal run scripts/modal_gpu.py            # GPU tests
```
