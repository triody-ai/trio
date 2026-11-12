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

## What the outside holds a server by

Four things, and a change to any of them is a change to someone's
deployment: the HTTP API, the flags of `cesium serve`, the names of the
metrics (`/metrics`), and the events of a call (`/v1/realtime`). Change
one, and the old stays for a minor release, says so when it is used, and
the change is in CHANGELOG.md. `python/cesium/front.py` is what every
server has whatever it serves; a thing every server should do goes there,
once.

Nothing that serves adds work to the engine's thread, or a Python object
per token to the interpreter it shares with the server: what is counted
is counted in the scheduler (`core/src/count.rs`) and read in one call.

## Before a release

The numbers in README.md are true of the release, or they are changed.
On the machine they were measured on:

```bash
cesium bench personaplex                                       # the calls a machine keeps on time: not 10% under the last release's
cesium bench personaplex --workload call-hour --levels 64      # an hour of calls: none late, and the arena flat (cesium:arena_used_bytes)
```
