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

That is everything, and everything is for once, before a pull request.
While working, run the tests of what you touched; they are a few seconds
where the whole is minutes:

| Touched | Run |
|---|---|
| `core/` | `cargo test`, then `pytest tests/test_core.py tests/test_engine.py` |
| a model (`python/cesium/models/x.py`) | its file: `pytest tests/test_x.py` |
| a kernel | the model tests that select it, with and without `CESIUM_REFERENCE_KERNELS=1`; on a GPU, `tests/test_kernels_gpu.py` |
| `server.py`, `front.py`, a call | `pytest tests/test_server.py tests/test_front.py tests/test_realtime.py` |
| `bench/` | `pytest tests/test_bench.py` |
| `docs/`, `README.md`, `catalog.py` | `mkdocs build --strict`, `pytest tests/test_catalog.py` |
| what only a GPU can say: a kernel's speed, a captured graph, what a caller hears and when | `modal run scripts/modal_gpu.py`; `scripts/accept.py` against a server |

CI does the same (`.github/workflows/ci.yml`): a change to the core
alone runs the core's checks and the Python suite, a change to Python
does not rebuild the argument about Rust formatting, a change to the
docs runs the one test that reads them, and a push ends the run of the
push before it. Nothing in CI needs a GPU; what a GPU decides is run by
hand and its numbers are kept (`bench/results/`, `plan/`).

## What a test is for

- A test is there for the change that would turn it red. If the only
  such change is an edit to the test, it is not a test: delete it.
- Each layer has its oracle (a kernel its torch reference, a model
  transformers, the scheduler its unit tests). A thing is tested once,
  in its own layer, on the smallest model that shows it.
- No test waits a while and looks. Not to catch a race, and not to say
  something is fast: on a busy machine both fail for no fault of the
  code, and then nobody believes a red run. A bound the code keeps
  whatever the machine does ("not before its timeout") is a test; "within
  two seconds" is a benchmark, and benchmarks are `cesium bench`'s.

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
