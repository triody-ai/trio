<!-- A series is one commit per change, each building on its own; a subject is `subsystem: what changed`, and the
body says why.  CONTRIBUTING.md has the rest. -->

## What changes, and why

## How it was checked

<!-- `scripts/check` runs what this change has to pass and says how many components it is in.  For a kernel, a
model or the scheduler: the oracle the new test is held to.  For what only a GPU can say: the machine, and the
numbers. -->

## Checklist

- [ ] `pre-commit run --all-files` passes.
- [ ] A test turns red without this change, in the layer the change is in.
- [ ] What the outside holds a server by (the HTTP API, the flags of `cesium serve`, the metrics' names, a call's
      events) is unchanged, or CHANGELOG.md's `Unreleased` says what changed.
- [ ] Numbers in README.md or the docs that this changes were measured again.

## CI

Lint, the messages of the commits, the docs and the core's Rust checks run for every pull request, and so do the
unit tests this change selects: those of the components it is in and of the components that import them
(`.github/scripts/components.py`). A label asks for more, or for less:

- `run-lint-only`: nothing more than lint (a comment, a typo).
- `run-unit-test-ci-only`: the whole CPU suite, not the selection.
- `run-gpu-ci`: the whole CPU suite, then the GPU suite on a rented card (a change to a kernel, a captured graph,
  the arena, or a model's path on CUDA). `run-on-h100` beside it rents an H100, for what only Hopper runs.

A push runs again; taking a label off stops what it started. The rules are
`.github/scripts/resolve_ci_labels.py`.
