<!-- A series is one commit per change, each building on its own; a subject is `subsystem: what changed`, and the
body says why.  CONTRIBUTING.md has the rest. -->

## What changes, and why

## How it was checked

<!-- The tests you ran (CONTRIBUTING.md: what you touched, and what to run for it).  For a kernel, a model or the
scheduler: the oracle the new test is held to.  For what only a GPU can say: the machine, and the numbers. -->

## Checklist

- [ ] `pre-commit run --all-files` passes.
- [ ] A test turns red without this change, in the layer the change is in.
- [ ] What the outside holds a server by (the HTTP API, the flags of `cesium serve`, the metrics' names, a call's
      events) is unchanged, or CHANGELOG.md's `Unreleased` says what changed.
- [ ] Numbers in README.md or the docs that this changes were measured again.

## CI

Lint, the layout of the tests, the docs and the core's Rust checks run for every pull request, and `lint` must
pass before anything else starts. The tests wait for a maintainer to say which of them this change needs, with a
label; until one is there the `ci` check is red.

- `run-lint-only`: nothing more than lint (a change to the docs, a comment, a typo).
- `run-unit-test-ci-only`: the unit tests, the CPU suite.
- `run-gpu-ci`: the unit tests, then the GPU suite on a rented card (a change to a kernel, a captured graph, the
  arena, or a model's path on CUDA). `run-on-h100` beside it rents an H100, for what only Hopper runs.

A push runs again whatever the labels select; taking a label off stops what it started. The rules are
`.github/scripts/resolve_ci_labels.py`.
