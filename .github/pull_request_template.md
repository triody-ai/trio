<!-- One commit per change, each building on its own. A commit's subject is `subsystem: what changed`, and its
body says why. CONTRIBUTING.md has the rest. -->

## What changed, and why

## How it was tested

<!-- `scripts/check` runs what this change has to pass and prints how many components it touches. For a kernel,
a model or the scheduler: the oracle the new test compares against. For results only a GPU can give: the GPU,
and the numbers. -->

## Checklist

- [ ] `pre-commit run --all-files` passes.
- [ ] A test in the layer of the change fails without this change.
- [ ] The public interface (the HTTP API, the flags of `cesium serve`, the metric names, a call's events) is
      unchanged, or CHANGELOG.md's `## Unreleased` describes the change.
- [ ] Any numbers in README.md or the docs that this change affects were measured again.

## CI

Every pull request runs lint (including the commit messages) and the unit tests this change selects: the tests
of the components it touches and of the components that import them (`.github/scripts/components.py`). A change
to the core also runs the Rust checks, and a change to the docs runs `mkdocs build --strict`. A label asks for
more, or for less:

| Label | Effect |
|---|---|
| `run-lint-only` | Only lint, no tests (a comment, a typo). |
| `run-unit-test-ci-only` | The whole CPU suite instead of the selection. |
| `run-gpu-ci` | The whole CPU suite, then the GPU suite on a rented GPU (a change to a kernel, a captured graph, the arena, or a model's CUDA path). |
| `run-on-h100` | With `run-gpu-ci`: an H100, for code only Hopper runs. |

A new push runs CI again; removing a label stops what it started. The rules are in
`.github/scripts/resolve_ci_labels.py`.
