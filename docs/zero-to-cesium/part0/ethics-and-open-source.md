# Part 0.1 Coding ethics and open source

Welcome to zero-to-cesium. Before any code, here are the rules to keep when you write code in cesium, open a pull request or discuss a change. They sound like common sense, but each one comes from a concrete lesson. cesium is also a real-time inference engine: when a change is wrong, the user hears a stutter, a wrong word or a stretch of silence, so these rules are a little stricter than in most projects.

---

## Coding ethics

### 1. Own your code

The open-source community does not object to code written with AI; almost everyone uses it. There is one requirement: every line you submit, you have read yourself, and you know why it is written that way.

Writing 500 lines now takes 30 seconds, but a reviewer still needs an afternoon to understand those 500 lines and judge whether they are right. The cost of producing code has come down; the cost of reviewing it has not, and the difference lands on the maintainers. So before you open a pull request, ask yourself:

- What problem does this pull request solve, and is the motivation clear?
- What is the result, and how can someone else reproduce it?
- Which modules does it touch, what is the call chain, and how far does it reach?
- Point at any function: can I say what would happen if it were deleted?

If you cannot answer one of them, do not submit yet. Keep the pull request small: small enough that you understand all of it, and that a reviewer reads it quickly.

In cesium, owning your code has a concrete meaning as well: **each layer has its own oracle**. A change is checked in its own layer:

| What changed | What it is checked against |
|---|---|
| The scheduler, the arena, streams (`core/`) | Rust unit tests, then `pytest tests/core tests/engine` |
| A model file | transformers, diffusers or the vendor's own loop, token for token, on tiny random models built in the test |
| A fast kernel | its torch reference |
| A server (`server.py`, `api.py`, `calls.py`, `rtc.py`) | what the engine gives for the same request, and the contract of the API |

Layered oracles let an error be located. When a model's output is wrong, set `CESIUM_REFERENCE_KERNELS=1` so that every kernel is replaced by its torch reference, and run again: if the answer is now right, the kernel is wrong; if it is still wrong, the model is. Before you change a model file, add a case for it in `tests/models/`; when you change the scheduler, add a unit test for the scheduler. If you cannot say which oracle a change should be checked against, it probably crosses layers and should be split.

You do not have to work out by hand what to run. `scripts/check` reads what differs from `main` and runs what that has to pass: lint, then the tests of the components the change is in and of the components that import them. It first says how many components the change touches, which is how far it reaches. CONTRIBUTING.md has the table of components, what each imports and what tests it.

### 2. Write in your own words

Write issues, pull request descriptions and review replies in your own words; do not paste an AI's answer whole. The reason is the same as above: respect other people's time.

Compare these two replies:

> Thank you for the review! Your point is extremely valuable. On whether to enable batching for full duplex, I carried out an in-depth analysis. 1. Latency: batching makes some frames wait... 2. Throughput: batching reduces repeated reads of the weights... In summary, this is a reasonable trade-off, and I look forward to your further guidance...

> Tried it. With 64 calls, holding batches brought the batches in a frame's time from x to y, and late frames from a% to 0. The command and the trace are below.

The second says what it means at a glance. The first is typical AI slop: out of a hundred words, fewer than twenty carry anything, and the reader's trust in it drops accordingly, along with the suspicion that nobody has read the pull request either.

cesium asks one more thing of its writing: **its words have edges**. `docs/NAMING.md` in the repository lists the whole vocabulary: every name is either something done to a stream (open, append, close, truncate, read) or a quantity of a clock (time, rate, lead, deadline). A word borrowed from vLLM keeps vLLM's meaning. If a new concept cannot be said in these words, NAMING.md says to delete it rather than give it a new name. Commit messages are the same: the subject is `subsystem: what changed`, one sentence in lowercase, such as `sched: a window rolled back reads again from its input, on a stride` from the repository's history; the body says why.

### 3. Measure, then change

The first step of any performance work is to measure. The order is: measure, find the bottleneck, change, measure again, compare. Many people optimize a piece of code that takes 3% of the time; brought down to zero, the whole thing is only 3% faster. Before you start, answer: under a real load, how much of the time does the part I am about to change take? If you cannot answer, go and measure first; that hour can save two weeks.

cesium has its own way of measuring. `cesium bench <pipeline>` raises the load step by step and reports how many sessions a machine keeps **on time**, and where the time before the first position went. Part I chapter 6 covers these readings in detail. For now, remember two things:

1. The numbers in `bench/results/` are single runs, and differences under 10% are noise. "5% faster" is not enough to support a conclusion.
2. A real-time system is judged by its tail and by what is late, not by the mean. A change that lowers the mean latency and makes p99 worse is a step back for a call.

So a performance pull request carries at least three things: numbers from before and after the change, a command that reproduces them, and evidence of why it is faster, such as which part of the trace became shorter.

### 4. In short: what a first pull request should not be

1. A large pull request generated by AI that its author has not read, who cannot answer a question about any part of it.
2. A performance pull request without numbers or a command that reproduces them.
3. A special case for one model in the scheduler. cesium's rule is plain: the scheduler has no model-specific code; when a model needs something the scheduler cannot express, change the data structures, do not add a branch.
4. A stepper that allocates device memory itself. A stepper takes its weights and every session's state from the arena at bind time.
5. A fast kernel without a torch reference and a test comparing the two.
6. A design decision made without discussion: a new dependency, a new abstraction, a changed default.
7. Ten pull requests at once, none with a clear motivation.

A good first pull request is small and complete, solves an existing issue, and comes with its checks. The order is: understand first, then ask, then contribute. Someone who can first pin a problem down and write it up as a good issue can usually write a good pull request too.

---

## Open-source spirit

### One for all, all for one

Everything this course uses, PyTorch, Triton, FlashAttention, transformers, vLLM and SGLang, and the open weights you download, was left by other people for free. The default attitude of open source is simple: you benefit from what others left, and you leave what you make behind too.

For this course, that means: you will hit problems setting up an environment or running the mini cesium. Ten minutes spent writing a problem up clearly and posting it saves the next person hours. Contributions are not only code, either: documentation, reproducing a benchmark and helping someone locate an issue matter as much as writing a kernel. cesium's documentation is the site itself, and if any page in `docs/` is unclear, a change to it is welcome.

Taking part in open source for your résumé is fine in itself. The trouble is mixing up the means and the end, so that the goal becomes a count of pull requests instead of problems solved.

This lesson comes down to three points: respect other people's time, respect the technology, and own your code. Take them into the next lesson.
