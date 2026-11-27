# Benchmarks

This directory holds the benchmark scripts that are not part of the package,
the results they wrote (`results/`) and the runs kept for replay
(`journals/`). [results/README.md](results/README.md) lists every number
cesium claims in public, with the file it came from.

## `cesium bench`

`cesium bench <pipeline>` measures how many sessions one machine keeps on
time. It opens N sessions of a workload at once, records when every position
of every output arrives, and compares each arrival with the clock the
workload sets for that stream. It searches for the largest N at which every
session is on time (doubling, then bisecting, up to `--most`). Without
`--url` it starts the pipeline's server itself, with the defaults
`cesium serve` uses, and calls it over HTTP.

From the same records it also reports:

- **Capacity at three tolerances** (tight, target, loose): the most sessions
  with no position later than the tolerance.
- **Attribution**: where the first position's time went, per node (waiting
  for input, waiting to be scheduled, computing), and what the client saw.
- **Replay**: the engine's journal of the run, replayed through the
  scheduler on a CPU, predicts the capacity; the gap is the composition
  error.
- **The usual readings**: TTFT, TPOT, ITL, E2EL and, for audio, RTF, as
  `vllm bench serve` defines them.

Every reading is defined in [plan/BENCH.md](../plan/BENCH.md); the code is
`python/cesium/bench/`.

```bash
cesium bench llm                                          # search for capacity on this machine
cesium bench personaplex --levels 32,64,128 --repeats 2   # run these levels only, twice each
cesium bench llm --url http://localhost:8000              # a server already running
python -m cesium.bench.client --url http://host:8000 --model ...   # the client alone, against any engine's server
```

| Flag | What it does |
|---|---|
| `--workload` | a workload name from `python/cesium/bench/workloads/`, or a file; the pipeline's usual one if not given |
| `--url` | measure a server that is already running (any engine) instead of starting one |
| `--levels` | run these numbers of sessions instead of searching |
| `--most` | the largest number of sessions the search tries (default 256) |
| `--repeats` | run every level this many times; every run is written down |
| `--out` | write the result as JSON: the records, every reading, the workload's hash, the commit, the hardware |
| `--keep PATH` | keep the run for replay: the engine's journal at `PATH.journal` and its replay at `PATH.json` (see [journals/](journals/README.md)) |
| `--warmed` | the server at `--url` has already answered; send no warm-up session |
| `--unchecked` | skip the audits (repeated input, cache); for a run among several against one server |
| `--device` | the devices to serve on |

### Workloads

A workload is a JSON file: the inputs, when each session opens, and the clock
of every stream it reads. A clock says position p is due at
`start + p / rate`; the three tolerances say how late counts as late.

| Workload | Endpoint | Clock (start, rate, tolerances) | What it is |
|---|---|---|---|
| `chat` | completions | text: 1 s, 20 tokens/s, 0.25 / 0.5 / 1 s | questions answered in text; 128 tokens, greedy, `ignore_eos` |
| `spoken-chat` | chat | text as `chat`; audio: 2 s, 24 000 samples/s, 0.05 / 0.1 / 0.2 s | questions answered in text and speech |
| `speech` | speech | audio: 1 s, 24 000 samples/s, 0.05 / 0.1 / 0.2 s | text read aloud |
| `image` | images | image: 5 s, one position, 0.5 / 1 / 2 s | one picture for a class label |
| `barge-in` | completions | text as `chat` | every answer is cut off 2 s in; measures how fast the engine stops |
| `call` | realtime | audio: a frame every 80 ms, 40 / 80 / 160 ms | a full-duplex call of 30 s; the clock starts 15 s after the line opens; calls that open together share it |
| `call-spread` | realtime | as `call` | as `call`, each call opening at a moment of its own within 2 s |
| `call-hour` | realtime | as `call` | as `call-spread`, each call an hour long; run at a fixed `--levels` |

## Scripts

| Script | What it measures | Where its results go |
|---|---|---|
| `cesium bench`, `python -m cesium.bench.client` | the sessions a server keeps on time, as above | `--out` |
| `scripts/modal_gpu.py --bench <pipeline>` | `cesium bench` on a Modal GPU | `results/ruler/<pipeline>-<workload>-<hardware>.json` |
| `scripts/modal_personaplex.py::bench` | `cesium bench personaplex`, `cesium serve` in its own process | `results/ruler/personaplex-*.json` |
| `scripts/modal_personaplex.py::evaluate` | PersonaPlex with the engine in process: cesium against NVIDIA's loop, then N calls at once | `results/personaplex/` |
| `scripts/modal_cesium_compare.py` | Qwen3-Omni, cesium against vLLM-Omni on the same Modal cards, with both engines' clients | a Modal volume; the runs kept are in `results/qwen3-omni/` and `results/ruler/qwen3-omni-compare-*.json` |
| `scripts/modal_cesium_compare.py::personaplex` | PersonaPlex on vLLM-Omni, with its own duplex client and the ruler's `call` workloads (`scripts/vllm_omni_calls.py`) | `results/ruler/personaplex-<workload>-vllm-omni-*.json` |
| `scripts/modal_bench.py` | cesium or vLLM on the same Modal GPU, the same model, the `chat` workload at 1, 8, 32 and 64 sessions after a short warm-up | `results/<engine>-<gpu>-<model>.json` |
| `scripts/pod_bench.sh` | the same on a rented box | `results/<engine>-<gpu>-<model>.json` |
| `scripts/pod_cesium_compare.sh` | Qwen2.5-Omni, vLLM-Omni (as shipped, then with CUDA graphs) against cesium on one box, `spoken-chat` | `results/cesium-compare/` |
| `scripts/modal_h3.py` | MiniMax-H3: one video on one or four H200s, the scheduling scenarios, fl2va and ref2va, FastH3 | `results/h3/` |
| `bench/h3/urgent.py`, `bench/h3/mixed.py` | an urgent video behind a long one; short videos behind a long one (run by `scripts/modal_h3.py`) | `results/h3/urgent.json`, `results/h3/mixed.json` |
| `scripts/hpc_sglang_omni_minicpm.sh`, `scripts/sglang_omni_calls.py` | MiniCPM-o 4.5 calls on SGLang-Omni, with its own client, on NUS Hopper | `results/minicpm-o/sglang-omni/`, summarised in `results/minicpm-o/summary.json` |
| `scripts/hpc_minicpm_o_calls.sh`, `scripts/minicpm_o_calls.py` | MiniCPM-o 4.5 calls on cesium's engine, and the check against the vendor's loop (`scripts/minicpm_o_vendor.py`) | `results/minicpm-o/cesium/`, summarised in `results/minicpm-o/summary.json` |
| `scripts/accept.py` | a running server under production load: more calls than it holds, a second wave, `/metrics`, an hour of calls | printed; not committed |
| `bench/engine_bench.py` | offline engine throughput for N text sessions, no HTTP, with a breakdown by batch shape | printed |
| `bench/compare_hf.py` | the first layer where a stepper's forward diverges from transformers on a real checkpoint | printed |

Results written before the ruler existed (`results/cesium-compare/`,
`results/cesium-voices/`, `results/vllm-*.json` and
`results/cesium-NVIDIA-A40-*.json`) came from the old clients `load.py` and
`pipelines.py`, which the ruler replaced; they keep the old fields.

The H3 scenarios (`bench/h3/`) run the engine in process. `/v1/videos` now
takes a `deadline`, but these runs were not repeated through the server.
In them a clip is a position, and whether one was late is read with the
ruler's `on_time`, not with a definition of their own.

```bash
modal run scripts/modal_bench.py --engine cesium --gpu L4 --model Qwen/Qwen2.5-0.5B-Instruct
modal run scripts/modal_bench.py --engine vllm --gpu L4 --model Qwen/Qwen2.5-0.5B-Instruct
```

Numbers are from one run each unless a result says otherwise; treat
differences under 10% as noise.
