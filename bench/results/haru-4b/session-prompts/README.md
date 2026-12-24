# Haru-4B with 256 distinct characters and voices

On one H200, 16 groups of 16 calls started at intervals of 2/7.5 seconds. Each call
ran for 16 seconds. The last group dialled four seconds after the first. Timing
includes the initial message, reference handling, independent prefill and first
response in the five-second ringing gate. Both caller and server ran on the same host.

| One worker, separate queues | Result |
| --- | ---: |
| GoodCall at 133.33 ms | 256/256 |
| Latest pickup to earliest hang-up | 12.0202 s |
| Common interval of measured audio arrivals | 11.7348 s |
| Longest dial to pickup | 93.8 ms |
| Median / worst per-call p99 | 49.0 / 52.4 ms |
| Measured responses over one frame | 0 / 30,464 |
| Caller send lateness p99 / p99.9 | 1.2 / 1.4 ms |

Each call sent 120 paced packets and received 119 counted responses by hang-up.
The standard reader permits up to four outstanding frames. There were no missing
call records. This single short run measures timing. Voice fidelity, long calls and
steady-state random arrivals require separate evaluation.

An earlier two-worker experiment passed 256/256 with the same groups, then stalled
at 256 simultaneous starts with zero pickups. We interrupted a subsequent attempt
on that stalled server. After a restart we routed both queues through one GPU worker
and measured the grouped run above. Simultaneous starts remain untested with this
configuration. Subsequent removal of the unused worker, cancellation handling and
individual dispatch of long native prefills were tested locally only.

## Rescore

From this directory with Trio installed, use the standard GoodCall reader. The worker
logs are concatenated in filename order and gzip compressed. The event loop records
and arrival table are unchanged.

```sh
python - <<'PY'
from pathlib import Path
from trio_engine.bench.goodcall import attainment, pct, read_run

r = read_run(Path("runs/custom-256-isolated"))
assert r["caller"]["ok"] and r["missing"] == 0
calls = r["calls"]
n = r["meta"]["table"]["measured"]
p99 = [1000 * c["p99"] for c in calls]
print(round(n * attainment(r, 1 / 7.5)), "/", n)
print("Median and worst p99 in ms", pct(p99, .5), max(p99))
print("Longest ring in ms", 1000 * max(c["rang"] for c in calls))
PY
```

## Replay

Use the [parent setup](../README.md#measurement), including the same microphone WAV,
Haru revision and BF16 weights. Use the `split` server command with `--session-prompts`
added. Start a fresh server with 640 slots, 1024 positions and a 0.3 ms frame wait.

The [manifest](manifest.json) maps each call index to a character, source recording,
speaker and WAV digest. References use the first three seconds of 256 different speakers
from [LibriSpeech](https://www.openslr.org/12/) by V. Panayotov, G. Chen, D. Povey and
S. Khudanpur ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), resampled
to 24 kHz PCM16. Supply the extracted dev-clean, test-clean, dev-other, test-other and
train-clean-100 splits under `/data/LibriSpeech`. Audio is excluded from the repository.

The caller wrapper changes only the greeting by call index. The global persona field in
`run.json` is empty. The actual initial messages include both instructions and an inline
WAV. All 256 prompts fit the graph, at 33–41 positions after trimming and tokenization.

```sh
python replay.py --prepare /data
python replay.py --wire trio-haru --table runs/custom-256-isolated.json \
  --url ws://127.0.0.1:9000/v1/realtime --clip jfk.wav --out rerun \
  --drain 2 --lead 2 --per-worker 18 --note config=custom --note wave=16 \
  --note gap=0.26666666666666666
```
