# Kept runs

A kept run is a recorded benchmark run that every later version of the
scheduler is tested against. Each run is two files:

| File | What it holds |
|---|---|
| `name.journal` | everything the engine told the scheduler during the run, and when |
| `name.json` | where the run was recorded, and what its replay gives: for each number of sessions, how many were on time at each of the three tolerances |

`tests/bench` replays every kept run through the current scheduler, on a
CPU, in seconds. The test fails if a session that was on time in the kept
replay is now late.

```bash
cesium bench personaplex --levels 32,64,128 --keep bench/journals/personaplex-h100   # record, on the card
pytest tests/bench -k kept                                                           # replay, anywhere
```

A change that is meant to move a reading either records the run again or
edits `on_time` in its `.json`, so the changed line shows in the pull
request.

A journal is replayed through the current binding. A journal recorded
before a change to what `open` or `append` take cannot be replayed, and has
to be recorded again.

| Run | Recorded on | What it tests |
|---|---|---|
| `llm-tiny-cpu` | a CPU, a tiny random model | the scheduler's batching of 1, 4, 16 and 64 text sessions; not a card's speed |
