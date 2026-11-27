# Runs kept

A run kept here is one the schedulers after it are held to. `name.journal` is everything the engine told the
scheduler during the run, and when; `name.json` says where it was recorded and what its replay gives: at each
number of sessions, how many are on time at each grade of tolerance. `tests/bench` replays every one through
the scheduler as it is now, on a CPU, in seconds, and fails if a session that was on time is late.

```bash
cesium bench personaplex --levels 32,64,128 --keep bench/journals/personaplex-h100   # on the card
pytest tests/bench -k kept                                                           # anywhere, afterwards
```

A change that is meant to move a reading keeps the run again, or edits `on_time` in its `.json`: the line that
changed is in the pull request for whoever reads it.

A journal is replayed through the binding as it is now. One recorded before a change to what `open` or
`append` take cannot be, and is recorded again.

| Run | Recorded on | What it holds |
|---|---|---|
| `llm-tiny-cpu` | a CPU, a tiny random model | the scheduler's batching of 1, 4, 16 and 64 sessions of text; not a card's speed |
