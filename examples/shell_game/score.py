"""Score recorded answers against the simulator only after inference has ended."""

import argparse
import gzip
import json
import statistics
from pathlib import Path

from scene import FPS, ROUNDS, answer, timeline


def check(record, n, rate):
    rows = record["rows"]
    _, mid, _, end, reveal, _ = timeline(n)
    assert record["fps"] == rate and not record["initial"]
    assert [r["frame"] for r in rows] == [
        round(i * FPS / rate) for i in range(reveal) if round(i * FPS / rate) < reveal
    ]
    questions = [(i, row) for i, row in enumerate(rows) if row["query"] is not None]
    assert [r["query"] for _, r in questions] == [0, 1, 2]
    for (i, r), frame in zip(questions, (10, mid + 2, end + 2), strict=True):
        assert r["frame"] >= frame and rows[i - 1]["frame"] < frame
        assert r["ids"][-1] == 151671
        assert i / rate + r["token_ms"][-1] / 1000 < reveal / FPS
    assert all(0 <= r["sent_ms"] <= r["token_ms"][0] and len(r["ids"]) == len(r["token_ms"]) for r in rows)
    if not record["assisted"]:
        assert all(r["xy"] is None and r["slot"] is None for r in rows)
    return [r["text"] for _, r in questions]


def controls(data, rate):
    correct = [0, 0, 0]
    for initial in range(1, 7):
        record = data[f"start-{initial}-{rate}"]
        assert record["initial_slot"] == initial
        assert record["source_sha256"] == data[f"start-{initial}-26"]["source_sha256"]
        replies = check(record, 6, rate)
        for i, t in enumerate((0, *timeline(6)[1:4:2])):
            correct[i] += int(replies[i] == str(answer(6, t, initial)))
    return correct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    for n in ROUNDS:
        digests = set()
        for mode in ["raw", "assisted"]:
            for rate in (10, 26):
                record = json.loads((args.folder / f"{n}-{rate}-{mode}.json").read_text())
                assert record["assisted"] == (mode == "assisted")
                digests.add(record["source_sha256"])
                replies = check(record, n, rate)
                rows = record["rows"]
                delays = [r["token_ms"][-1] for r in rows if r["query"] is not None]
                late = sum(r["token_ms"][-1] > 1000 / rate for r in rows)
                print(n, mode, rate, replies, delays, "ms", late, "late of", len(rows))
        assert len(digests) == 1
    for mode in ("raw", "assisted"):
        path = args.folder / f"{mode}-controls"
        if path.is_dir():
            data = {f.stem: json.loads(f.read_text()) for f in path.glob("*.json")}
        else:
            with gzip.open(path.with_suffix(".json.gz"), "rt") as f:
                data = json.load(f)
        assert all(record["assisted"] == (mode == "assisted") for record in data.values())
        for rate in (10, 26):
            times = [
                r["token_ms"][-1]
                for record in data.values()
                if record["fps"] == rate
                for r in record["rows"]
                if r["query"] is not None
            ]
            print(mode, rate, "correct of six", controls(data, rate), "median ms", round(statistics.median(times), 2))


if __name__ == "__main__":
    main()
