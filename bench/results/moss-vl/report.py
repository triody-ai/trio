"""Check and summarize two compare.py runs using only the standard library."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import mean, median, quantiles


def load(path):
    if path.is_dir():
        return {p.stem: json.loads(p.read_text()) for p in sorted(path.glob("*.json"))}
    with gzip.open(path, "rt") as f:
        return json.load(f)


def check(a, b):
    assert a.keys() == b.keys(), "unpaired evidence"
    env, other = a["environment"], b["environment"]
    for key in ["gpu", "torch"]:
        assert env[key] == other[key], key
    for key in ["checkpoint", "fps", "duration", "trials", "repeats"]:
        assert env["args"][key] == other["args"][key], key
    assert env["args"]["backend"] == "so" and other["args"]["backend"] == "trio"
    if env["args"].get("probe"):
        assert other["args"]["probe"]
        for key in ("probe-971", "probe-1681", "probe-control"):
            assert a[key]["digest"] == b[key]["digest"] and a[key]["flashes"] == b[key]["flashes"]
            for run in [a[key], b[key]]:
                assert [row["i"] for row in run["frames"]] == list(range(288))
                assert all(row["ids"][-1] == 151671 for row in run["frames"])
        return {}
    assert len(a["fixed"]) == len(b["fixed"]) == env["args"]["repeats"]
    for run in a["fixed"] + b["fixed"]:
        assert run["signature"] == a["fixed"][0]["signature"]
        assert len(run["frame_seconds"]) == 8 and len(run["decode_intervals"]) == 63
    tasks = {}
    for i in range(4):
        x, y = a[f"task-{i}"], b[f"task-{i}"]
        assert x["case_id"] == y["case_id"] and x["input_ok"] and x["kv_recovered"]
        assert len(y["ends"]) == len(x["processed_events"]) + 1
        tasks[x["case_id"]] = dict(
            so=x["task_check"]["status"],
            trio=y["task_check"]["status"],
            identical=x["token_ids"] == y["token_ids"],
            tokens=len(y["token_ids"]),
        )
    for fps in env["args"]["fps"]:
        for i in range(env["args"]["trials"]):
            key = f"pulse-{fps}-{i}"
            assert a[key]["digest"] == b[key]["digest"]
            count = round(fps * env["args"]["duration"])
            for r in [a[key], b[key]]:
                assert [f["i"] for f in r["frames"]] == list(range(count))
                assert all(f["ids"][-1] == 151671 for f in r["frames"])
    return tasks


def fixed(runs):
    columns = {}
    for field in ("frame_seconds", "prompt_ttft_seconds", "decode_intervals"):
        xs = [x * 1000 for r in runs for x in (r[field] if isinstance(r[field], list) else [r[field]])]
        columns[field] = dict(mean_ms=mean(xs), p95_ms=quantiles(xs, n=20, method="inclusive")[18], n=len(xs))
    return columns


def pulse(run):
    rows, fps = run["frames"], run["fps"]
    expected = len(run.get("flashes", [1, 2, 3]))
    # Match at most one answer per sampled red interval. Count repeated or off-colour answers too.
    matched = False
    hits = wrong = 0
    reactions = []
    for row in rows:
        if not row["red"]:
            matched = False
        if answer := row["text"].strip():
            if row["red"] and not matched and answer.casefold() == "red":
                hits += 1
                reactions.append(1000 * row["elapsed"])
                matched = True
            else:
                wrong += 1
    late = sum(x["elapsed"] > 1 / fps for x in rows)
    assert late == run["late"]
    return dict(
        frames=len(rows),
        hits=hits,
        response_ms=reactions,
        wrong=wrong,
        late=late,
        p95_ms=1000 * run["p95"],
        last_ms=1000 * rows[-1]["elapsed"],
        passed=hits == expected and not wrong and late <= 0.05 * len(rows) and rows[-1]["elapsed"] <= 1 / fps,
    )


def results(data):
    args = data["environment"]["args"]
    if args.get("probe"):
        probes = {}
        for key, run in data.items():
            if not key.startswith("probe-"):
                continue
            # Completion including sampling delay, queueing and generation through silence.
            times = []
            for onset, duration in run["flashes"]:
                hits = [
                    r
                    for r in run["frames"]
                    if onset <= r["i"] / 24 < onset + duration and r["text"].strip().casefold() == "red"
                ]
                times.append(1000 * (hits[0]["i"] / 24 + hits[0]["elapsed"] - onset) if hits else None)
            probes[key] = dict(pulse(run), from_onset_ms=times)
        matched = [t for run in probes.values() for t in run["from_onset_ms"] if t is not None]
        if len(matched) >= 2:
            probes["correct_events"] = dict(
                count=len(matched),
                median_ms=median(matched),
                p95_ms=quantiles(matched, n=20, method="inclusive")[18],
                max_ms=max(matched),
            )
        return probes
    rates = {}
    for fps in args["fps"]:
        trials = [pulse(data[f"pulse-{fps}-{i}"]) for i in range(args["trials"])]
        rates[fps] = dict(passed=all(t["passed"] for t in trials), trials=trials)
    return dict(fixed=fixed(data["fixed"]), rates=rates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("so", type=Path)
    parser.add_argument("trio", type=Path)
    parser.add_argument("--archive", type=Path, help="write both sets of raw measurements here")
    args = parser.parse_args()
    a, b = load(args.so), load(args.trio)
    tasks = check(a, b)
    if args.archive:
        args.archive.mkdir(exist_ok=True, parents=True)
        for name, data in [("so", a), ("trio", b)]:
            raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
            (args.archive / f"{name}.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    print(json.dumps(dict(tasks=tasks, so=results(a), trio=results(b)), indent=2))


if __name__ == "__main__":
    main()
