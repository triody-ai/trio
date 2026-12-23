"""Recompute absolute decision deadlines and audio coverage from the client traces."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median

from trio_engine.bench import goodcall


def ms(seconds):
    return f"{1000 * median(seconds):.1f}" if seconds else "-"


def summarize(path):
    run = goodcall.read_run(path)
    timing = run["caller"]
    calls = [c for c in run["calls"] if c["measured"]]
    n = run["meta"]["table"]["measured"]
    meta = run["meta"]
    name = Path(meta["table"]["path"]).name
    here = Path(__file__).parent
    source = here / name if name == "6b.json" else here.parent / "a100" / "tables" / name
    table = json.loads(source.read_text())
    if meta["exit"] != [0, 0] or not timing["ok"] or n != sum(row[2] for row in table["calls"]):
        raise ValueError(f"invalid caller run: {path}")
    if ("-mix-" in path.name) != (Path(meta["clip"]).name == "mix") or path.name.split("-")[-1] != Path(name).stem:
        raise ValueError(f"unexpected workload: {path}")
    if meta["packet"] != 1280 or meta["voice"] != "serena" or meta["persona"] or meta["workers"] != 2:
        raise ValueError(f"unmatched configuration: {path}")
    seen = set()
    audio, first, length = set(), [], []
    for f in path.glob("calls-*.jsonl*"):
        with (gzip.open if f.suffix == ".gz" else open)(f, "rt") as lines:
            for c in map(json.loads, lines):
                index = c["call"]
                at, seconds, measured = table["calls"][index]
                if index in seen or (at, seconds, measured) != (c["at"], c["seconds"], c["measured"]):
                    raise ValueError(f"unexpected call {index} in {path}")
                if measured and len(c["sends"]) != int(seconds * 16000) // 1280:
                    raise ValueError(f"truncated input in {path}, call {index}")
                seen.add(index)
                unit_ids = [unit for unit, _ in c["units"]]
                if len(unit_ids) > len(c["sends"]) or unit_ids != list(range(len(unit_ids))):
                    raise ValueError(f"unexpected receipts in {path}, call {index}")
                if c["measured"] and c["audio"]:
                    audio.add(c["call"])
                    first.append(c["audio"][0][0] - c["picked"])
                    length.append(sum(v for _, v in c["audio"]) / 48000)
    if len(seen) != len(table["calls"]):
        raise ValueError(f"incomplete input table in {path}")
    whole = [c for c in calls if c["whole"] and not c["error"]]
    print(
        path.name,
        timing["ok"],
        timing["p99_ms"],
        timing["p999_ms"],
        n,
        len(whole),
        len(audio),
        ms([c["rang"] for c in calls if c["in"]]),
        ms([c["p99"] for c in whole]),
        ms(first),
        ms(length),
        *(round(n * goodcall.attainment(run, b / 1000)) for b in (80, 145, 200, 400)),
        *(
            sum(c["call"] in audio and c["rang"] <= goodcall.RING_S and c["p99"] <= b for c in whole)
            for b in (0.145, 0.200, 0.400)
        ),
    )

    return {c["call"]: c["p99"] for c in whole}


def paired(results):
    print("base trio common_count base_p99_ms trio_p99_ms ratio_of_medians")
    for name, baseline in results.items():
        if name.startswith("trio-"):
            continue
        suffix = name.split("-", 1)[1]
        for other in ("trio-" + suffix, "trio-full-" + suffix):
            if other not in results:
                continue
            trio = results[other]
            common = trio.keys() & baseline.keys()
            if common:
                a = [baseline[k] for k in common]
                b = [trio[k] for k in common]
                print(name, other, len(common), ms(a), ms(b), f"{median(a) / median(b):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="?", type=Path, default=Path(__file__).with_name("runs"))
    args = parser.parse_args()
    print(
        "run paced send99 send999 calls whole pcm pickup p99 first_pcm pcm_ms <=80 <=145 <=200 <=400 <=145+pcm <=200+pcm <=400+pcm"
    )
    results = {}
    for folder in sorted(args.runs.glob("*")):
        if folder.is_dir():
            results[folder.name] = summarize(folder)
    if not results:
        parser.error("no runs found")
    paired(results)
