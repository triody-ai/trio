"""`cesium bench <pipeline>`: one machine's capacity, why, and the old numbers, from one command (plan/BENCH.md: 第一眼).

Starts the server as `cesium serve` would, with its defaults and nothing else, and measures it from outside over
real HTTP.  The engine's journal explains the result (attribution) and predicts it (replay); neither decides it.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import statistics
import subprocess
import threading
import time
import uuid
from pathlib import Path

import httpx

from .. import catalog
from . import ruler
from .client import Run, drive
from .workload import Workload


def serve(server, port: int):
    """The real HTTP server on a thread: an in-process transport buffers bodies and would hide streaming."""
    import uvicorn

    from ..api import create_app

    http = uvicorn.Server(uvicorn.Config(create_app(server), host="127.0.0.1", port=port, log_level="warning"))
    http.thread = threading.Thread(target=http.run, daemon=True)
    http.thread.start()
    for _ in range(300):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                return http
        except httpx.HTTPError:
            time.sleep(0.1)
    raise RuntimeError("server did not come up")


def hardware() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return f"{torch.cuda.device_count()}x {torch.cuda.get_device_name(0)}"
    except ImportError:
        pass
    return platform.processor() or platform.machine()


def commit() -> str | None:
    """The commit measured: the checkout's, or CESIUM_COMMIT where the code was copied without its history."""
    if os.environ.get("CESIUM_COMMIT"):
        return os.environ["CESIUM_COMMIT"]
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def dump(result: dict) -> str:
    """The result as a file: readable down to the records, which are a line each."""
    head = json.dumps({k: v for k, v in result.items() if k != "records"}, indent=1)
    records = ",\n".join(json.dumps(r, separators=(",", ":")) for r in result["records"])
    return f'{head[:-2]},\n "records": [\n{records}\n]}}\n'


def search(level, most: int) -> list[tuple[int, list[int]]]:
    """Capacity by doubling, then bisection: `level(n)` is how many of n sessions were on time, per grade.  The
    middle grade steers; every run is kept, so the other grades are read from the same runs."""
    runs = []
    full = lambda n: (runs.append((n, level(n))), runs[-1][1][1] == n)[1]  # noqa: E731
    lo, n = 0, 1
    while n <= most and full(n):
        lo, n = n, n * 2
    hi = min(n, most + 1)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if full(mid) else (lo, mid)
    return sorted(runs)


def engine_clocks(journal, w: Workload) -> dict[str, ruler.Clock]:
    """The workload's clocks by the engine's names for the streams: `thinker.text` is the client's `text`."""
    named = dict(w.engine)
    client = lambda s: named.get(s, s.rsplit(".", 1)[-1])  # noqa: E731
    return {s: w.clocks[client(s)] for _, _, s, _, _ in journal.outputs if client(s) in w.clocks}


def bench(
    pipeline: str,
    model: str | None = None,
    device: str = "cuda",
    workload: str | None = None,
    url: str | None = None,
    most: int = 256,
    repeats: int = 1,
    out: str | None = None,
    port: int = 8765,
    say=print,
    journal: dict | None = None,
    server=None,
    levels: list[int] | None = None,
    warm: bool = True,
    check: bool = True,
    keep_as: str | None = None,
    **serve_args,
) -> dict:
    """`serve_args`: the server's, for tests on a CPU; `cesium bench` passes none, so what is measured is what `cesium serve`
    gives; or `server`, one already made.  `journal`: a dict to leave the engine's journal in.  `keep_as`: where to
    keep the run for later schedulers to be held to (`replay.keep`)."""
    row = catalog.BY[pipeline]  # the workload and the model a pipeline is measured with when none is named
    w = Workload.load(workload or row.workload)
    model = model or row.model
    nonce = uuid.uuid4().hex
    http = None
    remote = url is not None
    keep, journal = journal, None
    t0 = time.perf_counter()
    if url is None:
        from ..server import Server

        server = server or Server(model, device, pipeline=pipeline, **serve_args)
        server.start()
        server.warm()
        http = serve(server, port)
        url = f"http://127.0.0.1:{port}"
        # One session nobody counts: the wire's first request pays for imports and routes, not for the engine.
        asyncio.run(drive(url, model, w, w.sessions(1, f"{nonce}/warm")))
        journal = server.engine.core
        journal.start()
    else:
        if warm:
            asyncio.run(drive(url, model, w, w.sessions(1, f"{nonce}/warm")))
        httpx.get(f"{url}/journal", timeout=30)  # a fresh page, if it keeps one
    startup = time.perf_counter() - t0
    kept: dict[int, Run] = {}
    values: dict[int, list] = {}
    lags: dict[int, dict] = {}
    lates: dict[int, list] = {}
    engines: dict[int, dict] = {}

    def level(n: int) -> list[int]:
        """`n` sessions, `repeats` times: per grade, the median count on time.  Every count is kept."""
        counts = []
        for k in range(repeats):
            run = asyncio.run(drive(url, model, w, w.sessions(n, f"{nonce}/{n}/{k}")))
            counts.append(ruler.on_time(run.records, w.clocks, n))
            kept.setdefault(n, run)
            lates.setdefault(n, []).append(
                {
                    "lateness": ruler.spread(ruler.lateness(run.records, w.clocks)),
                    "late": ruler.late(run.records, w.clocks),
                    "failed": len(run.failed),
                }
            )
            late = ruler.spread(ruler.lateness(run.records, w.clocks))
            try:  # a cesium server that keeps a journal says what its engine did meanwhile
                r = httpx.get(f"{url}/journal", timeout=30) if remote else None
                if r is not None and r.status_code == 200 and r.json():
                    engines[n] = r.json()
            except httpx.HTTPError:
                pass
            if run.lag:  # the ruler's own lateness: lateness under this is the client's, not the engine's
                lags[n] = ruler.spread(run.lag)
            say(
                f"  {n} sessions: {counts[-1]} on time, {len(run.failed)} failed, lateness p50 {late['p50']} p99 {late['p99']} max {late['max']}"
                + (f", client lag p99 {lags[n]['p99']}" if n in lags else "")
                + (f" ({next(iter(run.failed.values()))})" if run.failed else "")
            )
        values[n] = counts
        return [int(statistics.median(c[g] for c in counts)) for g in range(3)]

    try:
        runs = sorted((n, level(n)) for n in levels) if levels else search(level, most)
        cap = ruler.capacity(runs)
        at = cap[1] if cap[1] in kept else min(kept)  # the run the readings are of: the most sessions all on time
        result = {
            "pipeline": pipeline,
            "model": model,
            "hardware": hardware(),
            "commit": commit(),
            "workload": {"name": w.name, "hash": w.hash, "nonce": nonce},
            "capacity": dict(zip(("tight", "target", "loose"), cap)),
            "runs": [
                {
                    "sessions": n,
                    "on_time": ok,
                    "repeats": values[n],
                    "lateness": lates[n][0]["lateness"],
                    "late": lates[n][0]["late"],
                    "each": lates[n],
                }
                | ({"client_lag": lags[n]} if n in lags else {})
                | ({"engine": engines[n]} if n in engines else {})
                for n, ok in runs
            ],
            "n": repeats,
            "readings": ruler.read(kept[at].records, w.clocks, at, kept[at].truncated),
            "failed": {n: r.failed for n, r in kept.items() if r.failed},
            "audit": audit(url, model, w, nonce, kept[min(kept)]) if check else None,
            "budget": {"startup_s": round(startup, 2)},
            "records": [r.json() for r in kept[at].records],
        }
        say(f"{model} · {result['hardware']} · {cap[1]} sessions on time ({w.name}; {cap[0]} tight, {cap[2]} loose)")
        if journal is not None:
            journal.stop()
            if keep is not None:
                keep["journal"] = journal
            result |= explain(journal, w, kept[1], runs, cap, say)
            if keep_as is not None:
                from .replay import keep as keep_run

                recorded = {k: result[k] for k in ("pipeline", "model", "hardware", "commit", "workload")}
                levels = [n for n, _ in runs]
                keep_run(journal, engine_clocks(journal, w), levels, w.stagger, keep_as, recorded)
                say(f"  kept at {keep_as}.journal: what its replay gives is in {keep_as}.json")
            result["engine"] = {"device": device, **{k: str(v) for k, v in serve_args.items()}}
        for stream, d in result["readings"]["streams"].items():
            ms = lambda x: "-" if x is None else f"{x * 1e3:.0f}ms"  # noqa: E731
            say(
                f"  {stream}: TTFT {ms(d['ttft']['p50'])} (p99 {ms(d['ttft']['p99'])}) · TPOT {ms(d['tpot']['p50'])} · "
                f"E2EL {ms(d['e2el']['p50'])}"
                + (f" · RTF {d['rtf']['p50']:.2f}" if d.get("rtf", {}).get("p50") else "")
                + f"   at {at} sessions"
            )
        if out:
            Path(out).write_text(dump(result))
        return result
    finally:
        if http is not None:
            http.should_exit = True
            http.thread.join(timeout=30)  # until the port is free: the next bench in this process takes the same one
            server.close()


def audit(url: str, model: str, w: Workload, nonce: str, first: Run) -> dict:
    """Two checks nobody should pass by accident (plan/BENCH.md: 尺子不能被改).  The lone session's input sent
    again, mark and all: what it says must be what it said (a run under load may not answer differently), and
    it may not come back faster than the workload tolerates (a cache that remembers the benchmark)."""
    again = asyncio.run(drive(url, model, w, w.sessions(1, f"{nonce}/1/0")))
    stream = next(iter(w.clocks))
    a, b = ([r for r in run.records if r.stream == stream] for run in (first, again))
    speedup = ruler.ttft(b) / ruler.ttft(a) if a and b else None
    greedy = w.request.get("temperature") == 0 and w.truncate is None
    return {
        "same_output": first.text.get(0) == again.text.get(0) if greedy else None,
        "repeat_ttft_ratio": speedup,
        "cache_ok": speedup is None or speedup >= w.audit,
    }


def explain(journal, w: Workload, lone: Run, runs: list, cap: list[int], say) -> dict:
    """What the engine's own clock adds: where the lone session's first positions went, the capacity a replay
    of the layers' numbers predicts, and how far that is from the one measured."""
    from .explain import attribute, table
    from .replay import fit, replay

    clocks = engine_clocks(journal, w)
    first = next(a[0] for _, name, a, _ in journal.inputs if name == "open")
    attribution = {}
    for stream in clocks:
        a = attribute(journal, first, stream)
        seen = next(
            (r.t for r in lone.records if r.stream == dict(w.engine).get(stream, stream.rsplit(".", 1)[-1])), None
        )
        attribution[stream] = a | {"client": seen}
        say(f"first of {stream}: {(seen or a['total']) * 1e3:.0f}ms\n{table(a, seen)}")
    predicted = ruler.capacity(
        [(n, ruler.on_time(replay(journal, n, pattern=1, stagger=w.stagger), clocks, n)) for n, _ in runs]
    )
    error = ruler.composition_error(predicted[1], cap[1])
    say(f"  replay predicts {predicted[1]} sessions" + ("" if error is None else f" (composition error {error:.0%})"))
    names = journal.names()
    cost = {names[s]: dict(zip(("batch_s", "row_s", "token_s"), map(float, c))) for s, c in fit(journal).items()}
    for name, c in cost.items():  # a stepper alone: what to read before and after a change to one
        say(
            f"  a batch of {name}: {c['batch_s'] * 1e3:.2f}ms + {c['row_s'] * 1e3:.3f}ms a row "
            f"+ {c['token_s'] * 1e6:.1f}us a token"
        )
    if w.truncate is not None:
        from .explain import stopping

        attribution["stopping"] = ruler.spread(stopping(journal))
        say(
            f"  cut off, the engine ran on for {(attribution['stopping']['p50'] or 0) * 1e3:.1f}ms (p99 {(attribution['stopping']['p99'] or 0) * 1e3:.1f}ms)"
        )
    return {
        "attribution": attribution,
        "predicted": dict(zip(("tight", "target", "loose"), predicted)),
        "composition_error": error,
        "cost": cost,
        "least_free_chunks": journal.least_free,
    }
