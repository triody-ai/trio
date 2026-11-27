"""Attribution: where the time before a position went, node by node (plan/BENCH.md: Attribution).

There is one scheduler and one clock, so the time from a session opening to a position leaving the engine is
cut into pieces that touch: a node computing, or a node waiting to be scheduled.  A node's wait for input is
what the nodes upstream of it took.  Scheduling and computing sum to the whole, and a test holds them to it.
"""

from __future__ import annotations

from bisect import bisect_right


def attribute(journal, session: int, stream: str, pos: int = 0) -> dict:
    """{"total": seconds from open to the position leaving the engine, "nodes": {node: {"input", "scheduling",
    "computing"}}},
    nodes in pipeline order.  Walks back from the position: the step that made it, what that step waited for
    (the node's own step before, or the node upstream), and so on to the open."""
    opened, pipeline = next((ns, a[1]) for ns, name, a, _ in journal.inputs if name == "open" and a[0] == session)
    at = next(ns for ns, s, st, p, n in journal.outputs if s == session and st == stream and p <= pos < p + max(n, 1))
    names = journal.names()
    nodes = {n["name"]: n for n in pipeline["nodes"]}
    writer = {o: n["name"] for n in pipeline["nodes"] for o in n.get("outputs", ())}
    steps = {
        name: sorted(
            (start, end)
            for stepper, sessions, _, start, end, _ in journal.steps
            if names[stepper] == n["stepper"] and session in sessions
        )
        for name, n in nodes.items()
    }
    ends = {name: [e for _, e in s] for name, s in steps.items()}

    def last(node: str, by: int) -> int:
        """Which of the node's steps landed last by then: -1 if none had."""
        return bisect_right(ends[node], by) - 1

    rows = {name: {"input": 0.0, "scheduling": 0.0, "computing": 0.0} for name in nodes}
    node, t = writer[stream], at
    i = last(node, t)
    while True:
        if i < 0:
            rows[node]["scheduling"] += (t - opened) / 1e9
            break
        start, end = steps[node][i]
        # What the step waited for: the node's own step before it, or a node upstream landing.
        before = [(ends[node][i - 1], node, i - 1)] if i else []
        before += [
            (ends[n][k], n, k)
            for n in (writer[x] for x in nodes[node].get("inputs", ()) if x in writer)
            if (k := last(n, start)) >= 0
        ]
        ready, nxt, k = max(before) if before else (opened, None, -1)
        rows[node]["computing"] += (end - start) / 1e9
        rows[node]["scheduling"] += (t - end + start - ready) / 1e9
        if nxt is None:
            break
        node, t, i = nxt, ready, k

    def upstream(name: str) -> set[str]:
        above = {writer[i] for i in nodes[name].get("inputs", ()) if i in writer}
        return above.union(*(upstream(n) for n in above))

    for name, row in rows.items():
        row["input"] = sum(rows[n]["scheduling"] + rows[n]["computing"] for n in upstream(name))
    return {"total": (at - opened) / 1e9, "nodes": rows}


def stopping(journal) -> list[float]:
    """For every session cut off, how long the engine went on for it: from the abort or truncate reaching the
    scheduler to its last step landing.  0 when nothing of it was in flight.  The client cannot see this over
    HTTP (its truncate is hanging up), so the stop delay it reads is completed from here."""
    out = []
    for ns, name, a, _ in journal.inputs:
        if name in ("abort", "truncate"):
            ends = [end for _, sessions, _, start, end, _ in journal.steps if a[0] in sessions and start <= ns]
            out.append(max(0.0, (max(ends, default=ns) - ns) / 1e9))
    return out


def summary(journal) -> dict:
    """A run in a few numbers, from the engine's side: per stepper how many batches, how many rows each and how
    long they took; and for sessions the world feeds (a call), how long each position took from being given
    to its answer being made, position for position.  What the client saw, less this, is the server and the
    wire."""
    from collections import defaultdict

    from .ruler import spread

    names = journal.names()
    by = defaultdict(list)
    for stepper, sessions, _, start, end, _ in journal.steps:
        by[names[stepper]].append((len(sessions), (end - start) / 1e9))
    steppers = {
        n: {"batches": len(b), "rows": spread([float(r) for r, _ in b]), "seconds": spread([t for _, t in b])}
        for n, b in by.items()
    }
    given = defaultdict(list)  # session -> when each position it was given came
    for ns, name, a, _ in journal.inputs:
        if name == "append":
            given[a[0]] += [ns] * sum(n for _, n in a[2])
    made = defaultdict(dict)
    for ns, session, stream, pos, _ in journal.outputs:
        made[session, stream].setdefault(pos, ns)
    answers = {}
    for (session, stream), at in made.items():
        took = [(at[p] - t) / 1e9 for p, t in enumerate(given.get(session, ())) if p in at]
        if took:
            answers.setdefault(stream, []).extend(took)
    first = min((s for *_, s, _, _ in journal.steps), default=0)
    span = (max((e for *_, e, _ in journal.steps), default=0) - first) / 1e9
    # The steps that took twice their stepper's usual time, and whether the collector was running under them:
    # a stall is the model's, or the process stopping, and this is how to tell.
    usual = {n: s["seconds"]["p50"] for n, s in steppers.items()}
    pauses = getattr(journal, "pauses", [])
    slow = []
    for stepper, sessions, _, start, end, _ in journal.steps:
        took = (end - start) / 1e9
        if took > 2 * usual[names[stepper]] and len(sessions) > 1:
            under = sum(min(end, b) - max(start, a) for a, b, _ in pauses if a < end and b > start) / 1e9
            slow.append(
                {
                    "stepper": names[stepper],
                    "at": round((start - first) / 1e9, 3),
                    "seconds": round(took, 4),
                    "rows": len(sessions),
                    "collecting": round(under, 4),
                }
            )
    collected = {
        "pauses": len(pauses),
        "seconds": spread([(b - a) / 1e9 for a, b, _ in pauses]),
        "by_generation": {
            str(g): sum(1 for *_, x in pauses if x == g) for g in sorted({x for *_, x in pauses if x is not None})
        },
    }
    return {
        "seconds": span,
        "steppers": steppers,
        "given_to_made": {s: spread(t) for s, t in answers.items()},
        "slow": sorted(slow, key=lambda x: -x["seconds"])[:24],
        "slow_steps": len(slow),
        "collector": collected,
    }


def table(a: dict, client: float | None = None) -> str:
    """The attribution as text; `client`: when the client saw the position, the rest being the wire and the server."""
    ms = lambda x: f"{x * 1e3:>10.1f}ms"  # noqa: E731
    lines = [f"  {'':<12}{'input':>12}{'scheduling':>12}{'computing':>12}"]
    lines += [
        f"  {n:<12}{ms(r['input'])}{ms(r['scheduling'])}{ms(r['computing'])}"
        for n, r in a["nodes"].items()
        if r["scheduling"] or r["computing"]
    ]
    if client is not None:
        lines.append(f"  {'wire':<12}{ms(client - a['total'])}")
    return "\n".join(lines)
