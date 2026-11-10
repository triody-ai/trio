"""Attribution: where the time before a position went, node by node (docs/BENCH.md: 归因).

There is one scheduler and one clock, so the time from a session opening to a position leaving the engine is
cut into pieces that touch: a node computing, or a node waiting to be scheduled.  A node's wait for input is
the rows above it.  The pieces sum to the whole by construction, and a test holds them to it.
"""

from __future__ import annotations

from bisect import bisect_right


def attribute(journal, session: int, stream: str, pos: int = 0) -> dict:
    """{"total": seconds from open to the position leaving the engine, "nodes": {node: {"waiting", "computing"}}},
    nodes in pipeline order.  Walks back from the position: the step that made it, what that step waited for
    (the node's own step before, or the node upstream), and so on to the open."""
    opened, pipeline = next((ns, a[1]) for ns, name, a, _ in journal.inputs if name == "open" and a[0] == session)
    at = next(ns for ns, s, st, p, n in journal.outputs if s == session and st == stream and p <= pos < p + max(n, 1))
    names = journal.names()
    nodes = {n["name"]: n for n in pipeline["nodes"]}
    writer = {o: n["name"] for n in pipeline["nodes"] for o in n.get("outputs", ())}
    steps = {name: sorted((start, end) for stepper, sessions, _, start, end, _ in journal.steps
                          if names[stepper] == n["stepper"] and session in sessions) for name, n in nodes.items()}
    ends = {name: [e for _, e in s] for name, s in steps.items()}

    def last(node: str, by: int) -> tuple[int, int] | None:
        i = bisect_right(ends[node], by)
        return steps[node][i - 1] if i else None

    rows = {name: {"waiting": 0.0, "computing": 0.0} for name in nodes}
    node, t = writer[stream], at
    while node is not None:
        step = last(node, t)
        if step is None:
            rows[node]["waiting"] += (t - opened) / 1e9
            break
        start, end = step
        before = [(s[1], n) for n in [node] + [writer[i] for i in nodes[node].get("inputs", ()) if i in writer]
                  if (s := last(n, start if n != node else start - 1)) is not None]
        ready, nxt = max(before) if before else (opened, None)
        rows[node]["computing"] += (end - start) / 1e9
        rows[node]["waiting"] += (t - end + start - ready) / 1e9
        node, t = nxt, ready
    return {"total": (at - opened) / 1e9, "nodes": rows}


def table(a: dict, client: float | None = None) -> str:
    """The attribution as text; `client`: when the client saw the position, the rest being the wire and the server."""
    lines = [f"  {'':<12}{'waiting':>10}{'computing':>11}"]
    lines += [f"  {n:<12}{r['waiting'] * 1e3:>8.1f}ms{r['computing'] * 1e3:>9.1f}ms" for n, r in a["nodes"].items()
              if r["waiting"] or r["computing"]]
    if client is not None:
        lines.append(f"  {'wire':<12}{(client - a['total']) * 1e3:>8.1f}ms")
    return "\n".join(lines)
