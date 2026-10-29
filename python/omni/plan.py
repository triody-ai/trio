"""Plans: the graph a request runs on, as plain data."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Node:
    name: str
    stepper: str
    kind: tuple
    device: int = 0


@dataclass
class Edge:
    src: int
    dst: int
    window: int = 1 << 20
    #: (start_ns, positions per second, lead_ns): deadlines for the consumer's output.
    clock: tuple[int, float, int] | None = None


@dataclass
class Plan:
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    outputs: list[int] = field(default_factory=list)

    def add(self, name: str, stepper: str, kind: tuple) -> int:
        self.nodes.append(Node(name, stepper, kind))
        return len(self.nodes) - 1

    def connect(self, src: int, dst: int, window: int = 1 << 20, clock=None) -> None:
        self.edges.append(Edge(src, dst, window, clock))

    def to_dict(self) -> dict:
        return {
            "nodes": [{"name": n.name, "stepper": n.stepper, "kind": n.kind, "device": n.device} for n in self.nodes],
            "edges": [{"from": e.src, "to": e.dst, "window": e.window, "clock": e.clock} for e in self.edges],
            "outputs": list(self.outputs),
        }

    def explain(self) -> str:
        lines = []
        for i, n in enumerate(self.nodes):
            kind = n.kind[0] + ("" if len(n.kind) == 1 else str(n.kind[1:]))
            out = " -> client" if i in self.outputs else ""
            lines.append(f"[{i}] {n.name}: {n.stepper} {kind} @device{n.device}{out}")
        for e in self.edges:
            clock = f" clock(rate={e.clock[1]})" if e.clock else ""
            lines.append(f"    {self.nodes[e.src].name} -> {self.nodes[e.dst].name} window={e.window}{clock}")
        return "\n".join(lines)


def llm(stepper: str) -> Plan:
    """One autoregressive model, tokens in, tokens out."""
    p = Plan()
    n = p.add("lm", stepper, ("ar",))
    p.outputs.append(n)
    return p


def speech(lm: str, codec: str, stride: int, lookback: int, window: int, clock=None) -> Plan:
    """An autoregressive model producing codec tokens, decoded to audio."""
    p = Plan()
    a = p.add("lm", lm, ("ar",))
    c = p.add("codec", codec, ("map", stride, lookback))
    p.connect(a, c, window, clock)
    p.outputs.append(c)
    return p


def diffusion(stepper: str, steps: int, decoder: str | None = None) -> Plan:
    """Iterative denoising, optionally followed by a one-shot decoder (VAE)."""
    p = Plan()
    d = p.add("denoise", stepper, ("diffusion", steps))
    if decoder is None:
        p.outputs.append(d)
    else:
        v = p.add("decode", decoder, ("map", 1, 0))
        p.connect(d, v, 4)
        p.outputs.append(v)
    return p
