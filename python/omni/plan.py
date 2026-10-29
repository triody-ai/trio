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


@dataclass
class Plan:
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    outputs: list[int] = field(default_factory=list)

    def add(self, name: str, stepper: str, kind: tuple) -> int:
        self.nodes.append(Node(name, stepper, kind))
        return len(self.nodes) - 1

    def connect(self, src: int, dst: int, window: int = 1 << 20) -> None:
        self.edges.append(Edge(src, dst, window))

    def node(self, name: str) -> int:
        return next(i for i, n in enumerate(self.nodes) if n.name == name)

    def to_dict(self) -> dict:
        return {
            "nodes": [{"name": n.name, "stepper": n.stepper, "kind": n.kind, "device": n.device} for n in self.nodes],
            "edges": [{"from": e.src, "to": e.dst, "window": e.window} for e in self.edges],
            "outputs": list(self.outputs),
        }

    def explain(self) -> str:
        lines = []
        for i, n in enumerate(self.nodes):
            kind = n.kind[0] + ("" if len(n.kind) == 1 else str(n.kind[1:]))
            out = " -> client" if i in self.outputs else ""
            lines.append(f"[{i}] {n.name}: {n.stepper} {kind} @device{n.device}{out}")
        for e in self.edges:
            lines.append(f"    {self.nodes[e.src].name} -> {self.nodes[e.dst].name} window={e.window}")
        return "\n".join(lines)


def llm(stepper: str) -> Plan:
    """One autoregressive model, tokens in, tokens out."""
    p = Plan()
    n = p.add("lm", stepper, ("ar",))
    p.outputs.append(n)
    return p


def speech(lm: str, codec: str, stride: int, lookback: int, window: int) -> Plan:
    """An autoregressive model producing codec tokens, decoded to audio."""
    p = Plan()
    a = p.add("lm", lm, ("ar",))
    c = p.add("codec", codec, ("map", stride, lookback))
    p.connect(a, c, window)
    p.outputs.append(c)
    return p


def orpheus(lm: str = "lm", codes: str = "codes", codec: str = "snac", window: int = 7 * 8) -> Plan:
    """Orpheus: LLM -> audio-token filter -> SNAC, seven tokens per frame, three frames of lookback."""
    p = Plan()
    a = p.add("lm", lm, ("ar",))
    f = p.add("codes", codes, ("map", 1, 0))
    c = p.add("codec", codec, ("map", 7, 21))
    p.connect(a, f, window)
    p.connect(f, c, window)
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
