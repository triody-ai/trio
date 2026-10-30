"""Plans: the graph a request runs on, as plain data."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Node:
    name: str
    stepper: str
    kind: tuple
    device: int = 0
    #: Output streams: port 0 is the main output, further ports carry what the stepper adds.
    ports: int = 1


@dataclass
class Edge:
    src: int
    dst: int
    window: int = 1 << 20
    from_port: int = 0


@dataclass
class Plan:
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    outputs: list[int] = field(default_factory=list)

    def add(self, name: str, stepper: str, kind: tuple, ports: int = 1) -> int:
        self.nodes.append(Node(name, stepper, kind, ports=ports))
        return len(self.nodes) - 1

    def connect(self, src: int, dst: int, window: int = 1 << 20, from_port: int = 0) -> None:
        self.edges.append(Edge(src, dst, window, from_port))

    def node(self, name: str) -> int:
        return next(i for i, n in enumerate(self.nodes) if n.name == name)

    def to_dict(self) -> dict:
        return {
            "nodes": [{"name": n.name, "stepper": n.stepper, "kind": n.kind, "device": n.device, "ports": n.ports} for n in self.nodes],
            "edges": [{"from": e.src, "from_port": e.from_port, "to": e.dst, "window": e.window} for e in self.edges],
            "outputs": list(self.outputs),
        }

    def explain(self) -> str:
        lines = []
        for i, n in enumerate(self.nodes):
            kind = n.kind[0] + ("" if len(n.kind) == 1 else str(n.kind[1:]))
            out = " -> client" if i in self.outputs else ""
            who = n.stepper or "given"
            lines.append(f"[{i}] {n.name}: {who} {kind} @device{n.device}{out}")
        for e in self.edges:
            port = f":{e.from_port}" if e.from_port else ""
            lines.append(f"    {self.nodes[e.src].name}{port} -> {self.nodes[e.dst].name} window={e.window}")
        return "\n".join(lines)


def llm(stepper: str, encoder: str | None = None) -> Plan:
    """One autoregressive model, tokens in, tokens out; with `encoder` (the model's towers), clips and images in too."""
    p = Plan()
    if encoder:
        m = p.add("media", "", ("source",))
        e = p.add("encoder", encoder, ("map", 1 << 20, 0))
        p.connect(m, e, 1 << 20)
    n = p.add("lm", stepper, ("fed",) if encoder else ("ar",))
    if encoder:
        p.connect(e, n, 1 << 20)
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


def qwen_omni(thinker: str = "thinker", talker: str = "talker", wav: str = "token2wav", chunk: int = 120,
              context: int = 84, encoder: str | None = None, first: int = 0) -> Plan:
    """Thinker text on port 0; its hidden states on port 1 feed the talker, whose codec tokens become audio.

    Audio is synthesized `chunk` codes at a time with `context` codes of
    lookback (what the token2wav stepper needs around a chunk), the first
    step after `first` codes and the next ones growing to `chunk`.  The
    talker's prompt is the whole thinker prompt, so that edge's window must
    hold one; the vectors are small and the windows are not a knob here.

    With `encoder` (the stepper of the thinker's towers), the request's
    clips and images are a source node the encoder turns into one page per
    token, and the thinker's prompt takes those pages where it says -1.
    """
    p = Plan()
    if encoder:
        m = p.add("media", "", ("source",))
        e = p.add("encoder", encoder, ("map", 1 << 20, 0))  # a whole clip or image at once
        p.connect(m, e, 1 << 20)
    t = p.add("thinker", thinker, ("fed",) if encoder else ("ar",), ports=2)
    if encoder:
        p.connect(e, t, 1 << 20)
    k = p.add("talker", talker, ("fed",))
    w = p.add("wav", wav, ("map", chunk, context, first))
    p.connect(t, k, 1 << 20, from_port=1)
    p.connect(k, w, 1 << 20)
    p.outputs = [t, w]
    return p


def qwen3_omni(thinker: str = "thinker", talker: str = "talker", wav: str = "code2wav", chunk: int = 25,
               context: int = 25, first: int = 1) -> Plan:
    """Qwen3-Omni: thinker text on port 0; on port 1 what the talker reads, one frame of codes per step,
    which code2wav turns into audio `chunk` frames at a time with `context` frames before them, the first
    step after `first` frames and the next ones growing to `chunk`."""
    p = Plan()
    t = p.add("thinker", thinker, ("ar",), ports=2)
    k = p.add("talker", talker, ("fed",))
    w = p.add("wav", wav, ("map", chunk, context, first))
    p.connect(t, k, 1 << 20, from_port=1)
    p.connect(k, w, 1 << 20)
    p.outputs = [t, w]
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
