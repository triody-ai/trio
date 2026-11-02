"""Plans: which streams a request joins, and through which steppers, as plain data.

A plan is nodes and streams.  A node names the stepper that advances it, the
stream it reads, if any, and the streams it writes, `node.output`; a stream no
node writes is one the client gives.  A request names both: its prompts,
sampling and conds by node, its clocks and inputs by stream.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: How far a writer may run ahead of its readers unless a plan says otherwise.
WINDOW = 1 << 20


@dataclass(frozen=True)
class Stream:
    #: `node.output` for a stream a node writes; the client's name for one it gives.
    name: str
    #: Positions its writer may run ahead of its slowest reader.
    window: int = WINDOW


@dataclass
class Node:
    name: str
    stepper: str
    kind: tuple
    #: The stream it reads, if any.
    input: Stream | None
    #: The streams it writes: the first its main output, the others what its stepper adds.
    outputs: tuple[Stream, ...]


@dataclass
class Plan:
    nodes: list[Node] = field(default_factory=list)
    streams: list[Stream] = field(default_factory=list)
    #: Streams the client reads.
    outputs: list[Stream] = field(default_factory=list)

    def input(self, name: str) -> Stream:
        """A stream the client gives."""
        s = Stream(name)
        self.streams.append(s)
        return s

    def add(self, stepper: str, input: Stream | None = None, *, outputs: tuple[str, ...], kind: tuple,
            name: str | None = None, window: int = WINDOW) -> Stream | tuple[Stream, ...]:
        """A node `name` (the stepper's, unless said) that reads `input` and writes a stream per name in `outputs`,
        at most `window` positions ahead of its readers.  Returns the stream it writes, or a tuple of them."""
        name = name or stepper
        made = tuple(Stream(f"{name}.{o}", window) for o in outputs)
        self.streams += made
        self.nodes.append(Node(name, stepper, kind, input, made))
        return made[0] if len(made) == 1 else made

    def output(self, *streams: Stream) -> None:
        """The client reads `streams`."""
        self.outputs += streams

    def stream(self, name: str) -> Stream:
        return next(s for s in self.streams if s.name == name)

    def writer(self, stream: Stream) -> Node | None:
        """The node that writes `stream`; None for one the client gives."""
        return next((n for n in self.nodes if stream in n.outputs), None)

    def to_dict(self) -> dict:
        return {
            "nodes": [{"name": n.name, "stepper": n.stepper, "kind": n.kind, "input": n.input and n.input.name,
                       "outputs": [s.name for s in n.outputs]} for n in self.nodes],
            "streams": [{"name": s.name, "window": s.window} for s in self.streams],
            "outputs": [s.name for s in self.outputs],
        }

    def explain(self) -> str:
        """The plan, a node a line: how it advances, what it reads, what it writes."""
        given = [s.name for s in self.streams if self.writer(s) is None]
        rows = [("inputs", ", ".join(given), "", "")] if given else []
        for n in self.nodes:
            name = n.name if n.name == n.stepper else f"{n.name} ({n.stepper})"
            rows.append((name, _advance(n.kind), f"<- {n.input.name}" if n.input else "",
                         "-> " + ", ".join(s.name for s in n.outputs)))
        rows.append(("outputs", ", ".join(s.name for s in self.outputs), "", ""))
        nodes = rows[bool(given):-1]
        width = [max(len(r[0]) for r in rows)] + [max(len(r[i]) for r in nodes) for i in (1, 2)]
        lines = []
        for r in rows:
            if r[0] in ("inputs", "outputs") and not r[2]:
                lines.append(f"{r[0].ljust(width[0])}  {r[1]}")
            else:
                lines.append("  ".join(c.ljust(w) for c, w in zip(r, width)) + "  " + r[3])
        return "\n".join(line.rstrip() for line in lines)


def _advance(kind: tuple) -> str:
    """How a node advances, in words."""
    if kind[0] in ("ar", "fed"):
        return "autoregressive"
    if kind[0] == "diffusion":
        return f"steps {kind[1]}"
    first = f", first {kind[3]}" if len(kind) > 3 and kind[3] else ""
    return f"stride {kind[1]}, lookback {kind[2]}{first}"


def llm(stepper: str, encoder: str | None = None) -> Plan:
    """One autoregressive model, tokens in, tokens out; with `encoder` (the model's towers), clips and images in too."""
    p = Plan()
    embeds = p.add(encoder, p.input("media"), outputs=("embeds",), kind=("map", 1 << 20, 0)) if encoder else None
    p.output(p.add(stepper, embeds, outputs=("text",), kind=("fed",) if encoder else ("ar",)))
    return p


def speech(lm: str, codec: str, stride: int, lookback: int, window: int) -> Plan:
    """An autoregressive model producing codec tokens, decoded to audio."""
    p = Plan()
    text = p.add(lm, outputs=("text",), kind=("ar",), window=window)
    p.output(p.add(codec, text, outputs=("audio",), kind=("map", stride, lookback)))
    return p


def orpheus(lm: str = "lm", codes: str = "filter", codec: str = "snac", window: int = 7 * 8) -> Plan:
    """Orpheus: LLM -> audio-token filter -> SNAC, seven tokens per frame, three frames of lookback."""
    p = Plan()
    text = p.add(lm, outputs=("text",), kind=("ar",), window=window)
    picked = p.add(codes, text, outputs=("codes",), kind=("map", 1, 0), window=window)
    p.output(p.add(codec, picked, outputs=("audio",), kind=("map", 7, 21)))
    return p


def qwen_omni(thinker: str = "thinker", talker: str = "talker", wav: str = "token2wav", chunk: int = 120,
              context: int = 84, encoder: str | None = None, first: int = 0) -> Plan:
    """Thinker text, and its hidden states read by the talker, whose codec tokens become audio.

    Audio is synthesized `chunk` codes at a time with `context` codes of
    lookback (what the token2wav stepper needs around a chunk), the first
    step after `first` codes and the next ones growing to `chunk`.  The
    talker's prompt is the whole thinker prompt, so the hidden states'
    window must hold one; the vectors are small and the windows are not a
    knob here.

    With `encoder` (the stepper of the thinker's towers), the request's
    clips and images are the `media` stream, which the encoder turns into one
    page per token, and the thinker's prompt takes those pages where it says -1.
    """
    p = Plan()
    embeds = p.add(encoder, p.input("media"), outputs=("embeds",), kind=("map", 1 << 20, 0)) if encoder else None
    text, hidden = p.add(thinker, embeds, outputs=("text", "hidden"), kind=("fed",) if encoder else ("ar",))
    codes = p.add(talker, hidden, outputs=("codes",), kind=("fed",))
    p.output(text, p.add(wav, codes, outputs=("audio",), kind=("map", chunk, context, first)))
    return p


def qwen3_omni(thinker: str = "thinker", talker: str = "talker", wav: str = "code2wav", chunk: int = 25,
               context: int = 25, first: int = 1) -> Plan:
    """Qwen3-Omni: thinker text, and what the talker reads of the thinker, one frame of codes per step, which
    code2wav turns into audio `chunk` frames at a time with `context` frames before them, the first step after
    `first` frames and the next ones growing to `chunk`."""
    p = Plan()
    text, hidden = p.add(thinker, outputs=("text", "hidden"), kind=("ar",))
    codes = p.add(talker, hidden, outputs=("codes",), kind=("fed",))
    p.output(text, p.add(wav, codes, outputs=("audio",), kind=("map", chunk, context, first)))
    return p


def diffusion(stepper: str, steps: int, decoder: str | None = None) -> Plan:
    """Iterative denoising, optionally followed by a one-shot decoder (VAE)."""
    p = Plan()
    latents = p.add(stepper, outputs=("latents",), kind=("diffusion", steps), window=4)
    p.output(latents if decoder is None else p.add(decoder, latents, outputs=("image",), kind=("map", 1, 0)))
    return p
