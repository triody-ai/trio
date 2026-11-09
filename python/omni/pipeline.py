"""Plans: which streams a request joins, and through which steppers, as plain data.

A pipeline is nodes and streams.  A node names the stepper that advances it, the
streams it reads, if any, and the streams it writes, `node.output`; a stream no
node writes is one the client gives.  A request names both: its prompts,
sampling and conds by node, its clocks and inputs by stream.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: How far a writer may run ahead of its readers unless a pipeline says otherwise.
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
    #: The stepper that advances it, and says how.
    stepper: str
    #: The streams it reads: at most one, which it advances over; a denoising node reads any number, each whole,
    #: one after another.
    inputs: tuple[Stream, ...]
    #: The streams it writes: the first its main output, the others what its stepper adds.
    outputs: tuple[Stream, ...]


@dataclass
class Pipeline:
    """Nodes and streams.  The pipeline names steppers, it does not hold them: it prints without a model loaded
    (`explain`), and how each node advances is its stepper's to say (`Engine.explain`)."""

    nodes: list[Node] = field(default_factory=list)
    streams: list[Stream] = field(default_factory=list)
    #: Streams the client reads.
    outputs: list[Stream] = field(default_factory=list)

    def input(self, name: str, window: int = WINDOW) -> Stream:
        """A stream the client gives: whole at open, or appended to as the world comes in and then closed, at
        most `window` positions ahead of its slowest reader (what is given whole fits whatever the window)."""
        s = Stream(name, window)
        self.streams.append(s)
        return s

    def add(self, stepper: str, *inputs: Stream | None, outputs: tuple[str, ...], name: str | None = None,
            window: int = WINDOW) -> Stream | tuple[Stream, ...]:
        """A node `name` (the stepper's, unless said) that reads `inputs` and writes a stream per name in `outputs`,
        at most `window` positions ahead of its readers.  Returns the stream it writes, or a tuple of them."""
        if isinstance(outputs, str):
            raise TypeError(f"outputs is a tuple of names: outputs=({outputs!r},)")
        name = name or stepper
        made = tuple(Stream(f"{name}.{o}", window) for o in outputs)
        self.streams += made
        self.nodes.append(Node(name, stepper, tuple(s for s in inputs if s is not None), made))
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
            "nodes": [{"name": n.name, "stepper": n.stepper, "inputs": [s.name for s in n.inputs],
                       "outputs": [s.name for s in n.outputs]} for n in self.nodes],
            "streams": [{"name": s.name, "window": s.window} for s in self.streams],
            "outputs": [s.name for s in self.outputs],
        }

    def explain(self, advance: dict[str, str] | None = None) -> str:
        """The pipeline, a node a line: what it reads and what it writes; with `advance` (stepper: how it advances,
        as `Engine.explain` gives it), how it advances too."""
        given = [s.name for s in self.streams if self.writer(s) is None]
        nodes = []
        for n in self.nodes:
            name = n.name if n.name == n.stepper else f"{n.name} ({n.stepper})"
            nodes.append((name, (advance or {}).get(n.stepper, ""), f"<- {', '.join(s.name for s in n.inputs)}" if n.inputs else "",
                          "-> " + ", ".join(s.name for s in n.outputs)))
        ends = [("inputs", ", ".join(given))] if given else []
        ends.append(("outputs", ", ".join(s.name for s in self.outputs)))
        label = max(len(r[0]) for r in nodes + ends)
        width = [max(len(r[i]) for r in nodes) for i in (1, 2)]
        lines = [f"{ends[0][0].ljust(label)}  {ends[0][1]}"] if given else []
        for r in nodes:
            middle = "".join(c.ljust(w) + "  " for c, w in zip(r[1:3], width) if w)
            lines.append(f"{r[0].ljust(label)}  {middle}{r[3]}")
        lines.append(f"{ends[-1][0].ljust(label)}  {ends[-1][1]}")
        return "\n".join(line.rstrip() for line in lines)


def llm(stepper: str, encoder: str | None = None) -> Pipeline:
    """One autoregressive model, tokens in, tokens out; with `encoder` (the model's towers), clips and images in too."""
    p = Pipeline()
    embeds = p.add(encoder, p.input("media"), outputs=("embeds",)) if encoder else None
    p.output(p.add(stepper, embeds, outputs=("text",)))
    return p


def speech(lm: str, codec: str, window: int) -> Pipeline:
    """An autoregressive model producing codec tokens, decoded to audio."""
    p = Pipeline()
    p.output(p.add(codec, p.add(lm, outputs=("text",), window=window), outputs=("audio",)))
    return p


def orpheus(lm: str = "lm", codes: str = "filter", codec: str = "snac", window: int = 7 * 8) -> Pipeline:
    """Orpheus: LLM -> audio-token filter -> SNAC."""
    p = Pipeline()
    text = p.add(lm, outputs=("text",), window=window)
    p.output(p.add(codec, p.add(codes, text, outputs=("codes",), window=window), outputs=("audio",)))
    return p


def qwen_omni(thinker: str = "thinker", talker: str = "talker", wav: str = "token2wav", encoder: str | None = None) -> Pipeline:
    """Thinker text, and its hidden states read by the talker, whose codec tokens become audio.

    The talker's prompt is the whole thinker prompt, so the hidden states'
    window must hold one; the vectors are small and the windows are not a
    knob here.  With `encoder` (the stepper of the thinker's towers), the
    request's clips and images are the `media` stream, which the encoder
    turns into one page per token, and the thinker's prompt takes those
    pages where it says -1.
    """
    p = Pipeline()
    embeds = p.add(encoder, p.input("media"), outputs=("embeds",)) if encoder else None
    text, hidden = p.add(thinker, embeds, outputs=("text", "hidden"))
    p.output(text, p.add(wav, p.add(talker, hidden, outputs=("codes",)), outputs=("audio",)))
    return p


def qwen3_omni(thinker: str = "thinker", talker: str = "talker", wav: str = "code2wav") -> Pipeline:
    """Qwen3-Omni: thinker text, and what the talker reads of the thinker, one frame of codes per step, which
    code2wav turns into audio."""
    p = Pipeline()
    text, hidden = p.add(thinker, outputs=("text", "hidden"))
    p.output(text, p.add(wav, p.add(talker, hidden, outputs=("codes",)), outputs=("audio",)))
    return p


def diffusion(stepper: str, decoder: str | None = None) -> Pipeline:
    """Iterative denoising, optionally followed by a one-shot decoder (VAE)."""
    p = Pipeline()
    latents = p.add(stepper, outputs=("latents",), window=4)
    p.output(latents if decoder is None else p.add(decoder, latents, outputs=("image",)))
    return p


def h3(task: str = "t2va", encoder: str = "encoder", transformer: str | None = None, decoder: str = "decoder",
       conditioner: str = "conditioner", vision: str = "vision") -> Pipeline:
    """MiniMax-H3: the prompt's hidden states, denoised into video and audio latents, decoded into an mp4.

    fl2va (keyframes) and ref2va (references) bring media, which come in twice: as the vision tower sees them
    (`pictures`, whose tokens the prompt reads where it says -1) and as the VAEs encode them (`conditions`, into
    rows of condition latents); the transformer reads the hidden states, then the rows.  ref2va's transformer is
    its own, `h3_ref`.  The decoder makes the mp4 a clip at a time: `decoder.av` is its bytes, in order."""
    if task not in ("t2va", "fl2va", "ref2va"):
        raise ValueError(f"MiniMax-H3's tasks are t2va, fl2va and ref2va, not {task}")
    transformer = transformer or ("h3_ref" if task == "ref2va" else "h3")
    p = Pipeline()
    if task == "t2va":
        _, hidden = p.add(encoder, outputs=("text", "hidden"))
        latents = p.add(transformer, hidden, outputs=("latents",))
    else:
        seen = p.add(vision, p.input("pictures"), outputs=("tokens",))
        _, hidden = p.add(encoder, seen, outputs=("text", "hidden"))
        rows = p.add(conditioner, p.input("conditions"), outputs=("rows",))
        latents = p.add(transformer, hidden, rows, outputs=("latents",))
    p.output(p.add(decoder, latents, outputs=("av",)))
    return p


def personaplex(encoder: str = "mimi_enc", lm: str = "moshi", decoder: str = "mimi_dec", window: int = 64) -> Pipeline:
    """PersonaPlex (Moshi): the microphone's frames (one element a frame of PCM16) encoded to a page of codes each,
    read a frame a step by the model, whose text is one output and whose frames of codes the decoder turns into
    PCM.  Full duplex is the microphone staying open: the client appends frames as they come and closes it when the
    call ends.  `window`: frames the client may run ahead of the encoder, and the decoder of the client."""
    p = Pipeline()
    heard = p.add(encoder, p.input("mic", window), outputs=("codes",), window=window)
    # The model's outputs take the default window: its prompt, the system prompt, is hundreds of positions, and a
    # step must have room for all of it on every output.
    text, said = p.add(lm, heard, outputs=("text", "codes"))
    p.output(text, p.add(decoder, said, outputs=("pcm",), window=window))
    return p
