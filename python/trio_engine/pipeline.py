"""Pipelines: which streams a session joins, and through which steppers, as plain data.

A pipeline is nodes and streams.  A node names the stepper that advances it, the
streams it reads, if any, and the streams it writes, `node.output`; a stream no
node writes is one the client gives.  A session names both: its prompts,
sampling and conds by node, its clocks and inputs by stream.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: How far a writer may run ahead of its readers unless a pipeline says otherwise.
BUFFER = 1 << 20


@dataclass(frozen=True)
class Stream:
    #: `node.output` for a stream a node writes; the client's name for one it gives.
    name: str
    #: Positions its writer may run ahead of its slowest reader.
    buffer: int = BUFFER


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

    def input(self, name: str, buffer: int = BUFFER) -> Stream:
        """A stream the client gives: whole at open, or appended to as the world comes in and then closed, at
        most `buffer` positions ahead of its slowest reader (what is given whole fits whatever the buffer)."""
        s = Stream(name, buffer)
        self.streams.append(s)
        return s

    def add(
        self,
        stepper: str,
        *inputs: Stream | None,
        outputs: tuple[str, ...],
        name: str | None = None,
        buffer: int = BUFFER,
    ) -> Stream | tuple[Stream, ...]:
        """A node `name` (the stepper's, unless said) that reads `inputs` and writes a stream per name in `outputs`,
        at most `buffer` positions ahead of its readers.  Returns the stream it writes, or a tuple of them."""
        if isinstance(outputs, str):
            raise TypeError(f"outputs is a tuple of names: outputs=({outputs!r},)")
        name = name or stepper
        made = tuple(Stream(f"{name}.{o}", buffer) for o in outputs)
        self.streams += made
        self.nodes.append(Node(name, stepper, tuple(s for s in inputs if s is not None), made))
        return made[0] if len(made) == 1 else made

    def output(self, *streams: Stream) -> None:
        """The client reads `streams`."""
        self.outputs += streams

    @property
    def inputs(self) -> list[Stream]:
        """Streams the client gives: the ones no node writes."""
        return [s for s in self.streams if self.writer(s) is None]

    def stream(self, name: str) -> Stream:
        return next(s for s in self.streams if s.name == name)

    def writer(self, stream: Stream) -> Node | None:
        """The node that writes `stream`; None for one the client gives."""
        return next((n for n in self.nodes if stream in n.outputs), None)

    def to_dict(self) -> dict:
        return {
            "nodes": [
                {
                    "name": n.name,
                    "stepper": n.stepper,
                    "inputs": [s.name for s in n.inputs],
                    "outputs": [s.name for s in n.outputs],
                }
                for n in self.nodes
            ],
            "streams": [{"name": s.name, "buffer": s.buffer} for s in self.streams],
            "outputs": [s.name for s in self.outputs],
        }

    def explain(self, advance: dict[str, str] | None = None) -> str:
        """The pipeline, a node a line: what it reads and what it writes; with `advance` (stepper: how it advances,
        as `Engine.explain` gives it), how it advances too."""
        given = [s.name for s in self.inputs]
        nodes = []
        for n in self.nodes:
            name = n.name if n.name == n.stepper else f"{n.name} ({n.stepper})"
            nodes.append(
                (
                    name,
                    (advance or {}).get(n.stepper, ""),
                    f"<- {', '.join(s.name for s in n.inputs)}" if n.inputs else "",
                    "-> " + ", ".join(s.name for s in n.outputs),
                )
            )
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


def speech(lm: str, codec: str, buffer: int) -> Pipeline:
    """An autoregressive model producing codec tokens, decoded to audio."""
    p = Pipeline()
    p.output(p.add(codec, p.add(lm, outputs=("text",), buffer=buffer), outputs=("audio",)))
    return p


def orpheus(lm: str = "lm", codes: str = "filter", codec: str = "snac", buffer: int = 7 * 8) -> Pipeline:
    """Orpheus: LLM -> audio-token filter -> SNAC."""
    p = Pipeline()
    text = p.add(lm, outputs=("text",), buffer=buffer)
    p.output(p.add(codec, p.add(codes, text, outputs=("codes",), buffer=buffer), outputs=("audio",)))
    return p


def qwen_omni(
    thinker: str = "thinker", talker: str = "talker", wav: str = "token2wav", encoder: str | None = None
) -> Pipeline:
    """Thinker text, and its hidden states read by the talker, whose codec tokens become audio.

    The talker's prompt is the whole thinker prompt, so the hidden states'
    buffer must hold one; the vectors are small and the buffers are not a
    knob here.  With `encoder` (the stepper of the thinker's towers), the
    session's clips and images are the `media` stream, which the encoder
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


def sophon_realtime(thinker: str = "thinker", talker: str = "talker") -> Pipeline:
    """Sophon v2's gateway-shaped graph: heard audio drives parallel speech and thought; speech is voiced.

    The official weight pack executes this graph.  It is described here so the catalog remains plain data; trio's
    engine does not bind these nodes.
    """
    p = Pipeline()
    speech, thought = p.add(thinker, p.input("mic"), outputs=("speech", "thought"))
    p.output(p.add(talker, speech, outputs=("audio",)), thought)
    return p


def diffusion(stepper: str, decoder: str | None = None) -> Pipeline:
    """Iterative denoising, optionally followed by a one-shot decoder (VAE)."""
    p = Pipeline()
    latents = p.add(stepper, outputs=("latents",), buffer=4)
    p.output(latents if decoder is None else p.add(decoder, latents, outputs=("image",)))
    return p


def h3(
    task: str = "t2va",
    encoder: str = "encoder",
    transformer: str | None = None,
    decoder: str = "decoder",
    conditioner: str = "conditioner",
    vision: str = "vision",
    draws: int = 1,
) -> Pipeline:
    """MiniMax-H3: the prompt's hidden states, denoised into video and audio latents, decoded into an mp4.

    fl2va (keyframes) and ref2va (references) bring media, which come in twice: as the vision tower sees them
    (`pictures`, whose tokens the prompt reads where it says -1) and as the VAEs encode them (`conditions`, into
    rows of condition latents); the transformer reads the hidden states, then the rows.  ref2va's transformer is
    its own, `h3_ref`.  The decoder makes the mp4 a clip at a time: `decoder.av` is its bytes, in order.

    `draws`: as many videos of the one prompt, a seed each.  What they share is read once (the prompt, the media);
    each draw is a transformer node and a decoder node of its own, `h3.0` and `decoder.0` and on, which read the
    same streams."""
    if task not in ("t2va", "fl2va", "ref2va"):
        raise ValueError(f"MiniMax-H3's tasks are t2va, fl2va and ref2va, not {task}")
    if draws < 1:
        raise ValueError(f"a video is at least one draw, not {draws}")
    transformer = transformer or ("h3_ref" if task == "ref2va" else "h3")
    p = Pipeline()
    if task == "t2va":
        _, hidden = p.add(encoder, outputs=("text", "hidden"))
        reads = (hidden,)
    else:
        seen = p.add(vision, p.input("pictures"), outputs=("tokens",))
        _, hidden = p.add(encoder, seen, outputs=("text", "hidden"))
        reads = (hidden, p.add(conditioner, p.input("conditions"), outputs=("rows",)))
    for d in draw_names(draws):
        latents = p.add(transformer, *reads, outputs=("latents",), name=transformer + d)
        p.output(p.add(decoder, latents, outputs=("av",), name=decoder + d))
    return p


def self_forcing(encoder: str = "umt5", generator: str = "generator", decoder: str = "wan_vae") -> Pipeline:
    """Self-Forcing: a video made a block at a time as it plays, steered by its prompt.  The client gives `prompt`,
    an element a prompt, and appends another to change it; the encoder makes a page of each, the generator a block
    of latents a step conditioned on the newest page, and the decoder a block of frames of each.  `generator.blocks`
    says a block is made (its token is nothing); `decoder.frames` is the video, a block of RGB frames a position.

    The generator runs at most two blocks ahead of the decoder: what it has made and the decoder has not is what
    a prompt changed now no longer steers."""
    p = Pipeline()
    # The page the generator is conditioned on stays in the stream until a newer one is there: room for it and
    # the next prompt's.
    text = p.add(encoder, p.input("prompt"), outputs=("text",), buffer=2)
    # Room for the block being decoded and the next: a block stays in the stream until it is decoded, so with room
    # for one a decoder on a worker of its own would hold the generator up for every decode.
    blocks, latents = p.add(generator, text, outputs=("blocks", "latents"), buffer=2)
    p.output(blocks, p.add(decoder, latents, outputs=("frames",)))
    return p


def draw_names(draws: int) -> list[str]:
    """What a draw's nodes are named after their stepper: nothing for a single video, ".0", ".1", ... for draws."""
    return [""] if draws == 1 else [f".{i}" for i in range(draws)]


def personaplex(encoder: str = "mimi_enc", lm: str = "moshi", decoder: str = "mimi_dec", buffer: int = 64) -> Pipeline:
    """Moshi and PersonaPlex: the microphone's frames (one element a frame of PCM16) encoded to a page of codes each,
    read a frame a step by the model, whose text is one output and whose frames of codes the decoder turns into
    PCM.  Full duplex is the microphone staying open: the client appends frames as they come and closes it when the
    call ends.  `buffer`: frames the client may run ahead of the encoder, and the decoder of the client."""
    p = Pipeline()
    heard = p.add(encoder, p.input("mic", buffer), outputs=("codes",), buffer=buffer)
    # The model's outputs take the default buffer: its prompt, the system prompt, is hundreds of positions, and a
    # step must have room for all of it on every output.
    text, said = p.add(lm, heard, outputs=("text", "codes"))
    p.output(text, p.add(decoder, said, outputs=("pcm",), buffer=buffer))
    return p


def minicpm_o(
    hear: str = "hear",
    lm: str = "omni",
    speech: str = "speech",
    flow: str = "flow",
    buffer: int = 64,
    room: int = 8192,
    second: int = 76,
    told: int = 0,
) -> Pipeline:
    """MiniCPM-o: the microphone (a position a tenth of a second, and with it what the camera sent in that
    tenth) heard a second at a time, ten vectors of it, after the sixty-six of a frame if the second had one;
    the backbone, which reads a second and says a unit, its text one output and what its speech decoder reads
    of it the other; the decoder's codes, twenty-five a second; and the waveform made of them.  A turn of
    speech is a stretch of the three streams behind the backbone: it closes them when it has said the turn's
    last word, and opens them again when it next speaks.  `buffer`: tenths of a second the client may run ahead
    of the encoder.  `room`: positions the backbone's outputs hold, which a step of its prompt must fit in.
    `second`: the most positions a second is to the backbone, of which the encoder may run two ahead.  `told`:
    the most positions a result the call tells the model is (Realtime-Venus: a task's), 0 for a model told
    nothing; what it is told is a stream of its own, `told`, a result an element, which the ear reads beside the
    microphone as it comes.  One is told at a time, when the model has read the one before."""
    p = Pipeline()
    mic = p.input("mic", buffer)
    heard = p.add(
        hear, mic, p.input("told", 1) if told else None, outputs=("heard",), buffer=max(buffer, 2 * (second + told))
    )
    # A step of the backbone's must have room on every output for all its positions, and its first is of its
    # prompt, hundreds of them.  But what its second output may hold is also what the door sets aside of a
    # call's memory (the world feeds a call, which cannot wait for pages): the default buffer, which no machine
    # has the pages for, would have every call refused.
    text, hidden = p.add(lm, heard, outputs=("text", "hidden"), buffer=room)
    p.output(text, p.add(flow, p.add(speech, hidden, outputs=("s3",)), outputs=("pcm",)))
    return p
