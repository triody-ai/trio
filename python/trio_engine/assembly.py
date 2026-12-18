"""What a server of each pipeline is made of.

A row of the catalog names one of the functions here (`Row.assemble`).  It is handed what `trio serve` was
told, loads the pipeline's steppers and returns what it made, a `Served`: the steppers in the pipeline's order
(the first is given the first device), and what an API will ask of them: a tokenizer and the pipeline text is
answered with, the pipeline speech or pictures or a call runs on, the voices, and how a chat is opened as a
session.  Nothing here knows a server: what is made is a value, and whoever serves it reads it.  A new pipeline
is a function here and its row.

MiniMax-H3 is served by a module of its own (`videos.py`), and what that server and `trio generate` are made
of is here too: `h3_engine`, its steppers bound on an engine over the machine's devices (`device`, `memory`).
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial

import torch

from . import pipeline as pipelines
from . import recipe
from .engine import Clock, Engine, chunk_for
from .models import decoder, loader
from .tokenizer import Tokenizer

#: Tokens of a task's result a call of a model that hands tasks off (Realtime-Venus) may tell it at once, its
#: `<backend>` and `</backend>` among them.  The vendor's harness tells it at most three sentences
#: (`limit_spoken_sentences(speech, 3)`), under a hundred tokens; what is set aside for this is the ear's two
#: seconds of pages, 4 MB a call.  A longer result is refused, with why.
TOLD = 256
#: When a spoken answer's playback is taken to start, after its session; every sample is due
#: then plus its place in the speech, and the deadline is inherited up the graph.  The scheduler
#: then serves first the stream about to run dry, and a new session's first words.
PLAYBACK_S = 0.3


class TooLong(ValueError):
    """The request cannot fit the model's context."""


@dataclass
class Served:
    """What was made of a checkpoint, for whoever serves it.  Each part is None, or empty, where the pipeline has
    none: what a server can be asked for is what is here."""

    #: The pipeline's steppers, in its order.
    steppers: list = field(default_factory=list)
    #: Text: the decoder, its tokenizer, the tokens that end an answer, and the pipeline text is answered with.
    lm: object = None
    tok: Tokenizer | None = None
    eos: list[int] = field(default_factory=list)
    text_pipeline: pipelines.Pipeline | None = None
    #: The pipelines speech and pictures come from, the one a spoken chat runs on, and the ones that take clips
    #: and images (by whether the answer is spoken), with how such a prompt is opened into its placeholders.
    speech_pipeline: pipelines.Pipeline | None = None
    image_pipeline: pipelines.Pipeline | None = None
    omni_pipeline: pipelines.Pipeline | None = None
    media_pipelines: dict[bool, pipelines.Pipeline] = field(default_factory=dict)
    open: Callable | None = None
    #: What a request for speech opens, given its text, the voice it names if it names one, and the sampling it
    #: names: pipeline, prompts, sampling, clocks.  And what one for a picture opens, given its prompt and its
    #: seed if it has one: pipeline, prompts; a ValueError says what is wrong with the prompt.
    speak: Callable | None = None
    picture: Callable | None = None
    #: Spoken answers: the steppers that speak, the voices, the audio's rate, the system prompt the model speaks
    #: under (if it needs one), and what a spoken chat opens (`chat` asks it).
    talker: object = None
    wav: object = None
    encoder: object = None
    voices: list[str] = field(default_factory=list)
    sample_rate: int = 24000
    system_prompt: str | None = None
    turns: tuple[int, int] | None = None
    omni_request: Callable | None = None
    #: Full duplex: the pipeline a call runs on and its model, behind /v1/realtime, and the samples in a frame
    #: of a call.  What a call is given and what it hears are the pipeline's to name.
    duplex: object = None
    duplex_pipeline: pipelines.Pipeline | None = None
    frame: int = 0
    #: The rate of a call's microphone, where it is not the rate the model speaks at (0: it is).
    heard_rate: int = 0
    #: What is made ready once the steppers hold their memory, before the first session.
    bound: Callable[[], None] = lambda: None

    live_pipeline: pipelines.Pipeline | None = None

    def place(self, devices: int, placement: list[int] | None = None) -> list[tuple[int, int | None]]:
        """Where each stepper goes on a machine of `devices`: (its device, where the pages it emits live when that
        is elsewhere).  Unless `placement` says, a device a stepper, the first stepper (the thinker) has the first
        device and the rest share the last.  What the first emits is written where the second reads it, once,
        rather than gathered across devices at every step of the reader."""
        where = (
            [d % devices for d in placement]
            if placement
            else [min(i, 1) * (devices - 1) for i in range(len(self.steppers))]
        )
        return [(d, where[1] if i == 0 and len(where) > 1 else None) for i, d in enumerate(where)]

    def playback(self) -> Clock:
        """The clock of speech asked for now: it starts playing PLAYBACK_S from now."""
        return Clock(start=time.monotonic() + PLAYBACK_S, rate=self.sample_rate, lead=0.05)

    def chat(
        self, prompt: list[int], sampling: dict, voice: str | None = None, media: list = (), asked: bool = True
    ) -> tuple:
        """What one chat or completion opens to the engine: pipeline, prompts, sampling, clocks, conds, inputs.
        `voice`: the answer is spoken, in it.  `media`: the clips and images the prompt names.  `asked`: the
        request put a length on its answer; one that did not is as long as `sampling` says, or as the context
        has room for.  Raises ValueError before anything is opened."""
        inputs, grids = None, []
        if media:
            pipeline_ = self.media_pipelines[voice is not None]
            prompt, inputs, grids = self.open(pipeline_, prompt, media)
        else:
            pipeline_ = self.text_pipeline if voice is None else self.omni_pipeline
        limit = self.lm.cfg.max_position
        if not asked and len(prompt) < limit:
            sampling["max_new"] = min(sampling["max_new"], limit - len(prompt))
        if len(prompt) + sampling["max_new"] > limit:
            raise TooLong(
                f"prompt ({len(prompt)}) plus max_tokens ({sampling['max_new']}) exceeds the context of {limit}"
            )
        if voice is not None:
            return self.omni_request(pipeline_, prompt, sampling, voice, inputs, grids)
        lm = pipeline_.writer(pipeline_.outputs[0]).name
        conds = {lm: ("tokens", grids)} if grids else None
        return pipeline_, {lm: ("tokens", prompt)}, {lm: sampling}, None, conds, inputs


def text(model: str, *, dtype, max_num_batched_tokens: int, **_) -> Served:
    """A decoder and its tokenizer: what every pipeline that answers in text begins with."""
    lm = decoder(model, dtype=dtype, max_num_batched_tokens=max_num_batched_tokens)
    tok = Tokenizer(lm.path)
    return Served(
        steppers=[lm],
        lm=lm,
        tok=tok,
        eos=sorted(tok.eos | set(lm.cfg.eos)),
        text_pipeline=pipelines.llm(lm.manifest.name),
    )


def llm(model: str, **told) -> Served:
    return text(model, **told)


def orpheus(model: str, **told) -> Served:
    from .models.snac import SAMPLE_RATE, OrpheusCodes, Snac

    served = text(model, **told)
    served.steppers += [OrpheusCodes(), Snac()]
    served.speech_pipeline = pipelines.orpheus(lm=served.lm.manifest.name)
    served.sample_rate = SAMPLE_RATE
    served.speak = partial(_orpheus_request, served)
    return served


def nemotron(model: str, *, max_num_batched_tokens=1024, **_) -> Served:
    from .models.nemotron import Nemotron
    from .models.nemotron.media import Encoder

    path = loader.resolve(model)
    lm = Nemotron(path, max_num_batched_tokens)
    enc = Encoder(path)
    tok = Tokenizer(path)
    # The inline tokenizer_config template serializes a list of parts as Python text.
    # The standalone template in this repository knows the two media markers.
    template = path / "chat_template.jinja"
    if tok.template is None or not template.is_file():
        raise ValueError("expected Nano Omni's chat_template.jinja")
    tok.template = tok.template.environment.from_string(template.read_text())
    tok.template.globals["enable_thinking"] = False
    served = Served(
        steppers=[enc, lm],
        lm=lm,
        tok=tok,
        eos=sorted(tok.eos | {lm.cfg.eos}),
        text_pipeline=pipelines.llm("lm"),
        encoder=enc,
        media_pipelines={False: pipelines.llm("lm", "encoder")},
    )
    served.live_pipeline = pipelines.llm("lm", "encoder", buffer=min(lm.cfg.max_position, 8192))
    served.open = partial(_nemotron_media, served)
    return served


def _nemotron_media(served, pipeline_, prompt, media):
    # The template groups images before clips in each message. Preserve order within each modality.
    enc = served.encoder
    markers = {enc.image_token: ("<img>", "</img>"), enc.audio_token: ("<so_start>", "<so_end>")}
    pending = {t: iter([m for m in media if m.token == t]) for t in markers}
    marked = []
    ordered = []
    for t in prompt:
        if t in markers:
            part = next(pending[t], None)
            if part is None:
                raise ValueError("media placeholder without matching input")
            ordered.append(part)
            start, end = markers[t]
            marked.extend([*served.tok.encode(start), t, *served.tok.encode(end)])
        else:
            marked.append(t)
    if len(ordered) != len(media):
        raise ValueError("input without a matching media placeholder")
    return _media(served, pipeline_, marked, ordered)


def qwen_omni(model: str, **told) -> Served:
    from .models.qwen_omni import SAMPLE_RATE, SYSTEM_PROMPT, Encoder, Talker, Token2Wav

    served = text(model, **told)
    served.encoder = Encoder(model, dtype=told["dtype"])
    if os.getenv("TRIO_QWEN_THINKER_ONLY") == "1":
        lm, encoder = served.lm.manifest.name, served.encoder.manifest.name
        served.media_pipelines = {False: pipelines.llm(lm, encoder)}
        served.live_pipeline = pipelines.llm(lm, encoder, buffer=min(served.lm.cfg.max_position, 8192))
        served.open = partial(_qwen_live_media, served)
        served.steppers.append(served.encoder)
        return served
    served.talker = Talker(model, dtype=told["dtype"], max_num_batched_tokens=told["max_num_batched_tokens"])
    served.wav = Token2Wav(model)
    served.omni_pipeline = pipelines.qwen_omni()
    served.voices, served.sample_rate, served.system_prompt = served.wav.names, SAMPLE_RATE, SYSTEM_PROMPT
    encoder = served.encoder.manifest.name
    served.media_pipelines = {
        False: pipelines.llm(served.lm.manifest.name, encoder=encoder),
        True: pipelines.qwen_omni(encoder=encoder),
    }
    served.open = partial(_media, served)
    served.omni_request = partial(_qwen_omni_request, served)
    served.steppers += [served.talker, served.wav, served.encoder]
    return served


def _qwen_live_media(served, pipeline_, prompt, media):
    if pipeline_ is served.live_pipeline:
        markers = served.encoder.boundaries
        wrapped = []
        for token in prompt:
            if token in markers:
                left, right = markers[token]
                wrapped.extend((left, token, right))
            else:
                wrapped.append(token)
        prompt = wrapped
    return _media(served, pipeline_, prompt, media)


def qwen3_omni(model: str, **told) -> Served:
    from .models import qwen3_omni as model_

    served = text(model, **told)
    served.talker = model_.Talker(model, dtype=told["dtype"], max_num_batched_tokens=told["max_num_batched_tokens"])
    served.wav = model_.Code2Wav(model)
    served.omni_pipeline = pipelines.qwen3_omni()
    # transformers speaks as Ethan unless told otherwise; so does a session that names no voice.
    names = sorted(served.talker.speakers, key=lambda n: n != "ethan")
    served.voices, served.sample_rate = [n.capitalize() for n in names], model_.SAMPLE_RATE
    c = model_.config(served.lm.path)
    served.turns = (c["im_start_token_id"], c["user_token_id"])
    served.omni_request = partial(_qwen3_omni_request, served)
    served.steppers += [served.talker, served.wav]
    return served


def dit(model: str, *, dtype, steps: int = 50, guidance: float = 4.0, **_) -> Served:
    from .models.dit import Dit
    from .models.vae import VaeDecoder

    steppers = [Dit(model, dtype=dtype, steps=steps, guidance=guidance), VaeDecoder(model, dtype=dtype)]
    served = Served(steppers=steppers, image_pipeline=pipelines.diffusion("dit", decoder="vae"))
    served.picture = partial(_dit_request, served)
    return served


def moshi(model: str, *, dtype, sessions: int, context: int | None = None, **_) -> Served:
    """Full duplex, Moshi's or PersonaPlex's: the pipeline a call runs on and its model, behind /v1/realtime, and
    the samples in a frame of a call.  A call has a slot set aside for it, in the model's batch and in the codec's
    two ends: `sessions`.  Which checkpoint it is, the model reads from the checkpoint (`MoshiConfig.load`)."""
    from .models import moshi

    served = Served()
    served.duplex = moshi.Moshi(model, dtype=dtype, max_batch_size=sessions, context=context)
    served.duplex_pipeline = pipelines.personaplex()
    served.sample_rate, served.frame = moshi.SAMPLE_RATE, moshi.FRAME
    served.voices = served.duplex.voices()
    served.steppers = [
        moshi.MimiEncoder(model, slots=sessions),
        served.duplex,
        moshi.MimiDecoder(model, slots=sessions),
    ]
    return served


def hibiki(model: str, *, dtype, sessions: int, context: int | None = None, **_) -> Served:
    """Simultaneous translation, as full duplex: a call's microphone is what the model translates, and what it
    says is the call's speaker.  The pipeline of PersonaPlex, Mimi at the codebooks the checkpoint hears and
    says.  A call has a slot set aside for it, in the model's batch and in the codec's two ends: `sessions`."""
    from .models import hibiki as hb
    from .models import moshi

    served = Served()
    served.duplex = translator = hb.Hibiki(model, dtype=dtype, max_batch_size=sessions, context=context)
    cfg, mimi = translator.cfg, str(translator.path / translator.cfg.mimi)
    served.duplex_pipeline = pipelines.personaplex(lm=translator.manifest.name)
    served.sample_rate, served.frame = hb.SAMPLE_RATE, hb.FRAME
    served.steppers = [
        moshi.MimiEncoder(model, slots=sessions, weights=mimi, codebooks=cfg.heard),
        translator,
        moshi.MimiDecoder(model, slots=sessions, weights=mimi, codebooks=cfg.dep_q),
    ]
    return served


def minicpm_o(
    model: str,
    *,
    dtype,
    sessions: int,
    context: int | None = None,
    flow_steps: int | None = None,
    delegate: str | None = None,
    remember: float = 0.0,
    **_,
) -> Served:
    """Full duplex, a second at a time: the ear and the eye, the backbone, the speech decoder and what speaks
    its codes, behind /v1/realtime.  A call gives its microphone at 16 kHz, a tenth of a second a beat, with
    what its camera sent in it, and hears 24 kHz.  A call has a slot set aside for it in each of them:
    `sessions`.  A checkpoint that hands tasks off (its tokens say so) is this model: its calls are asked to do
    them, and tell it the results (`call.Delegating`).  Told to (`delegate`), the server does them: by
    Realtime-Venus's harness where the result is `<backend>`, and by an OpenAI-compatible backend where the
    result is a tool turn (`minicpm_o.backend`).  With `remember`, seconds, a checkpoint that keeps a memory of
    the call keeps that much on the host, and a call may ask what it heard and saw in words
    (`call.Delegating.asked`)."""
    import torch

    from .models import loader
    from .models import minicpm_o as mo
    from .models.minicpm_o import call

    # A model that hands tasks off is told their results, beside what it hears.  Which tokens frame them is the
    # checkpoint's: `<backend>` is Realtime-Venus's result, and its memory; a handoff with no end token is a tool
    # turn, and keeps no such memory.
    tokens = mo.Tokens.of(loader.resolve(model))
    told = TOLD if tokens.delegate is not None else 0
    if remember and not told:
        raise ValueError(f"{model} is told nothing in words: --remember is for a model that is (Realtime-Venus)")
    if remember and tokens.backend is None:
        raise ValueError(f"{model} keeps no memory of a call: --remember is Realtime-Venus's")
    hear = mo.Sense(model, dtype=dtype, slots=sessions, told=told)
    kept = {"context": context} if context else {}
    omni = mo.Omni(model, dtype=dtype, max_batch_size=sessions, remember=remember, **kept)
    speech = mo.Speech(model, dtype=dtype, max_batch_size=sessions)
    # What speaks is in halves where the backbone is: a turn keeps a set of keys and values an Euler step, a
    # third of a gigabyte a call in halves.  And a turn may be in any of the checkpoint's voices.
    voices = [call.recording(p) for p in sorted((loader.resolve(model, also=mo.ASSETS) / "assets").glob("*.wav"))]
    speak = mo.Wave(
        model,
        dtype=torch.float32 if dtype == torch.float32 else torch.float16,
        slots=min(sessions, 32),
        turns=sessions,
        longest=max((len(v) for v in voices), default=0) / call.HEARD + 0.1,
        **({"steps": flow_steps} if flow_steps else {}),
    )
    served = Served(steppers=[hear, omni, speech, speak])
    served.duplex = (call.Delegating if told else call.Duplex)(hear, omni, speech, speak)
    if delegate is not None:
        if not told:
            raise ValueError(f"{model} hands no task off: --delegate is for a model that does")
        if tokens.backend is not None:
            from .models.minicpm_o.harness import Harness

            served.duplex.harness = Harness(delegate)
        else:
            from .models.minicpm_o.backend import Backend

            served.duplex.harness = Backend(delegate)
    served.bound = served.duplex.bound
    served.duplex_pipeline = pipelines.minicpm_o(told=told)
    served.heard_rate, served.frame = call.HEARD, call.SLICE
    served.voices = served.duplex.voices
    return served


def _media(served, pipeline_: pipelines.Pipeline, prompt: list[int], media: list) -> tuple[list[int], dict, list[int]]:
    """The prompt with each clip's and image's token opened into its placeholders; the media as the pipeline's
    input; the images' grids."""
    tokens = {served.encoder.audio_token, served.encoder.image_token}
    if [t for t in prompt if t in tokens] != [m.token for m in media]:
        raise ValueError("the prompt's clips and images do not match the ones given")
    if any(m.tokens < 1 for m in media):
        raise ValueError("a clip is too short to hear")
    left = iter(media)
    opened = [x for t in prompt for x in ([-1] * next(left).tokens if t in tokens else [t])]
    inputs = {"media": [(("bytes", m.payload), m.tokens) for m in media]}
    return opened, inputs, [d for m in media if m.grid for d in m.grid]


def _orpheus_request(served, text: str, voice: str | None = None, sampling: dict | None = None) -> tuple:
    """Speech from text, as Orpheus is asked for it: the prompt names a voice (tara's unless said) and the text;
    its own sampling, with what the request named over it; and every sample due from when playback starts."""
    from .models.snac import ORPHEUS_SAMPLING, orpheus_prompt

    lm = served.lm.manifest.name
    prompt = orpheus_prompt(served.tok, text, voice or "tara")
    clocks = {served.speech_pipeline.outputs[0].name: served.playback()}
    return served.speech_pipeline, {lm: ("tokens", prompt)}, {lm: {**ORPHEUS_SAMPLING, **(sampling or {})}}, clocks


def _dit_request(served, prompt, seed: int | None = None) -> tuple:
    """A picture, as a class-conditional DiT is asked for one: the prompt is an ImageNet class's index."""
    try:
        label = int(prompt)
    except (TypeError, ValueError):
        raise ValueError("prompt must be an ImageNet class index") from None
    node = served.image_pipeline.nodes[0].name
    return served.image_pipeline, {node: ("tokens", [label] if seed is None else [label, seed])}


def _seed(sampling: dict) -> dict:
    """The seed a request named, if it named one: what every node of a spoken answer that draws is given."""
    return {"seed": sampling["seed"]} if "seed" in sampling else {}


def _qwen_omni_request(
    served,
    pipeline_: pipelines.Pipeline,
    prompt: list[int],
    sampling: dict,
    voice: str,
    inputs: dict | None,
    grids: list[int],
) -> tuple:
    """What to open for text and speech from one chat prompt: pipeline, prompts, sampling, clocks, conds, inputs."""
    speaker = served.wav.speakers[voice]
    # The talker's prompt is the thinker's plus two; its codes must fit its context too.
    room = served.talker.lm.cfg.max_position - (len(prompt) + 2)
    if room < 1:
        raise TooLong(
            f"prompt ({len(prompt)}) leaves the talker no room in its context of {served.talker.lm.cfg.max_position}"
        )
    talker = {**served.talker.sampling, **_seed(sampling), "max_new": min(served.talker.sampling["max_new"], room)}
    t, k, w = served.lm.manifest.name, served.talker.manifest.name, served.wav.manifest.name
    return (
        pipeline_,
        {t: ("tokens", prompt), k: ("tokens", [-1] * (len(prompt) + 2))},
        {t: sampling, k: talker},
        {f"{w}.audio": served.playback()},
        {
            t: ("tokens", [speaker["bos_token"], *grids]),
            w: ("tokens", [served.wav.names.index(voice), *_seed(sampling).values()]),
        },
        inputs,
    )


def _qwen3_omni_request(
    served,
    pipeline_: pipelines.Pipeline,
    prompt: list[int],
    sampling: dict,
    voice: str,
    inputs: dict | None,
    grids: list[int],
) -> tuple:
    """Qwen3-Omni: the talker hears the user turns (each from its <|im_start|> to the next) and then the
    answer; its prompt is those positions and the nine the thinker adds around the first token."""
    start, user = served.turns
    marks = [i for i, t in enumerate(prompt) if t == start] + [len(prompt)]
    spans = [x for a, b in zip(marks, marks[1:]) if a + 1 < len(prompt) and prompt[a + 1] == user for x in (a, b)]
    heard = sum(b - a for a, b in zip(spans[::2], spans[1::2])) + 9
    room = served.talker.lm.cfg.max_position - heard
    if room < 1:
        raise TooLong(
            f"the user turns ({heard - 9}) leave the talker no room in its context of {served.talker.lm.cfg.max_position}"
        )
    talker = {**served.talker.sampling, **_seed(sampling), "max_new": min(served.talker.sampling["max_new"], room)}
    t, k, w = served.lm.manifest.name, served.talker.manifest.name, served.wav.manifest.name
    return (
        served.omni_pipeline,
        {t: ("tokens", prompt), k: ("tokens", [-1] * heard)},
        {t: {**sampling, "max_new": max(2, sampling["max_new"])}, k: talker},
        {f"{w}.audio": served.playback()},
        {t: ("tokens", [*prompt[-3:], *spans]), k: ("tokens", [served.talker.speakers[voice.lower()]])},
        None,
    )


def device(arg: str | None, most: int | None = 1) -> str:
    """The devices asked for; unless said, the machine's: as many of its GPUs as the pipeline spreads over
    (`most`; all of them if None), the first ones CUDA_VISIBLE_DEVICES shows."""
    if arg:
        return arg
    if torch.cuda.is_available():
        n = torch.cuda.device_count() if most is None else min(most, torch.cuda.device_count())
        return ",".join(f"cuda:{i}" for i in range(n)) if n > 1 else "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def memory(arg: str | list) -> list[int | float]:
    """Per device, in order: a fraction ("0.9") or bytes ("8G"); the last holds for the rest.  What is already
    read is itself."""
    if not isinstance(arg, str):
        return list(arg)
    return [int(float(a[:-1]) * (1 << 30)) if a.endswith(("G", "g")) else float(a) for a in arg.split(",")]


@contextmanager
def h3_engine(a, canvas=None, keyframes: bool = False, largest=None, ref2va: bool = False) -> Iterator[tuple]:
    """An engine with MiniMax-H3's steppers bound, as `trio generate` and `trio serve` run it: (engine, (encoder,
    transformer, decoder, vision, conditioner)), the last two None without media (`keyframes` or `ref2va`).  On
    several devices the transformer and the decoder are split over all of them, a worker process each; the
    encoder, the vision tower and the conditioner, which see a request once, run on the first, where the
    transformer's pages are.  `canvas`: a request's that names none,
    `a`'s unless said; `largest`: the largest one a request may name, `canvas` unless said.  `ref2va`: the
    transformer is ref2va's own, `transformer_ref`, which takes references in place of keyframes."""
    from .models import h3

    devices = device(a.device)
    dtype = torch.float32 if devices.startswith("cpu") else torch.bfloat16
    if canvas is None:
        geometry = h3.Geometry.load(a.model)
        canvas = geometry.canvas(
            geometry.frames(a.seconds) if a.seconds else a.frames, a.height or 768, a.width or 1344
        )
    media = keyframes or ref2va
    vision, conditioner = (h3.Vision(a.model, dtype), h3.Conditioner(a.model, canvas, dtype)) if media else (None, None)
    which = dict(name=h3.REF2VA, weights=h3.REF2VA_WEIGHTS) if ref2va else {}
    if getattr(a, "fasth3", None):  # four steps between its rungs, in place of a.steps
        which["student"] = h3.Student.load(a.fasth3, a.variant, whole=a.student)
    rows = getattr(a, "split", "sequence") == "rows"  # draws side by side, a device each
    encoder, transformer, decoder = (
        h3.Encoder(a.model, dtype),
        h3.H3(
            a.model,
            canvas,
            a.steps,
            dtype,
            largest=largest,
            split="rows" if rows else "sequence",
            fp8=getattr(a, "fp8", False),
            fp4=getattr(a, "fp4", False),
            **which,
        ),
        h3.Decoder(a.model, canvas, dtype, largest=largest, split="rows" if rows else "tiles"),
    )
    steppers = [s for s in (encoder, transformer, decoder, vision, conditioner) if s is not None]
    everyone = tuple(range(len(devices.split(","))))
    with Engine(
        recipe.find("h3", recipe.card(devices), getattr(a, "sessions", None)),
        devices,
        memory(a.memory),
        chunk_for(steppers),
        processes=len(everyone) > 1,
    ) as engine:
        engine.add(transformer, everyone)
        if media:
            engine.add(vision, 0)  # before the encoder, which reads its pages
            engine.add(conditioner, 0)  # beside the transformer's leader, which reads its rows
        engine.add(encoder, 0)
        engine.add(decoder, everyone)
        yield engine, (encoder, transformer, decoder, vision, conditioner)
