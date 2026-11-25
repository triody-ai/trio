"""What a server of each pipeline is made of.

A row of the catalog names one of the functions here (`Row.assemble`).  It is handed the server and what
`cesium serve` was told, loads the pipeline's steppers and returns them in the pipeline's order (the first is
given the first device), and puts on the server what its API will ask it for: a tokenizer and the pipeline text
is answered with, the pipeline speech or pictures or a call runs on, the voices, and how a chat is opened as a
session.  `Server` names no model: a new pipeline is a function here and its row.
"""

from __future__ import annotations

from functools import partial

from . import pipeline as pipelines
from .models import decoder
from .tokenizer import Tokenizer


class TooLong(ValueError):
    """The request cannot fit the model's context."""


def text(server, model: str, *, dtype, max_num_batched_tokens: int, **_) -> list:
    """A decoder and its tokenizer: what every pipeline that answers in text begins with."""
    server.lm = decoder(model, dtype=dtype, max_num_batched_tokens=max_num_batched_tokens)
    server.tok = Tokenizer(server.lm.path)
    server.eos = sorted(server.tok.eos | set(server.lm.cfg.eos))
    server.text_pipeline = pipelines.llm(server.lm.manifest.name)
    return [server.lm]


def llm(server, model: str, **told) -> list:
    return text(server, model, **told)


def orpheus(server, model: str, **told) -> list:
    from .models.snac import OrpheusCodes, Snac

    steppers = text(server, model, **told) + [OrpheusCodes(), Snac()]
    server.speech_pipeline = pipelines.orpheus(lm=server.lm.manifest.name)
    return steppers


def qwen_omni(server, model: str, **told) -> list:
    from .models.qwen_omni import SAMPLE_RATE, SYSTEM_PROMPT, Encoder, Talker, Token2Wav

    steppers = text(server, model, **told)
    server.talker = Talker(model, dtype=told["dtype"], max_num_batched_tokens=told["max_num_batched_tokens"])
    server.wav = Token2Wav(model)
    server.encoder = Encoder(model, dtype=told["dtype"])
    server.omni_pipeline = pipelines.qwen_omni()
    server.voices, server.sample_rate, server.system_prompt = server.wav.names, SAMPLE_RATE, SYSTEM_PROMPT
    encoder = server.encoder.manifest.name
    server.media_pipelines = {
        False: pipelines.llm(server.lm.manifest.name, encoder=encoder),
        True: pipelines.qwen_omni(encoder=encoder),
    }
    server.open = partial(_media, server)
    server.omni_request = partial(_qwen_omni_request, server)
    return steppers + [server.talker, server.wav, server.encoder]


def qwen3_omni(server, model: str, **told) -> list:
    from .models import qwen3_omni as model_

    steppers = text(server, model, **told)
    server.talker = model_.Talker(model, dtype=told["dtype"], max_num_batched_tokens=told["max_num_batched_tokens"])
    server.wav = model_.Code2Wav(model)
    server.omni_pipeline = pipelines.qwen3_omni()
    # transformers speaks as Ethan unless told otherwise; so does a session that names no voice.
    names = sorted(server.talker.speakers, key=lambda n: n != "ethan")
    server.voices, server.sample_rate = [n.capitalize() for n in names], model_.SAMPLE_RATE
    c = model_.config(server.lm.path)
    server.turns = (c["im_start_token_id"], c["user_token_id"])
    server.omni_request = partial(_qwen3_omni_request, server)
    return steppers + [server.talker, server.wav]


def dit(server, model: str, *, dtype, steps: int, guidance: float, **_) -> list:
    from .models.dit import Dit
    from .models.vae import VaeDecoder

    server.image_pipeline = pipelines.diffusion("dit", decoder="vae")
    return [Dit(model, dtype=dtype, steps=steps, guidance=guidance), VaeDecoder(model, dtype=dtype)]


def personaplex(server, model: str, *, dtype, sessions: int, **_) -> list:
    """Full duplex: the pipeline a call runs on and its model, behind /v1/realtime, and the samples in a frame of
    a call.  A call has a slot set aside for it, in the model's batch and in the codec's two ends: `sessions`."""
    from .models import moshi

    server.duplex = moshi.Moshi(model, dtype=dtype, max_batch_size=sessions)
    server.duplex_pipeline = pipelines.personaplex()
    server.sample_rate, server.frame = moshi.SAMPLE_RATE, moshi.FRAME
    voices = server.duplex.path / "voices"
    server.voices = sorted(f.stem for f in voices.rglob("*.pt")) if voices.exists() else []
    return [moshi.MimiEncoder(model, slots=sessions), server.duplex, moshi.MimiDecoder(model, slots=sessions)]


def minicpm_o(server, model: str, *, dtype, sessions: int, **_) -> list:
    """Full duplex, a second at a time: the ear and the eye, the backbone, the speech decoder and what speaks
    its codes, behind /v1/realtime.  A call gives its microphone at 16 kHz, a tenth of a second a beat, with
    what its camera sent in it, and hears 24 kHz.  A call has a slot set aside for it in each of them:
    `sessions`."""
    import torch

    from .models import loader
    from .models import minicpm_o as mo
    from .models.minicpm_o import call

    hear = mo.Sense(model, dtype=dtype, slots=sessions)
    omni = mo.Omni(model, dtype=dtype, max_batch_size=sessions)
    speech = mo.Speech(model, dtype=dtype, max_batch_size=sessions)
    # What speaks is in halves where the backbone is: a turn keeps a set of keys and values an Euler step, a
    # third of a gigabyte a call in halves.  And a turn may be in any of the checkpoint's voices.
    voices = [call.recording(path) for path in sorted((loader.resolve(model) / "assets").glob("*.wav"))]
    speak = mo.Wave(
        model,
        dtype=torch.float32 if dtype == torch.float32 else torch.float16,
        slots=min(sessions, 32),
        turns=sessions,
        longest=max((len(v) for v in voices), default=0) / call.HEARD + 0.1,
    )
    server.duplex = call.Duplex(hear, omni, speech, speak)
    server.duplex_pipeline = pipelines.minicpm_o()
    server.heard_rate, server.frame = call.HEARD, call.SLICE
    server.voices = server.duplex.voices
    return [hear, omni, speech, speak]


def _media(server, pipeline_: pipelines.Pipeline, prompt: list[int], media: list) -> tuple[list[int], dict, list[int]]:
    """The prompt with each clip's and image's token opened into its placeholders; the media as the pipeline's
    input; the images' grids."""
    tokens = {server.encoder.audio_token, server.encoder.image_token}
    if [t for t in prompt if t in tokens] != [m.token for m in media]:
        raise ValueError("the prompt's clips and images do not match the ones given")
    if any(m.tokens < 1 for m in media):
        raise ValueError("a clip is too short to hear")
    left = iter(media)
    opened = [x for t in prompt for x in ([-1] * next(left).tokens if t in tokens else [t])]
    inputs = {"media": [(("bytes", m.payload), m.tokens) for m in media]}
    return opened, inputs, [d for m in media if m.grid for d in m.grid]


def _seed(sampling: dict) -> dict:
    """The seed a request named, if it named one: what every node of a spoken answer that draws is given."""
    return {"seed": sampling["seed"]} if "seed" in sampling else {}


def _qwen_omni_request(
    server,
    pipeline_: pipelines.Pipeline,
    prompt: list[int],
    sampling: dict,
    voice: str,
    inputs: dict | None,
    grids: list[int],
) -> tuple:
    """What to open for text and speech from one chat prompt: pipeline, prompts, sampling, clocks, conds, inputs."""
    speaker = server.wav.speakers[voice]
    # The talker's prompt is the thinker's plus two; its codes must fit its context too.
    room = server.talker.lm.cfg.max_position - (len(prompt) + 2)
    if room < 1:
        raise TooLong(
            f"prompt ({len(prompt)}) leaves the talker no room in its context of {server.talker.lm.cfg.max_position}"
        )
    talker = {**server.talker.sampling, **_seed(sampling), "max_new": min(server.talker.sampling["max_new"], room)}
    t, k, w = server.lm.manifest.name, server.talker.manifest.name, server.wav.manifest.name
    return (
        pipeline_,
        {t: ("tokens", prompt), k: ("tokens", [-1] * (len(prompt) + 2))},
        {t: sampling, k: talker},
        {f"{w}.audio": server.playback()},
        {
            t: ("tokens", [speaker["bos_token"], *grids]),
            w: ("tokens", [server.wav.names.index(voice), *_seed(sampling).values()]),
        },
        inputs,
    )


def _qwen3_omni_request(
    server,
    pipeline_: pipelines.Pipeline,
    prompt: list[int],
    sampling: dict,
    voice: str,
    inputs: dict | None,
    grids: list[int],
) -> tuple:
    """Qwen3-Omni: the talker hears the user turns (each from its <|im_start|> to the next) and then the
    answer; its prompt is those positions and the nine the thinker adds around the first token."""
    start, user = server.turns
    marks = [i for i, t in enumerate(prompt) if t == start] + [len(prompt)]
    spans = [x for a, b in zip(marks, marks[1:]) if a + 1 < len(prompt) and prompt[a + 1] == user for x in (a, b)]
    heard = sum(b - a for a, b in zip(spans[::2], spans[1::2])) + 9
    room = server.talker.lm.cfg.max_position - heard
    if room < 1:
        raise TooLong(
            f"the user turns ({heard - 9}) leave the talker no room in its context of {server.talker.lm.cfg.max_position}"
        )
    talker = {**server.talker.sampling, **_seed(sampling), "max_new": min(server.talker.sampling["max_new"], room)}
    t, k, w = server.lm.manifest.name, server.talker.manifest.name, server.wav.manifest.name
    return (
        server.omni_pipeline,
        {t: ("tokens", prompt), k: ("tokens", [-1] * heard)},
        {t: {**sampling, "max_new": max(2, sampling["max_new"])}, k: talker},
        {f"{w}.audio": server.playback()},
        {t: ("tokens", [*prompt[-3:], *spans]), k: ("tokens", [server.talker.speakers[voice.lower()]])},
        None,
    )
