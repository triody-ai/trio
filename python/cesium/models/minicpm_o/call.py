"""MiniCPM-o on the line: what a server asks of the model to begin a call, and to read one out.

A call is opened on the model's whole pipeline, and three of its nodes are told something: the backbone its
prompt (who it is, and the voice it answers in, as the ear heard that voice), the speech decoder that its own
is empty, and the node that speaks, which voice.  A voice is a reference recording, one of the checkpoint's own
(`assets/*.wav`): it is read the first time a call asks for it, by the ear for the backbone and by the flow's
reader for the node that speaks, and every later call in it shares what was made.
"""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import torch

from ...tokenizer import Detokenizer, Tokenizer
from .. import loader
from . import see
from . import voice as voices
from .hear import Hear
from .layout import Tasks, Unit
from .omni import Omni
from .speech import Speech
from .wave import Wave

#: The microphone as a call gives it: its rate, and the samples of what a beat takes of it, a tenth of a second.
HEARD, SLICE = voices.RATE, voices.RATE // 10
#: What the model is told it is when a call says nothing of it: the vendor's own.
INSTRUCTIONS = "Streaming Omni Conversation."
#: The voice the vendor's own loop answers in, when a call names none.
VOICE = "HT_ref_audio"


def recording(path: Path) -> np.ndarray:
    """A reference recording as the model's readers take one: samples at 16 kHz in [-1, 1], one channel."""
    import torch
    import torchaudio

    with wave.open(str(path)) as f:
        if f.getsampwidth() != 2:
            raise ValueError(f"{path.name} is not PCM16")
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).reshape(-1, f.getnchannels())
        rate = f.getframerate()
    samples = torch.from_numpy(pcm.astype(np.float32).mean(axis=1) / 32768.0)
    if rate != HEARD:
        samples = torchaudio.functional.resample(samples, rate, HEARD)
    return samples.numpy()


class Duplex:
    """The model as `calls.py` asks a full-duplex model: what a call of it may be asked for (`capabilities`),
    the voices there are, how one is opened (`open`), and its text as words (`wordless`, `piece`)."""

    #: The call's audio is not a frame out for a frame in: a second is answered with a second of sound when the
    #: model speaks and with nothing when it listens, so what it says is dated by the microphone alone.
    paced = False
    #: A call may show it what a camera shows: an image as an event carries one (`frame`), or the pixels of a
    #: video track (`picture`), either made the frame the eye reads.
    sees = True

    def __init__(self, hear: Hear, omni: Omni, speech: Speech, speak: Wave):
        self.hear, self.omni, self.speech, self.speak = hear, omni, speech, speak
        self.path = omni.path
        recordings = sorted(p.stem for p in (self.path / "assets").glob("*.wav"))
        #: The voices a call may name: the checkpoint's reference recordings, the vendor's own first.
        self.voices = sorted(recordings, key=lambda name: name != VOICE)
        self.loaded: set[str] = set()
        self.sampling, self.wordless = omni.sampling, omni.wordless
        #: What a call may ask of the model (LiveKit's RealtimeCapabilities).  It speaks, listens while it does
        #: and yields when spoken over, of itself; who it is is said once, when the call begins.
        self.capabilities = {
            "audio_output": True,
            "supports_overlapping_speech": True,
            "turn_detection": False,
            "user_transcription": False,
            "message_truncation": False,
            "mutable_instructions": False,
            "mutable_chat_context": False,
            "mutable_tools": False,
            "manual_function_calls": False,
            "auto_tool_reply_generation": False,
        }
        self._tokenizer: Tokenizer | None = None

    @property
    def tokenizer(self) -> Tokenizer:
        if self._tokenizer is None:
            self._tokenizer = Tokenizer(self.path)
        return self._tokenizer

    def bound(self) -> None:
        """The steppers hold their memory: the first voice is read now, and the graphs a turn in it is spoken
        through are made, so that no call waits for them."""
        if self.voices:
            self.voice(self.voices[0])

    def voice(self, name: str) -> None:
        """Have the voice `name` read, if it is not: by the ear, as the backbone hears it in a prompt, and by
        the flow's reader, as a turn is spoken in it."""
        if name in self.loaded:
            return
        if name not in self.voices:
            raise ValueError(f"no voice {name}: {', '.join(self.voices)}")
        heard = recording(self.path / "assets" / f"{name}.wav")
        self.omni.voices[name] = self.hear.voice(heard).float().cpu()
        self.speak.voice(name, voices.read(heard, self.speak.models))
        self.loaded.add(name)

    def open(self, voice: str, instructions: str = "") -> tuple[dict, dict, dict]:
        """A call in `voice`, the model told it is `instructions`: the prompts, the sampling and the conds it is
        opened with, each by the stepper it is for.  The backbone's prompt is the vendor's: a system turn of
        the instructions and the voice's recording, and the `<unit>` the first second follows."""
        self.voice(voice)
        tok = self.tokenizer
        before = tok.encode(f"<|im_start|>system\n{instructions or INSTRUCTIONS}\n<|audio_start|>")
        after = tok.encode("<|audio_end|><|im_end|>")
        prompt, cond = self.omni.prompt(before, voice, tuple(after))
        omni, speech, speak = (s.manifest.name for s in (self.omni, self.speech, self.speak))
        prompts = {omni: ("tokens", prompt), speech: ("tokens", [])}
        sampling = {omni: dict(self.omni.sampling), speech: dict(self.speech.sampling)}
        return prompts, sampling, {omni: cond, speak: cond}

    def frame(self, image: bytes) -> bytes:
        """An image a call's camera sent (a JPEG, a PNG), as the frame the eye reads: decoded, and resized as the
        vendor's processor would.  Tens of milliseconds of a core, which a server spends off its loop."""
        import io

        from PIL import Image

        eye = self.hear.eye
        return see.frame(Image.open(io.BytesIO(image)), eye.scale, eye.patch)

    def picture(self, pixels) -> bytes:
        """A frame a call's camera sent over a video track, [height, width, 3] of uint8, as the eye reads one."""
        eye = self.hear.eye
        return see.frame(pixels, eye.scale, eye.patch)

    def units(self):
        """A call's reader of which seconds it has answered: given each output (its text's tokens, or a unit's
        sound), the units answered by it.  A unit is closed by the backbone's `<unit>`; one the speech decoder
        was given nothing of (`Unit.gives`, which the backbone asks too) is answered then, and one it speaks
        when its second of sound is handed over: the flow hands over one for every unit spoken (`Wave.step`),
        in order.  This is how scripts/minicpm_o_calls.py reads a unit's answer in process."""
        from collections import deque

        given = _given(self.omni.tokens)
        spoken: deque[int] = deque()
        closed = [0]

        def read(kind: str, data) -> list[int]:
            if kind == "audio":
                return [spoken.popleft()] if spoken else []
            done = []
            for token in data:
                if (unit := given(token)) is None:
                    continue
                k, closed[0] = closed[0], closed[0] + 1
                (spoken if unit[0] else done).append(k)
            return done

        return read

    def turns(self):
        """A call's reader of where the model stops speaking: given each output as `units` is, whether what it
        said is all handed over.  A stretch of speech ends at the unit that closes it (`Unit.gives`), and the
        speech decoder takes a step for every unit given something and for that one, each a piece of sound;
        when the last is out, so is the stretch: the end a client plays to."""
        given = _given(self.omni.tokens)
        owed, talking, closing = 0, False, False

        def read(kind: str, data) -> bool:
            nonlocal owed, talking, closing
            if kind == "audio":
                owed -= 1
            else:
                for token in data:
                    if (unit := given(token)) is None:
                        continue
                    gave, closes = unit
                    # A stretch that closes with nothing said was never begun, and is no step.
                    owed += gave or (closes and talking)
                    closing |= closes and (talking or gave)
                    talking = (talking or gave) and not closes
            if closing and owed <= 0:
                owed, closing = 0, False
                return True
            return False

        return read

    def words(self):
        """A call's text as it is read out: what takes its tokens one at a time and gives the text each
        completes, which is nothing while a character is still a token short."""
        return Detokenizer(self.tokenizer).push


class Delegating(Duplex):
    """Realtime-Venus on the line: MiniCPM-o's call, with a model that hands off what takes long.  As it speaks
    it may say a task (`<delegate>` ... `</delegate>`), which is no word of what is heard: the call is asked to
    do it, as OpenAI's Realtime API asks a client to call a function (`delegate`, with the task in words).  The
    call goes on meanwhile.  When the client has the result it tells the call (`told`), and the model reads it
    with the next second it hears, as the vendor's harness tells it (`<backend>` ... `</backend>`), and speaks
    of it when it will."""

    #: What a call may be asked to do, as a Realtime session says its tools.
    tools = [
        {
            "type": "function",
            "name": "delegate",
            "description": "A task the model hands off, in words. Do it and give its result as the output: the "
            "model speaks of it when it is told.",
            "parameters": {"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]},
        }
    ]

    def __init__(self, hear: Hear, omni: Omni, speech: Speech, speak: Wave):
        super().__init__(hear, omni, speech, speak)
        #: It answers a result of its own accord: the call tells it, and need not ask for a response.
        self.capabilities = {**self.capabilities, "auto_tool_reply_generation": True}
        #: Tokens of a result a call may tell at once: what a second carries beside what was heard.
        self.most = hear.told

    def tasks(self):
        """A call's reader of what the model hands off: given the tokens of its text as they come, those the call
        hears, and the tasks completed by them, in words."""
        tasks = Tasks(self.omni.tokens)

        def read(tokens: list[int]) -> tuple[list[int], list[str]]:
            heard, done = [], []
            for token in tokens:
                hears, task = tasks.read(token)
                if hears:
                    heard.append(token)
                if task is not None:
                    done.append(self.tokenizer.decode(task).strip())
            return heard, done

        return read

    def told(self, output: str) -> bytes:
        """A task's result as a second carries it to the ear: `<backend>` and `</backend>` around the result's
        tokens, as the backbone's vectors of them, in the backbone's precision.  What marks a unit or a task is not
        a result's to say, and is taken out of it, as the vendor's harness does.  A ValueError says why one is not
        told: nothing to say, or more than a second carries."""
        t, text = self.omni.tokens, output
        marks = list(json.loads((self.path / "added_tokens.json").read_text()))
        while (bare := _without(text, marks)) != text:
            text = bare
        text = text.strip()
        if not text:
            raise ValueError("a result says something: this one is empty")
        ids = [t.backend, *self.tokenizer.encode(text), t.backend_end]
        if len(ids) > self.most:
            raise ValueError(f"a result is at most {self.most - 2} tokens; this one is {len(ids) - 2}")
        vectors = loader.rows(self.path, f"{self.omni.lm.prefix}model.embed_tokens.weight", ids)
        vectors = vectors.to(self.hear.dtype).contiguous().view(torch.uint8)
        return see.HEADER.pack(0, len(ids)) + vectors.numpy().tobytes()


def _without(text: str, marks: list[str]) -> str:
    for mark in marks:
        text = text.replace(mark, "")
    return text


def _given(t):
    """What is read of the backbone's text a token at a time: nothing until a `<unit>` closes a unit, and then
    whether the speech decoder was given any of it, and whether the stretch of speech closes with it, by the
    rule the backbone gives by (`Unit.gives`); `t` is the backbone's tokens."""
    unit, gives = Unit(), [(False, False)]

    def read(token: int) -> tuple[bool, bool] | None:
        if token == t.unit:
            unit.begin()
            return gives[0]
        over, turn_over = unit.say(token, t)
        if over:
            kept, closes = unit.gives(token, turn_over, t)
            gives[0] = (kept is not None, closes)
        return None

    return read
