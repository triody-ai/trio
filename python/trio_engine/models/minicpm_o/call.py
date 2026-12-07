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
from collections import deque
from pathlib import Path

import numpy as np
import torch

from ...tokenizer import Detokenizer, Tokenizer
from .. import loader
from . import see
from . import voice as voices
from .hear import SECOND, Hear
from .layout import Tasks, Unit, query_of, tool_turn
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
    #: A call says who it is, in the system turn of its prompt.
    instructions = True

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

    def units(self) -> Answers:
        """A call's reader of which seconds the backbone has answered (`Answers`)."""
        return Answers(self.omni.tokens)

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


class Answers:
    """A call's reader of what its backbone answered, a unit at a time: given each event of its text (`text`),
    of its sound (`audio`, a unit's second of it) and where it heard it was cut (`cut`), the seconds of the
    call answered by it.

    The reader says of each unit what the backbone said of it, by the backbone's own rule (`Unit`): a second
    the speech decoder was given nothing of is answered with its `<unit>`, and one it was given something of
    when the flow hands its second of sound over (`Wave.step`, one a unit, in order).  A cut is told the
    backbone with its next step (`step.cut`), and the reader learns at which of its tokens (`Cut`): from there
    on it says what the backbone says knowing it, and what it gave the speech decoder before it knew is
    dropped with the stretch that was cut, its sound not to come.

    A unit may read no second: a result the call was told (`told`), read as soon as it came, between two
    seconds.  It is answered too, and its sound comes like any other's, but it is no second of the call's.
    When the model may be told one is the vendor's model server's rule (`quiet`)."""

    def __init__(self, t):
        self.t = t
        self.unit = Unit()
        #: The second the unit being said reads, None for a unit of what it was told; and of each unit the
        #: speech decoder was given, the second, in order, until its sound comes.
        self.second: int | None = 0
        self.spoken: deque[int | None] = deque()
        #: Seconds read to their end, and results told and not yet begun to be read.
        self.seconds, self.telling = 0, 0
        self.gave, self.fresh, self.at_cut = False, True, None
        #: The unit being said has been said to its end (its terminator): the next `<unit>`, or the end of the
        #: call's text, answers it.
        self.over = False
        #: The vendor's two generations: a turn the model is saying of its own accord, which a unit that
        #: listens or ends it finishes; and its answer to a result, which only the end of a turn finishes.
        self.talking = self.answering = False

    def text(self, tokens, pos: int = 0) -> list[int]:
        t, unit, done = self.t, self.unit, []
        for i, token in enumerate(tokens):
            if self.at_cut is not None and pos + i >= self.at_cut:
                done += [k for k in self.spoken if k is not None]
                self.spoken.clear()
                unit.stop()
                self.at_cut = None
            if token == t.unit:
                if self.second is not None:
                    if not self.gave:
                        done.append(self.second)
                    self.seconds += 1
                self.gave, self.fresh, self.over = False, True, False
                continue
            if self.fresh:  # the step that reads the next unit begins it, after any cut it is told
                unit.begin()
                self.second = None if self.telling else self.seconds
                self.answering |= bool(self.telling)
                self.telling -= bool(self.telling)
                self.fresh = False
            over, turn_over = unit.say(token, t)
            if not over:
                continue
            self.over = True
            if unit.gives(token, turn_over, t)[0] is not None:
                self.gave = True
                self.spoken.append(self.second)
            # What the vendor's model server reports of the unit (`streaming_generate`): it listened, or it
            # ended the turn and did not; a turn the caller stopped is over either way.
            listened, ended = token == t.listen, turn_over and token != t.listen
            stopped = unit.stopping or unit.hushed
            self.talking = not (listened or ended or stopped)
            self.answering &= not (ended or stopped)
        return done

    def end(self) -> list[int]:
        """The call is over, and nothing more of it is coming: no `<unit>` to answer the unit its text ended
        with, nor sound for the units whose stretch of speech it never closed.  Each is answered now, in order:
        what the backbone said of it was said.  A call whose microphone ends on a second's end, or as the model
        speaks, has every second answered so."""
        done = [k for k in self.spoken if k is not None]
        self.spoken.clear()
        return done + (self.text([self.t.unit]) if self.over and not self.fresh else [])

    def audio(self) -> list[int]:
        k = self.spoken.popleft() if self.spoken else None
        return [] if k is None else [k]

    def cut(self, pos: int) -> None:
        self.at_cut = pos

    def told(self) -> None:
        """A result goes in now: the next unit the backbone says reads it."""
        self.telling += 1

    def quiet(self, heard: int) -> bool:
        """Whether a result may go in now, `heard` positions of the call's microphone given: as the vendor's
        server lets one in (`append_prefill`), when the model is saying no turn and no answer, nothing told is
        still to be read, and all it said is out ("drain pending model output before backend prefill"): it has
        answered every whole second it was given, and every unit's sound has come.  It then reads the result
        at once, between the second it answered last and the one it hears now."""
        idle = not (self.talking or self.answering or self.telling or self.spoken)
        return idle and self.seconds == heard // SECOND


class Delegating(Duplex):
    """MiniCPM-o's call, with a model that hands off what takes long.  As it speaks it may say a task, which is
    no word of what is heard: the call is asked to do it, as OpenAI's Realtime API asks a client to call a
    function (`delegate`, with the task in words).  The call goes on meanwhile.  When the client has the result
    it tells the call (`told`), and the model reads it as a unit of its own as soon as it may be told
    (`Answers.quiet`), and speaks of it when it will.  What frames the task and the result is the checkpoint's
    (`Tokens`): `<delegate>` ... `</delegate>` and `<backend>` ... `</backend>`, or `<|delegate|>` closed by the
    unit and a tool turn (`tool_turn`).  A server told to (`harness`, `trio serve --delegate`) does the tasks
    itself, by the vendor's harness or by an OpenAI-compatible backend, and tells the call each result as a
    client would (`errands`)."""

    #: What does the model's tasks when the server was told to (`trio serve --delegate`): the vendor's harness,
    #: or an OpenAI-compatible backend.  None: the call's client does them.
    harness = None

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
        #: Tokens a result may be: what the ear sets aside to read one.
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
                    text = self.tokenizer.decode(task).strip()
                    # The action-token payload is `{"query": "..."}`; the words the call is asked are the query.
                    done.append(query_of(text) if self.omni.tokens.delegate_end is None else text)
            return heard, done

        return read

    async def errands(self, call: str):
        """What does call `call`'s tasks, if the server does them (`harness`)."""
        return None if self.harness is None else await self.harness.open(call, self.omni.tokens, self.tokenizer)

    def told(self, output: str, *, query: str = "", task_id: str = "", status: str = "ok") -> bytes:
        """A task's result as the ear reads it, the backbone's vectors of its tokens, in the backbone's precision.
        Where the checkpoint has `<backend>`, those frame the result's tokens.  Where the handoff is an action
        token, the result is the tool turn the checkpoint was trained on (`tool_turn`): `query` is the task in
        words and `task_id` the function call it answers.  What marks a unit or a task is not a result's to say,
        and is taken out of it, as the vendor's harness does.  A ValueError says why one is not told: nothing to
        say, or more than the ear reads."""
        t, text = self.omni.tokens, output
        marks = list(json.loads((self.path / "added_tokens.json").read_text()))
        while (bare := _without(text, marks)) != text:
            text = bare
        text = text.strip()
        if not text:
            raise ValueError("a result says something: this one is empty")
        if t.backend is not None:
            ids = [t.backend, *self.tokenizer.encode(text), t.backend_end]
            room = self.most - 2
        else:
            ids = self.tokenizer.encode(tool_turn(text, query=query, task_id=task_id, status=status))
            room = self.most
        if len(ids) > self.most:
            raise ValueError(f"a result is at most {room} tokens; this one is {len(ids) - (self.most - room)}")
        return self._vectors(ids)

    def _vectors(self, ids: list[int]) -> bytes:
        vectors = loader.rows(self.path, f"{self.omni.lm.prefix}model.embed_tokens.weight", ids)
        return vectors.to(self.hear.dtype).contiguous().view(torch.uint8).numpy().tobytes()

    def asked(self, call: int, opened: tuple[dict, dict, dict], text: str) -> tuple[dict, dict, dict, bytes]:
        """A question in words of what call `call` heard and saw, as the vendor's memory answers one: a branch of
        the call, its prompt to its `<unit>` and what the question recalls (`Omni.recall`, `Omni.branch`), told
        the question as a unit of its own (`streaming_prefill(text_list=[question])`), in the call's voice.  A
        server that keeps nothing of its calls (`trio serve --remember`) is asked nothing."""
        omni = self.omni.manifest.name
        if not self.omni.remember:
            raise ValueError("this server keeps nothing of a call to be asked of: it is served with --remember")
        ids = self.tokenizer.encode(text.strip())
        if not ids or len(ids) > self.most:
            raise ValueError(f"a question is 1 to {self.most} tokens; this one is {len(ids)}")
        prompts, sampling, conds = opened
        voice = conds[omni][1].decode() or None
        tokens, cond = self.omni.branch(prompts[omni][1], voice, self.omni.recall(call, ids))
        prompts = {**prompts, omni: ("tokens", tokens)}
        return prompts, {k: dict(v) for k, v in sampling.items()}, {**conds, omni: cond}, self._vectors(ids)

    def branched(self, branch: int | None, call: int, conds: dict) -> None:
        """The branch is opened (its ear begins as the call's is, `Hear.fork`), or was not (its vectors go)."""
        if branch is None:
            self.omni.unbranch(conds[self.omni.manifest.name])
        else:
            self.hear.fork(branch, call)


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
