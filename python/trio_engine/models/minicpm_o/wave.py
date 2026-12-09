"""MiniCPM-o's voice: the speech decoder's codes as the waveform they are, a turn at a time.

A window over the codes, a second's twenty-five a step, or what the speech decoder said of a unit when it has
stopped sooner.  What it does with them is the vendor's `_generate_waveform_from_tokens`: a turn begins with
three codes of silence before its own; codes are spoken twenty-five at a time, with three more read ahead and
left for the next time (`flow.py`), as frames of mel and then as samples at 24 kHz (`hift.py`); a turn's first
unit is spoken as soon as it has five codes, whatever its length; and when the turn is over what is left is
spoken with nothing read ahead.  What is handed over of a unit is a second of sound: where a turn's first
unit is shorter, the silence is put before it, so that what follows is heard without a gap; a first unit of
fewer than five codes is a second of silence, and its codes are spoken with the next.  A unit the speech decoder
said no code of, with no turn being spoken, is handed over too, as no sound: every unit given is handed over.

A turn is spoken in a voice (`voice.py`), which the session names; what the flow and the vocoder keep of a
turn between its chunks is the turn's here, by session, and gone when the turn is over.  What the flow keeps
is large, a set of keys and values an Euler step for the voice and the turn's last two seconds, and is the
arena's: a slot for every turn that may be spoken at once, set aside when the stepper is bound, as are the
tensors the two networks' graphs run over.  The turns of a step
are a batch whatever each has said and however long its chunk is: the flow and the vocoder run them as rows
of one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import torch

from ...graph import position_rows
from ...stepper import Binding, Manifest, Stepper
from .. import loader
from ..snac import adopt
from . import flow as flows
from .hift import KEPT, HiFT, Tail
from .hift import RATE as SAMPLES
from .speech import RATE
from .voice import Voice

#: What of the checkpoint speaks, beside its weights: the flow, the vocoder and the readers of a voice, and the
#: voices' recordings.
ASSETS = ("assets/token2wav/*", "assets/*.wav")
#: Codes a turn's first unit must have before it is spoken: the vendor's, which is the fewest whose frames the
#: vocoder can hold a seam's worth of back.
FEWEST = 5
#: The most frames a chunk is: a turn's last, of all the codes a whole chunk has but one.
MOST = flows.FRAMES_A_CODE * (RATE + flows.AHEAD - 1)
#: What a turn's flow keeps that is the arena's: each of these, and the dimension it grows along, if it does.
KEPT_OF_A_TURN = {"ahead": None, "up": None, "codes": 3, "frames": 3, "convs": None, "keys": 4}


@dataclass
class _Turn:
    """A turn being spoken: what the flow and the vocoder keep of it, and the codes said and not yet spoken."""

    flow: flows.Turn
    tail: Tail
    #: Where in the arena what its flow keeps is.
    slot: int
    codes: list[int] = field(default_factory=lambda: [flows.SILENCE] * flows.AHEAD)
    #: Its first unit has not been cut into chunks yet.
    first: bool = True


class Wave(Stepper):
    def __init__(
        self,
        model: str,
        dtype: torch.dtype = torch.float32,
        name: str = "flow",
        slots: int = 64,
        steps: int = flows.STEPS,
        turns: int | None = None,
        longest: float = 8.0,
    ):
        """`dtype`: the flow's networks'; the vocoder is in floats whatever it is, since it sums a pitch into
        a phase.  `slots`: turns spoken as one batch.  `steps`: the flow's Euler steps a chunk; the
        checkpoint's own is ten.  `turns`: turns being spoken at once, of which a call has at most one (as
        many as `slots` unless said).  `longest`: seconds of the longest voice a turn may be spoken in: what
        a turn keeps is as large as its voice and two seconds more."""
        self.models = loader.resolve(model, also=ASSETS) / "assets" / "token2wav"
        self.dtype, self.steps = dtype, steps
        self.most = turns or slots
        #: The most frames of a voice, and with them the keys a turn keeps at most.
        self.voiced = round(longest * RATE) * flows.FRAMES_A_CODE
        self.manifest = Manifest(
            name=name,
            stride=RATE,
            max_num_batched_tokens=1 << 20,
            max_batch_size=slots,
            own_worker=True,
            slots=self.most,  # a call has at most one turn being spoken
        )
        #: Where every turn in a voice starts, by the voice's name.
        self.voices: dict[str, flows.Turn] = {}
        self.turns: dict[int, _Turn] = {}

    def bind(self, b: Binding) -> None:
        self.device = b.device
        self.flow = flows.Flow.load(self.models, self.steps, dtype=self.dtype).eval()
        self.hift = HiFT.load(str(self.models / "hift.pt")).eval()
        self.runs = [adopt(self.flow, b.arena), adopt(self.hift, b.arena)]
        self.arena = b.arena
        keys = self.voiced + flows.RECENT
        # A slot a turn for what its flow keeps: each tensor as large as it comes to with the longest voice.
        w, steps = self.flow.encoder_proj.weight, self.steps
        d = 2 * flows.WIDTH // flows.HEADS
        shapes = {
            "ahead": (flows.WIDTH, 2),
            "up": (flows.WIDTH, 2 * flows.FRAMES_A_CODE),
            "codes": (flows.LAYERS, 1, flows.HEADS, keys // 2, d),
            "frames": (flows.UP_LAYERS, 1, flows.HEADS, keys, d),
            "convs": (steps, flows.BLOCKS, 2, 2 * flows.WIDTH, 2),
            "keys": (steps, flows.BLOCKS, 2, flows.HEADS, keys, d),
        }
        self.kept = {name: self._zeros((self.most, *shape), w.dtype) for name, shape in shapes.items()}
        self.free = list(range(self.most))[::-1]
        if self.device.type == "cuda":
            # The two networks as graphs, for a batch of any of the sizes a step may be: of chunks as long as
            # the longest is, of turns in a voice as long as the longest.
            rows = position_rows(self.manifest.max_batch_size)
            self.flow.capture(rows, MOST, keys, self._zeros)
            self.hift.capture(rows, MOST + KEPT, self._zeros)

    def _zeros(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        """A tensor of the arena's, pinned, with nothing in it."""
        run = self.arena.reserve(math.prod(shape) * torch.empty(0, dtype=dtype).element_size())
        self.runs.append(run)
        return run.tensor(shape, dtype).zero_()

    def voice(self, name: str, voice: Voice) -> None:
        """A voice turns may be spoken in: no longer than the longest the stepper was made for."""
        if voice.mel.shape[1] > self.voiced:
            seconds = voice.mel.shape[1] / flows.FRAMES_A_CODE / RATE
            raise ValueError(f"a voice of {seconds:.1f} s: {self.voiced / flows.FRAMES_A_CODE / RATE:.0f} at most")
        to = lambda x: x.to(self.device)  # noqa: E731
        self.voices[name] = self.flow.voice(to(voice.codes), to(voice.speaker), to(voice.mel))

    def end(self, session: int) -> None:
        turn = self.turns.pop(session, None)
        if turn is not None:
            self.free.append(turn.slot)

    def _keep(self, slot: int, turn: flows.Turn) -> flows.Turn:
        """`turn` with what its flow keeps in the arena's slot `slot`: each tensor copied there."""
        kept = {}
        for name, along in KEPT_OF_A_TURN.items():
            mine, home = getattr(turn, name), self.kept[name][slot]
            if name in ("ahead", "up"):
                home = home[None]  # these are a row of a batch
            if along is not None:
                home = home.narrow(along, 0, mine.shape[along])
            kept[name] = home.copy_(mine)
        return replace(turn, **kept)

    def _chunks(self, turn: _Turn, last: bool) -> list[tuple[list[int], bool]]:
        """The chunks a turn's codes are spoken in now, each with whether it is the turn's last, as the vendor
        cuts them; what is not spoken yet stays the turn's."""
        whole, ahead = RATE + flows.AHEAD, flows.AHEAD
        out = []
        # A turn's first unit is spoken whatever its length; after it, a second's codes at a time.
        while len(turn.codes) >= (ahead + FEWEST if turn.first else whole):
            take = min(whole, len(turn.codes))
            out.append((turn.codes[:take], False))
            turn.codes = turn.codes[take - ahead :]
        if last:
            out.append((turn.codes, True))
            turn.codes = []
        turn.first = False
        return out

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        outs: list = [[] for _ in steps]
        said: dict[int, list[torch.Tensor]] = {}
        jobs: list[tuple[int, _Turn, list[tuple[list[int], bool]]]] = []
        over: list[int] = []
        for i, r in enumerate(steps):
            fresh = [t for pos, _, (_, v) in r.elements if pos >= r.to_pos - r.fresh for t in v]
            turn = self.turns.get(r.session)
            if turn is None:
                if not fresh:
                    # A unit given the speech decoder that said no code of it, and no turn being spoken: none
                    # of it is sound, and that is handed over, as every unit's sound is: what reads the call
                    # counts a unit given as answered when its sound comes.
                    outs[i] = [(("bytes", b""), 0)]
                    continue
                start = self.voices[bytes(r.cond[1]).decode()]
                turn = self.turns[r.session] = _Turn(start, Tail.start(1, self.device), self.free.pop())
            turn.codes += fresh
            jobs.append((i, turn, self._chunks(turn, r.last)))
            if r.last:
                over.append(r.session)
        # A row's chunks are spoken in order, and a chunk of every row at a time.
        while any(chunks for _, _, chunks in jobs):
            rows = [(i, turn, *chunks.pop(0)) for i, turn, chunks in jobs if chunks]
            # What a row keeps goes to its turn's slot as it is made; of a turn's last chunk nothing is kept.
            slots = [None if last else turn.slot for _, turn, _, last in rows]
            made = self.flow.chunks(
                [(torch.tensor(codes, device=self.device), turn.flow, last) for _, turn, codes, last in rows],
                keep=lambda i, flow, slots=slots: flow if slots[i] is None else self._keep(slots[i], flow),
            )
            spoken = self.hift.chunks([(mel, turn.tail, last) for (_, turn, _, last), (mel, _) in zip(rows, made)])
            for (i, turn, _, _), (_, flow), (speech, tail) in zip(rows, made, spoken):
                turn.flow, turn.tail = flow, tail
                said.setdefault(i, []).append(speech)
        for session in over:  # their slots are another turn's from the next step on, and not in this one
            self.end(session)
        for i, _, _ in jobs:
            wave = torch.cat(said.get(i, [torch.zeros(0, device=self.device)]))
            if not steps[i].last and len(wave) < SAMPLES:
                # A unit is a second of sound: where less of it was spoken (a turn's first, and none of it
                # when it has fewer codes than a chunk needs), its silence first.
                wave = torch.cat([wave.new_zeros(SAMPLES - len(wave)), wave])
            pcm = (wave.clamp(-1.0, 1.0) * 32767.0).to(torch.int16).cpu().numpy().tobytes()
            outs[i] = [(("bytes", pcm), len(wave))]
        return outs
