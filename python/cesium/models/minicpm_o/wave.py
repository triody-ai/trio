"""MiniCPM-o's voice: the speech decoder's codes as the waveform they are, a turn at a time.

A window over the codes, a second's twenty-five a step, or what the speech decoder said of a unit when it has
stopped sooner.  What it does with them is the vendor's `_generate_waveform_from_tokens`: a turn begins with
three codes of silence before its own; codes are spoken twenty-five at a time, with three more read ahead and
left for the next time (`flow.py`), as frames of mel and then as samples at 24 kHz (`hift.py`); a turn's first
unit is spoken as soon as it has five codes, whatever its length; and when the turn is over what is left is
spoken with nothing read ahead.  What is handed over of a unit is a second of sound: where a turn's first
unit is shorter, the silence is put before it, so that what follows is heard without a gap; a first unit of
fewer than five codes is a second of silence, and its codes are spoken with the next.

A turn is spoken in a voice (`voice.py`), which the session names; what the flow and the vocoder keep of a
turn between its chunks is the turn's here, by session, and gone when the turn is over.  The turns of a step
are a batch whatever each has said: the flow runs them as rows of one, and the vocoder those of them that
have as many frames.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ...graph import position_rows
from ...stepper import Binding, Manifest, Stepper
from .. import loader
from ..snac import adopt
from . import flow as flows
from .hift import KEPT, TAIL, HiFT, Tail
from .hift import RATE as SAMPLES
from .speech import RATE
from .voice import Voice

#: Codes a turn's first unit must have before it is spoken: the vendor's, which is the fewest whose frames the
#: vocoder can hold a seam's worth of back.
FEWEST = 5
#: The most frames a chunk is: a turn's last, of all the codes a whole chunk has but one.
MOST = flows.FRAMES_A_CODE * (RATE + flows.AHEAD - 1)
#: The keys a turn keeps are captured for in steps of these: a voice a little longer is the same graphs.
KEYS = 128


@dataclass
class _Turn:
    """A turn being spoken: what the flow and the vocoder keep of it, and the codes said and not yet spoken."""

    flow: flows.Turn
    tail: Tail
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
    ):
        """`dtype`: the flow's networks'; the vocoder is in floats whatever it is, since it sums a pitch into
        a phase.  `steps`: the flow's Euler steps a chunk; the checkpoint's own is ten."""
        self.models = loader.resolve(model) / "assets" / "token2wav"
        self.dtype, self.steps = dtype, steps
        self.manifest = Manifest(
            name=name, stride=RATE, max_num_batched_tokens=1 << 20, max_batch_size=slots, own_worker=True
        )
        #: Where every turn in a voice starts, by the voice's name.
        self.voices: dict[str, flows.Turn] = {}
        self.turns: dict[int, _Turn] = {}

    def bind(self, b: Binding) -> None:
        self.device = b.device
        self.flow = flows.Flow.load(self.models, self.steps, dtype=self.dtype).eval()
        self.hift = HiFT.load(str(self.models / "hift.pt")).eval()
        self.runs = [adopt(self.flow, b.arena), adopt(self.hift, b.arena)]
        if self.device.type == "cuda":
            # The vocoder, for every length a chunk may be, with the frames kept before it or (a turn's first)
            # without: a row at a time, and of whole chunks, which a turn is mostly made of, a batch.
            whole = flows.FRAMES_A_CODE * RATE + KEPT
            lengths = range(flows.FRAMES_A_CODE, MOST + 1, flows.FRAMES_A_CODE)
            alone = [shape for frames in lengths for shape in ((1, frames, 0), (1, frames + KEPT, TAIL))]
            self.hift.capture(alone + [(rows, whole, TAIL) for rows in position_rows(self.manifest.max_batch_size)])

    def voice(self, name: str, voice: Voice) -> None:
        """A voice turns may be spoken in.  On a card the flow's steps are captured for turns in it, unless
        they were for a voice as long: a batch of any of the sizes a step may be, of chunks of any length."""
        to = lambda x: x.to(self.device)  # noqa: E731
        start = self.voices[name] = self.flow.voice(to(voice.codes), to(voice.speaker), to(voice.mel))
        keys = start.prompt + flows.RECENT
        if self.device.type == "cuda" and all(keys > most for _, _, most in self.flow.captured):
            self.flow.capture(position_rows(self.manifest.max_batch_size), MOST, -(-keys // KEYS) * KEYS)

    def end(self, session: int) -> None:
        self.turns.pop(session, None)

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
        for i, r in enumerate(steps):
            fresh = [t for pos, _, (_, v) in r.elements if pos >= r.to_pos - r.fresh for t in v]
            turn = self.turns.get(r.session)
            if turn is None:
                if not fresh:
                    continue  # a turn that ended before it said a code
                start = self.voices[bytes(r.cond[1]).decode()]
                turn = self.turns[r.session] = _Turn(start, Tail.start(1, self.device))
            turn.codes += fresh
            jobs.append((i, turn, self._chunks(turn, r.last)))
            if r.last:
                del self.turns[r.session]
        # A row's chunks are spoken in order, and a chunk of every row at a time.
        while any(chunks for _, _, chunks in jobs):
            rows = [(i, turn, *chunks.pop(0)) for i, turn, chunks in jobs if chunks]
            made = self.flow.chunks(
                [(torch.tensor(codes, device=self.device), turn.flow, last) for _, turn, codes, last in rows]
            )
            alike: dict[tuple, list[int]] = {}
            for k, ((_, turn, _, last), (mel, flow)) in enumerate(zip(rows, made)):
                turn.flow = flow
                alike.setdefault((mel.shape[1], last, turn.tail.speech.shape[1] == 0), []).append(k)
            for (_, last, _), ks in alike.items():
                tail = Tail(*(torch.cat(part) for part in zip(*(rows[k][1].tail for k in ks))))
                speech, tail = self.hift.stream(torch.stack([made[k][0] for k in ks]), tail, last)
                for j, k in enumerate(ks):
                    rows[k][1].tail = Tail(*(part[j : j + 1] for part in tail))
                    said.setdefault(rows[k][0], []).append(speech[j])
        for i, _, _ in jobs:
            wave = torch.cat(said.get(i, [torch.zeros(0, device=self.device)]))
            if not steps[i].last and len(wave) < SAMPLES:
                # A unit is a second of sound: where less of it was spoken (a turn's first, and none of it
                # when it has fewer codes than a chunk needs), its silence first.
                wave = torch.cat([wave.new_zeros(SAMPLES - len(wave)), wave])
            pcm = (wave.clamp(-1.0, 1.0) * 32767.0).to(torch.int16).cpu().numpy().tobytes()
            outs[i] = [(("bytes", pcm), len(wave))]
        return outs
