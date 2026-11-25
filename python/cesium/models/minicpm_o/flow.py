"""MiniCPM-o's flow: the speech decoder's codes as frames of mel, a chunk of a turn at a time.

The first half of the vendor's token2wav (stepaudio2's `CausalMaskedDiffWithXvec`, streaming), the half before
the vocoder.  Codes come twenty-five a second; frames of mel leave fifty a second, eighty bins each.  Two
networks make them:

  a Conformer reads the codes, three ahead of those it answers (a turn's last chunk has none ahead, and is
  answered whole): six layers at the codes' rate, each code made two, four layers at the frames', and a
  projection to a frame's width.  What it gives is `mu`, what the frames are to say.
  an estimator, a transformer of sixteen blocks with a causal convolution in each, gives the velocity that
  takes noise to mel, told `mu` and who is speaking.  It is followed for `steps` Euler steps on a cosine
  schedule, two rows a step: one told everything and one told nothing, and the step taken is 1.7 of the first
  less 0.7 of the second.

A turn is spoken in a voice (`voice.py`), and begins where the voice's own codes and mel leave both networks:
the voice is run once as a chunk, its mel given to the estimator beside the noise, and what the networks keep
of it is the `Turn` every turn in that voice starts from.  Nothing of a turn is on the module: a chunk takes a
`Turn` and gives the next one, and leaves the one it took as it was.

How the vendor keeps a turn is kept here to the letter, since the mel is otherwise not the vendor's:

  the Conformer attends by relative position and the estimator by none at all, so the estimator's keys may be
  in any order, and the vendor's are newest first: a chunk's before those of the chunk before it, and the
  voice's last.
  an attention's keys are trimmed once they are more than the voice's frames and a hundred: to the first of
  them, as many as the voice's frames, and the last hundred.  Of the Conformer's second stage that is the voice
  and the turn's last two seconds.  Of the estimator's, newest first, it is the voice's last two seconds and
  the newest of the rest: a turn's frames push the voice's out, those before its last two seconds first, and
  then the turn's own oldest.  Of the Conformer's first stage it is the voice and the turn's first two seconds,
  and stays so: a code said after them is attended to by its own chunk's and by no later one's.
  a chunk's noise is the buffer's, from as many frames in as the estimator has keys.  Trimmed, that is the
  same place every time: once a turn has said two seconds, every chunk of it starts from the same noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

#: The checkpoint's `flow.yaml`: the codes there are, the networks' width and heads, a frame's bins, the
#: speaker's numbers, the codes the Conformer reads ahead and the frames a code is.
CODES, WIDTH, HEADS, BINS, SPEAKER, AHEAD, FRAMES_A_CODE = 6561, 512, 8, 80, 192, 3, 2
LAYERS, UP_LAYERS, BLOCKS, INNER = 6, 4, 16, 2048
#: The code of silence: what a voice's codes are followed by, for the Conformer to read ahead.
SILENCE = 4218
#: Euler steps, and how far the row told everything is preferred to the row told nothing.
STEPS, GUIDANCE = 10, 0.7
#: Keys an attention keeps of a turn beside the voice's, in frames; and the frames of noise there are.
RECENT, NOISE = 100, 50 * 600


@dataclass(frozen=True)
class Turn:
    """What a turn keeps between its chunks; or what B turns do that are as far along as each other, a row
    each.  Keys and values are side by side in the last dimension; the estimator's are a set an Euler step, two
    rows a turn: the B told everything, then the B told nothing."""

    speaker: torch.Tensor  # [B, 80]: who is speaking, as the estimator is told
    prompt: int  # frames of the voice's mel
    ahead: torch.Tensor  # [B, 512, 2]: the end of what the Conformer's first convolution last gave
    up: torch.Tensor  # [B, 512, 4]: the end of what its upsampling last read
    codes: torch.Tensor  # [6, B, 8, t, 128]: its first stage's keys and values, a code each
    frames: torch.Tensor  # [4, B, 8, 2 t, 128]: its second stage's, a frame each
    convs: torch.Tensor  # [steps, 16, 2 B, 1024, 2]: the end of what each block's two convolutions last read
    keys: torch.Tensor  # [steps, 16, 2 B, 8, T, 128]: the estimator's keys and values, newest first

    @property
    def shape(self) -> tuple[int, int, int]:
        """How far along it is: the voice's frames, the codes its Conformer keeps and the frames its estimator
        does.  Turns of one shape run as one."""
        return self.prompt, self.codes.shape[3], self.keys.shape[4]


def together(turns: list[Turn]) -> Turn:
    """Turns of one shape as rows of one."""
    twice = lambda name: torch.cat(  # noqa: E731
        [half for i in range(2) for half in (getattr(t, name).chunk(2, dim=2)[i] for t in turns)], dim=2
    )
    return Turn(
        speaker=torch.cat([t.speaker for t in turns]),
        prompt=turns[0].prompt,
        ahead=torch.cat([t.ahead for t in turns]),
        up=torch.cat([t.up for t in turns]),
        codes=torch.cat([t.codes for t in turns], dim=1),
        frames=torch.cat([t.frames for t in turns], dim=1),
        convs=twice("convs"),
        keys=twice("keys"),
    )


def apart(turn: Turn) -> list[Turn]:
    """The turns that were rows of one."""
    n = turn.speaker.shape[0]
    twice = lambda x, i: torch.cat([x[:, :, i : i + 1], x[:, :, n + i : n + i + 1]], dim=2)  # noqa: E731
    return [
        Turn(
            speaker=turn.speaker[i : i + 1],
            prompt=turn.prompt,
            ahead=turn.ahead[i : i + 1],
            up=turn.up[i : i + 1],
            codes=turn.codes[:, i : i + 1],
            frames=turn.frames[:, i : i + 1],
            convs=twice(turn.convs, i),
            keys=twice(turn.keys, i),
        )
        for i in range(n)
    ]


def _kept(past: torch.Tensor, prompt: int, dim: int) -> torch.Tensor:
    """An attention's keys along `dim` as the vendor trims them: once more than the voice's frames and
    `RECENT`, the first of them, as many as the voice's frames, and the last `RECENT`."""
    n = past.shape[dim]
    if n <= prompt + RECENT:
        return past
    return torch.cat([past.narrow(dim, 0, prompt), past.narrow(dim, n - RECENT, RECENT)], dim=dim)


# ----- the Conformer -----


def _positions(size: int, like: torch.Tensor) -> torch.Tensor:
    """ESPnet's relative positions [1, 2 size - 1, width]: from `size - 1` before, down to `size - 1` after."""
    at = torch.arange(size - 1, -size, -1, dtype=torch.float32)[:, None]
    rate = torch.exp(torch.arange(0, WIDTH, 2, dtype=torch.float32) * -(math.log(10000.0) / WIDTH))
    table = torch.zeros(2 * size - 1, WIDTH)
    table[:, 0::2], table[:, 1::2] = torch.sin(at * rate), torch.cos(at * rate)
    return table[None].to(like)


class _Embed(nn.Module):
    def __init__(self):
        super().__init__()
        self.out = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.LayerNorm(WIDTH, eps=1e-5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(x) * math.sqrt(WIDTH)


class _Lookahead(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1, self.conv2 = nn.Conv1d(WIDTH, WIDTH, AHEAD + 1), nn.Conv1d(WIDTH, WIDTH, 3)

    def forward(self, x: torch.Tensor, past: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Codes [B, T, width] to those of them with `AHEAD` after them [B, T - AHEAD, width]."""
        y = F.leaky_relu(self.conv1(x.transpose(1, 2)))
        return self.conv2(torch.cat([past, y], dim=2)).transpose(1, 2) + x[:, :-AHEAD], y[..., -2:]


class _RelativeAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_q, self.linear_k, self.linear_v, self.linear_out = (nn.Linear(WIDTH, WIDTH) for _ in range(4))
        self.linear_pos = nn.Linear(WIDTH, WIDTH, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros(HEADS, WIDTH // HEADS))
        self.pos_bias_v = nn.Parameter(torch.zeros(HEADS, WIDTH // HEADS))

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor, past: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x [B, T, width] over the S positions that are `past` [B, heads, S - T, 2 d] and itself; `positions`
        are those of S.  With it, `past` and its own keys and values after them."""
        B, T, _ = x.shape
        split = lambda y: y.view(y.shape[0], -1, HEADS, WIDTH // HEADS).transpose(1, 2)  # noqa: E731
        q = split(self.linear_q(x))
        past = torch.cat([past, torch.cat([split(self.linear_k(x)), split(self.linear_v(x))], dim=-1)], dim=2)
        k, v = past.chunk(2, dim=-1)
        S = k.shape[2]
        by_content = (q + self.pos_bias_u[:, None]) @ k.transpose(-2, -1)
        by_place = (q + self.pos_bias_v[:, None]) @ split(self.linear_pos(positions)).transpose(-2, -1)
        # A column a relative position [B, heads, T, 2 S - 1] to a column a key: row i, the last T of the S, is
        # shifted to begin at its own distance from the first key.
        by_place = F.pad(by_place, (1, 0)).view(B, HEADS, 2 * S, T)[:, :, 1:].reshape(B, HEADS, T, 2 * S - 1)[..., :S]
        attention = torch.softmax((by_content + by_place) / math.sqrt(WIDTH // HEADS), dim=-1)
        return self.linear_out((attention @ v).transpose(1, 2).reshape(B, T, WIDTH)), past


class _FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_1, self.w_2 = nn.Linear(WIDTH, INNER), nn.Linear(INNER, WIDTH)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(F.silu(self.w_1(x)))


class _ConformerLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn, self.feed_forward = _RelativeAttention(), _FeedForward()
        self.norm_ff, self.norm_mha = nn.LayerNorm(WIDTH, eps=1e-12), nn.LayerNorm(WIDTH, eps=1e-12)

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor, past: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attended, past = self.self_attn(self.norm_mha(x), positions, past)
        x = x + attended
        return x + self.feed_forward(self.norm_ff(x)), past


class _Upsample(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(WIDTH, WIDTH, 2 * FRAMES_A_CODE + 1)

    def forward(self, x: torch.Tensor, past: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Codes [B, T, width] to frames [B, 2 T, width]: each code twice, and a convolution over the five
        frames that end at each."""
        x = torch.cat([past, x.transpose(1, 2).repeat_interleave(FRAMES_A_CODE, dim=2)], dim=2)
        return self.conv(x).transpose(1, 2), x[..., -2 * FRAMES_A_CODE :]


class _Conformer(nn.Module):
    """The vendor's `UpsampleConformerEncoderV2`, named as the checkpoint names it under `encoder.`."""

    def __init__(self):
        super().__init__()
        self.embed, self.up_embed = _Embed(), _Embed()
        self.pre_lookahead_layer, self.up_layer = _Lookahead(), _Upsample()
        self.encoders = nn.ModuleList(_ConformerLayer() for _ in range(LAYERS))
        self.up_encoders = nn.ModuleList(_ConformerLayer() for _ in range(UP_LAYERS))
        self.after_norm = nn.LayerNorm(WIDTH, eps=1e-5)

    def forward(self, x: torch.Tensor, turn: Turn, last: bool) -> tuple[torch.Tensor, Turn]:
        """A chunk's codes, embedded [1, n, width], to its frames [1, F, width]: F is two for every code but
        the `AHEAD` read ahead, and for every code of a turn's last chunk."""
        x = self.embed(x)
        if last:
            x = F.pad(x, (0, 0, 0, AHEAD))
        x, ahead = self.pre_lookahead_layer(x, turn.ahead)
        positions, codes = _positions(turn.codes.shape[3] + x.shape[1], x), []
        for layer, past in zip(self.encoders, turn.codes):
            x, past = layer(x, positions, past)
            codes.append(past)
        x, up = self.up_layer(x, turn.up)
        x = self.up_embed(x)
        positions, frames = _positions(turn.frames.shape[3] + x.shape[1], x), []
        for layer, past in zip(self.up_encoders, turn.frames):
            x, past = layer(x, positions, past)
            frames.append(past)
        # The vendor keeps the first stage's keys twice over, to stack them with the second's, trims the stack
        # as one, and reads the first stage's back as the first half of what is left: of a voice of two seconds
        # or more, the first stage's first keys, as many as the voice's codes and fifty.
        twice = _kept(torch.stack(codes).repeat(1, 1, 1, 2, 1), turn.prompt, 3)
        codes = twice[:, :, :, : twice.shape[3] // 2]
        frames = _kept(torch.stack(frames), turn.prompt, 3)
        return self.after_norm(x), replace(turn, ahead=ahead, up=up, codes=codes, frames=frames)


# ----- the estimator -----


class _Time(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Times [B] in [0, 1] as vectors [B, width]."""
        rates = torch.exp(-math.log(10000) * torch.arange(128) / 128).to(t)
        angles = (t * 1000)[:, None] * rates[None]
        return self.mlp(torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1))


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        inner = WIDTH // HEADS
        self.to_q, self.to_k, self.to_v, self.proj = (nn.Linear(WIDTH, WIDTH) for _ in range(4))
        self.q_norm, self.k_norm = nn.LayerNorm(inner), nn.LayerNorm(inner)

    def forward(self, x: torch.Tensor, past: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x [B, T, width] over itself and `past` [B, heads, S, 2 d]; with it, its own keys and values and
        `past` after them."""
        B, T, _ = x.shape
        split = lambda y: y.view(B, T, HEADS, WIDTH // HEADS).transpose(1, 2)  # noqa: E731
        q, k, v = self.q_norm(split(self.to_q(x))), self.k_norm(split(self.to_k(x))), split(self.to_v(x))
        past = torch.cat([torch.cat([k, v], dim=-1), past], dim=2)
        out = F.scaled_dot_product_attention(q, *past.chunk(2, dim=-1))
        return self.proj(out.transpose(1, 2).reshape(B, T, WIDTH)), past


class _Convolutions(nn.Module):
    def __init__(self):
        super().__init__()
        # Named as the checkpoint names them: their places in the vendor's `Sequential`.
        self.block = nn.ModuleDict(
            {"1": nn.Conv1d(WIDTH, WIDTH, 3), "3": nn.LayerNorm(WIDTH), "6": nn.Conv1d(WIDTH, WIDTH, 3)}
        )

    def forward(self, x: torch.Tensor, past: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x [B, T, width], each convolution over the three frames that end at each; `past` [B, 2 width, 2] is
        the two frames before x's first, of what the first read and of what the second did."""
        first, second = past.split(WIDTH, dim=1)
        first = torch.cat([first, x.transpose(1, 2)], dim=2)
        x = F.mish(self.block["3"](self.block["1"](first).transpose(1, 2)))
        second = torch.cat([second, x.transpose(1, 2)], dim=2)
        return self.block["6"](second).transpose(1, 2), torch.cat([first[..., -2:], second[..., -2:]], dim=1)


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(WIDTH, 4 * WIDTH), nn.Linear(4 * WIDTH, WIDTH)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


def _norm(x: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(x, (WIDTH,), eps=1e-6)


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn, self.conv, self.mlp = _Attention(), _Convolutions(), _MLP()
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(WIDTH, 9 * WIDTH))

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, convs: torch.Tensor, keys: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # The time says how each part reads x (a shift and a scale) and how much of it is added (a gate).
        attn, mlp, conv = self.adaLN_modulation(t).split(3 * WIDTH, dim=-1)
        shift, scale, gate = attn.chunk(3, dim=-1)
        attended, keys = self.attn(_norm(x) * (1 + scale) + shift, keys)
        x = x + gate * attended
        shift, scale, gate = conv.chunk(3, dim=-1)
        convolved, convs = self.conv(_norm(x) * (1 + scale) + shift, convs)
        x = x + gate * convolved
        shift, scale, gate = mlp.chunk(3, dim=-1)
        return x + gate * self.mlp(_norm(x) * (1 + scale) + shift), convs, keys


class _Final(nn.Module):
    def __init__(self):
        super().__init__()
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(WIDTH, 2 * WIDTH))
        self.linear = nn.Linear(WIDTH, BINS)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(t).chunk(2, dim=-1)
        return self.linear(_norm(x) * (1 + scale) + shift)


class _Estimator(nn.Module):
    """The vendor's `DiT`, named as the checkpoint names it under `decoder.estimator.`."""

    def __init__(self):
        super().__init__()
        self.t_embedder = _Time()
        self.in_proj = nn.Linear(4 * BINS, WIDTH)
        self.blocks = nn.ModuleList(_Block() for _ in range(BLOCKS))
        self.final_layer = _Final()

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, convs: torch.Tensor, keys: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The velocity [B, 80, F] at times `t` [B] of x [B, 320, F]: the frames as they are, and under them
        what they are told.  `convs` [16, B, 1024, 2] and `keys` [16, B, 8, S, 128] are a step's; with the
        velocity, what the step keeps for the next chunk."""
        t = self.t_embedder(t)[:, None]
        x = self.in_proj(x.transpose(1, 2))
        kept_convs, kept_keys = [], []
        for block, conv, past in zip(self.blocks, convs, keys):
            x, conv, past = block(x, t, conv, past)
            kept_convs.append(conv)
            kept_keys.append(past)
        return self.final_layer(x, t).transpose(1, 2), torch.stack(kept_convs), torch.stack(kept_keys)


class _Solver(nn.Module):
    """What follows the estimator from noise to mel; the checkpoint's `decoder.`."""

    def __init__(self, steps: int):
        super().__init__()
        self.steps = steps
        self.estimator = _Estimator()

    def forward(self, x: torch.Tensor, told: torch.Tensor, turn: Turn) -> tuple[torch.Tensor, Turn]:
        """Noise x [B, 80, F] to mel, told `told` [B, 240, F]."""
        times = 1 - torch.cos(torch.linspace(0, 1, self.steps + 1, device=x.device, dtype=x.dtype) * 0.5 * torch.pi)
        t, dt = times[:1], times[1] - times[0]
        told = torch.cat([told, torch.zeros_like(told)])
        convs, keys = [], []
        for i in range(self.steps):
            v, conv, past = self.estimator(
                torch.cat([x.repeat(2, 1, 1), told], dim=1), t.expand(2 * len(x)), turn.convs[i], turn.keys[i]
            )
            everything, nothing = v.chunk(2)
            x = x + dt * ((1.0 + GUIDANCE) * everything - GUIDANCE * nothing)
            # The vendor's time is the sum of its steps, not the schedule's own: the last bits differ.
            t = t + dt
            if i + 1 < self.steps:
                dt = times[i + 2] - t
            convs.append(conv)
            keys.append(past)
        return x, replace(turn, convs=torch.stack(convs), keys=_kept(torch.stack(keys), turn.prompt, 4))


# ----- the flow -----


class Flow(nn.Module):
    """The flow, named as the checkpoint's `flow.pt` names it."""

    def __init__(self, steps: int = STEPS, seed: int = 0):
        super().__init__()
        self.input_embedding = nn.Embedding(CODES, WIDTH)
        self.spk_embed_affine_layer = nn.Linear(SPEAKER, BINS)
        self.encoder = _Conformer()
        self.encoder_proj = nn.Linear(WIDTH, BINS)
        self.decoder = _Solver(steps)
        #: The noise every chunk starts from, [1, 80, n].  The vendor's is drawn when its flow is made, from
        #: wherever torch's generator then is; to speak as a run of the vendor's did, put that run's here.
        noise = torch.randn(1, BINS, NOISE, generator=torch.Generator().manual_seed(seed))
        self.register_buffer("noise", noise, persistent=False)

    @classmethod
    def load(cls, models: Path | str, steps: int = STEPS, seed: int = 0) -> Flow:
        """`models`: the checkpoint's `assets/token2wav`."""
        flow = cls(steps, seed)
        flow.load_state_dict(torch.load(Path(models) / "flow.pt", map_location="cpu", weights_only=True))
        return flow

    def _begin(self, speaker: torch.Tensor, prompt: int) -> Turn:
        """A turn before its voice: nothing kept, and nothing before the convolutions' first frames."""
        w, steps = self.encoder_proj.weight, self.decoder.steps
        d = 2 * WIDTH // HEADS
        return Turn(
            speaker=self.spk_embed_affine_layer(F.normalize(speaker.to(w), dim=1)),
            prompt=prompt,
            ahead=w.new_zeros(1, WIDTH, 2),
            up=w.new_zeros(1, WIDTH, 2 * FRAMES_A_CODE),
            codes=w.new_zeros(LAYERS, 1, HEADS, 0, d),
            frames=w.new_zeros(UP_LAYERS, 1, HEADS, 0, d),
            convs=w.new_zeros(steps, BLOCKS, 2, 2 * WIDTH, 2),
            keys=w.new_zeros(steps, BLOCKS, 2, HEADS, 0, d),
        )

    @torch.inference_mode()
    def encode(self, codes: torch.Tensor, turn: Turn, last: bool) -> tuple[torch.Tensor, Turn]:
        """The Conformer's half of a chunk: its codes [B, n] to what its frames are to say, `mu` [B, 80, F]."""
        h, turn = self.encoder(self.input_embedding(codes), turn, last)
        return self.encoder_proj(h).transpose(1, 2), turn

    @torch.inference_mode()
    def solve(self, mu: torch.Tensor, turn: Turn, mel: torch.Tensor | None = None) -> tuple[torch.Tensor, Turn]:
        """The estimator's half: `mu` [B, 80, F] to mel [B, 80, F].  `mel` is given of a voice only: its own."""
        at, n = turn.keys.shape[4], mu.shape[2]
        told = [mu, turn.speaker[:, :, None].expand(-1, -1, n), torch.zeros_like(mu) if mel is None else mel]
        # Every row starts from the buffer's noise, as it would alone.
        noise = self.noise[:, :, at : at + n].expand(len(mu), -1, -1)
        return self.decoder(noise, torch.cat(told, dim=1), turn)

    @torch.inference_mode()
    def voice(self, codes: torch.Tensor, speaker: torch.Tensor, mel: torch.Tensor) -> Turn:
        """What every turn in a voice starts from: of the voice's codes [1, n], its speaker [1, 192] and its
        mel [1, 2 n, 80] (`voice.Voice`).  The vendor's `set_stream_cache`."""
        if mel.shape[1] != codes.shape[1] * FRAMES_A_CODE:
            raise ValueError(f"a voice of {codes.shape[1]} codes and {mel.shape[1]} frames of mel: two a code")
        codes = torch.cat([codes, codes.new_full((1, AHEAD), SILENCE)], dim=1)
        mu, turn = self.encode(codes, self._begin(speaker, mel.shape[1]), last=False)
        _, turn = self.solve(mu, turn, mel.to(mu).transpose(1, 2))
        return turn

    def chunk(self, codes: torch.Tensor, turn: Turn, last: bool) -> tuple[torch.Tensor, Turn]:
        """A chunk of a turn, or of B that are as far along (`together`): codes [B, n], the last `AHEAD` of
        them read ahead and said with the next chunk unless this is the turn's last, to mel [B, 80, F] and the
        turn after it.  The vendor's `stream`, as far as the vocoder."""
        mu, turn = self.encode(codes, turn, last)
        return self.solve(mu, turn)
