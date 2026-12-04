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

Turns are spoken together, whatever each has said and however many codes its chunk is: a row a turn, as long
as the longest, and nothing where a row is shorter.  Nothing a row is given is read from where it is not:
every convolution reads only what is before the frame it answers, and an attention is told which keys are a
row's.  What a row keeps is cut from where its own chunk ended.

On a card the Euler steps are some five thousand launches from Python a chunk, a tenth of a second whatever
the rows, and the math of a row is a hundredth of that: `capture` makes them a CUDA graph a batch size, over
tensors as large as the largest batch, and a batch that fits one is put there and replayed.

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
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from ...graph import Captured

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
    """What a turn keeps between its chunks.  Keys and values are side by side in the last dimension; the
    estimator's are a set an Euler step, of two rows: the one told everything, then the one told nothing."""

    speaker: torch.Tensor  # [1, 80]: who is speaking, as the estimator is told
    prompt: int  # frames of the voice's mel
    ahead: torch.Tensor  # [1, 512, 2]: the end of what the Conformer's first convolution last gave
    up: torch.Tensor  # [1, 512, 4]: the end of what its upsampling last read
    codes: torch.Tensor  # [6, 1, 8, t, 128]: its first stage's keys and values, a code each
    frames: torch.Tensor  # [4, 1, 8, 2 t, 128]: its second stage's, a frame each
    convs: torch.Tensor  # [steps, 16, 2, 1024, 2]: the end of what each block's two convolutions last read
    keys: torch.Tensor  # [steps, 16, 2, 8, T, 128]: the estimator's keys and values, newest first


def _together(parts: list[torch.Tensor], rows: int, along: int, front: bool = False) -> torch.Tensor:
    """Tensors that differ along `along` as rows of one, along `rows`: as long as the longest, with nothing
    after a shorter one, or with `front` before it."""
    longest = max(p.shape[along] for p in parts)
    shape = list(parts[0].shape)
    shape[rows], shape[along] = sum(p.shape[rows] for p in parts), longest
    out, at = parts[0].new_zeros(shape), 0
    for p in parts:
        k, n = p.shape[rows], p.shape[along]
        out.narrow(rows, at, k).narrow(along, longest - n if front else 0, n).copy_(p)
        at += k
    return out


def _ends(x: torch.Tensor, at: torch.Tensor, n: int) -> torch.Tensor:
    """Of x [B, C, N], the n columns before column `at` [B]: a row's own."""
    index = (at[:, None] - n + torch.arange(n, device=x.device)).clamp(min=0)
    return x.gather(2, index[:, None].expand(-1, x.shape[1], -1))


def _kept(past: torch.Tensor, prompt: int, dim: int) -> torch.Tensor:
    """An attention's keys along `dim` as the vendor trims them: once more than the voice's frames and
    `RECENT`, the first of them, as many as the voice's frames, and the last `RECENT`."""
    n = past.shape[dim]
    if n <= prompt + RECENT:
        return past
    return torch.cat([past.narrow(dim, 0, prompt), past.narrow(dim, n - RECENT, RECENT)], dim=dim)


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
        """Codes [B, T, width] to those of them with `AHEAD` after them [B, T - AHEAD, width]; and what the
        first convolution gave [B, width, T - AHEAD], whose end the next chunk begins with."""
        y = F.leaky_relu(self.conv1(x.transpose(1, 2)))
        return self.conv2(torch.cat([past, y], dim=2)).transpose(1, 2) + x[:, :-AHEAD], y


class _RelativeAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_q, self.linear_k, self.linear_v, self.linear_out = (nn.Linear(WIDTH, WIDTH) for _ in range(4))
        self.linear_pos = nn.Linear(WIDTH, WIDTH, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros(HEADS, WIDTH // HEADS))
        self.pos_bias_v = nn.Parameter(torch.zeros(HEADS, WIDTH // HEADS))

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor, past: torch.Tensor, real: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x [B, T, width] over the S positions that are `past` [B, heads, S - T, 2 d] and itself; `positions`
        are those of S, and `real` [B, S] says which of them are a row's.  With it, its own keys and values."""
        B, T, _ = x.shape
        split = lambda y: y.view(y.shape[0], -1, HEADS, WIDTH // HEADS).transpose(1, 2)  # noqa: E731
        q = split(self.linear_q(x))
        own = torch.cat([split(self.linear_k(x)), split(self.linear_v(x))], dim=-1)
        k, v = torch.cat([past, own], dim=2).chunk(2, dim=-1)
        S = k.shape[2]
        by_content = (q + self.pos_bias_u[:, None]) @ k.transpose(-2, -1)
        by_place = (q + self.pos_bias_v[:, None]) @ split(self.linear_pos(positions)).transpose(-2, -1)
        # A column a relative position [B, heads, T, 2 S - 1] to a column a key: row i, the last T of the S, is
        # shifted to begin at its own distance from the first key.
        by_place = F.pad(by_place, (1, 0)).view(B, HEADS, 2 * S, T)[:, :, 1:].reshape(B, HEADS, T, 2 * S - 1)[..., :S]
        scores = ((by_content + by_place) / math.sqrt(WIDTH // HEADS)).masked_fill(~real[:, None, None], -torch.inf)
        return self.linear_out((torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(B, T, WIDTH)), own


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
        self, x: torch.Tensor, positions: torch.Tensor, past: torch.Tensor, real: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attended, own = self.self_attn(self.norm_mha(x), positions, past, real)
        x = x + attended
        return x + self.feed_forward(self.norm_ff(x)), own


class _Upsample(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(WIDTH, WIDTH, 2 * FRAMES_A_CODE + 1)

    def forward(self, x: torch.Tensor, past: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Codes [B, T, width] to frames [B, 2 T, width]: each code twice, and a convolution over the five
        frames that end at each.  And what it read [B, width, 4 + 2 T], whose end the next chunk begins with."""
        x = torch.cat([past, x.transpose(1, 2).repeat_interleave(FRAMES_A_CODE, dim=2)], dim=2)
        return self.conv(x).transpose(1, 2), x


class _Conformer(nn.Module):
    """The vendor's `UpsampleConformerEncoderV2`, named as the checkpoint names it under `encoder.`."""

    def __init__(self):
        super().__init__()
        self.embed, self.up_embed = _Embed(), _Embed()
        self.pre_lookahead_layer, self.up_layer = _Lookahead(), _Upsample()
        self.encoders = nn.ModuleList(_ConformerLayer() for _ in range(LAYERS))
        self.up_encoders = nn.ModuleList(_ConformerLayer() for _ in range(UP_LAYERS))
        self.after_norm = nn.LayerNorm(WIDTH, eps=1e-5)

    def _attend(
        self, layers: nn.ModuleList, x: torch.Tensor, past: list[torch.Tensor], said: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A stage's layers over x [B, T, width], a row over its own `past` [layers, 1, heads, S, 2 d] and
        the `said` [B] of x that are its own.  A row's keys are side by side, its past's and then its own, and
        end where the longest's do: a place is as far from another as it would be alone.  With x, the keys
        and values the layers made of it [layers, B, heads, T, 2 d]."""
        had = torch.tensor([p.shape[3] for p in past], device=x.device)
        past = _together(past, rows=1, along=3, front=True)
        S, at = past.shape[3], torch.arange(past.shape[3] + x.shape[1], device=x.device)
        real = (at >= S - had[:, None]) & (at < S + said[:, None])
        positions, made = _positions(len(at), x), []
        for layer, keys in zip(layers, past):
            x, own = layer(x, positions, keys, real)
            made.append(own)
        return x, torch.stack(made)

    def forward(
        self, x: torch.Tensor, n: torch.Tensor, said: torch.Tensor, turns: list[Turn]
    ) -> tuple[torch.Tensor, list[Turn]]:
        """Chunks' codes, embedded [B, N, width], to their frames [B, F, width].  A row has `n` [B] codes and
        answers `said` [B] of them: all but the `AHEAD` it reads ahead, or all of them if the chunk is its
        turn's last, which reads nothing ahead.  N is `AHEAD` more than the most said, F two for each of
        those; a row's frames are two for each code it answers."""
        real = torch.arange(x.shape[1], device=x.device) < n[:, None]
        x = self.embed(x) * real[:, :, None]
        x, y = self.pre_lookahead_layer(x, torch.cat([t.ahead for t in turns]))
        ahead = _ends(y, said, 2)
        x, codes = self._attend(self.encoders, x, [t.codes for t in turns], said)
        x, read = self.up_layer(x, torch.cat([t.up for t in turns]))
        up = _ends(read, 2 * FRAMES_A_CODE + FRAMES_A_CODE * said, 2 * FRAMES_A_CODE)
        x, frames = self._attend(self.up_encoders, self.up_embed(x), [t.frames for t in turns], FRAMES_A_CODE * said)
        after = []
        for i, (turn, k) in enumerate(zip(turns, said.tolist())):
            mine = torch.cat([turn.codes, codes[:, i : i + 1, :, :k]], dim=3)
            # The vendor keeps the first stage's keys twice over, to stack them with the second's, trims the
            # stack as one, and reads the first stage's back as the first half of what is left: of a voice of
            # two seconds or more, the first stage's first keys, as many as the voice's codes and fifty.
            twice = _kept(mine.repeat(1, 1, 1, 2, 1), turn.prompt, 3)
            both = torch.cat([turn.frames, frames[:, i : i + 1, :, : FRAMES_A_CODE * k]], dim=3)
            after.append(
                replace(
                    turn,
                    ahead=ahead[i : i + 1],
                    up=up[i : i + 1],
                    codes=twice[:, :, :, : twice.shape[3] // 2],
                    frames=_kept(both, turn.prompt, 3),
                )
            )
        return self.after_norm(x), after


class _Time(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Times [B] in [0, 1] as vectors [B, width]."""
        rates = torch.exp(-math.log(10000) * torch.arange(128, device=t.device) / 128).to(t)
        angles = (t * 1000)[:, None] * rates[None]
        return self.mlp(torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).to(self.mlp[0].weight.dtype))


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        inner = WIDTH // HEADS
        self.to_q, self.to_k, self.to_v, self.proj = (nn.Linear(WIDTH, WIDTH) for _ in range(4))
        self.q_norm, self.k_norm = nn.LayerNorm(inner), nn.LayerNorm(inner)

    def forward(self, x: torch.Tensor, past: torch.Tensor, real: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x [B, T, width] over itself and `past` [B, heads, S, 2 d], of which `real` [B, T + S] are a row's;
        with it, its own keys and values."""
        B, T, _ = x.shape
        split = lambda y: y.view(B, T, HEADS, WIDTH // HEADS).transpose(1, 2)  # noqa: E731
        q, k, v = self.q_norm(split(self.to_q(x))), self.k_norm(split(self.to_k(x))), split(self.to_v(x))
        own = torch.cat([k, v], dim=-1)
        k, v = torch.cat([own, past], dim=2).chunk(2, dim=-1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=real[:, None, None])
        return self.proj(out.transpose(1, 2).reshape(B, T, WIDTH)), own


class _Convolutions(nn.Module):
    def __init__(self):
        super().__init__()
        # Named as the checkpoint names them: their places in the vendor's `Sequential`.
        self.block = nn.ModuleDict(
            {"1": nn.Conv1d(WIDTH, WIDTH, 3), "3": nn.LayerNorm(WIDTH), "6": nn.Conv1d(WIDTH, WIDTH, 3)}
        )

    def forward(self, x: torch.Tensor, past: torch.Tensor, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x [B, T, width], each convolution over the three frames that end at each; `past` [B, 2 width, 2] is
        the two frames before x's first, of what the first read and of what the second did.  With it, the same
        of the two frames a row's own `frames` [B] end with."""
        first, second = past.split(WIDTH, dim=1)
        first = torch.cat([first, x.transpose(1, 2)], dim=2)
        x = F.mish(self.block["3"](self.block["1"](first).transpose(1, 2)))
        second = torch.cat([second, x.transpose(1, 2)], dim=2)
        ends = torch.cat([_ends(first, frames + 2, 2), _ends(second, frames + 2, 2)], dim=1)
        return self.block["6"](second).transpose(1, 2), ends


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
        self, x: torch.Tensor, t: torch.Tensor, convs: torch.Tensor, keys: torch.Tensor, real: torch.Tensor, frames
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # The time says how each part reads x (a shift and a scale) and how much of it is added (a gate).
        attn, mlp, conv = self.adaLN_modulation(t).split(3 * WIDTH, dim=-1)
        shift, scale, gate = attn.chunk(3, dim=-1)
        attended, keys = self.attn(_norm(x) * (1 + scale) + shift, keys, real)
        x = x + gate * attended
        shift, scale, gate = conv.chunk(3, dim=-1)
        convolved, convs = self.conv(_norm(x) * (1 + scale) + shift, convs, frames)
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
        self, x: torch.Tensor, t: torch.Tensor, convs: torch.Tensor, keys: torch.Tensor, real: torch.Tensor, frames
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The velocity [B, 80, F] at times `t` [B] of x [B, 320, F]: the frames as they are, and under them
        what they are told.  `convs` [16, B, 1024, 2] and `keys` [16, B, 8, S, 128] are a step's; a row's own
        are its first `frames` [B] of the F, and the `real` [B, F + S] of them and the keys.  With the
        velocity, what the step keeps for the next chunk: the convolutions' ends, and the keys and values
        made of x [16, B, 8, F, 128]."""
        t = self.t_embedder(t)[:, None]
        x = self.in_proj(x.transpose(1, 2))
        kept_convs, kept_keys = [], []
        for block, conv, past in zip(self.blocks, convs, keys):
            x, conv, past = block(x, t, conv, past, real, frames)
            kept_convs.append(conv)
            kept_keys.append(past)
        return self.final_layer(x, t).transpose(1, 2), torch.stack(kept_convs), torch.stack(kept_keys)


class _Solver(nn.Module):
    """What follows the estimator from noise to mel; the checkpoint's `decoder.`."""

    def __init__(self, steps: int):
        super().__init__()
        self.steps = steps
        self.estimator = _Estimator()

    def forward(
        self,
        x: torch.Tensor,
        told: torch.Tensor,
        convs: torch.Tensor,
        keys: torch.Tensor,
        real: torch.Tensor,
        frames: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Noise x [B, 80, F] to mel, told `told` [B, 240, F].  The estimator is asked of two rows a turn, side
        by side: `convs` [steps, 16, 2 B, 1024, 2], `keys` [steps, 16, 2 B, 8, S, 128], `real` [2 B, F + S] and
        `frames` [2 B] are theirs, and so is what is kept: the convolutions' ends and the keys and values of
        the chunk [steps, 16, 2 B, 8, F, 128].  The steps are taken in floats whatever the estimator's are."""
        times = 1 - torch.cos(torch.linspace(0, 1, self.steps + 1, device=x.device) * 0.5 * torch.pi)
        t, dt = times[:1], times[1] - times[0]
        told = torch.stack([told, torch.zeros_like(told)], dim=1).flatten(0, 1)
        kept_convs, kept_keys = [], []
        for i in range(self.steps):
            asked = torch.cat([x.repeat_interleave(2, dim=0).to(told), told], dim=1)
            v, conv, own = self.estimator(asked, t.expand(len(asked)), convs[i], keys[i], real, frames)
            everything, nothing = v.float().unflatten(0, (-1, 2)).unbind(1)
            x = x + dt * ((1.0 + GUIDANCE) * everything - GUIDANCE * nothing)
            # The vendor's time is the sum of its steps, not the schedule's own: the last bits differ.
            t = t + dt
            if i + 1 < self.steps:
                dt = times[i + 2] - t
            kept_convs.append(conv)
            kept_keys.append(own)
        return x, torch.stack(kept_convs), torch.stack(kept_keys)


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
        #: The solver's graphs, by the batch each holds: rows, frames, keys (`capture`).
        self.captured: dict[tuple[int, int, int], Captured] = {}

    @classmethod
    def load(cls, models: Path | str, steps: int = STEPS, seed: int = 0, dtype: torch.dtype = torch.float32) -> Flow:
        """`models`: the checkpoint's `assets/token2wav`.  `dtype` is the networks'; the noise and the steps
        taken from it are floats whatever it is."""
        flow = cls(steps, seed)
        flow.load_state_dict(torch.load(Path(models) / "flow.pt", map_location="cpu", weights_only=True))
        noise = flow.noise
        flow.to(dtype)
        flow.noise = noise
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
    def encode(self, rows: Sequence[tuple[torch.Tensor, Turn, bool]]) -> tuple[torch.Tensor, torch.Tensor, list[Turn]]:
        """The Conformer's half of as many chunks, each a turn's codes [n], the turn, and whether the chunk is
        its last: what their frames are to say, `mu` [B, 80, F], how many of the F are each row's own [B], and
        the turns after it."""
        device = self.noise.device
        n = torch.tensor([len(codes) for codes, _, _ in rows], device=device)
        last = torch.tensor([last for _, _, last in rows], device=device)
        said = torch.where(last, n, n - AHEAD)
        codes = n.new_zeros(len(rows), int(said.max()) + AHEAD)
        for i, (mine, _, _) in enumerate(rows):
            codes[i, : len(mine)] = mine
        h, turns = self.encoder(self.input_embedding(codes), n, said, [turn for _, turn, _ in rows])
        return self.encoder_proj(h).transpose(1, 2), FRAMES_A_CODE * said, turns

    def _room(self, rows: int, frames: int, keys: int, zeros=None) -> tuple[tuple[torch.Tensor, ...], Captured | None]:
        """Where a batch of `rows` turns is put for the solver, when its chunks are at most `frames` frames
        and its turns keep at most `keys` keys: the solver's inputs, and the graph that runs them, if one was
        captured that such a batch fits.  A graph's are larger than the batch, and hold what was last there.
        Where none fits they are made, by `zeros(shape, dtype)` if it is given."""
        for (most, f, k), captured in self.captured.items():
            if zeros is None and rows <= most and frames <= f and keys <= k:
                return captured.inputs, captured
        w, steps, d = self.encoder_proj.weight, self.decoder.steps, 2 * WIDTH // HEADS
        zeros = zeros or (lambda shape, dtype: torch.zeros(shape, dtype=dtype, device=w.device))
        return (
            zeros((rows, BINS, frames), self.noise.dtype),
            zeros((rows, 3 * BINS, frames), w.dtype),
            zeros((steps, BLOCKS, 2 * rows, 2 * WIDTH, 2), w.dtype),
            zeros((steps, BLOCKS, 2 * rows, HEADS, keys, d), w.dtype),
            zeros((2 * rows, frames + keys), torch.bool),
            zeros((2 * rows,), torch.long),
        ), None

    @torch.inference_mode()
    def capture(self, rows: Sequence[int], frames: int, keys: int, zeros=None) -> None:
        """Capture the solver for batches of up to each of `rows` turns, whose chunks are at most `frames`
        frames and which keep at most `keys` keys; other batches are run as they come.  The graphs are over
        one set of tensors, as large as the largest of `rows`: a smaller batch's are their first rows.
        `zeros(shape, dtype)` is where those tensors are from, when they are not torch's own to give."""
        self.captured = {}
        whole, _ = self._room(
            max(rows),
            frames,
            keys,
            zeros or (lambda shape, dtype: torch.zeros(shape, dtype=dtype, device=self.noise.device)),
        )
        noise, told, convs, kept, real, n = whole
        # Rows that no turn is put in attend to their own first frame.
        real[:, 0], n[:] = True, 1
        pool = torch.cuda.graph_pool_handle()
        for most in sorted(rows, reverse=True):
            inputs = (
                noise[:most],
                told[:most],
                convs[:, :, : 2 * most],
                kept[:, :, : 2 * most],
                real[: 2 * most],
                n[: 2 * most],
            )
            self.captured[most, frames, keys] = Captured(self.decoder, inputs, pool)
        self.captured = dict(sorted(self.captured.items()))

    @torch.inference_mode()
    def solve(
        self,
        mu: torch.Tensor,
        frames: torch.Tensor,
        turns: list[Turn],
        mel: torch.Tensor | None = None,
        keep: Callable[[int, Turn], Turn] | None = None,
    ) -> tuple[torch.Tensor, list[Turn]]:
        """The estimator's half: `mu` [B, 80, F], of which a row's own are its first `frames` [B], to mel
        [B, 80, F] in floats.  `mel` is given of a voice only: its own.  `keep` as `chunks`'."""
        B, F_ = len(turns), mu.shape[2]
        had = torch.tensor([t.keys.shape[4] for t in turns], device=mu.device)
        (noise, told, convs, keys, real, n), captured = self._room(B, F_, int(had.max()))
        for i, (turn, at, k) in enumerate(zip(turns, had.tolist(), frames.tolist())):
            # Every row starts from the buffer's noise, as it would alone: from as many frames in as it has keys.
            noise[i, :, :k] = self.noise[0, :, at : at + k]
            convs[:, :, 2 * i : 2 * i + 2] = turn.convs
            keys[:, :, 2 * i : 2 * i + 2, :, :at] = turn.keys
        told[:B, :BINS, :F_] = mu
        told[:B, BINS : 2 * BINS] = torch.cat([t.speaker for t in turns])[:, :, None]
        told[:B, 2 * BINS :] = 0
        if mel is not None:
            told[:B, 2 * BINS :, :F_] = mel
        # Of a row's frames and keys, side by side, its own: its chunk's frames, and the keys it has.
        room, at = noise.shape[2], torch.arange(real.shape[1], device=mu.device)
        own = torch.where(at < room, at < frames[:, None], at - room < had[:, None])
        real[: 2 * B] = own.repeat_interleave(2, dim=0)
        n[: 2 * B] = frames.repeat_interleave(2)
        if captured is None:
            made, convs, keys = self.decoder(noise, told, convs, keys, real, n)
        else:
            made, convs, keys = captured()
        after = []
        for i, (turn, k) in enumerate(zip(turns, frames.tolist())):
            mine = torch.cat([keys[:, :, 2 * i : 2 * i + 2, :, :k], turn.keys], dim=4)
            turn = replace(turn, convs=convs[:, :, 2 * i : 2 * i + 2].clone(), keys=_kept(mine, turn.prompt, 4))
            # A row's keys are as large as its slot: put where they are kept before the next row's are made,
            # not a batch's worth of them beside the arena at once.
            after.append(turn if keep is None else keep(i, turn))
        return made[:B, :, :F_], after

    @torch.inference_mode()
    def voice(self, codes: torch.Tensor, speaker: torch.Tensor, mel: torch.Tensor) -> Turn:
        """What every turn in a voice starts from: of the voice's codes [1, n], its speaker [1, 192] and its
        mel [1, 2 n, 80] (`voice.Voice`).  The vendor's `set_stream_cache`."""
        if mel.shape[1] != codes.shape[1] * FRAMES_A_CODE:
            raise ValueError(f"a voice of {codes.shape[1]} codes and {mel.shape[1]} frames of mel: two a code")
        codes = torch.cat([codes[0], codes.new_full((AHEAD,), SILENCE)])
        mu, frames, turns = self.encode([(codes, self._begin(speaker, mel.shape[1]), False)])
        _, (turn,) = self.solve(mu, frames, turns, mel.to(mu).transpose(1, 2))
        return turn

    def chunks(
        self, rows: Sequence[tuple[torch.Tensor, Turn, bool]], keep: Callable[[int, Turn], Turn] | None = None
    ) -> list[tuple[torch.Tensor, Turn]]:
        """A chunk of each of as many turns, whatever each has said: a turn's codes [n], the last `AHEAD` of
        them read ahead and said with its next chunk unless this is its last; the turn; and whether it is its
        last.  For each, its mel [80, F] in floats, two frames for every code said, and the turn after it.
        The vendor's `stream`, as far as the vocoder.  `keep(i, turn)`, if given, is where row i's turn is
        kept: called as it is made, and what it returns is the row's."""
        mu, frames, turns = self.encode(rows)
        mel, turns = self.solve(mu, frames, turns, keep=keep)
        return [(mel[i, :, :n].clone(), turn) for i, (n, turn) in enumerate(zip(frames.tolist(), turns))]
