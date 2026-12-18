"""Mamba-2 over Trio resident pages. Only the recurrent state and convolution tail survive a step."""

import torch
from torch.nn import functional as F


def scan(x, b, c, dt, log_decay, skip, memory):
    """Parallel per-chunk SSD. B and C are shared by contiguous groups of heads.

    x is [batch, groups, heads per group, time, width]. No time dimension
    on the recurrent matrix. The only quadratic temporary is chunk-local.
    """
    dx = x * dt.unsqueeze(-1)
    if x.size(-2) == 1:
        # Rank-one update. Never mutate memory borrowed from a live prefix.
        if memory is None:
            updated = dx.transpose(-1, -2) * b
        else:
            updated = torch.addcmul(memory * log_decay.exp().unsqueeze(-1), dx.transpose(-1, -2), b)
        return c @ updated.transpose(-1, -2) + skip * x, updated

    # Sum log decays strictly after the source up to and including the
    # destination. A triangular scan avoids subtracting long prefix sums.
    length = x.size(-2)
    triangle = torch.ones(length, length, device=x.device, dtype=torch.bool).tril()
    increments = log_decay.unsqueeze(-1).expand(*log_decay.shape, length)
    factors = increments.masked_fill(~triangle.tril(-1), 0).cumsum(-2)
    weights = factors.masked_fill(~triangle, -torch.inf).exp()
    local = ((c @ b.transpose(-1, -2)) * weights) @ dx
    end = (dx * weights[..., -1, :, None]).transpose(-1, -2) @ b
    if memory is None:
        return local + skip * x, end
    carry = log_decay.cumsum(-1).exp().unsqueeze(-1)
    previous = (c @ memory.transpose(-1, -2)) * carry
    return previous + local + skip * x, memory * carry[..., -1:, :] + end


class Mamba2:
    """One pre-norm residual layer, accepting new hidden vectors only."""

    def __init__(self, config, weights):
        self.w = weights
        self.groups = config["n_groups"]
        self.heads = config["mamba_num_heads"]
        self.width = config["mamba_head_dim"]
        self.inner = self.heads * self.width
        self.n = config["ssm_state_size"]
        self.kernel = config["conv_kernel"]
        self.eps = config["layer_norm_epsilon"]
        self.limit = config["time_step_limit"]
        self.chunk = config["chunk_size"]
        if (
            self.heads % self.groups
            or self.kernel < 2
            or self.chunk < 1
            or config["mamba_hidden_act"] != "silu"
            or config["use_bias"]
        ):
            raise ValueError("Unsupported Nemotron Mamba configuration")
        self.channels = self.inner + 2 * self.groups * self.n
        shape = (1, self.groups, self.heads // self.groups, 1)
        self.a = -weights["mixer.A_log"].float().exp().view(shape)
        self.skip = weights["mixer.D"].float().view(*shape, 1)
        self.filters = weights["mixer.conv1d.weight"].squeeze(1).T.contiguous()

    def scan_chunk(self, projected, history, memory):
        batch, length, _ = projected.shape
        w = self.w
        gate, conv, dt = projected.split([self.inner, self.channels, self.heads], -1)
        combined = torch.cat((history, conv), 1)
        # Depthwise causal convolution on a short tail. Only K-1 past rows
        # are needed. Clone the new tail so old chunks can be freed.
        tail = combined[:, 1 - self.kernel :].clone()
        z = combined[:, :length] * self.filters[0]
        for offset in range(1, self.kernel):
            z = torch.addcmul(z, combined[:, offset : offset + length], self.filters[offset])
        if "mixer.conv1d.bias" in w:
            z = z + w["mixer.conv1d.bias"]
        x, b, c = F.silu(z).split([self.inner, self.groups * self.n, self.groups * self.n], -1)
        shape = (batch, length, self.groups, self.heads // self.groups)
        x = x.view(*shape, self.width).permute(0, 2, 3, 1, 4)
        b, c = (v.view(batch, length, self.groups, self.n).transpose(1, 2).unsqueeze(2) for v in (b, c))
        dt = F.softplus(dt.float() + w["mixer.dt_bias"]).clamp(*self.limit)
        dt = dt.view(shape).permute(0, 2, 3, 1)
        y, memory = scan(x, b, c, dt, self.a * dt, self.skip, memory)
        y = y.permute(0, 3, 1, 2, 4).reshape(batch, length, self.inner)
        group = self.inner // self.groups
        gated = (y * F.silu(gate)).view(batch, length, self.groups, group)
        y = F.rms_norm(gated, (group,), eps=self.eps).flatten(-2) * w["mixer.norm.weight"]
        return y, tail, memory

    def prefill(self, projected, batch, pages=None):
        """Scan equal-length chunks. Fresh prompts need no state read or clear."""
        rows = projected.view(batch, -1, projected.shape[-1])
        if pages is None:
            history = projected.new_zeros(batch, self.kernel - 1, self.channels)
            memory = None
        else:
            n = (self.kernel - 1) * self.channels
            history = pages[:, :n].view(batch, self.kernel - 1, self.channels)
            memory = pages[:, n:].view(batch, self.groups, self.heads // self.groups, self.width, self.n)
        parts = []
        for piece in rows.split(self.chunk, 1):
            y, history, memory = self.scan_chunk(piece, history, memory)
            parts.append(y)
        return torch.cat(parts, 1).flatten(0, 1), torch.cat((history.flatten(1), memory.flatten(1)), 1)

    def __call__(self, projected, pages):
        y, updated = self.prefill(projected, 1, pages.unsqueeze(0))
        pages.copy_(updated[0])
        return y

    def supports_decode(self):
        return (
            (self.kernel, self.groups, self.heads, self.width, self.n) == (4, 8, 64, 64, 128)
            and list(self.limit) == [0.0, 1e30]
            and self.filters.shape == (4, 6144)
            and "mixer.conv1d.bias" in self.w
            and self.w["mixer.conv1d.bias"].numel() == 6144
            and self.w["mixer.dt_bias"].numel() == 64
            and self.w["mixer.norm.weight"].numel() == 4096
        )

    def decode(self, projected, states, offsets):
        from ...kernels.nemotron_state import decode

        if projected.shape[1] != 10304 or not projected.is_contiguous():
            raise ValueError("Expected contiguous Nano Omni mixer inputs")
        w = self.w
        return decode(
            projected,
            states,
            offsets,
            self.filters,
            w["mixer.conv1d.bias"],
            self.a,
            self.skip,
            w["mixer.dt_bias"],
            w["mixer.norm.weight"],
            self.eps,
        )
