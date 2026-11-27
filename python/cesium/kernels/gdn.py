"""Gated delta rule (linear attention with a forgetting gate), torch references.

State per session and layer: a recurrent matrix per head [H, Dk, Dv] and
the last few inputs of the causal convolution.  Both live in the arena;
these functions take them in and hand them back updated.

`chunk` is the parallel form for prefill, `recurrent` the per-token form
for decode.  On CUDA the registry prefers the fla kernels when installed.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .registry import always, cuda, register


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


@register("causal_conv", always)
def causal_conv(x: torch.Tensor, state: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Depthwise causal conv with SiLU.  x [T, C], state [C, K-1], weight [C, K].

    Returns the activations [T, C] and the new state.
    """
    T = x.shape[0]
    full = torch.cat([state.to(x.dtype), x.t()], dim=1)  # [C, K-1+T]
    out = F.conv1d(full[None], weight[:, None, :].to(x.dtype), groups=weight.shape[0])[0]  # [C, T]
    return F.silu(out.t()), full[:, T:]


def gdn_recurrent(q, k, v, g, beta, state) -> tuple[torch.Tensor, torch.Tensor]:
    """One token per row.  q, k [B, H, Dk]; v [B, H, Dv]; g, beta [B, H]; state [B, H, Dk, Dv] (fp32).

    Returns the output [B, H, Dv] and the new state.
    """
    q = _l2norm(q.float()) * q.shape[-1] ** -0.5
    k = _l2norm(k.float())
    v = v.float()
    s = state * g.float().exp()[..., None, None]
    mem = (s * k[..., None]).sum(-2)
    delta = (v - mem) * beta.float()[..., None]
    s = s + k[..., None] * delta[..., None, :]
    return (s * q[..., None]).sum(-2), s


def gdn_chunk(q, k, v, g, beta, state, chunk: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """One sequence.  q, k [T, H, Dk]; v [T, H, Dv]; g, beta [T, H]; state [H, Dk, Dv] (fp32).

    Returns the output [T, H, Dv] and the new state.  Same math as the
    recurrent form, chunked so the within-chunk part is matmuls.
    """
    T = q.shape[0]
    q, k, v, g, beta = (x.float().transpose(0, 1).contiguous() for x in (q, k, v, g, beta))  # heads first
    q = _l2norm(q) * q.shape[-1] ** -0.5
    k = _l2norm(k)
    pad = (chunk - T % chunk) % chunk
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    g, beta = (F.pad(x, (0, pad)) for x in (g, beta))
    H, L = q.shape[0], T + pad
    n = L // chunk
    q, k, v = (x.view(H, n, chunk, -1) for x in (q, k, v))
    g, beta = (x.view(H, n, chunk) for x in (g, beta))
    cum = g.cumsum(-1)
    pair = (
        (cum[..., :, None] - cum[..., None, :])
        .masked_fill(torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).triu(1), float("-inf"))
        .exp()
    )
    k_beta = k * beta[..., None]
    v_beta = v * beta[..., None]
    ut = (k_beta @ k.transpose(-1, -2)) * pair
    attn = (q @ k.transpose(-1, -2)) * pair
    u = torch.linalg.solve_triangular(ut, v_beta, upper=False, unitriangular=True)
    w = torch.linalg.solve_triangular(ut, k_beta * cum.exp()[..., None], upper=False, unitriangular=True)
    q = q * cum.exp()[..., None]
    k = k * (cum[..., -1:] - cum).exp()[..., None]
    decay = cum[..., -1].exp()
    s = state.float()
    out = torch.empty_like(v)
    for i in range(n):
        v_new = u[:, i] - w[:, i] @ s
        out[:, i] = q[:, i] @ s + attn[:, i] @ v_new
        s = s * decay[:, i, None, None] + k[:, i].transpose(-1, -2) @ v_new
    return out.view(H, L, -1)[:, :T].transpose(0, 1), s


try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
except ImportError:  # pragma: no cover
    pass
else:

    @register("gdn_recurrent", cuda)
    def gdn_recurrent_fla(q, k, v, g, beta, state):
        # One token per row through the chunk kernel.  fla's fused recurrent
        # kernel returns outputs that match the reference but a final state
        # that does not (checked at head sizes 32 to 128), so it is not used.
        out, s = chunk_gated_delta_rule(
            q[:, None],
            k[:, None],
            v[:, None],
            g[:, None],
            beta[:, None],
            initial_state=state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        return out[:, 0], s

    @register("gdn_chunk", cuda)
    def gdn_chunk_fla(q, k, v, g, beta, state, chunk: int = 64):
        out, s = chunk_gated_delta_rule(
            q[None],
            k[None],
            v[None],
            g[None],
            beta[None],
            initial_state=state[None],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        return out[0], s[0]


register("gdn_recurrent", always)(gdn_recurrent)
register("gdn_chunk", always)(gdn_chunk)
