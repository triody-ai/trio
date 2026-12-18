"""One-position Mamba-2 for the pinned Nano Omni geometry on Hopper."""

import triton
import triton.language as tl


@triton.jit
def convolve(P, States, Offsets, Filters, Bias, Z):
    row = tl.program_id(0)
    i = tl.program_id(1) * 256 + tl.arange(0, 256)
    base = tl.load(Offsets + row)
    if base < 0:
        return
    src = States + base + i
    x0 = tl.load(src)
    x1 = tl.load(src + 6144)
    x2 = tl.load(src + 12288)
    x3 = tl.load(P + row * 10304 + 4096 + i)
    tl.store(src, x1)
    tl.store(src + 6144, x2)
    tl.store(src + 12288, x3)
    f = Filters + i
    z = x0 * tl.load(f)
    z += x1 * tl.load(f + 6144)
    z += x2 * tl.load(f + 12288)
    z += x3 * tl.load(f + 18432)
    z += tl.load(Bias + i)
    tl.store(Z + row * 6144 + i, z * tl.sigmoid(z))


@triton.jit
def update(P, Z, A, D, DtBias, States, Offsets, Y):
    row = tl.program_id(0)
    head = tl.program_id(1)
    i = tl.program_id(2) * 16 + tl.arange(0, 16)
    j = tl.arange(0, 128)
    offset = (head * 64 + i[:, None]) * 128 + j[None, :]
    base = tl.load(Offsets + row)
    if base < 0:
        return
    state = States + base + 18432 + offset
    prior = tl.load(state)
    t = tl.load(P + row * 10304 + 10240 + head) + tl.load(DtBias + head)
    # Stable softplus, including the small timesteps of slow channels.
    u = tl.exp(-tl.abs(t))
    small = u * (1.0 - u * (0.5 - u * (1.0 / 3.0 - u * 0.25)))
    dt = tl.maximum(t, 0.0) + tl.where(u < 0.02, small, tl.log(1.0 + u))
    dt = tl.minimum(dt, 1.0e30)
    scale = tl.exp(tl.load(A + head) * dt)
    z = Z + row * 6144
    x = tl.load(z + head * 64 + i)
    shared = (head // 8) * 128 + j
    b = tl.load(z + 4096 + shared)
    c = tl.load(z + 5120 + shared)
    mem = prior * scale + (dt * x)[:, None] * b[None, :]
    tl.store(state, mem)
    value = tl.sum(mem * c[None, :], axis=1) + x * tl.load(D + head)
    tl.store(Y + row * 4096 + head * 64 + i, value)


@triton.jit
def normalize(P, Y, Weight, Eps):
    row = tl.program_id(0)
    i = tl.program_id(1) * 512 + tl.arange(0, 512)
    ptr = Y + row * 4096 + i
    gate = tl.load(P + row * 10304 + i)
    gated = tl.load(ptr) * (gate * tl.sigmoid(gate))
    rms = tl.rsqrt(tl.sum(gated * gated, axis=0) / 512.0 + Eps)
    tl.store(ptr, gated * rms * tl.load(Weight + i))


def decode(projected, states, offsets, filters, bias, a, skip, dt_bias, norm, eps):
    """Update distinct arena pages in place. A negative offset is graph padding."""
    n = len(projected)
    z = projected.new_empty((n, 6144))
    y = projected.new_zeros((n, 4096))
    convolve[(n, 24)](projected, states, offsets, filters, bias, z)
    update[(n, 64, 4)](projected, z, a, skip, dt_bias, states, offsets, y)
    normalize[(n, 8)](projected, y, norm, eps)
    return y
