"""Two deterministic, collision-free shuffles. Coordinates are in table space."""

import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FPS = 26
# Each tuple lists disjoint pairs of adjacent cups by the left slot, zero-based.
# The two legs of each round are separated by a question.
ROUNDS = {
    3: (1, 14, [(1,), (0,)], [(1,), (0,), (1,)]),
    6: (
        2,
        6,
        [(0, 2, 4), (1, 3), (0, 4), (1, 3), (0, 2, 4), (1, 3)],
        [(0, 2, 4), (1, 3), (0, 3), (1, 4), (0, 2, 4), (1, 3), (0, 2), (3, 1), (0, 4)],
    ),
}
DEPTH = 0.82


def smooth(u):
    u = min(1, max(0, u))
    return u * u * (3 - 2 * u)


def timeline(n):
    _, stride, one, two = ROUNDS[n]
    first = 53
    mid = first + len(one) * stride
    second = mid + 33
    final = second + len(two) * stride
    return first, mid, second, final, final + 33, final + 86


def state(n, t):
    target, stride, one, two = ROUNDS[n]
    first, _, second, _, reveal, _ = timeline(n)
    order = list(range(n))
    offsets = [(0.0, 0.0)] * n
    for start, leg in [(first, one), (second, two)]:
        for i, pairs in enumerate(leg):
            u = (t - start) / stride - i
            if u >= 1:
                for j in pairs:
                    order[j], order[j + 1] = order[j + 1], order[j]
            elif u > 0:
                # Half ellipses with opposite depth, no path intersections.
                phase = math.pi * (u - 0.055 * math.sin(2 * math.pi * u))
                a, b = (1 - math.cos(phase)) / 2, 0.425 * math.sin(phase)
                for j in pairs:
                    sign = (-1) ** (j // 2 + i)
                    offsets[order[j]] = (a, sign * b)
                    offsets[order[j + 1]] = (-a, -sign * b)
    lift = 1 - smooth((t - 29) / 15) + smooth((t - reveal) / 15)
    points = [(slot + offsets[cup][0], offsets[cup][1], cup) for slot, cup in enumerate(order)]
    return points, target, lift


def answer(n, t, initial=None):
    points, target, _ = state(n, t)
    if initial is not None:
        target = initial - 1
    return next(round(slot) + 1 for slot, _, cup in points if cup == target)


def rgba(rgb, mask):
    return Image.fromarray(np.dstack((np.clip(rgb, 0, 255), mask * 255)).astype(np.uint8))


@lru_cache(None)
def cup(r):
    """Orthographic projection of a tapered cup with a rolled lip, ribs and a recessed base."""
    y, x = np.mgrid[-2 * r : 1 * r, -r:r] / r
    z = np.sqrt(np.maximum(0, 1 - x * x))
    contour = DEPTH * z
    inside = x * x + (y / DEPTH) ** 2 < 1
    # Solve the front intersection of the ray with the conical side.
    lo, hi = np.zeros_like(x), np.ones_like(x)
    for _ in range(12):
        h = (lo + hi) / 2
        near = DEPTH * np.sqrt(np.maximum(0, (1 - 0.25 * h) ** 2 - x * x)) - 0.96 * h
        lo, hi = np.where(y < near, h, lo), np.where(y < near, hi, h)
    a = x / (1 - 0.25 * lo)
    side = (np.abs(a) < 1) & (y <= contour) & (y >= -0.96)
    cap = np.hypot(x, (y + 0.96) / DEPTH)
    inside |= side | (cap <= 0.75)
    light = 0.54 + 0.34 * np.sqrt(np.maximum(0, 1 - a * a)) - 0.22 * a
    spec = 42 * np.exp(-(((a + 0.59) / 0.145) ** 2)) + 22 * np.exp(-(((a - 0.80) / 0.095) ** 2))
    # Ribs and the rolled rim follow the projection of the mold.
    for h in [0.026, 0.075, 0.17, 0.225, 0.28, 0.335, 0.39, 0.445, 0.91, 0.972]:
        d = lo - h
        s = 0.017 if h < 0.1 or h > 0.9 else 0.009
        spec += 36 * np.exp(-(((d - 0.005) / s) ** 2)) - 33 * np.exp(-(((d + 0.015) / s) ** 2))
    spec += 15 * (1 - lo)
    rgb = light[..., None] * [225, 33, 34] + spec[..., None] * [0.86, 0.94, 0.92]
    # A flat circular foot with a bevel and embossed concentric rings.
    slope = -x - 0.85 * (y + 0.96)
    top = 18 * slope + 8 * cap
    for rad, strength in [(0.735, 54), (0.667, -51), (0.608, 25), (0.51, -12), (0.46, 10)]:
        top += strength * (0.75 + slope * 0.65) * np.exp(-(((cap - rad) / 0.019) ** 2))
    rgb = np.where((cap <= 0.75)[..., None], [241, 65, 52] + top[..., None] * [0.65, 1.0, 0.93], rgb)
    return rgba(rgb, inside)


@lru_cache(None)
def ball(r):
    y, x = np.mgrid[-r:r, -r:r] / r
    z = np.sqrt(np.maximum(0, 1 - x * x - y * y))
    d = np.clip(-x * 0.4 - y * 0.56 + z * 0.73, 0, 1)
    rgb = [215, 113, 5] + d[..., None] ** 0.65 * [52, 121, 46] + d[..., None] ** 5 * [2, 10, 82]
    return rgba(rgb, x * x + y * y <= 1)


@lru_cache(None)
def shadow(r, blur, strength):
    layer = Image.new("L", (4 * r, 4 * r))
    ImageDraw.Draw(layer).ellipse((r, 1.18 * r, 3 * r, 2.82 * r), fill=strength)
    return layer.filter(ImageFilter.GaussianBlur(blur * r))


def geometry(n, w):
    h = w * 3 // 5
    step = w / (n + 0.5)
    return h, step, round(min(0.142 * h, 0.385 * step))


@lru_cache(None)
def table(n, w):
    h, step, r = geometry(n, w)
    y, x = np.ogrid[:h, :w]
    light = np.maximum(0, 1 - ((x / w - 0.42) * 1.24) ** 2 - ((y / h - 0.46) * 1.57) ** 2)
    grain = np.random.default_rng(664).normal(0, 2.7, (h, w))
    canvas = Image.fromarray(
        np.clip([8, 29, 31] + light[..., None] * [7, 65, 57] + grain[..., None], 0, 255).astype(np.uint8)
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=round(h * 0.096))
    for i in range(n):
        cx = round(w / 2 + (i - (n - 1) / 2) * step)
        cy = h * 0.558
        draw.ellipse(
            (cx - r * 1.08, cy - r * 0.89, cx + r * 1.08, cy + r * 0.89), outline=(59, 130, 116), width=max(1, w // 640)
        )
        draw.text((cx, h * 0.865), str(i + 1), fill=(244, 252, 224), font=font, anchor="mm")
    return canvas


def frame(n, t, w=1280):
    h, step, r = geometry(n, w)
    canvas = table(n, w).copy()
    points, target, lift = state(n, t)
    coords = sorted(
        (round(h * 0.558 + depth * step * DEPTH), round(w / 2 + (place - (n - 1) / 2) * step), cup_id)
        for place, depth, cup_id in points
    )
    for y, x, _ in coords:
        canvas.paste(
            (1, 12, 16),
            (x - 2 * r + round(r * (0.26 + 0.53 * lift)), y - 2 * r + round(r * 0.17)),
            shadow(r, 0.27 if lift < 0.5 else 0.48, 127 if lift < 0.5 else 83),
        )
        if lift < 0.45:
            canvas.paste((2, 9, 15), (x - 2 * r, y - 2 * r), shadow(r, 0.084, 139))
    if lift > 0:
        y, x, _ = next(p for p in coords if p[2] == target)
        b = round(r * 0.39)
        canvas.paste((6, 16, 10), (x - 2 * b + round(0.3 * b), y - 2 * b), shadow(b, 0.28, 162))
        canvas.paste(ball(b), (x - b, y - round(1.55 * b)), ball(b))
    for y, x, _ in coords:
        canvas.paste(cup(r), (x - r, y - 2 * r - round(1.88 * r * lift)), cup(r))
    return canvas
