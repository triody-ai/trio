"""Render the measured trials to a silent H.264 clip. No model is needed to replay."""

import argparse
import json
import math
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scene import FPS, answer, frame, geometry, smooth, timeline

PAPER = "#f4f3ec"
INK = "#102320"
MINT = "#a4f6bd"
MUTED = "#566c68"
WHITE = "#fffef3"
FAINT = "#91b8ab"
EDGE = "#cdd6cc"


@lru_cache(None)
def font(size, style):
    f = {"b": "WorkSans-SemiBold", "h": "WorkSans-Bold", "m": "IBMPlexMono-Medium", "r": "WorkSans-Regular"}[style]
    path = Path(os.environ.get("TRIO_FONT_DIR", "/Library/Fonts")) / (f + ".ttf")
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        face = "DejaVuSansMono" if style == "m" else "DejaVuSans"
        return ImageFont.truetype(face + ("-Bold" if style in "bh" else "") + ".ttf", size)


def label(d, x, y, text, size, color, style="b", anchor="lm"):
    d.text((x, y), text, fill=color, font=font(size, style), anchor=anchor)


def pill(d, x, y, w, h, color):
    d.rounded_rectangle((x, y, x + w, y + h), radius=h // 2, fill=color)


def mark(d, x, y):
    for j in range(3):
        a = x + j * 16
        d.polygon([(a, y + 34), (a + 13, y + 34), (a + 24, y), (a + 11, y)], fill=INK)


@lru_cache(None)
def background(n, assist, won):
    im = Image.new("RGB", (1920, 1080), PAPER)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 1279, 1080), fill="#081d1f")
    d.ellipse((58, 52, 72, 66), fill=MINT)
    label(d, 88, 59, "SHELL GAME    /    WARM-UP" if n == 3 else "SHELL GAME    /    SPEED TEST", 24, MINT, "m")
    title = "Follow the ball." if n == 3 else "Can you keep up?"
    label(d, 54, 128, f"Under cup {won}." if won else title, 69, MINT if won else WHITE, "b")
    label(d, 1222, 59, f"{n} CUPS", 24, FAINT, "m", "rm")
    pill(d, 1027, 99, 195, 56, MINT)
    d.ellipse((1051, 119, 1067, 135), fill=INK)
    label(d, 1084, 126, "26 FPS", 32, INK, "h")
    mark(d, 1334, 55)
    label(d, 1402, 70, "Trio", 54, INK, "h")
    pill(d, 1714, 47, 150, 47, "#dce6dc")
    label(d, 1789, 71, "REPLAY", 22, INK, "m", "mm")
    if assist:
        label(d, 1334, 137, "MOSS-VL  +  cup tracker", 28, MUTED, "b")
        d.ellipse((1688, 126, 1708, 146), fill="#28ff72", outline=INK, width=2)
    else:
        label(d, 1334, 137, "MOSS-VL-Realtime   /   One trial", 28, MUTED, "b")
    d.line((1334, 181, 1866, 181), fill=EDGE, width=2)
    return im


@lru_cache(None)
def fade():
    y = np.arange(768)
    return Image.fromarray(np.uint8(np.clip(np.minimum(y, 767 - y) / 32, 0, 1)[:, None] * np.ones((1, 1280)) * 255))


def clock(d, t, end, phase):
    label(d, 58, 958, phase, 27, WHITE, "m")
    label(d, 1222, 958, f"{t / FPS:05.2f} s", 26, WHITE, "m", "rm")
    # One tick per sampled frame, with the playhead tracking source time.
    for i in range(end):
        x = 58 + round(1162 * i / end)
        height = 34 if i % FPS == 0 else 19
        d.line((x, 1028 - height, x, 1028), fill=MINT if i <= t else "#395853", width=3)
    x = 58 + round(1162 * t / end)
    d.ellipse((x - 6, 1009 - 6, x + 6, 1009 + 6), fill=WHITE)


def conversation(d, t, entries):
    for k, (ask, done, value, ms, _, _) in enumerate(entries):
        if t < ask:
            break
        y = 216 + 200 * k
        question = ["Where’s the ball?", "And now?", "Final answer?"][k]
        width = int(font(33, "b").getlength(question)) + 58
        x = 1865 - width
        pill(d, x, y, width, 68, INK)
        label(d, x + width / 2, y + 33, question, 33, WHITE, "b", "mm")
        y += 86
        if t < done:
            for j in range(3):
                d.ellipse((1345 + 22 * j, y + 30, 1356 + 22 * j, y + 41), fill=MUTED)
            break
        y += round(9 * (1 - smooth((t - done + 1) / 4)))
        pill(d, 1334, y, 202, 75, "#cef2d9")
        label(d, 1435, y + 36, "Cup " + str(value), 42, INK, "b", "mm")
        d.polygon(
            [(1579, y + 21), (1562, y + 40), (1573, y + 40), (1569, y + 54), (1587, y + 33), (1576, y + 33)],
            fill="#217357",
        )
        label(d, 1598, y + 38, f"{ms:.0f} ms", 31, "#206345", "m")


def panel(d, t, entries, other, reveal, truth):
    d.line((1334, 822, 1866, 822), fill=EDGE, width=2)
    label(d, 1334, 870, "SAME SHUFFLE", 23, MUTED, "m")
    label(d, 1866, 870, "A100  /  BF16", 21, MUTED, "m", "rm")
    for i, trial in enumerate((other, entries)):
        x = 1334 + i * 278
        color = MINT if i else "#e4e8e1"
        d.rounded_rectangle((x, 908, x + 250, 1030), radius=21, fill=color)
        label(d, x + 21, 938, ("10" if i == 0 else "26") + " FPS", 23, INK, "m")
        rate = (10, 26)[i]
        sampled = min(t * rate // FPS + 1, math.ceil((reveal - 0.5) * rate / FPS))
        label(d, x + 228, 938, f"{sampled:03} fr", 21, MUTED, "m", "rm")
        active = [e for e in trial if e[1] <= t]
        word = "…" if not active else "Cup " + str(active[-1][2])
        label(d, x + 21, 987, word, 40, INK, "b")
        if t >= reveal + 12 and active:
            a = x + 203
            if str(truth) == str(active[-1][2]):
                d.line([(a - 12, 987), (a - 4, 995), (a + 14, 974)], fill="#146647", width=6)
            else:
                for sign in (1, -1):
                    d.line((a - 10, 985 + 10 * sign, a + 10, 985 - 10 * sign), fill="#c23d2e", width=6)


def compose(n, t, entries, other):
    first, mid, second, final, reveal, stop = timeline(n)
    truth = answer(n, final)
    im = background(n, entries[1][4] is not None, truth if t >= reveal + 12 else None).copy()
    d = ImageDraw.Draw(im)
    board = frame(n, t)
    for i, entry in enumerate(entries):
        if i > 0 and entry[4] is not None and entry[0] <= t < entry[0] + 17:
            x, y = entries[i][4]
            radius = round(entries[i][5] * 4)
            ImageDraw.Draw(board).ellipse(
                (x * 4 - radius, y * 4 - radius, x * 4 + radius, y * 4 + radius),
                fill="#28ff72",
                outline="#044822",
                width=7,
            )
    if t >= reveal + 9:
        h, step, r = geometry(n, 1280)
        x = 640 + (truth - 1 - (n - 1) / 2) * step
        y = h * 0.558
        scale = 1 + 0.16 * (1 - smooth((t - reveal - 9) / 10))
        rad = r * 1.10 * scale
        ImageDraw.Draw(board).ellipse((x - rad, y - rad * 0.82, x + rad, y + rad * 0.82), outline=MINT, width=6)
    im.paste(board, (0, 161), fade())
    phase = "WATCH THE BALL"
    if first <= t < mid or second <= t < final:
        phase = "SHUFFLING"
    elif mid <= t < second:
        phase = "CHECKPOINT"
    elif final <= t < reveal:
        phase = "LAST CALL"
    elif t >= reveal:
        phase = "REVEAL"
    clock(d, t, stop, phase)
    conversation(d, t, entries)
    panel(d, t, entries, other, reveal, truth)
    return im


def entries(folder, n, rate, mode="raw"):
    record = json.loads((folder / f"{n}-{rate}-{mode}.json").read_text())
    result = []
    _, _, r = geometry(n, 320)
    for i, row in enumerate(record["rows"]):
        if row["query"] is None:
            continue
        ask = i * FPS / rate
        elapsed = row["token_ms"][-1]
        done = math.ceil(ask + elapsed * FPS / 1000)
        if not row["text"].isdigit():
            raise ValueError(f"Expected one digit, got {row['text']!r}")
        result.append((ask, done, row["text"], elapsed, row["xy"], round(0.58 * round(1.42 * r))))
    if len(result) != 3 or result[-1][1] >= timeline(n)[4]:
        raise ValueError("All three answers must arrive before the reveal")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("movie", type=Path)
    p.add_argument("--cups", type=int, choices=[3, 6], nargs="+", default=[6])
    p.add_argument("--mode", choices=["raw", "assisted"], default="raw")
    args = p.parse_args()
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.movie),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
        for n in args.cups:
            main_run, slow_run = [entries(args.folder, n, hz, args.mode) for hz in (26, 10)]
            for t in range(timeline(n)[-1]):
                ff.stdin.write(compose(n, t, main_run, slow_run).tobytes())
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    main()
