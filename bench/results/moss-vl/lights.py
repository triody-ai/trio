"""Five start lights, one stream. No event labels or end prompt enter the model."""

import hashlib
import math
import random
import re
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw

SYSTEM = "You watch a live video. Stay silent unless the requested event happens."
PROMPT = 'Say "GO" once when there are no red circles visible. Otherwise stay silent.'


def lamps(count):
    image = Image.new("RGB", (320, 192), "#16191c")
    draw = ImageDraw.Draw(image)
    for i in range(5):
        x = 44 + i * 58
        draw.rounded_rectangle((x - 27, 55, x + 27, 137), 6, fill="#060708")
        draw.ellipse((x - 23, 73, x + 23, 119), fill="#ff1910" if i < count else "#373b40")
    return image


def schedule(fps, blackout, duration):
    for i in range(math.ceil(fps * duration)):
        t = i / fps
        yield i, t, 0 if blackout is not None and t >= blackout else min(5, 1 + int(t))


def reference_turn(reference, state, event):
    """Match the upstream Reference.semantic loop, timestamping each synchronized sample."""
    if event is not None:
        reference.extend(state, {"type": "frame", **event})
    tokens = []
    for _ in range(64):
        token = int(reference.stepper.sample_next_token(state).item())
        tokens.append((token, time.perf_counter()))
        if token == reference.silence:
            return tokens
        reference.stepper.commit_pending_tokens(state)
    raise RuntimeError("No turn boundary within 64 tokens")


def race(engine, backend, paths, fps, blackout, latest, prompt=PROMPT, duration=None):
    case = dict(system_prompt=SYSTEM, initial_prompt=prompt)
    so = backend == "so"
    hf = backend == "hf"
    if so:
        rid = engine.new(case)
        records = engine.streams[rid]["records"]
        tokenizer = engine.tokenizer
    elif hf:
        state = engine.initial(case)
        tokenizer = engine.tokenizer
    else:
        tokenizer = engine.model.tokenizer
    rows = []
    start = None

    def infer(event):
        if hf:
            return reference_turn(engine, state, event)
        if so:
            offset = len(records)
            if event is not None:
                engine.update(rid, event, event["seq_no"])
            engine.wait_silence(rid)
            return [(r["token"], r["time"]) for r in records[offset:]]
        if event is None:
            token = engine.start(SYSTEM, prompt)
        else:
            with Image.open(event["frame_path"]) as image:
                token = engine.step(image, timestamp=event["timestamp"])
        tokens = [(token, time.perf_counter())]
        while token != engine.model.silence:
            if len(tokens) >= 64:
                raise RuntimeError("No turn boundary within 64 tokens")
            token = engine.step()
            tokens.append((token, time.perf_counter()))
        return tokens

    def record(tokens, i, t, count, sent):
        ids = [token for token, _ in tokens]
        text = tokenizer.decode(ids, skip_special_tokens=True).strip()
        go = None
        if text:
            for j, (_, stamp) in enumerate(tokens, 1):
                if re.search(r"\bgo\b", tokenizer.decode(ids[:j], skip_special_tokens=True), re.I):
                    go = stamp - start
                    break
        rows.append(dict(i=i, t=t, lamps=count, sent=sent, done=tokens[-1][1] - start, ids=ids, text=text, go=go))

    duration = duration or (blackout + 0.85 if blackout is not None else 7.5)
    frames = list(schedule(fps, blackout, duration))
    try:
        initial = infer(None)
        start = time.perf_counter()
        record(initial, -1, None, None, None)
        i = 0
        while i < len(frames):
            delay = start + i / fps - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            sent = time.perf_counter() - start
            if latest:
                i = min(len(frames) - 1, max(i, int(sent * fps)))
            _, stamp, count = frames[i]
            event = dict(seq_no=len(rows) - 1, timestamp=stamp, frame_path=str(paths[count]))
            record(infer(event), i, stamp, count, sent)
            i += 1
    finally:
        if so:
            if not engine.recover([rid]):
                raise RuntimeError("SO failed to recover the session")
        elif hf:
            del state
        else:
            engine.close()
    calls = [r for r in rows if r["go"] is not None]
    status = "miss" if blackout else "quiet"
    elapsed = None
    if calls:
        first = calls[0]
        if first["lamps"] != 0 or blackout is None:
            status = "early"
        else:
            status = "go"
            elapsed = (first["go"] - blackout) * 1000
    return dict(
        status=status,
        ms=elapsed,
        calls=len(calls),
        fps=fps,
        blackout=blackout,
        latest=latest,
        offered=len(frames),
        processed=len(rows) - 1,
        prompt=prompt,
        rows=rows,
    )


def benchmark(engine, backend, save, rates, trials, latest):
    rng = random.Random(91628)
    starts = [round(rng.uniform(4.6, 6.8), 3) for _ in range(trials)] + [None]
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for count in range(6):
            image = lamps(count)
            path = Path(tmp) / (hashlib.sha256(image.tobytes()).hexdigest() + ".png")
            image.save(path)
            paths.append(path)
        race(engine, backend, paths, 10, 0.4, False, duration=0.8)
        for skip in [False, True] if latest else [False]:
            prefix = "latest" if skip else "start"
            for fps in rates:
                for i, off in enumerate(starts):
                    result = race(engine, backend, paths, fps, off, skip)
                    save(f"{prefix}-{fps}-{i}", result)
