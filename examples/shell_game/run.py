"""Run one model and one tracker at a time. Input to both is the same 320 x 192 RGB sequence."""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
from scene import FPS, ROUNDS, frame, timeline
from track import Tracker

SYSTEM = (
    "You are a live video assistant watching a shell game. The yellow ball stays with the same red cup. "
    "The numbers mark fixed positions from left to right. When asked, output only the single digit of the "
    "current position. Otherwise output <|silence|>."
)
INSTRUCTION = "Watch closely. Stay silent until I ask you where the ball is."
QUESTIONS = ["Which number is the yellow ball above?", "Where is the ball now?", "Which cup hides the ball now?"]


def sample(n, rate, frames):
    _, mid, _, final, reveal, _ = timeline(n)
    prompts = [10, mid + 2, final + 2]
    queue = []
    for i in range(len(frames)):
        idx = round(i * FPS / rate)
        if idx >= reveal:
            break
        q = None
        if prompts and idx >= prompts[0]:
            q = 3 - len(prompts)
            prompts.pop(0)
        queue.append((idx, frames[idx], q))
    return queue


def read(stream, token):
    tok = stream.model.tokenizer
    ids = []
    times = []
    while True:
        ids.append(token)
        times.append(time.perf_counter())
        if token == stream.model.silence:
            break
        if len(ids) >= 80:
            raise RuntimeError("No silence in 80 tokens")
        token = stream.step()
    return tok.decode(ids, skip_special_tokens=True).strip(), ids, times


def measure(stream, queue, rate, assist):
    tracker = None
    trace = []
    initial = read(stream, stream.start(SYSTEM, INSTRUCTION))[0]
    start = time.perf_counter()
    for i, (idx, image, q) in enumerate(queue):
        due = start + i / rate
        time.sleep(max(0, due - time.perf_counter()))
        sent = time.perf_counter()
        if assist and tracker is None:
            tracker = Tracker(np.asarray(image))
        slot = tracker.step(np.asarray(image)) if tracker else None
        prompt = QUESTIONS[q] if q is not None else None
        if assist and q in (1, 2):
            prompt = "What number is directly below the green dot? Reply with only one digit."
            image = tracker.overlay(image)
        elif not assist and q in (1, 2):
            prompt += " Reply with only one digit."
        token = stream.step(image, timestamp=idx / FPS, prompt=prompt)
        # Push-to-talk. Every image runs the model, but between questions
        # the next frame consumes silence instead of starting an unsolicited answer.
        if q is not None:
            text, ids, times = read(stream, token)
        else:
            text, ids, times = "", [token], [time.perf_counter()]
            stream.model.pending = stream.model.silence
        if q == 0 and assist:
            match = re.fullmatch(r"[1-9]", text)
            if match and int(text) <= len(tracker.slots):
                tracker.seed(int(text))
            else:
                raise RuntimeError(f"Expected a starting slot, got {text!r}")
        row = dict(
            frame=idx,
            xy=tracker.xy.tolist() if tracker and tracker.xy is not None else None,
            slot=slot,
            query=q,
            text=text,
            ids=ids,
            sent_ms=round((sent - due) * 1000, 2),
            token_ms=[round((t - due) * 1000, 2) for t in times],
        )
        trace.append(row)
        if text or prompt:
            print(idx, prompt, text, row["token_ms"][-1], flush=True)
    stream.close()
    return dict(fps=rate, assisted=assist, initial=initial, rows=trace)


def main():
    import cv2
    import torch

    from trio_engine.moss import MossVL, Stream

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("out", type=Path)
    p.add_argument("--mode", choices=["both", "raw", "assisted"], default="both")
    p.add_argument(
        "--controls",
        action="store_true",
        help="Repeat the same six-cup shuffle for each starting slot (one mode per output folder)",
    )
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    stream = Stream(MossVL.load(args.checkpoint, text=4096, vision=16384))
    if args.controls:
        if args.mode == "both":
            p.error("specify --mode raw or --mode assisted for controls")
        warm = [frame(3, i).resize((320, 192)) for i in range(13)]
        measure(stream, sample(3, FPS, warm), FPS, False)
        for initial in [3, 1, 2, 4, 5, 6]:
            ROUNDS[6] = (initial - 1, *ROUNDS[6][1:])
            frames = [frame(6, i).resize((320, 192)) for i in range(timeline(6)[4])]
            digest = hashlib.sha256(b"".join(f.tobytes() for f in frames)).hexdigest()
            for rate in [26, 10]:
                dest = args.out / f"start-{initial}-{rate}.json"
                print(dest, flush=True)
                result = measure(stream, sample(6, rate, frames), rate, args.mode == "assisted")
                result.update(source_sha256=digest, initial_slot=initial)
                dest.write_text(json.dumps(result, ensure_ascii=False) + "\n")
        return
    for n in ROUNDS:
        frames = [frame(n, i).resize((320, 192)) for i in range(timeline(n)[4])]
        digest = hashlib.sha256(b"".join(f.tobytes() for f in frames)).hexdigest()
        if n == 3:
            measure(stream, sample(n, FPS, frames)[:13], FPS, False)
        for rate in [26, 10]:
            queue = sample(n, rate, frames)
            for mode in ["raw", "assisted"]:
                if args.mode not in ("both", mode):
                    continue
                dest = args.out / f"{n}-{rate}-{mode}.json"
                print(dest, flush=True)
                try:
                    result = measure(stream, queue, rate, mode == "assisted")
                except RuntimeError as e:
                    print(str(e), flush=True)
                    stream.close()
                    continue
                result.update(
                    gpu=torch.cuda.get_device_name(),
                    torch=str(torch.__version__),
                    source_sha256=digest,
                    cups=n,
                    opencv=cv2.__version__,
                )
                dest.write_text(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
