"""One GPU, two fresh processes. Use the cases and timing harness from OpenMOSS."""

import argparse
import hashlib
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw


def fixed(stream, case, repeats):
    frames = [e for e in case["events"] if e["type"] == "frame"][:11]
    model = stream.model
    word = model.tokenizer.encode("the", add_special_tokens=False)[0]
    runs = []
    for _ in range(repeats + 1):
        begin = time.perf_counter()
        stream.start(case["system_prompt"], case["initial_prompt"])
        prefill = time.perf_counter() - begin
        times = []
        for e in frames:
            model.pending = model.silence
            t = time.perf_counter()
            with Image.open(e["frame_path"]) as image:
                stream.step(image, timestamp=e["timestamp"])
            times.append(time.perf_counter() - t)
        model.pending = model.silence
        t = time.perf_counter()
        stream.step(prompt="Describe everything that happened in the video so far, in detail.")
        ttft = time.perf_counter() - t
        signature = dict(
            forced_token=word,
            frames=[e["sha256"] for e in frames],
            encoder_tokens=model.seen,
            decoder_prefix_tokens=model.used,
        )
        intervals = []
        for _ in range(63):
            model.pending = word
            t = time.perf_counter()
            stream.step()
            intervals.append(time.perf_counter() - t)
        runs.append(
            dict(
                prefill_seconds=prefill,
                signature=signature,
                frame_seconds=times[3:],
                prompt_ttft_seconds=ttft,
                decode_intervals=intervals,
                decode_tokens=64,
            )
        )
        stream.close()
    return runs[1:]


def speak(stream, first):
    ids = [first]
    while ids[-1] != stream.model.silence:
        if len(ids) >= 256:
            raise RuntimeError("no silence in 256 tokens")
        ids.append(stream.step())
    return ids


def update(stream, event):
    if event["type"] == "prompt":
        return stream.step(prompt=event["prompt"])
    with Image.open(event["frame_path"]) as frame:
        return stream.step(frame, timestamp=event["timestamp"], prompt=event.get("prompt"))


def semantic(stream, case):
    from semantic_checks import assess

    ids = speak(stream, stream.start(case["system_prompt"], case["initial_prompt"]))
    ends = [len(ids)]
    for e in case["events"]:
        ids.extend(speak(stream, update(stream, e)))
        ends.append(len(ids))
    text = stream.model.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    stream.close()
    return dict(text=text, case_id=case["case_id"], token_ids=ids, ends=ends, task_check=assess(text, case["contract"]))


def pulse(directory, fps, duration, flashes=((1.31, 0.2), (3.47, 0.2), (5.79, 0.2))):
    # Clip generation is outside the timed region. The model receives only pixels and the frame timestamp.
    events = []
    for i in range(round(duration * fps)):
        t = i / fps
        hit = any(0 <= t - x < width for x, width in flashes)
        image = Image.new("RGB", (320, 192), "white")
        x = round(t * 47) % 210
        ImageDraw.Draw(image).rectangle((x, 40, x + 100, 140), fill="red" if hit else "blue")
        path = directory / f"{fps}-{i}.png"
        image.save(path)
        events.append(
            dict(
                timestamp=t,
                frame_path=str(path),
                seq_no=i,
                type="frame",
                red=hit,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    return dict(
        events=events,
        system_prompt="You watch a live video. Stay silent unless the requested event happens.",
        initial_prompt='Each time the square changes from blue to red, say "Red" once. Otherwise stay silent.',
    )


def paced(engine, backend, case, fps):
    if backend == "so":
        rid = engine.new(case)
        engine.wait_silence(rid)
        tokenizer = engine.tokenizer
        records = engine.streams[rid]["records"]
    else:
        speak(engine, engine.start(case["system_prompt"], case["initial_prompt"]))
        tokenizer = engine.model.tokenizer
    rows = []
    start = time.perf_counter()
    try:
        for i, e in enumerate(case["events"]):
            due = start + e["timestamp"]
            if due > time.perf_counter():
                time.sleep(max(0, due - time.perf_counter()))
            sent = time.perf_counter()
            if backend == "so":
                offset = len(records)
                engine.update(rid, e, i)
                engine.wait_silence(rid)
                ids = [r["token"] for r in records[offset:]]
            else:
                ids = speak(engine, update(engine, e))
            done = time.perf_counter()
            rows.append(
                dict(
                    i=i,
                    red=e["red"],
                    lag=sent - due,
                    seconds=done - sent,
                    elapsed=done - due,
                    ids=ids,
                    text=tokenizer.decode(ids, skip_special_tokens=True),
                )
            )
    finally:
        if backend == "so":
            if not engine.recover([rid]):
                raise RuntimeError("SO failed to release a session")
        else:
            engine.close()
    return dict(
        fps=fps,
        digest=hashlib.sha256("".join(e["sha256"] for e in case["events"]).encode()).hexdigest(),
        frames=rows,
        late=sum(r["elapsed"] > 1 / fps for r in rows),
        p95=statistics.quantiles([r["elapsed"] for r in rows], n=20, method="inclusive")[18],
    )


def probe(engine, backend, save):
    """Two fresh 12 s clips with jittered events and one negative control at 24 Hz."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        warm = pulse(Path(tmp), 24, 0.5, [(0.20, 0.2)])
        paced(engine, backend, warm, 24)
        for seed in (971, 1681, None):
            flashes = []
            if seed is not None:
                rng = random.Random(seed)
                widths = [0.1, 0.15, 0.2, 0.3, 0.5]
                rng.shuffle(widths)
                flashes = [(0.45 + 2.3 * i + rng.uniform(0, 1.1), width) for i, width in enumerate(widths)]
            case = pulse(Path(tmp), 24, 12, flashes)
            data = paced(engine, backend, case, 24)
            save(f"probe-{seed or 'control'}", dict(data, flashes=flashes))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("backend", choices=["so", "trio", "hf"])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("so", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fps", type=int, nargs="*", default=[1, 5, 10, 16, 24, 30])
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--duration", type=float, default=6.5)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--probe", action="store_true", help="run the longer 24 Hz probes alone")
    p.add_argument("--lights", action="store_true", help="measure five-light starts")
    p.add_argument("--latest", action="store_true", help="also run the start-light test skipping stale frames")
    p.add_argument("--eager", action="store_true")
    args = p.parse_args()
    if args.backend == "hf" and not args.lights:
        p.error("The Transformers comparison requires --lights")
    args.out.mkdir(exist_ok=True, parents=True)
    directory = args.so.resolve() / "deployment/moss_vl_realtime"
    sys.path[:0] = [str(directory), str(args.so.resolve())]
    from semantic_checks import load_suite

    cases = load_suite(directory / "cases")
    case = next(c for c in cases if c["case_id"] == "cd067_sbpro_L2_stream_000122")

    def save(name, data):
        (args.out / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False))
        print(name, str(data)[:180], flush=True)

    torch.set_num_threads(4)
    save(
        "environment",
        dict(
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            capacity={"trio": dict(text=4096, vision=24576), "so": dict(context=28672), "hf": dict(attention="eager")}[
                args.backend
            ],
            args=vars(args) | {k: str(v) for k, v in vars(args).items() if isinstance(v, Path)},
        ),
    )
    so = args.backend == "so"
    if so:
        from semantic_engine import Engine

        engine = Engine(
            args.checkpoint,
            context_length=24576 + 4096,
            server_args_overrides=dict(
                prefill_attention_backend="flashinfer", decode_attention_backend="flashinfer", enable_fp32_lm_head=False
            ),
        )
    elif args.backend == "hf":
        from semantic_tf import Reference

        engine = Reference(args.checkpoint)
    else:
        from trio_engine.moss import MossVL, Stream

        engine = Stream(MossVL.load(args.checkpoint, vision=24576, text=4096, graphs=not args.eager))
    try:
        if args.lights:
            from lights import benchmark

            if args.backend == "hf":
                save("fixed", engine.performance(case, args.repeats))
            benchmark(engine, args.backend, save, args.fps, args.trials, args.latest)
            return
        if args.probe:
            probe(engine, args.backend, save)
            return
        runs = engine.performance(case, args.repeats) if so else fixed(engine, case, args.repeats)
        save("fixed", runs)
        print("mean frame ms", statistics.mean(x * 1000 for r in runs for x in r["frame_seconds"]), flush=True)
        for i, c in enumerate(cases):
            save(f"task-{i}", engine.semantic([c], 1)[0] if so else semantic(engine, c))
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            for fps in args.fps:
                load = pulse(Path(tmp), fps, args.duration)
                paced(engine, args.backend, dict(load, events=load["events"][:3]), fps)
                for trial in range(args.trials):
                    result = paced(engine, args.backend, load, fps)
                    save(f"pulse-{fps}-{trial}", result)
                    print("late", result["late"], "p95", result["p95"], flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
