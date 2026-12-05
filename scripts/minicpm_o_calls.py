"""MiniCPM-o 4.5 calls on trio's engine: held to the vendor's loop token for token, then read as SGLang-Omni's are.

A call is its microphone, PCM16 at 16 kHz, heard by trio's ear (`--mic`), and its answer the waveform trio's
flow and vocoder make of the speech decoder's codes (`--wave`): the whole model.  Without `--mic` a call is
given as the backbone reads one (`heard`: ten vectors a second, what the vendor's audio encoder made of the
microphone, written down by scripts/minicpm_o_vendor.py) and `Heard` stands in for the ear and does no math;
without `--wave` it ends at the codes.  A result says which it was (`scope`).  A call the vendor was told
results in (Realtime-Venus, `told`) is told them with the same seconds: as the line tells them, the backbone's
vectors of the tokens with the second's last tenth, read by trio's senses after its audio.

results in (Realtime-Venus, `told`) is told them as the line tells them: each from the second it came in, when
the model may be told one (`Answers.quiet`), the backbone's vectors of its tokens on the stream `told`, which
trio's senses read beside the microphone as it comes.

    check   one call, greedy, a second at a time: `omni.text` and `speech.s3` against the vendor's.  The vendor
            never speaks a unit that ends a turn and then listens, and leaves its speech decoder in the turn
            that is over (tests/support/minicpm_o.py says why trio does not follow it): the codes are
            compared up to the first such unit, the text to the end.
    calls   N calls at once in real time, each opened where scripts/sglang_omni_calls.py opens it and given a
            tenth of a second at a time on the one beat a server gives every call's audio on; a level a
            result, in that script's shape.

What is read of a call, as there:

  lag       when a unit's answer was whole (the backbone at the `<unit>` it waits at, and the speech decoder
            stopped, if the unit spoke), less when the unit's last audio was the client's to send: the wait
            for the beat is the engine's
  late      a unit whose lag is over a second, or that was never answered
  response  end of a question to the first code of speech after it (SGLang-Omni's is to the first audio)

With `--remember` each call keeps its seconds on the host (`Omni(remember=...)`), and with `--ask` asks what it
remembers in words every so many seconds: a branch of the call is opened on what the question recalls
(`Omni.recall`, `Omni.branch`), its ear begun as the call's is, told the question and given the call's
microphone, and closed `--answer` seconds on.  What is read of each question: how long recalling took on the
host, the branch's prompt, and from the question to the branch's first token and its first code of speech.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np
import torch
from trio_engine._core import Refused

from trio_engine import pipeline
from trio_engine.engine import Clock, Engine, chunk_for
from trio_engine.models import minicpm_o as mo
from trio_engine.recipe import START
from trio_engine.stepper import Binding, Manifest, Stepper
from trio_engine.tokenizer import Tokenizer
from trio import pipeline
from trio_engine.models.minicpm_o.see import HEADER
from trio_engine.models.minicpm_o.call import Answers

UNIT = 1.0
#: What a call asks of what it remembers (`--ask`).
QUESTION = "What did you see a few minutes ago, and what was being said then?"
SLICES = 10  # positions of the microphone to a unit: a tenth of a second each
BEAT = UNIT / SLICES


def raw(vectors: torch.Tensor) -> bytes:
    return vectors.contiguous().view(torch.uint8).numpy().tobytes()


def told(a, call: dict, dtype: torch.dtype) -> dict[int, bytes]:
    """What a call was told with each second, as the line gives it with a tenth (`Delegating.told`)."""
    from trio_engine.models import loader

def told(a, call: dict, dtype: torch.dtype) -> list[tuple[int, bytes]]:
    """The results a call was told, in order: the second each came in, and what the line gives (`Delegating.told`)."""
    from trio_engine.models import loader

    name = "llm.model.embed_tokens.weight"
    path = loader.resolve(a.model)
    return [(r["came"], raw(loader.rows(path, name, r["ids"]).to(dtype))) for r in call.get("told", [])]


class Heard(Stepper):
    """Stands in for the audio encoder: a position of the microphone is already the vector it would be heard as."""

    def __init__(self, hidden: int, dtype: torch.dtype, sessions: int, told: int = 0):
        self.hidden, self.dtype = hidden, dtype
        self.manifest = Manifest(
            name="hear",
            stride=SLICES,
            max_num_batched_tokens=1 << 20,
            max_batch_size=sessions,
            emit=hidden * torch.empty(0, dtype=dtype).element_size(),
            emit_beside=told,
        )

    def fork(self, session: int, source: int) -> None:
        """A branch hears as its call does: this ear keeps nothing of a call to begin it from."""

    def bind(self, b: Binding) -> None:
        self.cls = b.emit_class
        self.pages = b.arena.pages(b.emit_class, (self.hidden,), self.dtype)

    def step(self, steps):
        outs = []
        for r in steps:
            # A result told beside the second goes first, an element of its own (`Sense.step`).
            given = [bytes(v) for _, _, (_, v) in r.beside]
            given += [b"".join(bytes(v) for pos, _, (_, v) in r.elements if pos >= r.to_pos - r.fresh)]
            out, at = [], 0
            for piece in filter(None, given):
                vectors = torch.frombuffer(bytearray(piece), dtype=torch.uint8).view(self.dtype).view(-1, self.hidden)
                mine, at = list(r.emit[at : at + len(vectors)]), at + len(vectors)
                idx = torch.tensor(mine, device=self.pages.device)
                self.pages[idx // self.pages.shape[1], idx % self.pages.shape[1]] = vectors.to(self.pages.device)
                out.append((("pages", self.cls, mine), len(mine)))
            outs.append(out)
        return outs


class Ear(mo.Hear):
    """The ear, keeping what it made of every second where it is asked to: to be held to the vendor's."""

    made: list | None = None

    def _encode(self, calls, mel):
        vectors = super()._encode(calls, mel)
        if self.made is not None:
            self.made += [v.float().cpu() for v in vectors]
        return vectors


class Senses(Ear, mo.Sense):
    """The ear and the eye, each keeping what it made where it is asked to."""

    seen: list | None = None

    def bind(self, b):
        super().bind(b)
        vectors = self.eye.vectors

        def kept(frames):
            made = vectors(frames)
            if self.seen is not None:
                self.seen += [v[1:-1].float().cpu() for v in made]  # the frame's own, less the tokens about them
            return made

        self.eye.vectors = kept


def shown(a, eye, pieces: list[bytes]) -> list[bytes]:
    """A call's microphone with what its camera shows: a frame with the first tenth of every second, the
    pictures in turn."""
    from PIL import Image

    paths = a.camera or [Path(a.model) / "assets" / name for name in ("fossil.png", "highway.png")]
    frames = [mo.frame(Image.open(path), eye.scale, eye.patch) for path in paths]
    return [piece + frames[i // SLICES % len(frames)] if i % SLICES == 0 else piece for i, piece in enumerate(pieces)]


def reference(a) -> np.ndarray:
    """The voice a call is answered in: a mono PCM16 wav at 16 kHz, as samples in [-1, 1]."""
    with wave.open(str(a.voice or Path(a.model) / "assets" / "HT_ref_audio.wav")) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000, 1, 2), "a mono PCM16 wav at 16 kHz"
        return np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def microphone(a, seconds: int) -> list[bytes]:
    """A call's microphone, a tenth of a second a piece."""
    piece = 2 * 16000 // SLICES
    pcm = a.mic.read_bytes()[: seconds * SLICES * piece]
    assert len(pcm) == seconds * SLICES * piece, f"the microphone is {len(pcm) / piece / SLICES:.1f} seconds"
    return [pcm[i : i + piece] for i in range(0, len(pcm), piece)]


class Omni(mo.Omni):
    """The backbone, writing down which units of each call it gave the speech decoder, by their place among the
    call's units: by its own rule (`Unit.gives`), as it gives them.  A unit that only listened, or that only
    handed a task off outside a turn of speech, is given none, and the decoder says each it was given in order
    and stops once for it: the decoder's stops are these units', one for one."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.whole: dict[int, int] = {}
        self.given: dict[int, list[int]] = {}
        self.held: dict[int, dict[int, tuple[int, int]]] = {}
        #: What moving a call's KV down took when a second of it was forgotten (`Llama.forget`), a batch at a
        #: time: (rows that forgot, positions they had, the time it took, as a pair of CUDA events or seconds).
        self.forgot: list[tuple] = []
        forget = self.lm.forget

        def timed(steps) -> None:
            rows = [r for r in steps if r.forget]
            if not rows:
                return forget(steps)
            positions = sum(r.start for r in rows)
            if not torch.cuda.is_available():
                t = time.perf_counter()
                forget(steps)
                return self.forgot.append((len(rows), positions, time.perf_counter() - t))
            began, ended = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            began.record()
            forget(steps)
            ended.record()
            self.forgot.append((len(rows), positions, (began, ended)))

        self.lm.forget = timed

    def forgetting(self) -> dict:
        """What moving the KV down took, of the batches since asked last: in ms a batch, and in all."""
        took = [t if isinstance(t, float) else t[0].elapsed_time(t[1]) / 1e3 for _, _, t in self.forgot]
        rows = sum(n for n, _, _ in self.forgot)
        out = {"batches": len(took), "rows": rows, "seconds": round(sum(took), 3), "ms": quantiles(took)}
        out["positions_a_row"] = round(sum(p for _, p, _ in self.forgot) / max(1, rows))
        self.forgot.clear()
        return out

    def step(self, steps):
        # What each call holds of the backbone's KV, minute by minute: the most positions and pages a step had.
        minute = int(time.monotonic() // 60)
        for r in steps:
            held = self.held.setdefault(r.session, {})
            was = held.get(minute, (0, 0))
            held[minute] = (max(was[0], r.start + len(r.tokens)), max(was[1], len(r.pages)))
        return super().step(steps)

    def _said(self, r, *args):
        said, closes = super()._said(r, *args)
        k = self.whole.get(r.session, 0)
        self.whole[r.session] = k + 1
        if said:
            self.given.setdefault(r.session, []).append(k)
        return said, closes


class Speech(mo.Speech):
    """The speech decoder, saying when it has said a unit: the end of the step in which a row stopped."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.stops: dict[int, list[float]] = {}

    def step(self, steps):
        outs = super().step(steps)
        now = time.monotonic()
        for r, out in zip(steps, outs):
            # Asked for codes, it said none, or fewer than it was asked for: the unit's are whole.
            if r.sample and (out is None or (isinstance(out, tuple) and len(out[0]) < r.decode_steps)):
                self.stops.setdefault(r.session, []).append(now)
        return outs


MEMORY: dict = {}


def served(a, call: dict, dtype: torch.dtype, sessions: int):
    from trio_engine.assembly import TOLD

def served(a, call: dict, dtype: torch.dtype, sessions: int, remember: float = 0.0, ask: bool = False):
    from trio_engine.assembly import TOLD

    omni = Omni(a.model, dtype=dtype, max_batch_size=sessions, context=a.context, remember=remember)
    speech = Speech(a.model, dtype=dtype, max_batch_size=sessions)
    most = TOLD if call.get("told") or ask else 0
    if a.camera is not None or (most and a.mic):
        ear = Senses(a.model, dtype=dtype, slots=sessions, told=most)
    else:
        hidden = call["heard"].shape[-1]
        ear = Ear(a.model, dtype=dtype, slots=sessions) if a.mic else Heard(hidden, dtype, sessions, most)
    flow = {"dtype": getattr(torch, a.flow_dtype), "slots": min(sessions, a.flow_rows), "steps": a.steps}
    flow |= {"turns": sessions, "longest": len(reference(a)) / 16000 + 0.1}
    wave = mo.Wave(a.model, **flow) if a.wave else None
    steppers = [ear, omni, speech, *([wave] if wave else [])]
    chunk = chunk_for(steppers)
    engine = Engine(START, a.device, a.memory, chunk)
    # Where the card goes: what each stepper sets aside at bind (weights, slots, graphs' buffers), what is left
    # of the arena for calls, and what torch holds beside it.
    MEMORY["arena_mib"] = engine.core.free_chunks() * chunk >> 20
    MEMORY["bound_mib"], MEMORY["beside_mib"] = {}, {}
    cuda = torch.cuda.is_available()
    held = lambda: torch.cuda.memory_allocated() >> 20 if cuda else 0  # noqa: E731
    if cuda and a.out:  # who holds what torch does beside the arena, by where it was asked for
        torch.cuda.memory._record_memory_history(max_entries=200_000)
    for s in steppers:
        free, before = engine.core.free_chunks(), held()
        engine.add(s)
        MEMORY["bound_mib"][s.manifest.name] = (free - engine.core.free_chunks()) * chunk >> 20
        MEMORY["beside_mib"][s.manifest.name] = held() - before
    p = pipeline.minicpm_o(told=most)
    if wave is None:
        p.nodes.pop()  # no waveform: the codes are where the call ends
        p.streams = [s for s in p.streams if s.name != "flow.pcm"]
    else:
        wave.voice("voice", mo.voice.read(reference(a), wave.models))
        torch.cuda.empty_cache()  # what loading the voice took and gave back is the calls', not torch's
    p.outputs = [p.stream(name) for name in ("omni.text", "speech.s3", *(["flow.pcm"] if wave else []))]
    omni.voices["voice"] = ear.voice(reference(a)).float().cpu() if a.mic else call["voice"]
    prompt = omni.prompt(call["before"], "voice", tuple(call["after"]))
    MEMORY["calls_mib"] = engine.core.free_chunks() * chunk >> 20
    if cuda and a.out:
        where = a.out.with_suffix(".memory.pickle") if a.out.suffix else a.out / f"memory-{sessions}.pickle"
        where.parent.mkdir(parents=True, exist_ok=True)
        torch.cuda.memory._dump_snapshot(str(where))
        torch.cuda.memory._record_memory_history(enabled=None)
    if cuda:
        MEMORY["beside_mib"]["all"] = torch.cuda.memory_allocated() >> 20
        free, total = torch.cuda.mem_get_info()
        MEMORY.update(
            card_mib=total >> 20, card_free_mib=free >> 20, torch_reserved_mib=torch.cuda.memory_reserved() >> 20
        )
    print(json.dumps({"memory": MEMORY}), flush=True)
    return engine, p, omni, speech, prompt, ear


def open_call(engine, p, omni, speech, prompt, on_event, greedy: bool = False, clock: Clock | None = None) -> int:
    tokens, cond = prompt
    cold = {"temperature": 0.0} if greedy else {}
    return engine.open(
        p,
        {"omni": ("tokens", tokens), "speech": ("tokens", [])},
        {"omni": {**omni.sampling, **cold}, "speech": {**speech.sampling, **cold}},
        clocks={"mic": clock} if clock else None,
        conds={"omni": cond, **({"flow": cond} if "flow.pcm" in [s.name for s in p.outputs] else {})},
        on_event=on_event,
    )


def words(a, omni, tokens: list[int]) -> str:
    """What the backbone said, as text."""
    if not (Path(a.model) / "tokenizer.json").exists():
        return ""
    return Tokenizer(Path(a.model)).decode([x for x in tokens if x not in omni.wordless])


def tokens_of(events: list, stream: str) -> list[tuple[float, int]]:
    """A stream's tokens and when each was handed over."""
    return [(t, token) for t, e in events if e.kind == "output" and e.stream == stream for token in e.data]


def units_of(text: list[tuple[float, int]], t: mo.Tokens) -> list[tuple[float, list[int]]]:
    """The backbone's units: when each was whole (its `<unit>`), and its tokens.  Which the speech decoder was
    given is the backbone's to say (`Omni.given`), never read again from the text by a rule of this file's."""
    units, ids = [], []
    for at, token in text:
        ids.append(token)
        if token == t.unit:
            units.append((at, ids))
            ids = []
    return units


def check(a) -> None:
    call = torch.load(a.call, weights_only=False)
    assert call["greedy"], "the vendor's call was drawn, not greedy: nothing to hold trio to"
    dtype = getattr(torch, a.dtype)
    engine, p, omni, speech, prompt, ear = served(a, call, dtype, 4)
    ear.made = [] if a.mic else None
    pieces = microphone(a, len(call["heard"])) if a.mic else None
    if a.camera is not None:
        ear.seen, pieces = [], shown(a, ear.eye, pieces)
    results = told(a, call, dtype)
    t = omni.tokens
    answers = Answers(t)
    events, done, whole = [], threading.Event(), threading.Semaphore(0)

    def on_event(e):
        events.append((time.monotonic(), e))
        if e.kind == "output" and e.stream == "omni.text":
            answers.text(e.data, e.pos)
            for token in e.data:
                if token == t.unit:
                    whole.release()
        elif e.kind in ("finished", "failed"):
            done.set()
            whole.release()

    stop = threading.Event()
    threading.Thread(target=engine.run, args=(stop,), daemon=True).start()
    session = open_call(engine, p, omni, speech, prompt, on_event, greedy=True)
    t0 = time.perf_counter()
    sounded = 0
    for k, second in enumerate(call["heard"].to(dtype)):
        # The backbone has answered every second before this one: a result that came by now goes in if the line
        # would tell it once all the model said is out (the speech decoder has said every unit it was given, a
        # unit's sound here), and is read before this second.
        if results and results[0][0] <= k:
            given = sounded + len(answers.spoken)
            while len(speech.stops.get(session, [])) < given:
                time.sleep(0.005)
            while answers.spoken:
                answers.audio()
            sounded = given
        if results and results[0][0] <= k and answers.quiet(SLICES * k):
            answers.told()
            engine.append(session, "told", [(("bytes", results.pop(0)[1]), 1)])
            assert whole.acquire(timeout=300) and not done.is_set(), events[-1]
        if pieces:
            engine.append(session, "mic", [(("bytes", piece), 1) for piece in pieces[k * SLICES : (k + 1) * SLICES]])
        else:
            engine.append(session, "mic", [(("bytes", raw(second)), SLICES)])
        assert whole.acquire(timeout=300) and not done.is_set(), events[-1]
    assert not results, f"results never told: {[came for came, _ in results]}"
    # The call is over when its last unit has been spoken: a microphone closed under the speech decoder would end
    # its turn there, and it would say less of that unit than the vendor, who has no end of a call.
    spoken = len(omni.given.get(session, []))
    until = time.monotonic() + 300
    while len(speech.stops.get(session, [])) < spoken and time.monotonic() < until:
        time.sleep(0.01)
    for given in p.inputs:
        engine.close(session, given.name)
    assert done.wait(300), "the call did not end"
    took = time.perf_counter() - t0
    stop.set()
    assert events[-1][1].kind == "finished", events[-1][1]

    text = [token for _, token in tokens_of(events, "omni.text")]
    codes = [code for _, code in tokens_of(events, "speech.s3")]
    want_text = [token for ids, _, _, _ in call["units"] for token in ids]
    # The vendor's codes are trio's until the vendor drops a turn's last words: a unit with words that listened.
    left = next((k for k, (ids, _, _, listened) in enumerate(call["units"]) if listened and ids[0] != t.listen), None)
    held = call["units"][:left]
    want_codes = [code for _, spoken, _, _ in held for code in spoken or []]

    def agree(got: list[int], want: list[int]) -> int:
        return next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))

    same_text, same_codes = agree(text, want_text), agree(codes, want_codes)
    out = {
        "dtype": a.dtype,
        "vendor_dtype": call["dtype"],
        "seconds": len(call["units"]),
        "text": {"vendor": len(want_text), "trio": len(text), "agree": same_text},
        "codes": {"vendor": len(want_codes), "trio": len(codes), "agree": same_codes, "units_held": len(held)},

        "text": {"vendor": len(want_text), "trio": len(text), "agree": same_text},
        "codes": {"vendor": len(want_codes), "trio": len(codes), "agree": same_codes, "units_held": len(held)},
        "told": {k: len(ids) for k, ids in call.get("told", {}).items()},

        "text": {"vendor": len(want_text), "trio": len(text), "agree": same_text},
        "codes": {"vendor": len(want_codes), "trio": len(codes), "agree": same_codes, "units_held": len(held)},
        "told": [{"unit": r["unit"], "came": r["came"], "tokens": len(r["ids"])} for r in call.get("told", [])],
        "turns": {
            "vendor": sum(end for _, _, end, _ in call["units"]),
            "trio": sum(e.kind == "paused" and e.stream == "speech.s3" for _, e in events),
        },
        "token_for_token": text == want_text and codes[: len(want_codes)] == want_codes,
        "took_s": round(took, 2),
        "vendor_seconds_a_unit": call["seconds_a_unit"],
    }
    for name, same, got, want in (("text", same_text, text, want_text), ("codes", same_codes, codes, want_codes)):
        if same < len(want):
            out[name]["first_difference"] = {
                "at": same,
                "vendor": want[same : same + 8],
                "trio": got[same : same + 8],
            }
    if a.mic:
        # The ear's own vectors against the vendor's, which are float32: the largest difference, beside how
        # large the vectors are.
        mine, theirs = torch.stack(ear.made), call["heard"].float()
        ours = omni.voices["voice"]
        out["ear"] = {
            "seconds": len(mine),
            "largest": round(float(theirs.abs().max()), 3),
            "difference": round(float((mine - theirs).abs().max()), 5),
            "difference_by_second": [round(float(d), 5) for d in (mine - theirs).abs().amax(dim=(1, 2))],
            "voice": {"vectors": len(ours), "difference": round(float((ours - call["voice"].float()).abs().max()), 5)},
        }
    if a.camera is not None:
        mine, theirs = torch.stack(ear.seen), call["seen"].float()
        out["eye"] = {
            "frames": len(mine),
            "largest": round(float(theirs.abs().max()), 3),
            "difference": round(float((mine - theirs).abs().max()), 5),
        }
    said = words(a, omni, text)
    print(json.dumps(out, indent=1))
    print("said:", said, flush=True)
    if a.out:
        a.out.write_text(json.dumps({**out, "said": said}, indent=1) + "\n")
    # In the vendor's own precision the call is the vendor's, or this fails; in another it is a reading.
    raise SystemExit(0 if out["token_for_token"] or a.dtype != call["dtype"] else 1)


def starts(n: int, period: float) -> list[float]:
    return [math.floor(i * period / n) + i / n for i in range(n)]


def quantiles(values: list[float], scale: float = 1e3) -> dict:
    if not values:
        return {"count": 0}
    v = np.asarray(values) * scale
    return {
        "count": len(values),
        **{f"p{p}": round(float(np.percentile(v, p)), 1) for p in (50, 90, 99)},
        "max": round(float(v.max()), 1),
    }


def gpu(samples: list, stop: threading.Event) -> None:
    """The card, a reading a second: utilisation and memory in use."""
    while not stop.wait(1.0):
        try:
            line = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
            ).stdout.splitlines()[0]
            samples.append(tuple(float(x) for x in line.split(",")))
        except (OSError, IndexError, ValueError):
            return


def stacks(counts: dict, stop: threading.Event, every: float = 0.005) -> None:
    """Where every thread is, two hundred times a second: (thread, its stack from the outside in) -> times seen."""
    me = threading.get_ident()
    while not stop.wait(every):
        names = {t.ident: t.name for t in threading.enumerate()}
        for ident, frame in sys._current_frames().items():
            if ident == me:
                continue
            stack = []
            while frame is not None and len(stack) < 24:
                code = frame.f_code
                stack.append(f"{Path(code.co_filename).name}:{code.co_name}")
                frame = frame.f_back
            key = (names.get(ident, str(ident)), ";".join(reversed(stack)))
            counts[key] = counts.get(key, 0) + 1


def waits(journal) -> dict:
    """Of every stepper's steps, from the engine's journal: how long a row was ready before its step began (its
    own step before had landed, and the step of the node it reads), how long the step took, and how much of
    the level the stepper was running.  Seconds, as quantiles in ms."""
    names = journal.names()
    order = {name: k for k, name in enumerate(("hear", "omni", "speech"))}
    landed: dict[tuple[int, str], list[int]] = {}  # (session, stepper) -> when its steps landed, in order
    mine: dict[str, list[tuple[int, int, list[int]]]] = {}
    for stepper, sessions, _, start, end, _ in sorted(journal.steps, key=lambda step: step[3]):
        mine.setdefault(names[stepper], []).append((start, end, sessions))
    out = {}
    span = max((end for steps in mine.values() for _, end, _ in steps), default=0) - min(
        (start for steps in mine.values() for start, _, _ in steps), default=0
    )
    for name in sorted(mine, key=lambda n: order.get(n, 9)):
        above = next((n for n in order if order[n] == order.get(name, 9) - 1), None)
        waited = []
        for start, end, sessions in mine[name]:
            for session in sessions:
                ready = [t[-1] for key in ((session, name), (session, above)) if (t := landed.get(key))]
                # Steps of the node above that landed after this one began are not what it waited for.
                ready = [t for t in ready if t <= start]
                if ready:
                    waited.append((start - max(ready)) / 1e9)
            for session in sessions:
                landed.setdefault((session, name), []).append(end)
        took = [(end - start) / 1e9 for start, end, _ in mine[name]]
        out[name] = {
            "waited_ms": quantiles(waited),
            "took_ms": quantiles(took),
            "running": round(sum(took) / max(1e-9, span / 1e9), 3),
        }
    return out


class Call:
    def __init__(self, start: float):
        self.start = start  # seconds after the level's first call: when its client opens it
        self.session: int | None = None
        self.refused: str | None = None
        self.next = 0  # the tenth of a second to give next
        #: Tenths of silence given before its first, that its seconds end on the beats every call's do
        #: (`calls.Mic`, as the server puts a call in step).
        self.lead = 0
        self.events: list = []
        self.over = threading.Event()
        self.asks: list[Call] = []  # the branches its questions were answered on, the last maybe still open
        self.read: dict = {}  # of a branch: what asking took
        self.asked, self.until, self.closed = 0.0, 0, False  # of a branch: when, the tenth it closes at, and if

    def on_event(self, e) -> None:
        self.events.append((time.monotonic(), e))
        if e.kind in ("finished", "failed"):
            self.over.set()


def ask(a, engine, p, omni, speech, ear, prompt, c: Call, at: float, clock: Clock) -> Call:
    """Call `c` asks what it remembers, at `at`: a branch of it, opened on what the question recalls and told the
    question, whose microphone is the call's from its next second (`clock`)."""
    b = Call(at)
    began = time.perf_counter()
    pieces = omni.recall(c.session, a.question)
    tokens, cond = omni.branch(prompt[0], "voice", pieces)
    recalled = time.perf_counter()
    memory = omni.memories.get(c.session)
    kept = [] if memory is None else {id(s): s for s in (*memory.archive, *memory.hot, *memory.audio)}.values()
    b.read = {
        "recall_ms": round(1e3 * (recalled - began), 2),
        "pieces": len(pieces),
        "positions": len(tokens),
        "remembered_s": len(kept),
        "remembered_mib": round(sum(s.vectors.nbytes for s in kept) / 2**20, 2),
    }
    try:
        b.session = open_call(engine, p, omni, speech, (tokens, cond), b.on_event, clock=clock)
    except Refused as e:
        b.refused = str(e.args[0])
        return b
    ear.fork(b.session, c.session)
    engine.append(b.session, "told", [(("bytes", a.asked), 1)])
    b.asked = time.monotonic()
    return b


def answered(b: Call) -> dict:
    """What asking took on a branch: from the question to its first token, and to its first code of speech."""
    out = {**b.read, "at": b.start, "refused": b.refused}
    if b.session is not None:
        for stream, key in (("omni.text", "first_token_ms"), ("speech.s3", "first_code_ms")):
            first = next((at for at, x in tokens_of(b.events, stream)), None)
            out[key] = None if first is None else round(1e3 * (first - b.asked), 1)
        out["ended"] = b.events[-1][1].kind if b.events else None
    return out


def level(
    a, n: int, seconds: int, engine, p, omni, speech, prompt, slices: list[bytes], questions: list, ear=None
) -> dict:
    """`n` calls of `seconds`, in real time."""
    calls = [Call(s) for s in starts(n, a.period)]
    busy: dict[str, list] = {}

    def count(name: str, sessions: list[int], took: float) -> None:
        b = busy.setdefault(name, [0, 0, 0.0])
        b[0], b[1], b[2] = b[0] + 1, b[1] + len(sessions), b[2] + took

    engine.on_batch.append(count)
    speech.stops.clear()
    omni.forgetting()
    # What the door foresees of a beat while every call is in, every ten seconds: a call's round, as a session's
    # (`Scheduler::foreseen`), to set beside what the beat took.
    foreseen: list = []
    engine.core.start()
    samples, watched = [], threading.Event()
    threading.Thread(target=gpu, args=(samples, watched), daemon=True).start()
    before = engine.counts()

    # The beat: a tenth of a second, on which every call is given the audio its client has sent by then.  Call
    # i's tenth j is its client's at start + (j + 1) / 10, and an answer is due a second after a unit's last.
    t0, pacing, total = time.monotonic() + 0.5, 0.0, seconds * SLICES
    for beat in range(math.ceil((calls[-1].start + seconds) / BEAT) + 2):
        at = beat * BEAT
        time.sleep(max(0.0, t0 + at - time.monotonic()))
        pacing = max(pacing, time.monotonic() - t0 - at)
        given, closing = [], []
        for c in calls:
            if c.refused or c.over.is_set() or c.next == total or c.start > at + 1e-9:
                continue
            if c.session is None:
                # Its seconds on the beats every call's end on, as the server has them: silence before its first
                # tenth, by the beat that tenth is given on, and given now.  A tenth is due a second after it is.
                c.lead = math.ceil((c.start + BEAT) / BEAT - 1e-9) % SLICES
                clock = Clock(start=t0 + c.start + UNIT + BEAT - c.lead * BEAT, rate=SLICES / UNIT, lead=a.lead)
                try:
                    c.session = open_call(engine, p, omni, speech, prompt, c.on_event, clock=clock)
                except Refused as e:
                    c.refused = str(e.args[0])
                    continue
                given.append((c.session, "mic", [(("bytes", bytes(len(slices[0]))), 1)] * c.lead))
            branch = c.asks[-1] if c.asks and c.asks[-1].session is not None and not c.asks[-1].closed else None
            if branch is not None and c.next >= branch.until:
                branch.closed = True
                closing.append(branch.session)
                branch = None
            due = a.ask and (c.next + c.lead) % SLICES == 0 and c.next + a.answer * SLICES < total
            if due and at >= c.start + (len(c.asks) + 1) * a.ask and (not c.asks or c.asks[-1].closed):
                first = c.start + (c.next + 1) * BEAT
                clock = Clock(start=t0 + first + UNIT, rate=SLICES / UNIT, lead=a.lead)
                b = ask(a, engine, p, omni, speech, ear, prompt, c, at, clock)
                b.until, b.closed = c.next + a.answer * SLICES, b.session is None
                c.asks.append(b)
                branch = b if b.session is not None else None
            while c.next < total and c.start + (c.next + 1) * BEAT <= at + 1e-9:
                given.append((c.session, "mic", [(("bytes", slices[c.next]), 1)]))
                if branch is not None:
                    given.append((branch.session, "mic", [(("bytes", slices[c.next]), 1)]))
                c.next += 1
            if c.next == total:
                closing.append(c.session)
                if branch is not None:
                    branch.closed = True
                    closing.append(branch.session)
        engine.append_all(given)
        if beat % round(10 / BEAT) == 0 and calls[-1].start <= at <= calls[0].start + seconds:
            open_ = next((c.session for c in calls if c.session is not None and not c.over.is_set()), None)
            if open_ is not None and (f := engine.core.foreseen(open_)) is not None:
                foreseen.append(f)
        for session in closing:
            for stream in p.inputs:
                engine.close(session, stream.name)
    deadline = time.monotonic() + 60
    for c in calls:
        for b in [c, *c.asks]:
            if b.session is not None:
                b.over.wait(max(0.0, deadline - time.monotonic()))
    watched.set()
    engine.core.stop()
    engine.on_batch.remove(count)
    after = engine.counts()
    for c in calls:  # a call that would not end is no part of the next level
        for b in [c, *c.asks]:
            if b.session is not None and not b.over.is_set():
                engine.abort(b.session)

    t = omni.tokens
    read, lags, steady, firsts, delays, spoke, codes_total, stops_total = [], [], [], [], [], 0, 0, 0
    stages: dict[str, list[float]] = {"text": [], "codes": [], "sound": []}
    lo, hi = calls[-1].start, calls[0].start + seconds
    for c in calls:
        if c.session is None:
            read.append({"start": c.start, "accepted": False, "refused": c.refused})
            continue
        units = units_of(tokens_of(c.events, "omni.text"), t)
        stops = speech.stops.get(c.session, [])
        # The decoder stopped once for each unit it was given, in the order given: a unit's stop is the one at
        # its own place among those, whatever came between.
        stop_of = {k: stops[j] for j, k in enumerate(omni.given.get(c.session, [])) if j < len(stops)}
        given = set(omni.given.get(c.session, []))
        codes = tokens_of(c.events, "speech.s3")
        sound = [(at, e.len) for at, e in c.events if e.kind == "output" and e.stream == "flow.pcm"]
        heard = codes if not a.wave else sound
        mine = []
        # When the last tenth of each of its units was given: the silence before its first is the first unit's.
        ended = [c.start + min((k + 1) * SLICES - c.lead, total) * BEAT for k in range(len(units))]
        for k, (at, _) in enumerate(units):
            due = t0 + ended[k]
            if k in given:
                # Its codes are whole when the decoder stopped; a unit still being spoken is not answered.
                said, whole = at, stop_of.get(k, math.inf)
                at = max(said, whole)
                if a.wave:
                    # And it is answered when the sound of those codes is handed over too: the first after the
                    # decoder stopped.  That may be before the backbone has said the unit's last token, which
                    # it says while the unit is spoken: looked for after that, the sound found was the next
                    # turn's, and the unit was read as seconds late.
                    heard_at = next((t for t, _ in sound if t >= whole), math.inf)
                    at = max(said, heard_at)
                if at < math.inf:
                    for stage, took in zip(stages, (said - due, max(0.0, whole - said), at - whole)):
                        stages[stage].append(took)
            if at < math.inf:
                mine.append(at - due)
                if k == 0:  # a call's first answer, from when its first tenth was given
                    firsts.append(at - t0 - c.start)
        lags += mine
        steady += [lag for k, lag in enumerate(mine) if lo <= ended[k] <= hi]
        spoke += sum(k in given for k in range(len(units)))
        codes_total += len(codes)
        stops_total += len(stops)
        asked = []
        for q, (_, end) in enumerate(questions):
            since = t0 + c.start + end
            until = t0 + c.start + (questions[q + 1][0] if q + 1 < len(questions) else seconds)
            first = next((at for at, _ in heard if since < at <= until), None)
            asked.append(None if first is None else round(first - since, 4))
        delays += asked
        read.append(
            {
                "start": c.start,
                "accepted": True,
                "ended": c.events[-1][1].kind if c.events else None,
                "units": len(mine),
                "late": sum(lag > UNIT for lag in mine),
                "lag_ms": [round(lag * 1e3, 1) for lag in mine],
                "response_delays": asked,
                "codes": len(codes),
                "spoken_units": sum(k in given for k in range(len(units))),
                "decoder_stops": len(stops),
                # [minute of the call, the most positions, the most pages of KV] it held in it.
                "held": [[k, *m] for k, (_, m) in enumerate(sorted(omni.held.get(c.session, {}).items()))],
                "asks": [answered(b) for b in c.asks],
            }
        )
    accepted = [c for c in calls if c.session is not None]
    expected = sum(-(-(total + c.lead) // SLICES) for c in accepted)
    late = expected - len(lags) + sum(lag > UNIT for lag in lags)
    said = words(a, omni, [x for _, x in tokens_of(accepted[0].events, "omni.text")]) if accepted else ""
    dated = lambda v: sum(v["lateness"]["counts"])  # noqa: E731  positions the scheduler had a time for
    streams = {
        s: {
            "positions": v["positions"] - before["streams"].get(s, {}).get("positions", 0),
            "dated": dated(v) - (dated(before["streams"][s]) if s in before["streams"] else 0),
            "late": v["late"] - before["streams"].get(s, {}).get("late", 0),
        }
        for s, v in after["streams"].items()
    }
    # A unit a second late had a position handed over after its time, if the scheduler gave its positions a time:
    # MiniCPM-o's answer has no clock of its own (it is due when the microphone it was made of is), and then the
    # scheduler counts nothing late, and there is nothing here to hold the reading to.
    agree = (
        None if not any(v["dated"] for v in streams.values()) else late == 0 or any(v["late"] for v in streams.values())
    )
    if agree is False:
        print(f"{late} units read as late, where the scheduler handed every position on time", flush=True)
    # The door's round set beside the beat as it ran: what it foresaw each stepper's step of all the calls in
    # would take (the median of its samples) and how much of each second the stepper ran.
    names = engine.core.names()
    span = max(1e-9, hi - lo)
    ran = waits(engine.core)
    door = {
        "beat_s": foreseen[-1][0] if foreseen else None,
        "samples": len(foreseen),
        "steppers": {
            names[s]: {
                "rows": rows,
                "tokens": tokens,
                "tokens_ctx": ctx,
                "foreseen_ms": round(1e3 * statistics.median(f[1][k][4] for f in foreseen), 2),
                "jitter_ms": round(1e3 * statistics.median(f[1][k][5] for f in foreseen), 2),
                "ran_ms_a_second": round(1e3 * ran.get(names[s], {}).get("running", 0.0), 1),
            }
            for k, (s, rows, tokens, ctx, _, _) in enumerate(foreseen[-1][1])
        }
        if foreseen
        else {},
        "forget": omni.forgetting(),
        "window_s": span,
    }
    return {
        "engine": "trio",
        "scope": ("the ear, " if a.mic else "the audio encoder's vectors given, ")
        + ("the eye (a frame a second), " if a.camera is not None else "")
        + "the backbone, the speech decoder"
        + (f", the flow of {a.steps} steps in {a.flow_dtype} and the vocoder" if a.wave else "; no waveform is made"),
        "workload": {
            "sessions": n,
            "seconds": seconds,
            "period": a.period,
            "questions": questions,
            "starts": [c.start for c in calls],
            "beat_ms": 1e3 * BEAT,
            "unit_s": UNIT,
        },
        "accepted": len(accepted),
        "refused": len(calls) - len(accepted),
        "refused_why": {why: sum(c.refused == why for c in calls) for why in {c.refused for c in calls} - {None}},
        "failed": {
            i: str(c.events[-1][1]) for i, c in enumerate(calls) if c.events and c.events[-1][1].kind == "failed"
        },
        "unfinished": sum(not (c.events and c.events[-1][1].kind == "finished") for c in accepted),
        "units": {
            "expected": expected,
            "answered": len(lags),
            "late": late,
            "late_fraction": late / max(1, expected),
            "scheduler_dated": sum(v["dated"] for v in streams.values()),
            "scheduler_late": sum(v["late"] for v in streams.values()),
            "agree": agree,
        },
        "door": door,
        "lag_ms": quantiles(lags),
        # A call's first unit answered, from when the call's first tenth was given: what a caller waits for first.
        "first_ms": quantiles(firsts),
        "steady": {
            "window_s": [lo, hi],
            "units": len(steady),
            "late": sum(x > UNIT for x in steady),
            "lag_ms": quantiles(steady),
        },
        "asks": {
            "remember_s": a.remember,
            "every_s": a.ask,
            "answer_s": a.answer,
            "question": len(a.question),
            "asked": sum(len(c.asks) for c in calls),
            "refused": sum(b.refused is not None for c in calls for b in c.asks),
            **{
                key: quantiles([x[key] for c in calls for b in c.asks if (x := answered(b)).get(key) is not None], 1)
                for key in ("recall_ms", "positions", "pieces", "remembered_mib", "first_token_ms", "first_code_ms")
            },
        },
        "response_delay_ms": quantiles([d for d in delays if d is not None])
        | {
            "questions": len(delays),
            "unanswered": sum(d is None for d in delays),
            "to": "the first sound" if a.wave else "the first code of speech",
        },
        # Of a unit that is spoken: from the end of its second of microphone to its text, from there to its
        # codes, and from them to its sound.
        "speaking_ms": {stage: quantiles(took) for stage, took in stages.items() if a.wave or stage != "sound"},
        "codes_s": round(codes_total / mo.RATE, 1),
        "speaking_units_fraction": spoke / max(1, len(lags)),
        "spoken_units": spoke,
        "decoder_stops": stops_total,
        "pacing_ms_max": round(pacing * 1e3, 1),
        "gpu": {
            "samples": len(samples),
            "utilization_pct_mean": round(float(np.mean([s[0] for s in samples])), 1) if samples else None,
            "utilization_pct_max": max((s[0] for s in samples), default=None),
            "memory_used_mib_max": max((s[1] for s in samples), default=None),
            # What of the card is the arena's, and what torch holds beside it (graphs' pools, activations, its
            # cache): the second is what a larger arena would have to come out of.
            "arena_mib": round(engine.arena.buf.numel() / 2**20) if engine.arena is not None else None,
            "torch_reserved_mib": round(torch.cuda.memory_reserved() / 2**20) if torch.cuda.is_available() else None,
            "torch_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None,
        },
        "steppers": {
            name: {"batches": b, "rows": r, "seconds": round(s, 3), "rows_a_batch": round(r / max(1, b), 2)}
            for name, (b, r, s) in busy.items()
        },
        "scheduler": {"streams": streams, "preemptions": after["preemptions"] - before["preemptions"]},
        "waits": waits(engine.core),
        "said": said,
        "calls": read,
    }


def run(a) -> None:
    call = torch.load(a.call, weights_only=False)
    dtype = getattr(torch, a.dtype)
    levels = [int(x) for x in a.levels.split("-")]
    like = json.loads(a.like.read_text())["workload"] if a.like else {}
    period = like.get("period", a.period)
    a.period = period
    seconds = a.seconds or int(like.get("seconds", len(call["heard"])))
    assert a.mic or seconds <= len(call["heard"]), f"the call written down is {len(call['heard'])} seconds"
    questions = like.get("questions") or [(k * period + 1.0, k * period + 1.0) for k in range(int(seconds // period))]
    t0 = time.perf_counter()
    # The server is made for the calls it lets in, not the calls that come: a slot of the ear and a turn of the
    # flow are a call's whether it was let in or not (`--slots`).
    engine, p, omni, speech, prompt, ear = served(
        a, call, dtype, min(max(levels), a.slots or max(levels)), a.remember, bool(a.ask)
    )
    startup = time.perf_counter() - t0
    policy = engine.turn(**json.loads(a.policy)) if a.policy else engine.turn()
    slices = (
        microphone(a, seconds) if a.mic else [raw(v) for second in call["heard"][:seconds].to(dtype) for v in second]
    )
    if a.camera is not None:
        slices = shown(a, ear.eye, slices)
    stop = threading.Event()
    threading.Thread(target=engine.run, args=(stop,), daemon=True).start()
    a.out.mkdir(parents=True, exist_ok=True)
    notes = dict(n.split("=", 1) for n in a.note)
    print(f"up after {startup:.0f}s", flush=True)
    # A fresh engine pays for its first calls: one unscored level at its widest first, as the baseline's has.
    a.question, a.asked = [], b""
    if a.remember and torch.cuda.is_available():
        # What reading kept KV back from the host would cost a question, beside computing it again: the card's
        # copy from pinned host memory, a GiB of it.
        host = torch.empty(1 << 30, dtype=torch.uint8, pin_memory=True)
        card = torch.empty_like(host, device=a.device)
        card.copy_(host)
        torch.cuda.synchronize()
        began = time.perf_counter()
        for _ in range(4):
            card.copy_(host, non_blocking=True)
        torch.cuda.synchronize()
        MEMORY["host_to_card_gib_s"] = round(4 / (time.perf_counter() - began), 1)
        del host, card
        torch.cuda.empty_cache()
    if a.ask:
        from trio_engine.models import loader

        a.question = Tokenizer(Path(a.model)).encode(QUESTION)
        a.asked = raw(loader.rows(loader.resolve(a.model), "llm.model.embed_tokens.weight", a.question).to(dtype))
    warm = level(a, max(levels), min(30, seconds), engine, p, omni, speech, prompt, slices, questions[:2], ear)
    print(json.dumps({"warm": max(levels), "units": warm["units"], "lag_ms": warm["lag_ms"]}), flush=True)
    for n in levels:
        while len(engine):
            time.sleep(0.5)
        seen, sampled = {}, threading.Event()
        if a.profile:
            threading.Thread(target=stacks, args=(seen, sampled), daemon=True).start()
        out = level(a, n, seconds, engine, p, omni, speech, prompt, slices, questions, ear)
        sampled.set()
        if a.journal:
            # The level as the scheduler was told it: replayed (bench/replay.py), it is the run again, on a CPU.
            engine.core.save(str(a.out / f"n{n}.journal"))
        if a.profile:
            lines = [f"{thread};{stack} {count}" for (thread, stack), count in sorted(seen.items())]
            (a.out / f"n{n}.stacks.txt").write_text("\n".join(lines) + "\n")
        out = {**out, **notes, "dtype": a.dtype, "context": a.context, "startup_s": round(startup, 1), "lead_s": a.lead}
        out["memory"] = MEMORY
        out["policy"] = policy
        # A level asked again is a run of its own beside the first, never written over it.
        name = next(
            f for k in range(1, 100) if not (a.out / (f := f"n{n}" + (f"-r{k}" if k > 1 else "") + ".json")).exists()
        )
        (a.out / name).write_text(json.dumps(out, indent=1) + "\n")
        brief = {
            k: out[k]
            for k in (
                "accepted",
                "refused",
                "unfinished",
                "units",
                "lag_ms",
                "steady",
                "response_delay_ms",
                "gpu",
                "steppers",
            )
        }
        brief |= {
            "waits": out["waits"],
            "speaking": round(out["speaking_units_fraction"], 3),
            **({"asks": out["asks"]} if a.ask else {}),
            "stops": [out["spoken_units"], out["decoder_stops"]],
        }
        print(json.dumps({"sessions": n, **brief, "pacing_ms_max": out["pacing_ms_max"]}), flush=True)
        if out["units"]["late_fraction"] > 0.25:
            print(f"a quarter of the units late at {n} calls: no further", flush=True)
            break
    stop.set()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="what", required=True)
    for name in ("check", "calls"):
        s = sub.add_parser(name)
        s.add_argument("--model", required=True, help="the checkpoint's directory")
        s.add_argument(
            "--call", type=Path, required=True, help="a call the vendor's loop wrote down (minicpm_o_vendor.py)"
        )
        s.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
        s.add_argument("--device", default="cuda")
        s.add_argument("--wave", action="store_true", help="the codes spoken, by trio's flow and vocoder")
        s.add_argument("--steps", type=int, default=10, help="the flow's Euler steps; the checkpoint's own is 10")
        s.add_argument("--flow-dtype", default="float32", choices=["float32", "float16", "bfloat16"])
        s.add_argument("--flow-rows", type=int, default=64, help="the most turns the flow speaks as one batch")
        s.add_argument("--memory", type=float, default=0.9, help="the arena's share of the device")
        s.add_argument("--slots", type=int, help="the most calls the server is made for, of all that come")
        s.add_argument(
            "--mic", type=Path, help="the call's microphone, PCM16 at 16 kHz with no header: heard by trio's ear"
        )
        s.add_argument(
            "--camera",
            type=Path,
            nargs="*",
            help="with --mic: what the call's camera shows, a picture a second in turn (two of the checkpoint's "
            "own unless named), seen by trio's eye",
        )
        s.add_argument(
            "--voice", type=Path, help="the voice's reference, a wav; the checkpoint's HT_ref_audio.wav unless said"
        )
        s.add_argument(
            "--context",
            type=int,
            help="positions of a call the backbone keeps, and the door sets aside; without, it keeps its seconds",
        )
        s.add_argument("--out", type=Path)
    s.add_argument("--levels", default="8-16-32-64", help="calls at once, level after level: N-N-N")
    s.add_argument(
        "--like", type=Path, help="a result of scripts/sglang_omni_calls.py: its seconds, period and questions"
    )
    s.add_argument("--seconds", type=int, help="of the call; the baseline's, or all that was written down, unless said")
    s.add_argument("--period", type=float, default=15.0, help="seconds from a call's question to its next")
    s.add_argument(
        "--lead",
        type=float,
        default=BEAT,
        help="seconds before its time an answer should be ready; a beat: it is due when its second is whole",
    )
    s.add_argument(
        "--remember", type=float, default=0.0, help="seconds of a call it keeps on the host for questions (Omni)"
    )
    s.add_argument("--ask", type=float, default=0.0, help="with --remember: seconds from a call's question to its next")
    s.add_argument("--answer", type=int, default=8, help="seconds a question's branch is given the microphone")
    s.add_argument("--journal", action="store_true", help="each level's journal beside its result")
    s.add_argument("--profile", action="store_true", help="every thread's stacks, sampled, beside a level's result")
    s.add_argument(
        "--policy",
        help='how the scheduler sends batches, as JSON (Engine.turn): {"release": "greedy"}; hold unless said',
    )
    s.add_argument("--note", action="append", default=[], metavar="KEY=VALUE", help="written into the result as given")
    a = p.parse_args()
    check(a) if a.what == "check" else run(a)


if __name__ == "__main__":
    main()
