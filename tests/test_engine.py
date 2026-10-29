"""The engine loop on CPU with steppers that do no math."""

import torch

from omni import plan
from omni.engine import Engine
from omni.stepper import Binding, Manifest, Stepper

MB = 1 << 20


class Counter(Stepper):
    """Autoregressive: the next token is the last token plus one."""

    manifest = Manifest(name="count", kind="ar", max_tokens=8, max_rows=4, kv=(1024, 4), state_bytes_per_token=256)

    def bind(self, binding: Binding) -> None:
        self.kv = binding.arena.pages(binding.kv_page_bytes, (4, 256), torch.uint8)
        self.binding = binding

    def step(self, rows):
        outs = []
        for r in rows:
            assert r.kind == "ar"
            # Touch the KV pages the scheduler gave us, as a model would.
            ppc = self.kv.shape[1]
            for p in r.pages:
                self.kv[p // ppc, p % ppc].fill_(1)
            outs.append(r.tokens[-1] + 1 if r.sample else None)
        return outs


class Tenfold(Stepper):
    """Map: emits each consumed token times ten, two positions at a time."""

    manifest = Manifest(name="tenfold", kind="map", max_tokens=64, max_rows=4)

    def bind(self, binding: Binding) -> None:
        pass

    def step(self, rows):
        outs = []
        for r in rows:
            assert r.kind == "map"
            toks = [t for pos, n, (tag, v) in r.elements for t in v if pos >= r.from_pos]
            outs.append([(("tokens", [10 * t for t in toks]), r.to_pos - r.from_pos)])
        return outs


def drive(engine):
    while engine.step():
        pass


def test_llm_plan_round_trip():
    engine = Engine("cpu", memory=8 * MB)
    engine.add(Counter())
    events = []
    rid = engine.submit(plan.llm("count"), {0: ("tokens", [1, 2, 3])}, {0: {"max_new": 3, "eos": []}}, on_event=events.append)
    drive(engine)
    tokens = [e[5][1][0] for e in events if e[0] == "output"]
    assert tokens == [4, 5, 6]
    assert events[-1] == ("finished", rid)
    assert len(engine) == 0


def test_requests_batch_within_the_token_budget():
    engine = Engine("cpu", memory=8 * MB)
    engine.add(Counter())
    done = []
    for i in range(3):
        engine.submit(plan.llm("count"), {0: ("tokens", [i] * 5)}, {0: {"max_new": 8, "eos": []}}, on_event=done.append)
    drive(engine)
    assert sum(e[0] == "finished" for e in done) == 3
    # Enough launches went by for the cost model to have an opinion.
    assert engine.core.predict(0, 1, 10, 256) is not None


def test_speech_plan_streams_through_the_codec():
    engine = Engine("cpu", memory=8 * MB)
    engine.add(Counter())
    engine.add(Tenfold())
    events = []
    p = plan.speech("count", "tenfold", stride=2, lookback=0, window=4, clock=(0, 1.0, 0))
    engine.submit(p, {0: ("tokens", [7])}, {0: {"max_new": 5, "eos": []}}, on_event=events.append)
    drive(engine)
    out = [e for e in events if e[0] == "output"]
    assert [e[2] for e in out] == [1, 1, 1]
    assert [e[5][1] for e in out] == [[80, 90], [100, 110], [120]]
    assert events[-1][0] == "finished"


def test_explain_is_readable():
    text = plan.speech("lm", "codec", 7, 21, 64, (0, 24000.0, 0)).explain()
    assert "lm -> codec window=64 clock(rate=24000.0)" in text
    assert "codec: codec map(7, 21)" in text
