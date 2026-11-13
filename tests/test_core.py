"""The Rust scheduler driven from Python with a fake model."""

from cesium._core import PyScheduler

MB = 1 << 20


def lm_scheduler(max_num_batched_tokens=64):
    s = PyScheduler(8 * MB, 2 * MB)
    kv = s.page_class("kv", 512 * 1024)
    s.register(
        "lm",
        max_num_batched_tokens=max_num_batched_tokens,
        max_batch_size=8,
        autoregressive=True,
        kv_class=kv,
        tokens_per_page=4,
        state_bytes_per_token=1000,
    )
    return s, kv


LM_PLAN = {
    "nodes": [{"name": "lm", "stepper": "lm", "outputs": ["lm.text"]}],
    "streams": [{"name": "lm.text"}],
    "outputs": ["lm.text"],
}


def run(s, token, max_ticks=50):
    """Tick until nothing batches, the clock jumping to when a held batch is due, as the engine's does."""
    events = []
    now = 0
    for _ in range(max_ticks):
        now = max(now, s.wake_ns() or 0)
        batches = s.schedule(now)
        if not batches:
            if s.wake_ns() is None:
                break
            continue  # held: the clock jumps to when it is due
        for l in batches:
            outs = []
            for r in l.steps:
                if r.kind == "autoregressive":
                    outs.append(token if r.sample else None)
                elif r.kind == "window":
                    outs.append([(("bytes", b"\0\0"), 2)])
                else:
                    outs.append([(("bytes", b"\1"), 1)] if r.denoise_step + 1 == r.num_inference_steps else None)
            s.complete(l.id, outs, 0.001)
        events.extend(s.events())
    return events


def test_generation_round_trip():
    s, kv = lm_scheduler(max_num_batched_tokens=5)
    s.open(1, LM_PLAN, {"lm": ("tokens", [1, 2, 3, 4, 5, 6, 7])}, {"lm": {"max_new": 3, "eos": [-1]}})
    batches = s.schedule(0)
    assert len(batches) == 1
    (step,) = batches[0].steps
    assert (step.kind, step.tokens, step.start, step.sample) == ("autoregressive", [1, 2, 3, 4, 5], 0, False)
    assert len(step.pages) == 2
    assert step.sampling["max_new"] == 3
    s.complete(batches[0].id, [None], 0.001)
    events = run(s, 9)
    outputs = [e for e in events if e[0] == "output"]
    assert len(outputs) == 3
    assert outputs[0] == ("output", 1, "lm.text", 0, 1, ("tokens", [9]))
    assert events[-1] == ("finished", 1)
    assert len(s) == 0
    assert s.available(kv) == 16 - 2


def test_eos_finishes_and_cost_model_learns():
    s, _ = lm_scheduler()
    for i in range(12):
        s.open(i, LM_PLAN, {"lm": ("tokens", [1, 2, 3])}, {"lm": {"max_new": 6, "eos": [-1]}})
    events = run(s, 9)
    assert sum(e[0] == "finished" for e in events) == 12
    assert s.predict(0, 12, 12 * 4, 0) is not None


def test_map_pipeline_and_truncate():
    s, _ = lm_scheduler()
    s.register("codec", max_num_batched_tokens=64, max_batch_size=8, stride=2, lookback=2, period=0.01, budget=0.005)
    pipeline = {
        "nodes": [
            {"name": "lm", "stepper": "lm", "outputs": ["lm.text"]},
            {"name": "codec", "stepper": "codec", "inputs": ["lm.text"], "outputs": ["codec.audio"]},
        ],
        "streams": [{"name": "lm.text", "window": 4}, {"name": "codec.audio"}],
        "outputs": ["codec.audio"],
    }
    s.open(1, pipeline, {"lm": ("tokens", [1, 2, 3])}, {"lm": {"max_new": 6, "eos": []}}, {"codec.audio": (0, 1.0, 0)})
    events = run(s, 5)
    outputs = [e for e in events if e[0] == "output"]
    assert [o[3] for o in outputs] == [0, 2, 4]
    assert events[-1] == ("finished", 1)

    s.open(2, pipeline, {"lm": ("tokens", [1, 2, 3])}, {"lm": {"max_new": 8, "eos": []}})
    for _ in range(4):
        for l in s.schedule(0):
            s.complete(l.id, [5 if r.kind == "autoregressive" else [(("bytes", b"\0\0"), 2)] for r in l.steps], 0.001)
    s.events()
    s.truncate(2, "lm.text", 1)
    (batch,) = s.schedule(0)
    (row,) = batch.steps
    assert row.kind == "autoregressive" and row.start + len(row.tokens) == 4


def test_diffusion_node():
    s = PyScheduler(8 * MB, 2 * MB)
    latent = s.page_class("latent", MB)
    s.register("dit", max_num_batched_tokens=8, max_batch_size=8, steps=3, state_pages=(latent, 2))
    pipeline = {
        "nodes": [{"name": "dit", "stepper": "dit", "outputs": ["dit.latents"]}],
        "streams": [{"name": "dit.latents"}],
        "outputs": ["dit.latents"],
    }
    s.open(1, pipeline, {"dit": ("tokens", [207])})
    steps = []
    for _ in range(5):
        batches = s.schedule(0)
        if not batches:
            break
        for l in batches:
            (r,) = l.steps
            assert r.kind == "denoise" and r.cond == ("tokens", [207]) and len(r.pages) == 2
            steps.append(r.denoise_step)
            s.complete(l.id, [[(("bytes", b"\1"), 1)] if r.denoise_step + 1 == r.num_inference_steps else None], 0.001)
    assert steps == [0, 1, 2]
    assert s.events()[-1] == ("finished", 1)
    assert s.available(latent) == 8


def test_bad_pipeline_is_rejected():
    s, _ = lm_scheduler()
    import pytest

    a = {"name": "a", "stepper": "lm", "inputs": ["b.out"], "outputs": ["a.out"]}
    b = {"name": "b", "stepper": "lm", "inputs": ["a.out"], "outputs": ["b.out"]}
    with pytest.raises(ValueError, match="cycle"):
        s.open(1, {"nodes": [a, b], "streams": [{"name": "a.out"}, {"name": "b.out"}]}, {})
    with pytest.raises(KeyError, match="no stream"):
        s.open(1, {"nodes": [a], "streams": [{"name": "a.out"}]}, {})
    with pytest.raises(KeyError, match="no node"):
        s.open(1, LM_PLAN, {"talker": ("tokens", [1])})


def test_a_stepper_advances_one_way():
    import pytest

    s, _ = lm_scheduler()
    for bad in ({}, {"autoregressive": True, "stride": 2}, {"steps": 3, "lookback": 1}, {"stride": 2, "first": 3}):
        with pytest.raises(ValueError):
            s.register("x", max_num_batched_tokens=8, max_batch_size=8, **bad)


def test_a_stream_dated_after_open_holds_its_batch_for_who_is_still_coming():
    """Two calls' microphones, a frame each, 10 ms apart.  Undated, each frame is a batch of its own the moment it
    comes.  Dated (a call's clock starts with its first frame, and these are later ones), the first waits for the
    second and the two ride one batch: a step is paid for once."""
    ms = 1_000_000
    pipeline = {
        "nodes": [{"name": "enc", "stepper": "enc", "inputs": ["mic"], "outputs": ["enc.codes"]}],
        "streams": [{"name": "mic", "buffer": 8}, {"name": "enc.codes"}],
        "outputs": ["enc.codes"],
    }
    frame = [(("bytes", b"\0\0"), 1)]

    def calls(dated: bool) -> list[int]:
        s = PyScheduler(8 * MB, 2 * MB)
        s.register("enc", max_num_batched_tokens=64, max_batch_size=8, stride=1, period=0.01, budget=0.005)
        sizes = []
        for session, at in ((1, 0), (2, 10 * ms)):  # both calls are open, and dated, before either frame comes
            s.open(session, pipeline, {})
            if dated:
                s.clock(session, "mic", (at + 80 * ms, 12.5, 0))
                s.clock(session, "enc.codes", (at + 80 * ms, 12.5, 0))
        for session, at in ((1, 0), (2, 10 * ms)):
            s.append(session, "mic", frame)
            for batch in s.schedule(at):
                sizes.append(len(batch.steps))
                s.complete(batch.id, [frame for _ in batch.steps], 0.005)
        while (wake := s.wake_ns()) is not None:
            for batch in s.schedule(wake):
                sizes.append(len(batch.steps))
                s.complete(batch.id, [frame for _ in batch.steps], 0.005)
        return sizes

    assert calls(dated=False) == [1, 1]
    assert calls(dated=True) == [2]
    import pytest

    s, _ = lm_scheduler()
    s.open(1, LM_PLAN, {"lm": ("tokens", [1])})
    with pytest.raises(ValueError, match="unknown session"):
        s.clock(9, "lm.text", (0, 1.0, 0))


def test_nobody_waits_for_a_call_that_has_not_spoken():
    """A dated call's frame, and a second call open beside it whose microphone has no clock yet (nobody has spoken
    on it).  The step is not held for the silent call: an undated stream promises nothing."""
    ms = 1_000_000
    pipeline = {
        "nodes": [{"name": "enc", "stepper": "enc", "inputs": ["mic"], "outputs": ["enc.codes"]}],
        "streams": [{"name": "mic", "buffer": 8}, {"name": "enc.codes"}],
        "outputs": ["enc.codes"],
    }
    frame = [(("bytes", b"\0\0"), 1)]
    s = PyScheduler(8 * MB, 2 * MB)
    s.register("enc", max_num_batched_tokens=64, max_batch_size=8, stride=1, period=0.01, budget=0.005)
    s.open(1, pipeline, {})
    s.open(2, pipeline, {})
    s.append(1, "mic", frame)
    s.clock(1, "mic", (80 * ms, 12.5, 0))
    s.clock(1, "enc.codes", (80 * ms, 12.5, 0))
    (batch,) = s.schedule(0)
    assert [r.session for r in batch.steps] == [1]
