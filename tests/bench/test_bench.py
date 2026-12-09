"""The ruler (plan/BENCH.md): its readings on records written by hand, and `trio bench` whole on a tiny model."""

import ast
import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from trio_engine.bench import ruler
from trio_engine.bench.ruler import Clock, Record
from trio_engine.bench.workload import Workload
from trio_engine.recipe import START

BENCH = Path(ruler.__file__).parent
MB = 1 << 20


def stream(session, times, name="text", n=1):
    return [Record(session, name, i * n, t, n) for i, t in enumerate(times)]


def a_port() -> int:
    """A port the machine says is free, for a server that is told a number."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_lateness_is_against_the_clock():
    clocks = {"text": Clock(start=1.0, rate=10, tolerance=(0.0, 0.1, 0.5))}
    rs = stream(0, [0.9, 1.1, 1.5])
    assert ruler.lateness(rs, clocks) == pytest.approx([-0.1, 0.0, 0.3])
    assert ruler.lateness(stream(0, [5.0], "hidden"), clocks) == []  # no clock, nothing to be late for
    # One session late by 0.3: on time only at the loosest grade.  A session that said nothing is not on time.
    assert ruler.on_time(rs + stream(1, [0.5, 0.6]), clocks, sessions=3) == [1, 1, 2]


def test_an_arrival_is_as_late_as_its_first_position():
    clocks = {"audio": Clock(start=0.0, rate=24000)}
    assert ruler.lateness([Record(0, "audio", 24000, 1.5, 4800)], clocks) == pytest.approx([0.5])


def test_capacity_is_the_most_sessions_all_on_time():
    runs = [(1, [1, 1, 1]), (2, [2, 2, 2]), (4, [3, 4, 4]), (8, [2, 5, 8])]
    assert ruler.capacity(runs) == [2, 4, 8]
    assert ruler.capacity([(1, [0, 0, 0])]) == [0, 0, 0]


def test_the_old_readings_as_vllm_defines_them():
    rs = stream(0, [0.2, 0.3, 0.5, 0.6])
    assert ruler.ttft(rs) == 0.2 and ruler.e2el(rs) == 0.6
    assert ruler.itl(rs) == pytest.approx([0.1, 0.2, 0.1])
    assert ruler.tpot(rs) == pytest.approx(0.4 / 3)  # the first token is not in it
    assert ruler.tpot(rs[:1]) is None
    audio = stream(0, [0.5, 1.0], "audio", n=24000)
    assert ruler.rtf(audio, 24000) == pytest.approx(0.5)


def test_full_duplex_readings():
    rs = stream(0, [1.0, 2.0, 2.3])
    assert ruler.response_delay(rs, stopped=1.4) == pytest.approx(0.6)
    assert ruler.response_delay(rs, stopped=3.0) is None
    assert ruler.stop_delay(rs, truncated=2.1) == pytest.approx(0.2)
    assert ruler.stop_delay(rs, truncated=2.5) == 0.0


def test_the_ruler_does_not_import_the_engine():
    """Its three files name nothing of trio but each other, wherever in a file an import is; and an interpreter
    that imports the client has loaded those three and the packages they are in, and no torch: whatever a
    package above them comes to import, the ruler has not got the engine by it."""
    for name in ("ruler", "workload", "client"):
        for node in ast.walk(ast.parse((BENCH / f"{name}.py").read_text())):
            if isinstance(node, ast.ImportFrom):
                assert node.level <= 1 and (node.level == 0 or node.module in ("ruler", "workload")), (
                    name,
                    node.module,
                )
            if isinstance(node, ast.Import | ast.ImportFrom):
                assert "trio_engine" not in (getattr(node, "module", None) or "") and all(
                    "trio_engine" not in a.name for a in node.names
                )
    loaded = "print(*sorted(m for m in sys.modules if m.split('.')[0] in ('trio_engine', 'torch')))"
    fresh = subprocess.run(
        [sys.executable, "-c", f"import sys, trio_engine.bench.client; {loaded}"], capture_output=True, text=True
    )
    assert fresh.returncode == 0, fresh.stderr
    assert set(fresh.stdout.split()) == {
        "trio_engine",
        "trio_engine.bench",
        "trio_engine.bench.client",
        "trio_engine.bench.ruler",
        "trio_engine.bench.workload",
    }


def test_workloads_load_and_no_two_sessions_share_a_first_input():
    for path in sorted((BENCH / "workloads").glob("*.json")):
        w = Workload.load(path.stem)
        assert w.name == path.stem and w.clocks and w.hash == Workload.load(str(path)).hash
        a, b = w.sessions(16, "x"), w.sessions(16, "y")
        assert len({s.input.split()[0] for s in a + b}) == 32 or w.endpoint == "images"
        assert a == w.sessions(16, "x")


def test_search_doubles_then_bisects():
    from trio_engine.bench.local import search

    tried = []
    runs = search(lambda n: (tried.append(n), [min(n, 11)] * 3)[1], most=64)
    assert tried == [1, 2, 4, 8, 16, 12, 10, 11] and ruler.capacity(runs) == [11, 11, 11]
    assert ruler.capacity(search(lambda n: [n] * 3, most=5)) == [5, 5, 5]


@pytest.fixture(scope="module")
def benched(tmp_path_factory):
    pytest.importorskip("transformers")
    from support.llama import make
    from support.serving import make_tokenizer
    from trio_engine.bench.local import bench

    path = tmp_path_factory.mktemp("model")
    make("llama", path)
    make_tokenizer(path)
    w = path / "tiny.json"
    w.write_text(
        json.dumps(
            {
                "name": "tiny",
                "endpoint": "completions",
                "request": {"max_tokens": 6, "temperature": 0, "ignore_eos": True},
                "streams": {"text": {"start": 30.0, "rate": 1, "tolerance": [0, 1, 2]}},
                "audit": 0.0,
                "inputs": ["t5 t17 t42 t9", "t77 t3 t100"],
            }
        )
    )
    kept = {}
    result = bench(
        "llm",
        str(path),
        "cpu",
        str(w),
        most=3,
        out=str(path / "result.json"),
        port=a_port(),
        say=lambda _: None,
        memory=32 * MB,
        dtype=torch.float32,
        journal=kept,
    )
    return result, kept["journal"], path


def test_bench_writes_one_result(benched):
    result, _, path = benched
    assert result["capacity"] == {"tight": 3, "target": 3, "loose": 3}  # the clock is generous; `most` stops it
    assert [r["sessions"] for r in result["runs"]] == [1, 2, 3]
    assert result["readings"]["streams"]["text"]["positions"] == 3 * 6
    assert result["audit"]["same_output"] is True and result["workload"]["hash"]
    assert json.loads((path / "result.json").read_text())["records"] == result["records"]


def test_attribution_sums_to_the_whole(benched):
    """The pieces are the engine's time to the position, no more and no less; the client saw it later."""
    result, journal, _ = benched
    from trio_engine.bench.explain import attribute

    for session in sorted({a[0] for _, name, a, _ in journal.inputs if name == "open"}):
        for pos in (0, 5):
            a = attribute(journal, session, "lm.text", pos)
            assert sum(r["scheduling"] + r["computing"] for r in a["nodes"].values()) == pytest.approx(
                a["total"], abs=1e-9
            )
            assert a["nodes"]["lm"]["computing"] > 0
    first = result["attribution"]["lm.text"]
    assert 0 < first["total"] <= first["client"]


def test_a_run_is_kept_with_what_its_replay_gives(benched, tmp_path):
    """Kept, read back from its two files and replayed, a run gives what was written down beside it."""
    from trio_engine.bench.local import engine_clocks
    from trio_engine.bench.replay import held, keep
    from trio_engine.bench.workload import Workload

    _, journal, path = benched
    w = Workload.load(str(path / "tiny.json"))
    said = keep(journal, engine_clocks(journal, w), [1, 3], w.stagger, str(tmp_path / "run"), {"hardware": "a test"})
    now, then = held(str(tmp_path / "run"))
    assert now == then == said["on_time"] == {"1": [1, 1, 1], "3": [3, 3, 3]}


KEPT = sorted((Path(__file__).resolve().parents[2] / "bench" / "journals").glob("*.json"))


@pytest.mark.parametrize("run", KEPT, ids=lambda path: path.stem)
def test_a_run_kept_in_the_repository_is_no_later_than_it_was(run):
    """Every run of bench/journals, replayed through the scheduler as it is now: no session that was on time is
    late.  One that is on time and was not is good news, and is written down by keeping the run again."""
    from trio_engine.bench.replay import held

    now, then = held(str(run.with_suffix("")))
    later = {level: (then[level], now[level]) for level in then if any(n < t for n, t in zip(now[level], then[level]))}
    assert not later, f"{run.stem}: on time at each grade, as kept and now, by sessions: {later}"


def test_replay_is_the_run_again(benched):
    """Deterministic, and position for position what the engine made; more sessions and cheaper steps are other runs."""
    _, journal, _ = benched
    from trio_engine.bench.replay import replay

    again = replay(journal)
    assert again == replay(journal)
    made = sorted((s, st, p, n) for _, s, st, p, n in journal.outputs)
    opens = [a[0] for _, name, a, _ in journal.inputs if name == "open"]
    assert sorted((opens[r.session - 1], r.stream, r.pos, r.n) for r in again) == made
    many = replay(journal, sessions=16, pattern=1)
    assert len({r.session for r in many}) == 16 and len(many) == 16 * 6
    fast = replay(journal, sessions=16, pattern=1, cost={"lm": 0.5})
    assert max(r.t for r in fast) < max(r.t for r in many)
    greedy = replay(journal, sessions=16, pattern=1, policy={"release": "greedy"})
    assert greedy == replay(journal, sessions=16, pattern=1, policy={"release": "greedy"}) and len(greedy) == 16 * 6
    late = replay(journal, sessions=16, pattern=1, jitter=0.05, seed=1)
    assert late == replay(journal, sessions=16, pattern=1, jitter=0.05, seed=1) and len(late) == 16 * 6


def test_what_a_session_samples_does_not_depend_on_its_batch(tmp_path):
    """Sampling at temperature 1, alone and then among others at a different batch size: the same tokens.  A draw
    is named by its session and position (trio_engine.batch.uniform), not taken from a state the batch shares."""
    pytest.importorskip("transformers")
    from support.llama import make
    from trio_engine import pipeline
    from trio_engine.engine import Engine, chunk_for
    from trio_engine.models import decoder

    make("llama", tmp_path)

    def run(prompts: dict[int, list[int]], batch: int) -> dict[int, list[int]]:
        lm = decoder(str(tmp_path), dtype=torch.float32, max_num_batched_tokens=batch)
        engine = Engine(START, "cpu", 32 * MB, chunk_for([lm]))
        engine.add(lm)
        said = {s: [] for s in prompts}
        for s, p in sorted(prompts.items()):
            engine.next_id = s
            engine.open(
                pipeline.llm("lm"),
                {"lm": ("tokens", p)},
                {"lm": {"max_new": 12, "eos": [], "temperature": 1.0, "top_k": 20}},
                on_event=lambda e: e[0] == "output" and said[e[1]].extend(e[5][1]),
            )
        while engine.step():
            pass
        return said

    prompts = {s: [3 + s, 17, 42, 9 * s % 100] for s in range(1, 6)}
    together = run(prompts, 64)
    assert len({tuple(t) for t in together.values()}) > 1  # it does sample
    assert run(prompts, 5) == together  # other batches, the same answers
    assert run({3: prompts[3]}, 64)[3] == together[3]  # alone, the same answer


def test_a_node_waits_for_input_as_long_as_those_upstream_took():
    """Two nodes on a journal written by hand: the codec's input is the lm's scheduling and computing."""
    from trio_engine.bench.explain import attribute
    from trio_engine.journal import Journal

    j = Journal(None)
    j.setup = [("register", ("lm",), {}), ("register", ("codec",), {})]
    pipeline = {
        "nodes": [
            {"name": "lm", "stepper": "lm", "outputs": ["lm.text"]},
            {"name": "codec", "stepper": "codec", "inputs": ["lm.text"], "outputs": ["codec.audio"]},
        ]
    }
    ms = 1_000_000
    j.inputs = [(0, "open", (7, pipeline), {})]
    j.steps = [(0, [7], 4, 2 * ms, 5 * ms, [1]), (0, [7], 1, 5 * ms, 7 * ms, [2]), (1, [7], 2, 10 * ms, 14 * ms, [b""])]
    j.outputs = [(15 * ms, 7, "codec.audio", 0, 2)]
    a = attribute(j, 7, "codec.audio")
    assert a["total"] == pytest.approx(0.015)
    assert a["nodes"]["lm"] == pytest.approx({"input": 0.0, "scheduling": 0.002, "computing": 0.005})
    assert a["nodes"]["codec"] == pytest.approx({"input": 0.007, "scheduling": 0.004, "computing": 0.004})


def test_bench_on_a_pipeline_of_several_nodes(tmp_path):
    """qwen-omni, tiny and random: text and audio each on its clock, the audio's time attributed through the
    talker to the thinker, and the replay (pages between nodes and all) making what the engine made."""
    pytest.importorskip("transformers")
    from support.qwen_omni import make, make_tokenizer
    from trio_engine.bench.explain import attribute
    from trio_engine.bench.local import bench
    from trio_engine.bench.replay import replay
    from trio_engine.server import Server

    make(tmp_path)
    make_tokenizer(tmp_path, 255)
    w = tmp_path / "spoken.json"
    w.write_text(
        json.dumps(
            {
                "name": "spoken",
                "endpoint": "chat",
                "audit": 0.0,
                "inputs": ["t5 t17 t42"],
                "request": {
                    "max_tokens": 5,
                    "temperature": 0,
                    "modalities": ["text", "audio"],
                    "audio": {"format": "pcm16"},
                },
                "streams": {
                    "text": {"start": 60.0, "rate": 1, "tolerance": [0, 1, 2]},
                    "audio": {"start": 60.0, "rate": 24000, "tolerance": [0, 1, 2]},
                },
            }
        )
    )
    server = Server(str(tmp_path), device="cpu", memory=64 * MB, dtype=torch.float32, pipeline="qwen-omni")
    server.served.talker.sampling.update(temperature=0.0, max_new=6)
    kept = {}
    result = bench(
        "qwen-omni",
        str(tmp_path),
        "cpu",
        str(w),
        most=2,
        port=a_port(),
        say=lambda _: None,
        journal=kept,
        server=server,
    )
    journal = kept["journal"]
    assert result["capacity"]["target"] == 2 and set(result["readings"]["streams"]) == {"text", "audio"}
    audio = next(s for s in result["attribution"] if s.endswith(".audio"))
    first = next(a[0] for _, name, a, _ in journal.inputs if name == "open")
    a = attribute(journal, first, audio)
    assert sum(r["scheduling"] + r["computing"] for r in a["nodes"].values()) == pytest.approx(a["total"], abs=1e-9)
    assert sum(r["computing"] > 0 for r in a["nodes"].values()) >= 3  # thinker, talker, vocoder
    writer = next(n for n, r in a["nodes"].items() if audio.startswith(n))
    assert a["nodes"][writer]["input"] > 0
    opens = [a[0] for _, name, a, _ in journal.inputs if name == "open"]
    again = replay(journal)
    assert sorted((opens[r.session - 1], r.stream, r.pos, r.n) for r in again) == sorted(
        (s, st, p, n) for _, s, st, p, n in journal.outputs
    )


def test_a_session_cut_off_stops(tmp_path):
    """barge-in on the tiny model: the client hangs up at the first word of an answer that would be long, nothing
    of the answer is in its records, and the journal says how long the engine ran on."""
    pytest.importorskip("transformers")
    from support.llama import make
    from support.serving import make_tokenizer
    from trio_engine.bench.local import bench

    make("llama", tmp_path)
    make_tokenizer(tmp_path)
    w = tmp_path / "cut.json"
    w.write_text(
        json.dumps(
            {
                "name": "cut",
                "endpoint": "completions",
                "truncate": 0.0,
                "inputs": ["t5 t17 t42 t9"],
                "request": {"max_tokens": 200, "temperature": 0, "ignore_eos": True},
                "streams": {"text": {"start": 30.0, "rate": 1, "tolerance": [0, 1, 2]}},
            }
        )
    )
    kept = {}
    result = bench(
        "llm",
        str(tmp_path),
        "cpu",
        str(w),
        most=2,
        port=a_port(),
        say=lambda _: None,
        memory=32 * MB,
        dtype=torch.float32,
        journal=kept,
    )
    # The cut is at the first piece that arrives, whenever that is: it is not a position, and none follows.
    assert result["readings"]["streams"] == {}
    assert result["readings"]["stop_delay"]["max"] == 0.0  # hung up: nothing more can arrive
    assert any(name == "abort" for _, name, _, _ in kept["journal"].inputs)
    # How long after is the machine's to say.
    assert result["attribution"]["stopping"]["max"] >= 0.0


def test_a_call_is_read_frame_by_frame(tmp_path):
    """The realtime client against a server that answers every frame of microphone with one of its own, 30 ms
    later: frames are read against the clock, none sooner than 30 ms after the microphone gave its own, and going
    quiet is a truncate.
    The microphone goes up a message at a time, whole frames or less; and a server that cut its frames to its
    own beat says how far before the call's they begin, which the ruler holds it to."""
    import asyncio
    import base64
    import threading
    import time

    import uvicorn
    from starlette.applications import Starlette
    from starlette.routing import WebSocketRoute

    pytest.importorskip("websockets")
    from trio_engine.bench.client import drive

    before = [0.0]  # the silence this server says it put before a call's audio, seconds

    async def realtime(ws):
        await ws.accept()
        got = sent = 0
        while True:
            msg = json.loads(await ws.receive_text())
            if msg["type"] == "session.update":
                await ws.send_text(json.dumps({"type": "session.updated", "session": {}}))
            elif msg["type"] == "input_audio_buffer.append":
                if not got and before[0]:
                    await ws.send_text(
                        json.dumps({"type": "session.updated", "session": {"audio_start_ms": -1e3 * before[0]}})
                    )
                got += len(base64.b64decode(msg["audio"])) // 2
                while got >= 1920 * (sent + 1):  # a frame of microphone is whole
                    sent += 1
                    await asyncio.sleep(0.03)
                    await ws.send_text(json.dumps({"type": "response.output_audio.delta", "delta": ""}))
            else:  # the caller went quiet: after two frames of silence, the answer
                loud = base64.b64encode((4000).to_bytes(2, "little") * 1920).decode()
                for delta in ("", "", loud, loud):
                    await asyncio.sleep(0.08)
                    await ws.send_text(json.dumps({"type": "response.output_audio.delta", "delta": delta}))
                await ws.send_text(json.dumps({"type": "response.done"}))
                return

    # The server listens where the machine gave it a port, and the test goes on when it does.
    listening = socket.socket()
    listening.bind(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{listening.getsockname()[1]}"
    http = uvicorn.Server(
        uvicorn.Config(Starlette(routes=[WebSocketRoute("/v1/realtime", realtime)]), log_level="warning")
    )
    serving = threading.Thread(target=http.run, kwargs={"sockets": [listening]}, daemon=True)
    serving.start()
    up = time.monotonic() + 60
    while not http.started:
        assert serving.is_alive() and time.monotonic() < up, "the server did not come up"
        time.sleep(0.01)
    spec = {
        "name": "call",
        "endpoint": "realtime",
        "inputs": ["be brief"],
        "request": {"seconds": 0.8, "frame": 1920, "rate": 24000},
        "streams": {"audio": {"start": 0.08, "rate": 12.5, "tolerance": [0.01, 0.08, 0.16], "engine": "mimi_dec.pcm"}},
    }

    def load(name: str, **more) -> Workload:
        d = (
            spec
            | {k: v for k, v in more.items() if k != "request"}
            | {"request": spec["request"] | more.get("request", {})}
        )
        (tmp_path / f"{name}.json").write_text(json.dumps(d))
        return Workload.load(str(tmp_path / f"{name}.json"))

    def lateness(run, w) -> list[float]:
        return ruler.lateness([r for r in run.records if r.stream == "audio" and r.pos < 10], w.clocks)

    try:
        w = load("call")
        # No frame is read sooner than the server made it, whatever the machine: how much later is the machine's
        # to say, and a test on a busy one is not where that is measured.
        run = asyncio.run(drive(url, "", w, w.sessions(3, "x")))
        audio = [r for r in run.records if r.stream == "audio"]
        assert not run.failed and len(audio) == 3 * (10 + 4) and w.engine == (("mimi_dec.pcm", "audio"),)
        assert 0.02 < min(lateness(run, w))  # the server's 30 ms, and the wire
        w = load("cut", truncate=0.4)
        run = asyncio.run(drive(url, "", w, w.sessions(1, "x")))
        reading = ruler.read(run.records, w.clocks, 1, run.truncated)
        assert 0.2 < reading["response_delay"]["p50"]  # two silent frames, then the voice: 240 ms at the least
        assert reading["stop_delay"]["max"] > reading["response_delay"]["p50"]
        # 20 ms at a time: four messages a frame, the same frames, read against the same clock.
        w = load("chunks", request={"chunk": 480})
        run = asyncio.run(drive(url, "", w, w.sessions(2, "x")))
        assert not run.failed and len([r for r in run.records if r.pos < 10]) == 2 * 10 and len(run.lag) == 2 * 40
        assert 0.02 < min(lateness(run, w))
        # A server whose frames begin 50 ms before the call's: its frame is due when the call had sent that far,
        # which a message at a time is 40 ms sooner, and the same arrivals read 40 ms later.
        before[0] = 0.05
        run = asyncio.run(drive(url, "", w, w.sessions(2, "x")))
        assert 0.06 < min(lateness(run, w))
    finally:
        http.should_exit = True
        serving.join(10)  # gone before the test is: a loop left running is still running when the interpreter goes


def test_late_counts_arrivals_and_says_where_the_last_one_was():
    clocks = {"audio": Clock(start=0.0, rate=10, tolerance=(0.0, 0.05, 0.2))}
    rs = stream(0, [0.3, 0.16, 0.2, 0.3], "audio") + stream(1, [0.0, 0.1, 0.2, 0.3], "audio")
    tight, target, loose = ruler.late(rs, clocks)
    assert (tight["arrivals"], tight["late"], tight["last"]) == (8, 2, 1)  # session 0, late at positions 0 and 1
    assert tight["where"] == {0: 1, 1: 1}
    assert (target["late"], target["last"]) == (2, 1) and (loose["late"], loose["last"]) == (1, 0)
    assert ruler.late(stream(0, [0.0], "audio"), clocks)[0] == {"arrivals": 1, "late": 0, "last": None, "where": {}}
