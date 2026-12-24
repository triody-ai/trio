"""Good calls (plan/GOODCALL.md): the load, the caller against a server of known latency, and the readings."""

import json
import math
import random
import socket
import subprocess
import sys
import time
import types
import wave
from pathlib import Path

import numpy as np
import pytest

from trio_engine.bench import arrivals, goodcall

ROOT = Path(__file__).resolve().parents[2]


def test_microphones_follow_global_call_indices_across_workers(tmp_path):
    from trio_engine.bench.caller import WIRES, prepare_packets

    wire = WIRES["trio-amphionlive"]
    calls = [(i, arrivals.Call(0.0, seconds, True)) for i, seconds in [(1, 0.16), (3, 0.24)]]
    for i, _ in calls:
        with wave.open(str(tmp_path / f"{i}.wav"), "wb") as wav:
            wav.setparams((1, 2, wire.rate, 0, "NONE", ""))
            wav.writeframes(np.full(wire.packet, i, dtype="<i2").tobytes())
    packets = prepare_packets(wire, str(tmp_path), calls)
    assert [len(packets[i]) for i, _ in calls] == [2, 3]
    assert packets[1][0] != packets[3][0]
    shared = prepare_packets(wire, str(tmp_path / "3.wav"), calls)
    assert shared[1] is shared[3]
    assert shared[1] == packets[3]


def test_a_calls_mean_length_is_exact():
    d = arrivals.Durations()
    rng = random.Random(7)
    drawn = sum(d.draw(rng) for _ in range(200_000)) / 200_000
    assert d.mean() == pytest.approx(drawn, rel=0.005)


def test_poisson_keeps_its_load_open_through_the_window():
    calls = arrivals.poisson(64, arrivals.Durations(), warm=120, window=300, seed=3)
    measured = [c for c in calls if c.measured]
    assert all(120 <= c.at < 420 for c in measured) and len(measured) > 300
    assert max(c.at for c in calls) > 420 + 150  # calls keep coming while the measured ones talk
    open_ = [sum(c.at <= t < c.at + c.seconds for c in calls) for t in np.arange(120, 600, 1.0)]
    assert np.mean(open_) == pytest.approx(64, rel=0.12)
    assert all(c.seconds <= 200 for c in calls)


def test_capacity_reads_between_the_loads_that_bracket_the_target():
    assert goodcall.capacity([(32, 1.0), (64, 0.995), (96, 0.95)], 0.99) == pytest.approx(
        (64 + 32 * 0.005 / 0.045, "64..96")
    )
    assert goodcall.capacity([(32, 0.9)], 0.99) == (0.0, "below 32")
    assert goodcall.capacity([(32, 1.0), (64, 1.0)], 0.99) == (64, "at least 64")


def test_a_unit_is_timed_from_its_last_sample_in_the_calls_own_audio():
    """Units of a second at 16 kHz, packets of 1600: unit 0's last sample is in packet 9.  With 100 ms of the
    server's silence first, unit 0 ends 100 ms sooner in the call's audio: packet 8."""
    sends = [[0.1 * (k + 1), 0.1 * (k + 1), 0.1 * (k + 1) + 0.001] for k in range(30)]
    rec = {"sends": sends, "units": [[0, 1.2], [1, 2.2]], "shifts": []}
    r = goodcall.united(rec, 1.0, 16_000, 1600)
    assert r["units"] == 3 and r["answered"] == 2 and not r["whole"]
    assert r["lat"] == pytest.approx([1.2 - 1.001, 2.2 - 2.001])
    rec["shifts"] = [[0.5, -100]]
    r = goodcall.united(rec, 1.0, 16_000, 1600)
    assert r["lat"][0] == pytest.approx(1.2 - 0.901)
    assert r["units"] == 3  # the silence moves every unit sooner in the call: the third still ends inside it


def test_the_caller_waits_for_the_units_the_reader_will_ask_for():
    """trio put 100 ms of silence first: its units end 100 ms sooner in the call's audio, and a call of
    43.92 s is owed 44 of them, not 43.  A caller that hung up at 43 cut the last one off."""
    from trio_engine.bench.caller import units_owed

    sends = [[0.02 * (k + 1)] * 3 for k in range(2196)]
    for ms in (0.0, -100.0, -40.0, 80.0):
        rec = {"sends": sends, "units": [], "shifts": [[0.0, ms]] if ms else []}
        assert units_owed(2196, 320, 16_000, ms, 16_000) == goodcall.united(rec, 1.0, 16_000, 320)["units"]
    assert units_owed(2196, 320, 16_000, -100.0, 16_000) == 44


def test_a_paced_call_is_real_time_only_when_every_frame_comes_on_its_clock():
    frame, rate = 1920, 24_000
    sends = [[0.08 * (k + 1)] * 3 for k in range(100)]
    on_time = [[s[2] + 0.03, frame] for s in sends]
    r = goodcall.paced({"sends": sends, "audio": on_time}, frame, rate, frame)
    assert r["whole"] and max(r["lat"]) == pytest.approx(0.03)
    stalled = [[t + (0.3 if k == 50 else 0.0), n] for k, (t, n) in enumerate(on_time)]
    assert not goodcall.paced({"sends": sends, "audio": stalled}, frame, rate, frame)["whole"]
    short = on_time[:-5]  # five frames owed at hang-up: too many for a server of one-frame packets...
    assert not goodcall.paced({"sends": sends, "audio": short}, frame, rate, frame)["whole"]
    packed = [[on_time[k + 4][0], 5 * frame] for k in range(0, 95, 5)]  # ...not for one of five-frame packets
    assert goodcall.paced({"sends": sends, "audio": packed}, frame, rate, frame)["whole"]


def test_a_paced_call_of_small_packets_is_timed_from_the_packet_that_completes_each_frame():
    """Packets of 20 ms, frames of 80: frame k's last sample is in packet 4k + 3, and a frame owed is a frame,
    not a packet."""
    frame, packet, rate = 1920, 480, 24_000
    sends = [[0.02 * (k + 1)] * 3 for k in range(400)]
    audio = [[sends[4 * k + 3][2] + 0.03, frame] for k in range(100)]
    r = goodcall.paced({"sends": sends, "audio": audio}, frame, rate, packet)
    assert r["whole"] and r["owed"] == 0 and max(r["lat"]) == pytest.approx(0.03) and len(r["lat"]) == 100
    r = goodcall.paced({"sends": sends, "audio": audio[:-4]}, frame, rate, packet)
    assert r["whole"] and r["owed"] == 4  # the bar, in frames
    assert not goodcall.paced({"sends": sends, "audio": audio[:-5]}, frame, rate, packet)["whole"]


def test_a_paced_call_is_timed_against_the_packet_the_server_says_it_answered():
    """A server that let a frame of the call's audio go (`audio_start_ms` +80) answers packet k + 1 with frame k
    from then on; one that put a frame of silence in (-80), packet k - 1.  Read against packet k, the first looks
    a frame slower than it is and the second a frame faster.  The frame the shift falls on is its own matter."""
    frame, rate = 1920, 24_000
    sends = [[0.08 * (k + 1)] * 3 for k in range(100)]
    for ms, j in ((80, 1), (-80, -1)):
        audio = [[sends[k if k < 10 else k + j][2] + 0.05, frame] for k in range(98)]
        shift = [[sends[9][2] + 0.051, ms]]  # said just after frame 9 came
        lat = goodcall.paced({"sends": sends, "audio": audio, "shifts": shift}, frame, rate, frame)["lat"]
        off = [x for x in lat if abs(x - 0.05) > 1e-6]
        assert len(off) <= 1, (ms, off)
        lat = goodcall.paced({"sends": sends, "audio": audio}, frame, rate, frame)["lat"]  # the shift not heard
        assert sum(abs(x - 0.05 - 0.08 * j) < 1e-6 for x in lat) >= 85


def test_minicpm_o_says_a_unit_is_answered_when_it_listened_or_when_its_sound_is_out():
    from trio_engine.models.minicpm_o.call import Duplex
    from trio_engine.models.minicpm_o.layout import Tokens

    t = Tokens(unit=1, unit_end=2, image=3, image_end=4, listen=5, speak=6, tts_bos=7, chunk_eos=8,
               chunk_tts_eos=9, turn_eos=10)  # fmt: skip
    duplex = object.__new__(Duplex)
    duplex.omni = types.SimpleNamespace(tokens=t)
    read = duplex.units()
    assert read.text([5, 1]) == [0]  # listened: answered with its `<unit>`
    assert read.text([6, 42, 43, 8, 1, 5, 1]) == [2]  # unit 1 spoken, waits for its sound; unit 2 listened
    assert read.audio() == [1]
    assert read.audio() == []


def test_a_unit_cut_short_is_answered_where_the_backbone_heard_the_cut():
    """The caller wants no more of what the model is saying.  Unit 1 was given the speech decoder by a step
    that was out when the cut came, and its sound is dropped with the turn: it is answered where the backbone
    heard the cut.  The next unit is the one the backbone stops with, and gives the decoder nothing.  Cut in the
    middle of a unit, the backbone says the rest of it to no one: answered with its `<unit>`."""
    from trio_engine.models.minicpm_o.call import Duplex
    from trio_engine.models.minicpm_o.layout import Tokens

    t = Tokens(unit=1, unit_end=2, image=3, image_end=4, listen=5, speak=6, tts_bos=7, chunk_eos=8,
               chunk_tts_eos=9, turn_eos=10)  # fmt: skip
    duplex = object.__new__(Duplex)
    duplex.omni = types.SimpleNamespace(tokens=t)
    read = duplex.units()
    assert read.text([6, 42, 8, 2, 1], 0) == []  # unit 0 spoken
    assert read.audio() == [0]
    assert read.text([6, 44, 8], 5) == []  # unit 1 spoken, by the step that was out
    read.cut(8)
    assert read.text([2, 1], 8) == [1]  # its sound is not coming
    assert read.text([10, 5, 2, 1], 10) == [2]  # the unit it stops with: `<|turn_eos|>`, and it listens
    assert read.audio() == []

    read = duplex.units()
    assert read.text([6, 42, 43], 0) == []
    read.cut(3)
    assert read.text([44, 8, 2, 1], 3) == [0]  # what was left of unit 0 was said to no one
    assert read.text([10, 5, 2, 1], 7) == [1]
    assert read.audio() == []


def a_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize(
    "wire", ["trio", "vllm-omni", "trio-minicpm-o", "sglang-omni", "trio-amphionlive", "sglang-amphionlive"]
)
def test_the_caller_reads_the_servers_latency_and_nothing_of_its_own(wire, tmp_path):
    pytest.importorskip("websockets")
    pytest.importorskip("uvloop")
    from trio_engine.bench.caller import WIRES

    w = WIRES[wire]
    clip = tmp_path / "mic.wav"
    with wave.open(str(clip), "wb") as f:
        f.setparams((1, 2, w.rate, 0, "NONE", "NONE"))
        f.writeframes(np.random.default_rng(0).normal(0, 800, 4 * w.rate).astype("<i2").tobytes())
    table = tmp_path / "t.json"
    calls = arrivals.poisson(6, arrivals.Durations(4, 0.3, 3, 6), warm=2, window=6, seed=1)
    table.write_text(json.dumps(arrivals.table(calls, kind="poisson", load=6)))
    env = {"PYTHONPATH": str(ROOT / "python")}
    port = a_port()
    server = subprocess.Popen([sys.executable, "-m", "trio_engine.bench.fake", "--wire", wire, "--port", str(port),
                               "--delay-ms", "30", "--most", "5"], env=env)  # fmt: skip
    try:
        time.sleep(1.0)
        out = tmp_path / "run"
        subprocess.run([sys.executable, "-m", "trio_engine.bench.caller", "--wire", wire, "--table", str(table),
                        "--url", f"ws://127.0.0.1:{port}/v1/realtime", "--clip", str(clip), "--out", str(out),
                        "--drain", "1", "--lead", "1"], env=env, check=True, timeout=120)  # fmt: skip
    finally:
        server.kill()
    run = goodcall.read_run(out)
    assert run["missing"] == 0 and run["caller"]["ok"]
    inn = [c for c in run["calls"] if c["in"]]
    refused = [c for c in run["calls"] if c["refused"]]
    assert len(inn) + len(refused) == len(calls) and inn
    assert all(c["whole"] for c in inn)
    for c in inn:  # the server's 30 ms and a few of the loopback's; a shared login node's tail is tens of ms
        assert 0.029 <= c["p50"] <= 0.034 and c["p99"] <= 0.060
    assert goodcall.attainment(run, 0.040) == pytest.approx(
        sum(c["measured"] for c in inn) / run["meta"]["table"]["measured"]
    )
    assert math.isclose(goodcall.attainment(run, 0.020), 0.0)


def test_a_result_given_back_is_timed_from_going_in_to_the_first_sound_of_its_answer(tmp_path):
    pytest.importorskip("websockets")
    pytest.importorskip("uvloop")
    from trio_engine.bench.caller import WIRES

    w = WIRES["trio-minicpm-o"]
    clip = tmp_path / "mic.wav"
    with wave.open(str(clip), "wb") as f:
        f.setparams((1, 2, w.rate, 0, "NONE", "NONE"))
        f.writeframes(np.random.default_rng(0).normal(0, 800, 4 * w.rate).astype("<i2").tobytes())
    table = tmp_path / "t.json"
    calls = arrivals.poisson(3, arrivals.Durations(4, 0.3, 3, 6), warm=1, window=4, seed=1)
    table.write_text(json.dumps(arrivals.table(calls, kind="poisson", load=3)))
    env = {"PYTHONPATH": str(ROOT / "python")}
    port = a_port()
    server = subprocess.Popen([sys.executable, "-m", "trio_engine.bench.fake", "--wire", "trio-minicpm-o", "--port",
                               str(port), "--delay-ms", "30", "--asks"], env=env)  # fmt: skip
    try:
        time.sleep(1.0)
        out = tmp_path / "run"
        subprocess.run([sys.executable, "-m", "trio_engine.bench.caller", "--wire", "trio-minicpm-o", "--table",
                        str(table), "--url", f"ws://127.0.0.1:{port}/v1/realtime", "--clip", str(clip), "--out",
                        str(out), "--drain", "1", "--lead", "1", "--task", "0.5"], env=env, check=True, timeout=120)  # fmt: skip
    finally:
        server.kill()
    run = goodcall.read_run(out)
    inn = [c for c in run["calls"] if c["in"]]
    assert inn and all(c["told"]["tasks"] == c["told"]["given"] == len(c["told"]["reply"]) == 1 for c in inn)
    # The server lets the result in 30 ms after it was given, and answers 30 ms later: the client may hear the two
    # nearly at once on a loaded machine, but never the answer sooner than 60 ms after it gave the result, nor
    # either timed from the task's asking (0.5 s before).
    for c in inn:
        wait, reply = c["told"]["wait"][0], c["told"]["reply"][0]
        assert 0.029 <= wait <= 0.25 and 0 <= reply and 0.059 <= wait + reply <= 0.3


def test_the_floor_is_the_fastest_systems_serial_calls_and_no_curve_reads_them():
    def run(system, kind, p99s, load=None):
        calls = [{"measured": True, "in": True, "whole": True, "error": None, "rang": 0.1, "p99": p} for p in p99s]
        table = {"kind": kind, "measured": len(calls), **({"load": load} if load is not None else {})}
        return {"calls": calls, "caller": {"ok": True}, "meta": {"note": {"system": system}, "table": table}}

    runs = [run("a", "serial", [0.30, 0.20, 0.25]), run("b", "serial", [0.40, 0.41, 0.39]),
            run("a", "poisson", [0.3] * 10, load=32)]  # fmt: skip
    assert goodcall.floor(runs) == pytest.approx(0.25)
    assert set(goodcall.curves(runs, 0.25, 0.99)) == {"a"}


def test_latency_takes_the_best_configuration_that_held_and_rules_off_where_the_next_run_failed():
    def run(config, load, p99s, whole=None):
        whole = len(p99s) if whole is None else whole
        calls = [{"measured": True, "in": True, "whole": i < whole, "error": None, "rang": 0.1, "p99": p}
                 for i, p in enumerate(p99s)]  # fmt: skip
        table = {"kind": "poisson", "load": load, "measured": len(calls)}
        note = {"system": "vllm-omni", "config": config}
        return {"calls": calls, "caller": {"ok": True}, "meta": {"wire": "vllm-omni", "note": note, "table": table}}

    runs = [run("small", 8, [0.1] * 10), run("big", 8, [0.3] * 10), run("mid", 8, [0.2] * 10),
            run("small", 16, [0.2] * 10, whole=5), run("big", 16, [0.4] * 9 + [0.6]),
            run("big", 24, [0.5] * 10, whole=8)]  # fmt: skip
    row = goodcall.latency(runs, "p99")["PersonaPlex-7B"]["vllm-omni"]
    assert [(x, cfg) for x, _, _, cfg in row["points"]] == [(8, "small"), (16, "big")]
    assert row["points"][1][1:3] == pytest.approx((0.42, 0.6))
    # "mid" was run at 8 alone and is not taken to fail anywhere past it; "big" was run at 24, and failed.
    assert row["ceiling"] == 24
