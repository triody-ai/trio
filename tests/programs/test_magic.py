"""cesium-magic's kernel (magic/kernel), a program of its own, against a server as `cesium serve` makes one for
calls: its provider finds what the server serves, its feature opens a call on a key, what a shell would give
goes up and what the model says comes down.  The shell (the Mac's own microphone, speaker and island) is not
here: `swift test` and `cesium-magic --selftest` are its."""

import json
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest
import uvicorn

pytest.importorskip("moshi")
from cesium.api import create_app

KERNEL = Path(__file__).resolve().parents[2] / "magic" / "kernel"


def node() -> str:
    """A Node that runs TypeScript as it is, with the kernel's packages beside it, or the test is skipped."""
    found = shutil.which("node")
    if found is None or not (KERNEL / "node_modules" / "cordis").exists():
        pytest.skip("the kernel wants Node and its packages: cd magic/kernel && npm ci")
    major, minor = (int(n) for n in subprocess.check_output([found, "--version"], text=True)[1:].split(".")[:2])
    if (major, minor) < (22, 18):
        pytest.skip("the kernel wants Node 22.18 or later")
    return found


@pytest.fixture
def line(calls):
    """The server on a port of its own: (its address, the server)."""
    _, server = calls
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    http = uvicorn.Server(uvicorn.Config(create_app(server), host="127.0.0.1", port=port, log_level="warning"))
    serving = threading.Thread(target=http.run, daemon=True)
    serving.start()
    by = time.monotonic() + 60
    while not http.started:
        assert serving.is_alive() and time.monotonic() < by, "the server did not come up"
        time.sleep(0.01)
    yield f"http://127.0.0.1:{port}", server
    http.should_exit = True
    serving.join(10)


def test_a_key_opens_a_call_and_the_model_answers(line):
    url, server = line
    # Nothing is selected: what is selected is said in the call's instructions, and a tiny checkpoint has no
    # tokenizer to read them with.
    ran = subprocess.run([node(), "test/call.ts", url, "1"], cwd=KERNEL, capture_output=True, text=True, timeout=120)
    assert ran.returncode == 0, ran.stderr
    call = json.loads(ran.stdout.strip().splitlines()[-1])
    # Rung, picked up, hung up by the second tap: nothing ended it but that.
    assert call["states"] == ["connecting", "live", "ended"] and "reason" not in call
    # The provider read the server as it says itself: what it serves, and who is on the line.
    assert call["status"]["state"] == "ready" and "realtime" in call["status"]["serves"]
    assert call["label"] == f"{Path(server.model).name} · {url.removeprefix('http://')}"
    # A second of microphone went up 20 ms at a time; the model answers a frame of 80 ms for a frame.
    assert call["heard_ms"] >= 480 and call["heard_ms"] % 80 == 0 and call["in_order"]
    # Talking is talking: the screen is not opened for it.
    assert not call["screen_opened"]
    by = time.monotonic() + 10
    while len(server.engine) and time.monotonic() < by:  # the server lets go of the call when it is hung up
        time.sleep(0.01)
    assert len(server.engine) == 0


def test_a_call_over_webrtc_is_the_same_call(line):
    """The server's other wire, the one for a caller across the internet: the offer answered, the events on a data
    channel, the sound as Opus over UDP each way."""
    pytest.importorskip("aiortc")
    url, server = line
    ran = subprocess.run(
        [node(), "test/call.ts", url, "1", "", "webrtc"], cwd=KERNEL, capture_output=True, text=True, timeout=120
    )
    assert ran.returncode == 0, ran.stderr
    call = json.loads(ran.stdout.strip().splitlines()[-1])
    assert call["states"] == ["connecting", "live", "ended"] and "reason" not in call
    assert call["label"].endswith(" · WebRTC")  # and not the WebSocket it would fall back to
    # The server speaks a packet of 20 ms at a time at its own pace, silence when the model says nothing: what a
    # second of call hears is about a second, whatever the model made of it.
    assert call["heard_ms"] >= 480 and call["heard_ms"] % 20 == 0 and call["in_order"]
    by = time.monotonic() + 10
    while len(server.engine) and time.monotonic() < by:  # hanging up closes the channel, and the server lets go
        time.sleep(0.01)
    assert len(server.engine) == 0
