"""A healthy HTTP loop alone cannot admit calls after CUDA worker failure."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from trio_engine.amphionlive import WorkerHealth, configure_talker


@pytest.mark.parametrize(
    ("mode", "warmup", "argv", "expected"),
    [
        ("thread", 499, [], "process"),
        ("thread", 16, ["--talker-mode", "thread"], "process"),
        ("thread", 499, ["--talker-mode=thread"], "thread"),
        ("process", 16, ["--talker-mode", "process"], "process"),
    ],
)
def test_compiler_isolation(mode, warmup, argv, expected):
    args = SimpleNamespace(talker_mode=mode, talker_procs=1, dots_optimize=True, warmup_patches=warmup)
    configure_talker(args, argv)
    assert args.talker_mode == expected


def test_short_warmup_warns_even_with_isolated_workers(capsys):
    args = SimpleNamespace(talker_mode="process", talker_procs=1, dots_optimize=True, warmup_patches=16)
    configure_talker(args, [])
    assert "--warmup-patches 499" in capsys.readouterr().out
    assert args.warmup_patches == 16


def server():
    s = WorkerHealth()
    s.engine = SimpleNamespace(thread=Mock())
    s.talker = SimpleNamespace(processes=[Mock(), Mock()])
    return s


@pytest.mark.parametrize("failed", ["engine", "talker"])
def test_dead_workers_refuse_http_and_websocket_admission(failed):
    s = server()
    worker = s.engine.thread if failed == "engine" else s.talker.processes[-1]
    worker.is_alive.return_value = False
    connection = SimpleNamespace(respond=lambda code, body: (code, json.loads(body)))
    for path in ("/healthz", "/status", "/", "/v1/realtime"):
        code, body = asyncio.run(s.process_request(connection, SimpleNamespace(path=path)))
        assert code == 503
        assert body["ready"] is False and body["capacity"] == 0 and failed in body["error"]


def test_pending_admission_ends_when_worker_exits():
    async def run():
        s = server()
        stopped = asyncio.Event()

        async def pending(ws):
            s.engine.thread.is_alive.return_value = False
            try:
                await asyncio.Future()
            finally:
                stopped.set()

        s.serve_call = pending
        ws = SimpleNamespace(close=AsyncMock())
        await asyncio.wait_for(s.handle(ws), 3)
        ws.close.assert_awaited_once_with(code=1011, reason="engine worker stopped")
        assert stopped.is_set()

    asyncio.run(run())


def test_normal_call_returns_without_waiting_for_health_poll():
    s = server()
    s.talker = None
    s.serve_call = AsyncMock()
    ws = SimpleNamespace(close=AsyncMock())
    asyncio.run(asyncio.wait_for(s.handle(ws), 0.5))
    s.serve_call.assert_awaited_once_with(ws)
    ws.close.assert_not_called()


@pytest.mark.parametrize("path", ["/", "/v1/realtime?model=9b"])
def test_healthy_workers_preserve_native_and_realtime_handshakes(path):
    class Upstream:
        async def handle(self, wire):
            self.wire = wire

    class Live(WorkerHealth, Upstream):
        pass

    s = Live()
    s.engine = SimpleNamespace(thread=Mock())
    s.talker = None
    ws = SimpleNamespace(request=SimpleNamespace(path=path), send=AsyncMock())
    asyncio.run(s.handle(ws))
    if path == "/":
        assert s.wire is ws
        ws.send.assert_not_awaited()
    else:
        assert s.wire.socket is ws
        assert json.loads(ws.send.await_args.args[0])["type"] == "session.created"


@pytest.mark.parametrize("thread", [False, True])
def test_batched_talker_groups_frames_in_both_worker_modes(thread):
    from trio_engine.amphion_batch import TalkerRounds, round_worker

    def inspect(*args):
        return args[6], args[-1]

    inbox = object()
    worker = round_worker(inspect)
    options = {"thread": thread, "batched_dots": True}
    messages, settings = worker(None, "", "", 0.8, True, 16, inbox, None, 1, "cuda", options)
    assert isinstance(messages, TalkerRounds) and messages.inbox is inbox
    assert settings["max_pause"] == 0 and "max_pause" not in options
    plain, _ = worker(None, "", "", 0.8, True, 16, inbox, None, 1, "cuda", {})
    assert plain is inbox


def test_capabilities_are_available_before_opening_a_session():
    s = server()
    conn = SimpleNamespace(
        respond=lambda code, body: SimpleNamespace(
            code=code, body=json.loads(body), headers={"Content-Type": "text/plain"}
        )
    )
    response = asyncio.run(s.process_request(conn, SimpleNamespace(path="/v1/realtime/capabilities")))
    assert response.headers["Content-Type"] == "application/json"
    assert response.code == 200 and response.body["native_unit_ms"] == 80
    assert response.body["output_modalities"] == ["audio", "text"]


def test_bad_handshake_closes_before_native_admission():
    class Upstream:
        async def handle(self, wire):
            await wire.recv()
            raise AssertionError("bad handshake reached admission")

    class Live(WorkerHealth, Upstream):
        pass

    s = Live()
    ws = SimpleNamespace(
        request=SimpleNamespace(path="/v1/realtime"),
        send=AsyncMock(),
        close=AsyncMock(),
        recv=AsyncMock(return_value='{"type":"session.close"}'),
    )
    asyncio.run(s.serve_call(ws))
    assert json.loads(ws.send.await_args.args[0])["sglang"]["fatal"] is True
    assert ws.close.await_args.kwargs["code"] == 1008
