import pytest
import torch


@torch.no_grad()
def test_haru_decode_tracks_independent_qwen_caches_and_slot_reuse():
    hf = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from trio_engine.haru_batch import Backbone

    torch.manual_seed(91)
    config = hf.Qwen3_5TextConfig(
        hidden_size=64,
        intermediate_size=64,
        vocab_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        layer_types=["linear_attention", "full_attention"],
        rope_parameters={
            "rope_theta": 10000.0,
            "rope_type": "default",
            "partial_rotary_factor": 1.0,
            "mrope_section": [6, 5, 5],
        },
    )
    lm = hf.Qwen3_5TextModel(config).eval()
    batch = Backbone(lm, 3, 16)
    inputs = torch.randn(3, 6, 64)
    prefix = inputs[:1, :1]
    batch.step(prefix[:, 0], torch.tensor([0]), torch.tensor([0]))
    batch.save_prefix(1)
    batch.reset(torch.arange(3))
    counts = [0, 0, 0]
    for order in ([0, 1], [1, 2, 0], [2], [0, 2], [1, 0]):
        rows = torch.tensor(order)
        pos = torch.tensor([counts[i] for i in order])
        got = batch.step(inputs[rows, pos], rows, pos + 1)
        for output, i in zip(got, order, strict=True):
            counts[i] += 1
            hidden = torch.cat((prefix, inputs[i : i + 1, : counts[i]]), dim=1)
            ref = lm(inputs_embeds=hidden, use_cache=False).last_hidden_state[0, -1]
            torch.testing.assert_close(output, ref, atol=3e-5, rtol=2e-5)
        if order == [2]:
            counts[0] = 0
            batch.reset(torch.tensor([0]))


def test_haru_scheduler_keeps_rows_and_releases_hung_up_calls():
    from trio_engine.haru import Frame, Schedule

    class Echo:
        slots = 5
        buckets = [1, 2]

        def run(self, requests):
            return [(r.slot, r.step) for r in requests]

    schedule = Schedule(Echo())
    for turn in range(25):
        order = [4, 3, 0, 2, 1] if turn % 2 else [0, 1, 2, 3, 4]
        frames = [Frame(i, turn, None) for i in order]
        assert schedule.run(frames) == [(i, turn) for i in order]
        schedule.close(order[0])
    for i in range(5):
        schedule.close(i)
    assert not schedule.ids


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@torch.no_grad()
def test_haru_paged_attention_and_delta_on_reordered_slots():
    hf = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from trio_engine.haru_batch import Backbone

    torch.manual_seed(7)
    config = hf.Qwen3_5TextConfig(
        hidden_size=256,
        intermediate_size=512,
        vocab_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=256,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        layer_types=["linear_attention", "full_attention"],
        rope_parameters={
            "rope_theta": 10000000.0,
            "rope_type": "default",
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
        },
    )
    lm = hf.Qwen3_5TextModel(config).eval()
    ref = Backbone(lm, 5, 128)
    import copy

    gpu = Backbone(copy.deepcopy(lm).to("cuda", torch.bfloat16), 5, 128)
    for i in range(36):
        order = torch.tensor([4, 2, 1] if i % 2 else [1, 4, 2])
        pos = torch.full_like(order, i)
        x = torch.randn(3, 256)
        expected = ref.step(x, order, pos)
        got = gpu.step(x.cuda().bfloat16(), order.cuda(), pos.cuda()).float().cpu()
        torch.testing.assert_close(got, expected, atol=0.055, rtol=0.02)
        assert (torch.nn.functional.cosine_similarity(got, expected) > 0.999).all()


def test_haru_close_after_bad_audio_frees_the_only_slot():
    import asyncio
    import json
    from concurrent.futures import ThreadPoolExecutor

    pytest.importorskip("pybase64")
    pytest.importorskip("orjson")
    pytest.importorskip("websockets")
    from trio_engine.haru import Server

    class Frames:
        slots = 1
        buckets = [1]
        limit = 4

    class Peer:
        def __init__(self):
            self.sent = []

        async def __aiter__(self):
            yield '{"type":"session.update","session":{}}'
            yield '{"type":"input_audio_buffer.append","audio":""}'

        async def send(self, data, text):
            assert text
            self.sent.append(json.loads(data)["type"])

    async def calls():
        with ThreadPoolExecutor(max_workers=1) as pool:
            server = Server(Frames(), pool, "", 0)
            for _ in range(3):
                peer = Peer()
                await server.handle(peer)
                assert peer.sent == ["session.created", "error"]
                assert server.free == [0] and not server.peers

    asyncio.run(calls())


def test_haru_buckets_fit_small_deployments():
    from trio_engine.haru import parse_args

    assert parse_args(["--slots", "1"]).buckets == [1]
    assert parse_args(["--slots", "5"]).buckets == [1, 2, 4, 5]
    with pytest.raises(SystemExit):
        parse_args(["--slots", "5", "--buckets", "8"])


def test_haru_realtime_releases_capacity_and_restarts_at_frame_zero():
    import asyncio
    import base64
    import json
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import suppress

    pytest.importorskip("pybase64")
    pytest.importorskip("orjson")
    websockets = pytest.importorskip("websockets", minversion="15")
    from trio_engine.haru import Server

    class Frames:
        slots = 1
        buckets = [1]
        limit = 2

        def run(self, rows):
            return [(bytes(6400), row.step) for row in rows]

    async def calls():
        update = json.dumps({"type": "session.update", "session": {"instructions": "test"}})
        audio = json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(bytes(12800)).decode()})
        with ThreadPoolExecutor(max_workers=1) as pool:
            server = Server(Frames(), pool, "test", 0)
            async with websockets.serve(server.handle, "127.0.0.1", 0) as listener:
                url = f"ws://127.0.0.1:{listener.sockets[0].getsockname()[1]}/v1/realtime"
                drive = asyncio.create_task(server.drive())
                try:
                    for ending in ("close", "disconnect", "limit"):
                        async with websockets.connect(url, proxy=None) as client:
                            await client.send(update)
                            assert json.loads(await client.recv())["type"] == "session.created"
                            async with websockets.connect(url, proxy=None) as other:
                                await other.send(update)
                                assert "no free" in json.loads(await other.recv())["error"]["message"]
                            for step in range(2):
                                await client.send(audio)
                                event = json.loads(await client.recv())
                                assert event["token"] == step and len(base64.b64decode(event["delta"])) == 6400
                            if ending == "close":
                                await client.send('{"type":"session.close"}')
                                await client.wait_closed()
                            elif ending == "limit":
                                await client.send(audio)
                                assert "context exhausted" in json.loads(await client.recv())["error"]["message"]
                        while not server.free:
                            await asyncio.sleep(0.001)
                        assert server.free == [0] and not server.schedule.ids
                finally:
                    drive.cancel()
                    with suppress(asyncio.CancelledError):
                        await drive

    asyncio.run(asyncio.wait_for(calls(), 10))
