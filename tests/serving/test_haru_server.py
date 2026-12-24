import pytest
import torch


def tiny_qwen_config():
    return dict(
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


@torch.no_grad()
def test_haru_decode_tracks_independent_qwen_caches_and_slot_reuse():
    hf = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from trio_engine.haru_batch import Backbone

    torch.manual_seed(91)
    config = hf.Qwen3_5TextConfig(**tiny_qwen_config())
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


@torch.no_grad()
def test_haru_mixed_prompts_match_independent_native_calls_and_reused_slots(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    pytest.importorskip("haru")
    from haru import HaruConfig, HaruModel
    from haru.config import CodecConfig, HeadConfig
    from haru.prompt import build_prompt

    from trio_engine.haru import Frame
    from trio_engine.haru_batch import Frames
    from trio_engine.haru_prefill import PromptBatch

    torch.manual_seed(125)
    config = HaruConfig(
        lm=tiny_qwen_config(),
        head=HeadConfig(hidden_size=64, num_layers=1),
        codec=CodecConfig(base_channels=2, encoder_depths=(0,) * 7, decoder_depths=(0,) * 7, latent_std=0),
        pad_token_id=0,
        eop_token_id=1,
    )
    model = HaruModel(config).eval()
    model.tokenizer = SimpleNamespace(encode=lambda text, **kwargs: SimpleNamespace(ids=list(text.encode())))
    for p in model.codec.parameters():
        p.normal_(std=0.12)

    # Execute the actual frame code on CPU, replacing CUDA replay and just the
    # streaming audio I/O. The reference encoder and both Qwen layer types are real.
    observed = []
    model.lm.norm.register_forward_hook(lambda module, args, output: observed.append(output))

    def capture(frames, capacity):
        size = frames.buckets[0]
        index = torch.zeros(2, size, dtype=torch.long)
        mic = torch.zeros(size, 3200)
        frames.encoder = SimpleNamespace(run=lambda *a, **kw: torch.zeros(size, 1, config.latent_dim))
        frames.decoder = SimpleNamespace(run=lambda *a, **kw: mic)
        pcm = torch.empty(size, 3200, dtype=torch.int16)
        tokens = torch.empty(size, dtype=torch.long)

        def replay():
            audio, text = frames.forward(index, mic)
            pcm.copy_(audio)
            tokens.copy_(text)

        frames.graphs = {size: (SimpleNamespace(replay=replay), index, mic, (pcm, tokens))}

    monkeypatch.setattr(Frames, "_capture", capture)
    default = Frames(model, 4, 96, "shared", [4])
    assert default.prompts is None
    default.run([Frame(2, 0, np.zeros(3200, dtype="<f4"))])
    shared = observed[-1][0]
    frames = Frames(model, 4, 96, "shared", [4], session_prompts=True)
    prompts = PromptBatch(frames.prompts, 4, len(frames.tokens))
    history = {}
    queued = []

    def start(slot, card="shared", ref=None):
        frames.prompts.release(slot)
        p = build_prompt(config, model.codec, model.tokenizer, card, ref)
        history[slot] = model.embed(p.tokens, p.model_latents, p.user_latents, p.model_mask, p.user_mask)
        if card != "shared" or ref is not None:
            queued.append((slot, card, ref))

    def check(rows, steps):
        if queued:
            limits = prompts.run(queued)
            for request, limit in zip(queued, limits, strict=True):
                length = len(history[request[0]])
                if length > prompts.width + 1:
                    assert limit is None
                    limit = frames.prompts.prepare(*request)
                assert limit == 97 - length
            queued.clear()
        for slot, step in zip(rows, steps, strict=True):
            if step:
                x = model.embed(frames.tokens[[slot]], frames.latents[[slot]], torch.zeros(1, config.latent_dim))
                history[slot] = torch.cat((history[slot], x))
        frames.run([Frame(i, t, np.zeros(3200, dtype="<f4")) for i, t in zip(rows, steps, strict=True)])
        got = observed[-1]
        for i, slot in enumerate(rows):
            expected = model(history[slot][None], model.new_cache())[0, -1]
            torch.testing.assert_close(got[i], expected, atol=3e-5, rtol=2e-5)
        return got

    start(0, "Alice", torch.randn(6401))
    start(1, "Alice", torch.randn(6401))
    start(2)
    start(3, "Bob")
    first = check([1, 0, 3, 2], [0, 0, 0, 0])
    torch.testing.assert_close(first[3], shared)
    assert not torch.allclose(first[0], first[1])
    check([3, 0, 1], [1, 1, 1])
    start(0)  # A previously voiced slot returns to the original shared snapshot.
    start(1, "", torch.randn(3200))  # One-position prompt, no prefix to copy.
    start(3, "shared", torch.randn(3201))
    check([2, 1, 0, 3], [1, 0, 0, 0])
    check([0, 2, 1], [1, 2, 1])
    start(0, "A longer card that takes the native path")
    start(3, "Alice", torch.randn(3200 * 25))
    check([3, 2, 0], [0, 3, 0])
    frames.prompts.release(1)
    invalid, valid = prompts.run([(2, "x" * 100, None), (1, "Bob", None)])
    assert isinstance(invalid, ValueError) and valid > 1
    check([2], [4])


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
    from trio_engine.haru_prefill import prefill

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
    prompt = torch.randn(3, 48, 256)
    rows = torch.tensor([3, 0, 4])
    lengths = torch.tensor([37, 0, 48])
    prefill(ref, prompt, rows, lengths)
    prefill(gpu, prompt.cuda().bfloat16(), rows.cuda(), lengths.cuda())
    for index in range(2):
        x = torch.randn(3, 256)
        expected = ref.step(x, rows, lengths + index)
        got = gpu.step(x.cuda().bfloat16(), rows.cuda(), (lengths + index).cuda()).float().cpu()
        torch.testing.assert_close(got, expected, atol=0.055, rtol=0.02)
        assert (torch.nn.functional.cosine_similarity(got, expected) > 0.999).all()
    for batch in (ref, gpu):
        for pair in batch.state:
            for tensor in pair:
                tensor.zero_()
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

    assert not parse_args([]).session_prompts
    assert parse_args(["--session-prompts"]).session_prompts
    assert parse_args(["--slots", "1"]).buckets == [1]
    assert parse_args(["--slots", "5"]).buckets == [1, 2, 4, 5]
    with pytest.raises(SystemExit):
        parse_args(["--slots", "5", "--buckets", "8"])


def test_haru_voice_upload_is_bounded_and_resampled():
    import base64
    import io

    import numpy as np

    sf = pytest.importorskip("soundfile")
    pytest.importorskip("haru")
    pytest.importorskip("pybase64")
    from trio_engine.haru import decode_reference

    def wav(samples):
        with io.BytesIO() as buf:
            sf.write(buf, samples, 16000, format="WAV", subtype="FLOAT")
            return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()

    stereo = np.zeros((16000, 2), dtype=np.float32)
    stereo[:, 1] = 0.5
    ref = decode_reference(wav(stereo))
    assert ref.shape == (24000,) and ref.dtype == torch.float32
    assert ref[100:-100].mean().item() == pytest.approx(0.25, abs=0.001)
    for bad in (
        "https://example.com/not-a-file.wav",
        "data:audio/wav;base64,!",
        "data:audio/wav;base64,YWJj",
        wav(np.zeros(3200)),
        wav(np.full(3200, np.nan)),
        wav(np.ones(30 * 16000 + 1)),
    ):
        with pytest.raises(ValueError, match="ref_audio"):
            decode_reference(bad)


@pytest.mark.parametrize("enabled", [False, True])
def test_haru_custom_sessions_are_opt_in_and_release_even_before_frame_zero(monkeypatch, enabled):
    import asyncio
    import base64
    import json
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import suppress
    from types import SimpleNamespace

    pytest.importorskip("pybase64")
    pytest.importorskip("orjson")
    websockets = pytest.importorskip("websockets", minversion="15")
    from trio_engine import haru

    class Prompts:
        batch = SimpleNamespace(batch_size=1)

        def __init__(self):
            self.active = {}
            self.calls = []

        def prepare_batch(self, requests):
            [(slot, card, ref)] = requests
            if card == "native":
                return [None]
            self.calls.append((card, ref))
            if card == "long":
                return [ValueError("session prompt exceeds context")]
            self.active[slot] = card, ref
            return [1]

        def prepare(self, slot, card, ref):
            assert card == "native"
            self.active[slot] = card, ref
            return 1

        def release(self, slot):
            self.active.pop(slot, None)

    class Frames:
        slots = 1
        buckets = [1]
        limit = 2

        def run(self, rows):
            return [(bytes(6400), row.step) for row in rows]

    monkeypatch.setattr(haru, "decode_reference", lambda uri: len(uri))
    audio = json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(bytes(12800)).decode()})

    async def calls():
        prompts = Prompts()
        frames = Frames()
        frames.prompts = prompts if enabled else None
        with ThreadPoolExecutor(max_workers=1) as pool:
            server = haru.Server(frames, pool, "default", 0)
            async with websockets.serve(server.handle, "127.0.0.1", 0) as listener:
                url = f"ws://127.0.0.1:{listener.sockets[0].getsockname()[1]}"

                async def call(session, count=0, error=None):
                    async with websockets.connect(url, proxy=None) as client:
                        await client.send(json.dumps({"type": "session.update", "session": session}))
                        event = json.loads(await client.recv())
                        if error:
                            assert error in event["error"]["message"]
                        else:
                            assert event["type"] == "session.created"
                            for i in range(count):
                                await client.send(audio)
                                assert json.loads(await client.recv())["token"] == i
                            if count:
                                await client.send(audio)
                                assert "context exhausted" in json.loads(await client.recv())["error"]["message"]
                    while not server.free:
                        await asyncio.sleep(0.001)
                    assert server.free == [0] and not prompts.active and not server.schedule.ids

                drive = asyncio.create_task(server.drive())
                try:
                    if not enabled:
                        await call({"instructions": "Alice"}, error="--session-prompts")
                        await call({"ref_audio": "a"}, error="--session-prompts")
                        assert not prompts.calls
                        return
                    await call({"instructions": []}, error="instructions")
                    await call({"ref_audio": 4}, error="ref_audio")
                    await call({"instructions": "long"}, error="context")
                    await call({"instructions": "Alice"})
                    await call({"instructions": "native"}, 1)
                    await call({"ref_audio": "a"}, 1)
                    await call({"instructions": "Bob", "ref_audio": "bb"}, 1)
                    await call({}, 2)
                    await call({"instructions": "default"}, 2)
                finally:
                    drive.cancel()
                    with suppress(asyncio.CancelledError):
                        await drive
        assert prompts.calls == [("long", None), ("Alice", None), ("default", 1), ("Bob", 2)]

    asyncio.run(asyncio.wait_for(calls(), 10))


def test_haru_admission_yields_to_frames_and_holds_cancelled_slots_until_release():
    import asyncio
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import suppress
    from types import SimpleNamespace

    pytest.importorskip("orjson")
    pytest.importorskip("pybase64")
    pytest.importorskip("websockets")
    from trio_engine.haru import Frame, Server

    started, resume = threading.Event(), threading.Event()
    batches = []

    class Prompts:
        batch = SimpleNamespace(batch_size=2)

        def prepare_batch(self, requests):
            batches.append([item[1] for item in requests])
            started.set()
            assert resume.wait(5)
            return [3, ValueError("too long")]

        def release(self, slot):
            assert resume.is_set()

    class Peer:
        close_code = None

        def __init__(self, name):
            self.name = name
            self.sent = []

        async def __aiter__(self):
            yield '{"type":"session.update","session":{"instructions":"' + self.name + '"}}'

        async def send(self, data, text):
            self.sent.append(data)

    async def run():
        def replay(rows):
            batches.append(["frame"])
            return [42]

        frames = SimpleNamespace(slots=5, buckets=[1, 2], limit=8, prompts=Prompts(), run=replay)
        with ThreadPoolExecutor(1) as live:
            server = Server(frames, live, "", 0)
            drive = asyncio.create_task(server.drive())
            a, b = Peer("first"), Peer("second")
            first = asyncio.create_task(server.handle(a))
            second = asyncio.create_task(server.handle(b))
            try:
                assert await asyncio.to_thread(started.wait, 2)
                first.cancel()
                third = asyncio.create_task(server.handle(Peer("third")))
                fourth = asyncio.create_task(server.handle(Peer("fourth")))
                result = asyncio.get_running_loop().create_future()
                server.pending.put_nowait((Frame(0, 0, None), result))
                # Let the handlers enqueue both admissions and the frame while
                # the first prefill is still holding the only worker.
                while server.admissions.qsize() < 2 or not server.pending.empty():
                    await asyncio.sleep(0)
                await asyncio.sleep(0)
                assert not result.done()
                assert server.free == [0]
                resume.set()
                assert await asyncio.wait_for(result, 2) == 42
                with pytest.raises(asyncio.CancelledError):
                    await first
                await asyncio.gather(second, third, fourth)
                assert batches == [["first", "second"], ["frame"], ["third", "fourth"]]
                assert not a.sent and b"too long" in b.sent[0]
                assert sorted(server.free) == [0, 1, 2, 3, 4]
            finally:
                resume.set()
                drive.cancel()
                with suppress(asyncio.CancelledError):
                    await drive

    asyncio.run(asyncio.wait_for(run(), 10))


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


@pytest.mark.parametrize("fail", [False, True])
def test_haru_backlog_releases_each_replay_before_the_next_completes(fail):
    import asyncio
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import suppress

    from trio_engine.haru import Frame, Server

    release = threading.Event()

    class Frames:
        slots = 5
        buckets = [1, 2]
        limit = 8

        def run(self, batch):
            if any(row.slot in (2, 3) for row in batch):
                if not release.wait(5):
                    raise AssertionError("first replay was held behind the backlog")
                if fail:
                    raise RuntimeError("inference failed")
            return [(row.slot, row.step) for row in batch]

    async def play():
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as pool:
            server = Server(Frames(), pool, "", 0)
            results = [loop.create_future() for _ in range(5)]
            for slot, result in enumerate(results):
                server.pending.put_nowait((Frame(slot, 0, None), result))
            worker = asyncio.create_task(server.drive())
            try:
                assert await asyncio.wait_for(asyncio.gather(*results[:2]), 2) == [(0, 0), (1, 0)]
                assert not any(x.done() for x in results[2:])
                release.set()
                if fail:
                    with pytest.raises(RuntimeError, match="inference failed"):
                        await asyncio.wait_for(worker, 2)
                    assert server.failed and all(x.cancelled() for x in results[2:])
                else:
                    assert await asyncio.wait_for(asyncio.gather(*results[2:]), 2) == [(2, 0), (3, 0), (4, 0)]
            finally:
                release.set()
                if not worker.done():
                    worker.cancel()
                    with suppress(asyncio.CancelledError):
                        await worker

    asyncio.run(play())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@torch.no_grad()
def test_haru_fused_causal_conv_updates_only_requested_slots():
    from trio_engine.haru_cuda import causal_conv

    torch.manual_seed(12)
    for channels in (319, 8192):
        history = torch.randn(7, channels, 3, device="cuda", dtype=torch.bfloat16)
        expected = history.clone()
        weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
        for order in ([6, 0, 1], [3, 0, 6, 2], [6]):
            rows = torch.tensor(order, device="cuda")
            x = torch.randn(len(rows), channels, device="cuda", dtype=torch.bfloat16)
            window = torch.cat((expected[rows], x.unsqueeze(-1)), dim=-1)
            expected[rows] = window[..., 1:]
            reference = torch.nn.functional.silu((window.float() * weight.float()).sum(-1)).bfloat16()
            got = causal_conv(x, history, weight, rows)
            torch.testing.assert_close(got, reference, atol=0.002, rtol=0.01)
            torch.testing.assert_close(history, expected, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@torch.no_grad()
def test_haru_codec_time_tiles_match_upstream_with_and_without_next_norm():
    kernels = pytest.importorskip("haru.codec_triton.kernels")
    from haru.models.vibevoice_codec import Block

    from trio_engine.haru_cuda import narrow_block

    torch.manual_seed(37)
    for channels, length in ((32, 3200), (64, 1600), (64, 113)):
        params = kernels.block_params(Block(channels, 1e-5).cuda().bfloat16())
        # The checkpoint loader normally populates these torch.empty parameters.
        params["dw_w"].normal_(std=0.2)
        params["dw_b"].zero_()
        params["gamma"].fill_(0.25)
        params["ffn_gamma"].fill_(0.5)
        x = torch.randn(4, length, channels, device="cuda", dtype=torch.bfloat16)
        state = torch.randn(4, 6, channels, device="cuda", dtype=torch.bfloat16)
        for norm in (None, params["norm_w"]):
            ref_state = torch.empty_like(state)
            new_state = torch.empty_like(state)
            ref, ref_next = kernels.block(params, x, state, ref_state, None, norm)
            got, next_x = narrow_block(params, x, state, new_state, None, norm)
            torch.testing.assert_close(got, ref, atol=0.016, rtol=0.01)
            torch.testing.assert_close(new_state, ref_state, atol=0, rtol=0)
            if norm is None:
                assert ref_next is None and next_x is None
            else:
                torch.testing.assert_close(next_x, ref_next, atol=0.02, rtol=0.01)


def test_haru_concurrent_hangups_collect_once_after_the_last_slot_returns(monkeypatch):
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    pytest.importorskip("pybase64")
    pytest.importorskip("orjson")
    pytest.importorskip("websockets")
    from trio_engine import haru

    class Peer:
        async def __aiter__(self):
            yield '{"type":"session.update","session":{}}'
            yield '{"type":"session.close"}'

        async def send(self, data, text):
            pass

    async def play():
        slots = 16
        with ThreadPoolExecutor(max_workers=1) as pool:
            server = haru.Server(SimpleNamespace(slots=slots, buckets=[1, 4], limit=4), pool, "", 0)
            collected = []
            gc = SimpleNamespace(isenabled=lambda: False, collect=lambda: collected.append(len(server.free)))
            monkeypatch.setattr(haru, "gc", gc)
            await asyncio.gather(*(server.handle(Peer()) for _ in range(slots)))
            assert collected == [slots]

    asyncio.run(play())


def test_haru_packs_wire_microphones_in_replay_order_without_aliasing():
    import numpy as np

    from trio_engine.haru import Frame
    from trio_engine.haru_batch import pack_microphones

    rng = np.random.default_rng(72)
    for n in (1, 23, 128):
        original = rng.uniform(-1, 1, (n, 3200)).astype("<f4")
        order = rng.permutation(n)
        requests = [Frame(slot, 1, np.frombuffer(original[slot].tobytes(), dtype="<f4")) for slot in order]
        batch = pack_microphones(requests)
        assert batch.is_contiguous() and batch.dtype == torch.float32
        assert batch.numpy().tobytes() == original[order].tobytes()
        batch.zero_()
        assert all(frame.audio.tobytes() == original[frame.slot].tobytes() for frame in requests)
