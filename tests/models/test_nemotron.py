"""Nano Omni's paged hybrid decoder and the multimodal prompt boundary."""

import json

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models

from trio_engine import assembly, pipeline
from trio_engine.engine import Engine
from trio_engine.models.nemotron import Nemotron
from trio_engine.models.nemotron.media import Encoder
from trio_engine.recipe import START
from trio_engine.stepper import Manifest, Stepper


def checkpoint(path):
    c = dict(
        hybrid_override_pattern="ME*M",
        hidden_size=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=128,
        mamba_num_heads=2,
        mamba_head_dim=4,
        n_groups=1,
        ssm_state_size=3,
        conv_kernel=3,
        time_step_limit=[0, 1e30],
        chunk_size=4,
        layer_norm_epsilon=1e-5,
        mamba_hidden_act="silu",
        use_bias=False,
        attention_bias=False,
        mlp_bias=False,
        n_group=1,
        n_shared_experts=1,
        n_routed_experts=3,
        mlp_hidden_act="relu2",
        num_experts_per_tok=2,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
    )
    (path / "config.json").write_text(
        json.dumps(
            dict(
                llm_config=c,
                max_sequence_length=128,
                eos_token_id=11,
                img_context_token_id=18,
                sound_context_token_id=27,
            )
        )
    )
    rng = torch.Generator().manual_seed(71)

    def rand(*dims):
        return torch.randn(*dims, generator=rng) * 0.18

    weights = {
        "backbone.embeddings.weight": rand(32, 8),
        "backbone.norm_f.weight": torch.ones(8),
        "lm_head.weight": rand(32, 8),
    }
    for i, kind in enumerate(c["hybrid_override_pattern"]):
        prefix = f"backbone.layers.{i}."
        weights[prefix + "norm.weight"] = torch.ones(8)
        if kind == "M":
            w = {
                "in_proj.weight": rand(24, 8),
                "out_proj.weight": rand(8, 8),
                "conv1d.weight": rand(14, 1, 3),
                "conv1d.bias": rand(14),
                "dt_bias": rand(2),
                "A_log": rand(2),
                "D": rand(2),
                "norm.weight": torch.ones(8),
            }
        elif kind == "*":
            w = {f"{p}_proj.weight": rand(d, 8) for p, d in zip("qkvo", [8, 4, 4, 8])}
        else:
            w = {"gate.weight": rand(3, 8), "gate.e_score_correction_bias": rand(3)}
            for expert in ["shared_experts", "experts.0", "experts.1", "experts.2"]:
                for proj in ("up", "down"):
                    w[expert + "." + proj + "_proj.weight"] = rand(8, 8)
        weights.update({prefix + "mixer." + k: v for k, v in w.items()})
    save_file({"language_model." + k: v for k, v in weights.items()}, path / "model.safetensors")


class Feed(Stepper):
    manifest = Manifest(name="encoder", stride=1, emit=8 * 4)

    def bind(self, b):
        pass


def generate(path, prompts, budget):
    with Engine(START, "cpu", memory=32 << 20) as engine:
        engine.add(Feed())
        engine.add(Nemotron(path, budget))
        accs = []
        for prompt in prompts:
            acc = []
            engine.open(
                pipeline.llm("lm"),
                {"lm": ("tokens", prompt)},
                {"lm": {"max_new": 4, "eos": [], "temperature": 0.0}},
                on_event=acc.append,
            )
            accs.append(acc)
        while engine.step():
            pass
        return [[e[5][1][0] for e in acc if e[0] == "output"] for acc in accs]


def test_hybrid_pages_and_split_prefill(tmp_path):
    checkpoint(tmp_path)
    a, b = list(range(1, 20)), [6, 8, 1]
    alone = [generate(tmp_path, [row], 64)[0] for row in [a, b]]
    assert len(alone[0]) == len(alone[1]) == 4 and alone[0] != alone[1]
    assert generate(tmp_path, [a, b], 3) == alone
    assert generate(tmp_path, [b, a], 64) == alone[::-1]


def test_audio_and_image_pages(tmp_path):
    checkpoint(tmp_path)
    encoder = Encoder(tmp_path)
    assert encoder.fit(512, 512) == (512, 512)
    assert encoder.image(np.zeros((512, 512, 3), dtype=np.uint8)).tokens == 256
    for n in (1, 1600, 31999, 32000, 480000):
        clip = encoder.clip(np.zeros(n, dtype=np.float32))
        assert clip.tokens == (max(n, 1600) // 160 + 7) // 8
    with pytest.raises(ValueError):
        encoder.clip(np.zeros(480001))
    with pytest.raises(ValueError):
        encoder.fit(10, 512)


def test_template_and_media_order(tmp_path):
    checkpoint(tmp_path)
    names = [f"t{i}" for i in range(32)]
    names[18:21] = ["<image>", "<img>", "</img>"]
    names[27:30] = ["<so_embedding>", "<so_start>", "<so_end>"]
    tok = Tokenizer(models.WordLevel({name: i for i, name in enumerate(names)}))
    tok.add_special_tokens(names)
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": "text only"}))
    (tmp_path / "chat_template.jinja").write_text("<image><so_embedding>{% if enable_thinking %}t5{% endif %}")
    served = assembly.nemotron(str(tmp_path))
    prompt = served.tok.encode(served.tok.chat([]))
    enc = served.encoder
    image = enc.image(np.zeros((32, 32, 3), dtype=np.uint8))
    clip = enc.clip(np.zeros(1600, dtype=np.float32))
    for media in ([image, clip], [clip, image]):
        _, prompts, _, _, _, inputs = served.chat(prompt, {"max_new": 8}, media=media)
        assert prompts["lm"] == ("tokens", [19, -1, 20, 28, -1, -1, 29])
        assert inputs["media"] == [(("bytes", image.payload), 1), (("bytes", clip.payload), 2)]
    with pytest.raises(ValueError, match="placeholder"):
        served.chat(prompt, {"max_new": 8}, media=[image])


def test_chunk_scan_matches_token_recurrence():
    from trio_engine.models.nemotron.mamba import scan

    rng = torch.Generator().manual_seed(29)

    def rand(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float64)

    x = rand(2, 2, 3, 9, 4)
    b, c = rand(2, 2, 2, 1, 9, 5)
    dt = rand(2, 2, 3, 9).sigmoid()
    decay = -rand(2, 2, 3, 9).abs()
    skip = rand(1, 2, 3, 1, 1)
    memory = rand(2, 2, 3, 4, 5)
    y, final = scan(x, b, c, dt, decay, skip, memory)
    expected = []
    for i in range(9):
        token = x[..., i, :]
        memory = (
            memory * decay[..., i, None, None].exp() + (token * dt[..., i, None]).unsqueeze(-1) * b[..., i, None, :]
        )
        expected.append((memory * c[..., i, None, :]).sum(-1) + skip.squeeze(-1) * token)
    torch.testing.assert_close(y, torch.stack(expected, -2))
    torch.testing.assert_close(final, memory)


def test_pack_experts_reverse_order():
    from trio_engine.models.nemotron import pack

    class Run:
        def tensor(self, shape, dtype):
            return torch.empty(shape, dtype=dtype)

    dtype = torch.float8_e4m3fn
    names = [f"backbone.layers.7.mixer.experts.{i}.up_proj.weight" for i in (1, 0)]
    entries = [(name, torch.full((3, 4), i + 1).to(dtype)) for i, name in enumerate(names)]
    weights, banks = pack(Run(), entries, [((3, 4), dtype)] * 2, 2)
    bank = banks[7, "up_proj.weight"]
    assert bank.is_contiguous()
    for i, name in enumerate(names):
        assert bank[1 - i].data_ptr() == weights[name].data_ptr()
        torch.testing.assert_close(bank[1 - i].float(), entries[i][1].float())


def test_state_offsets_account_for_chunk_padding():
    from types import SimpleNamespace

    from trio_engine.models.nemotron import state_offsets

    states = torch.empty_strided((4, 3, 7), (25, 7, 1))
    steps = [SimpleNamespace(state=[7, 0]), SimpleNamespace(state=[3, 5])]
    assert state_offsets(states, steps, 4).tolist() == [[57, 25, -1, -1], [0, 39, -1, -1]]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="Hopper")
def test_decode_preserves_unselected_pages():
    from types import SimpleNamespace

    from trio_engine.models.nemotron import mixed_scan, mixer_groups
    from trio_engine.models.nemotron.mamba import Mamba2

    rng = torch.Generator("cuda").manual_seed(29)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=rng) * 0.25

    c = dict(
        mamba_num_heads=64,
        mamba_head_dim=64,
        n_groups=8,
        ssm_state_size=128,
        conv_kernel=4,
        layer_norm_epsilon=1e-5,
        time_step_limit=[0.0, 1e30],
        chunk_size=128,
        mamba_hidden_act="silu",
        use_bias=False,
    )
    w = {
        "mixer.A_log": rand(64),
        "mixer.D": rand(64),
        "mixer.conv1d.weight": rand(6144, 1, 4),
        "mixer.conv1d.bias": rand(6144),
        "mixer.norm.weight": rand(4096),
        "mixer.dt_bias": rand(64) - 3,
    }
    m = Mamba2(c, w)
    assert m.supports_decode()
    pages = rand(5, 542720)
    reference = pages.clone()
    for ids in ((3, 0, 2), (2, 3, 0)):
        projected = rand(4, 10304)
        offsets = torch.tensor([pages.stride(0) * p for p in ids] + [-1], device="cuda")
        out = m.decode(projected, pages, offsets)
        expected = torch.cat([m(projected[i : i + 1], reference[p]) for i, p in enumerate(ids)])
        torch.testing.assert_close(out[:3], expected, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(out[3], torch.zeros_like(out[3]))
        torch.testing.assert_close(pages, reference, atol=1e-5, rtol=1e-4)
        assert torch.equal(pages[[1, 4]], reference[[1, 4]])

    # Interleave two decodes, a split continuation and two fresh prompts.
    states = pages.unsqueeze(1)
    steps = [
        SimpleNamespace(start=start, tokens=list(range(length)), state=[page])
        for start, length, page in [(4, 1, 3), (0, 4, 2), (7, 3, 1), (3, 1, 0), (0, 4, 4)]
    ]
    projected = rand(13, 10304)
    actual = mixed_scan(m, projected, states, list(mixer_groups(states, steps)), 0)
    expected = []
    for row, r in zip(projected.split([len(r.tokens) for r in steps]), steps, strict=True):
        state = reference[r.state[0]]
        if not r.start:
            state.zero_()
        expected.append(m(row, state))
    torch.testing.assert_close(actual, torch.cat(expected), atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(pages, reference, atol=2e-5, rtol=1e-4)


def test_screen_batches_restore_page_order(tmp_path):
    from types import SimpleNamespace

    from trio_engine.models.nemotron.media import merge

    checkpoint(tmp_path)
    encoder = Encoder(tmp_path)
    encoder.emit_class = 1
    encoder.feeds = torch.zeros(3, 2, 8)
    batches = []

    class Vision:
        def encode_many(self, frames):
            batches.append(len(frames))
            return [torch.full((f.numel() // 3072, 8), float(f[0, 0, 0])) for f in frames]

    encoder.vision = Vision()

    def frame(color, width):
        e = encoder.image(np.full((32, width, 3), color, dtype=np.uint8))
        return 0, e.tokens, ("bytes", e.payload)

    requests = [
        SimpleNamespace(emit=[4, 2, 3], elements=[frame(1, 32), frame(2, 64)]),
        SimpleNamespace(emit=[0], elements=[frame(3, 32)]),
    ]
    result = encoder.step(requests)
    assert batches == [2, 1]
    assert result == [[(("pages", 1, [4]), 1), (("pages", 1, [2, 3]), 2)], [(("pages", 1, [0]), 1)]]
    assert encoder.feeds[:, :, 0].tolist() == [[3, 0], [2, 2], [1, 0]]
    cells = torch.arange(32).view(2, 8, 2)
    merged = merge(cells, 2, 4)
    assert merged.shape == (2, 2, 8)
    assert merged[1, 0].tolist() == [16, 17, 18, 19, 24, 25, 26, 27]


def tiny_mixer(tmp_path):
    from trio_engine.models import loader
    from trio_engine.models.nemotron.mamba import Mamba2

    checkpoint(tmp_path)
    prefix = "language_model.backbone.layers.0."
    names = {n for n in loader.names(tmp_path) if n.startswith(prefix)}
    weights = {n.removeprefix(prefix): v for n, v in loader.tensors(tmp_path, names)}
    return Mamba2(loader.config(tmp_path)["llm_config"], weights)


@pytest.mark.parametrize("length", [1, 3, 4, 9])
def test_fresh_states_match_individual_split_scan(tmp_path, length):
    layer = tiny_mixer(tmp_path)
    inputs = torch.randn(3, length, 24, generator=torch.Generator().manual_seed(211))
    actual, pages = layer.prefill(inputs.flatten(0, 1), 3)
    reference = torch.zeros(3, 52)
    expected = torch.cat([layer(x, p) for x, p in zip(inputs, reference, strict=True)])
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(pages, reference)


class LiveFeed(Feed):
    manifest = Manifest(name="encoder", stride=128, emit=8 * 4, max_num_batched_tokens=128)

    def bind(self, b):
        self.feeds = b.arena.pages(b.emit_class, (8,), torch.float32)
        self.emit_class = b.emit_class

    def step(self, steps):
        results = []
        for r in steps:
            ids = list(r.emit)
            self.feeds.flatten(0, 1)[ids] = 1.0
            results.append([(("pages", self.emit_class, ids), len(ids))])
        return results


@pytest.mark.parametrize("flight", [True, False])
def test_live_injection(tmp_path, flight):
    checkpoint(tmp_path)
    acc = []

    def outputs():
        return [e[5][1][0] for e in acc if e[0] == "output"]

    with Engine(START, "cpu", memory=32 << 20) as engine:
        engine.add(LiveFeed())
        lm = Nemotron(tmp_path, 64)
        engine.add(lm)
        sid = engine.open(
            pipeline.llm("lm", "encoder", buffer=128),
            {"lm": ("tokens", [])},
            {"lm": {"max_new": 4, "eos": [], "temperature": 0.0}},
            on_event=acc.append,
        )

        def inject(tokens, media=()):
            return engine.inject(sid, tokens, list(media), limit=128)

        with pytest.raises(ValueError):
            inject([1, -1, 2])
        assert inject([1, 2, 3]) == 0
        step = lm.step

        def during(steps):
            lm.step = step
            assert inject([4, 5]) == 1
            return step(steps)

        if flight:
            lm.step = during
        while not outputs():
            assert engine.step(), acc
        if not flight:
            assert inject([4, 5]) == 1
        while engine.step():
            pass
        got = outputs()
        assert len(got) == 4, acc
    assert got[1:] == generate(tmp_path, [[1, 2, 3, got[0], 4, 5]], 64)[0][:3]


def test_live_media_placement(tmp_path):
    """A shared worker can fold leading text into the image step. Separate workers can overlap."""
    checkpoint(tmp_path)

    def run(split, budget=64):
        seen, events = [], []

        class Traced(Nemotron):
            def step(self, steps):
                seen.extend((r.start, list(r.tokens), len(r.embeds), r.sample) for r in steps)
                return super().step(steps)

        with Engine(START, ["cpu", "cpu:1"] if split else "cpu", memory=32 << 20, overlap=split) as engine:
            engine.add(LiveFeed(), device=int(split), emit_device=0)
            engine.add(Traced(tmp_path, budget))
            sid = engine.open(
                pipeline.llm("lm", "encoder", buffer=128),
                {"lm": ("tokens", [])},
                {"lm": {"max_new": 4, "eos": list(range(32)), "temperature": 0.0}},
                on_event=events.append,
            )
            for i in range(2):
                assert engine.inject(sid, [1, 2, -1, -1, 3], [(("bytes", b"a"), 2)], limit=128) == i
                while engine.step():
                    pass
            engine.abort(sid)
        return [event[5][1][0] for event in events if event[0] == "output"], seen

    sampled, joined = run(False)
    other, split = run(True)
    assert len(sampled) == 2 and other == sampled
    assert joined == [
        (0, [1, 2, -1, -1, 3], 2, True),
        (5, [sampled[0], 1, 2, -1, -1, 3], 2, True),
    ]
    assert split == [
        (0, [1, 2], 0, False),
        (2, [-1, -1, 3], 2, True),
        (5, [sampled[0], 1, 2], 0, False),
        (8, [-1, -1, 3], 2, True),
    ]
    # The second leading run includes the stop token, enough to fill a chunk.
    chunked, steps = run(False, 3)
    assert chunked == sampled
    assert steps == [
        (0, [1, 2, -1], 1, False),
        (3, [-1, 3], 1, True),
        (5, [sampled[0], 1, 2], 0, False),
        (8, [-1, -1, 3], 2, True),
    ]


def test_live_image_after_cached_prefix(tmp_path):
    checkpoint(tmp_path)
    with Engine(START, "cpu", memory=32 << 20) as engine:
        engine.add(LiveFeed())
        lm = Nemotron(tmp_path, 64)
        engine.add(lm)
        seen = []
        step = lm.step

        def record(rows):
            seen.extend((r.start, len(r.tokens), len(r.embeds), bool(r.restore)) for r in rows)
            return step(rows)

        lm.step = record
        outputs = []
        for cached in (0, 32):
            events = []
            sid = engine.open(
                pipeline.llm("lm", "encoder", buffer=128),
                {"lm": ("tokens", [])},
                {"lm": {"max_new": 1, "temperature": 0.0}},
                on_event=events.append,
            )
            prompt = [1, 2] * 16 + [3, -1, -1, 4]
            media = [(("bytes", b"a"), 2)]
            assert engine.start_live(sid, prompt, media, limit=128, prefix=32) == cached
            while engine.step():
                pass
            outputs.append([e[5][1][0] for e in events if e[0] == "output"])
            engine.abort(sid)
        assert len(outputs[0]) == 1 and outputs[0] == outputs[1]
        assert seen == [(0, 32, 0, False), (32, 4, 2, True), (32, 4, 2, True)]


def test_live_media_and_resume(tmp_path):
    checkpoint(tmp_path)
    with Engine(START, "cpu", memory=32 << 20) as engine:
        engine.add(LiveFeed())
        engine.add(Nemotron(tmp_path, 3))
        events = []
        sid = engine.open(
            pipeline.llm("lm", "encoder", buffer=128),
            {"lm": ("tokens", [])},
            {"lm": {"max_new": 4, "eos": list(range(32)), "temperature": 0.0}},
            on_event=events.append,
        )
        for i in range(3):
            assert engine.inject(sid, [1, -1, -1, 2], [(("bytes", b"a"), 2)], limit=128) == i
            while engine.step():
                pass
            assert sum(e[0] == "output" for e in events) == i + 1, events
        engine.abort(sid)


def live_checkpoint(tmp_path, template):
    checkpoint(tmp_path)
    names = [f"t{i}" for i in range(32)]
    names[18:21] = ["<image>", "<img>", "</img>"]
    names[27:30] = ["<so_embedding>", "<so_start>", "<so_end>"]
    tok = Tokenizer(models.WordLevel({name: i for i, name in enumerate(names)}))
    tok.add_special_tokens(names)
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": "t1"}))
    (tmp_path / "chat_template.jinja").write_text(template)


def test_live_socket(tmp_path, monkeypatch):
    from starlette.testclient import TestClient

    from trio_engine.api import create_app
    from trio_engine.server import Server

    live_checkpoint(tmp_path, "t1t2t3")
    monkeypatch.setattr(Encoder, "bind", lambda self, b: None)
    server = Server(str(tmp_path), "cpu", 32 << 20, pipeline="nemotron", recipe=START)
    server.start()
    try:
        with TestClient(create_app(server)) as client, client.websocket_connect("/v1/duplex") as ws:
            ws.send_json({"type": "start", "messages": [], "temperature": 0, "ignore_eos": True, "max_tokens": 32})
            assert ws.receive_json()["first_position"] == 0
            ws.send_json({"type": "append", "input_id": 1, "content": [{"type": "text", "text": "t4"}]})
            first = None
            while True:
                event = ws.receive_json()
                if event["type"] == "done":
                    assert first is not None and event["input_id"] == 1
                    break
                if event["type"] == "input.accepted":
                    first = event["first_position"]
                else:
                    assert event["type"] == "delta", event
                    assert event["input_id"] == int(first is not None and event["position"] >= first)
        assert not server.held
    finally:
        server.close()


@pytest.mark.parametrize("in_flight", [False, True])
def test_live_prefill_without_decode(tmp_path, in_flight):
    checkpoint(tmp_path)
    events = []
    prefix = list(range(1, 17))
    with Engine(START, "cpu", memory=32 << 20) as engine:
        engine.add(LiveFeed())
        lm = Nemotron(tmp_path, 4)
        engine.add(lm)
        sid = engine.open(
            pipeline.llm("lm", "encoder", buffer=128),
            {"lm": ("tokens", [])},
            {"lm": {"max_new": 4, "eos": [], "temperature": 0.0}},
            on_event=events.append,
        )
        step = lm.step
        computed = []

        def count(steps):
            for row in steps:
                computed.extend(row.tokens)
            if in_flight and len(computed) == len(prefix):
                assert engine.inject(sid, [8, 9], [], limit=128) == 0
            return step(steps)

        lm.step = count
        assert engine.inject(sid, prefix, [], limit=128, prefill_only=True) == 0
        if not in_flight:
            while engine.step():
                pass
            assert computed == prefix
            assert not [e for e in events if e[0] == "output"]
            assert engine.inject(sid, [8, 9], [], limit=128) == 0
        while engine.step():
            pass
        got = [e[5][1][0] for e in events if e[0] == "output"]
        assert computed == prefix + [8, 9] + got[:-1]
    assert got == generate(tmp_path, [prefix + [8, 9]], 64)[0]


def test_socket_streamed_audio(tmp_path, monkeypatch):
    import threading

    from starlette.testclient import TestClient

    from trio_engine.api import create_app
    from trio_engine.server import Server

    live_checkpoint(tmp_path, "t1t2t3<so_embedding>t4")
    monkeypatch.setattr(Encoder, "bind", LiveFeed.bind)
    monkeypatch.setattr(Encoder, "step", LiveFeed.step)
    server = Server(str(tmp_path), "cpu", 32 << 20, pipeline="nemotron", recipe=START)
    prefix = threading.Event()
    computed = []
    inputs = []
    step = server.served.lm.step
    inject = server.engine.inject

    def count(steps):
        for row in steps:
            computed.extend(row.tokens)
        result = step(steps)
        prefix.set()
        return result

    def record(sid, tokens, media, **kw):
        inputs.extend(media)
        return inject(sid, tokens, media, **kw)

    monkeypatch.setattr(server.served.lm, "step", count)
    monkeypatch.setattr(server.engine, "inject", record)
    start = dict(
        type="start",
        messages=[{"role": "user", "content": [{"type": "audio"}]}],
        stream_audio=True,
        temperature=0,
        ignore_eos=True,
        max_tokens=4,
    )
    server.start()
    try:
        with TestClient(create_app(server)) as client:
            with client.websocket_connect("/v1/duplex") as ws:
                ws.send_json(start)
                assert ws.receive_json() == {"type": "audio.open", "prefix_tokens": 3, "rate": 16000}
                pcm = np.arange(-800, 800, dtype="<i2").tobytes()
                ws.send_bytes(pcm[:1024])
                assert prefix.wait(5)
                assert computed == [1, 2, 3]
                assert not inputs
                ws.send_bytes(pcm[1024:])
                ws.send_json({"type": "audio.commit"})
                assert ws.receive_json()["first_position"] == 0
                while (event := ws.receive_json())["type"] == "delta":
                    assert event["input_id"] == 0
                assert event["type"] == "done", event
                assert computed[:8] == [1, 2, 3, 28, -1, -1, 29, 4]
                assert inputs == [(("bytes", bytes(8) + pcm), 2)]
            for bad in (b"x", bytes(960002), {"type": "audio.commit"}, {"type": "cancel"}):
                with client.websocket_connect("/v1/duplex") as ws:
                    ws.send_json(start)
                    assert ws.receive_json()["type"] == "audio.open"
                    if isinstance(bad, bytes):
                        ws.send_bytes(bad)
                    else:
                        ws.send_json(bad)
                    if bad != {"type": "cancel"}:
                        assert ws.receive_json()["type"] == "error"
                    assert ws.receive()["type"] == "websocket.close"
        assert not server.held
    finally:
        server.close()


@pytest.mark.parametrize("budget", [5, 64])
def test_shared_instruction_pages(tmp_path, budget):
    checkpoint(tmp_path)
    prefix = [1, 2, 3, 4] * 8
    suffixes = [[6, 7, 5], [18, 14], [9], [12, 17, 3, 10], [14, 15]]
    expected = generate(tmp_path, [prefix + end for end in suffixes], 64)
    with Engine(START, "cpu", memory=32 << 20) as engine:
        engine.add(LiveFeed())
        lm = Nemotron(tmp_path, budget)
        engine.add(lm)
        steps = {}
        events = {}
        step = lm.step

        def record(rows):
            for row in rows:
                steps.setdefault(row.session, []).append(row)
                assert not set(row.restore).intersection(row.state)
            return step(rows)

        lm.step = record

        def submit(prompt, hit):
            acc = []
            sid = engine.open(
                pipeline.llm("lm", "encoder", buffer=128),
                {"lm": ("tokens", [])},
                {"lm": {"max_new": 4, "eos": [], "temperature": 0.0}},
                on_event=acc.append,
            )
            events[sid] = acc
            assert engine.start_live(sid, prompt, [], limit=128, prefix=32) == hit
            return sid

        def drain():
            while engine.step():
                pass

        def output(sid):
            return [e[5][1][0] for e in events[sid] if e[0] == "output"]

        first = submit(prefix + suffixes[0], 0)
        drain()
        assert output(first) == expected[0]
        # A reader can disappear before its first step. Two other branches
        # can resume together, including a single-token suffix.
        engine.abort(submit(prefix + [3], 32))
        left, right = [submit(prefix + end, 32) for end in suffixes[1:3]]
        drain()
        assert [output(left), output(right)] == expected[1:3]
        for sid in (left, right):
            row = steps[sid][0]
            assert row.start == 32 and row.restore
            assert row.pages[:2] == steps[first][-1].pages[:2]
            assert not any(r.restore for r in steps[sid][1:])
        # A one-token change in the final block must invalidate the recurrent state.
        changed = prefix[:-1] + [7, 4]
        another = submit(prefix + suffixes[3], 32)
        different = submit(changed, 0)
        drain()
        assert output(another) == expected[3]
        assert output(different) == generate(tmp_path, [changed], 64)[0]
        cold = submit(prefix + suffixes[4], 0)
        drain()
        assert output(cold) == expected[4]


@pytest.mark.parametrize("length", [1, 3])
def test_restore_mixed_scan(tmp_path, length):
    from types import SimpleNamespace

    from trio_engine.models.nemotron import mixed_scan, mixer_groups

    layer = tiny_mixer(tmp_path)
    rng = torch.Generator().manual_seed(71)
    pages = torch.randn(2, 2, 52, generator=rng)
    before = pages.clone()
    steps = [
        SimpleNamespace(tokens=[1] * length, start=16, restore=[0], state=[1]),
        SimpleNamespace(tokens=[2] * length, start=16, restore=[0], state=[2]),
        SimpleNamespace(tokens=[3] * length, start=32, restore=[], state=[3]),
    ]
    projected = torch.randn(3 * length, 24, generator=rng)
    expected = torch.stack([before[0, 0], before[0, 0], before[1, 1]])
    reference = torch.cat([layer(x, p) for x, p in zip(projected.split(length), expected, strict=True)])
    actual = mixed_scan(layer, projected, pages, list(mixer_groups(pages, steps)), 0)
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(pages.flatten(0, 1)[1:], expected)
    assert torch.equal(pages[0, 0], before[0, 0])


def test_live_instruction_cache(tmp_path, monkeypatch):
    from starlette.testclient import TestClient

    from trio_engine.api import create_app
    from trio_engine.server import Server

    live_checkpoint(
        tmp_path, "{{ messages[0].content }}{% if messages|length > 1 %}{{ messages[1].content }}{% endif %}"
    )
    monkeypatch.setattr(Encoder, "bind", LiveFeed.bind)
    monkeypatch.setattr(Encoder, "step", LiveFeed.step)
    server = Server(str(tmp_path), "cpu", 32 << 20, pipeline="nemotron", recipe=START)
    server.start()
    try:
        with TestClient(create_app(server)) as client:

            def turn(system, user, expected, audio=False):
                with client.websocket_connect("/v1/duplex") as ws:
                    ws.send_json(
                        {
                            "type": "start",
                            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                            "temperature": 0,
                            "max_tokens": 4,
                            "ignore_eos": True,
                            "stream_audio": audio,
                            "cache_system": expected is not None,
                        }
                    )
                    if audio:
                        assert ws.receive_json()["type"] == "audio.open"
                        ws.send_bytes(bytes(3200))
                        ws.send_json({"type": "audio.commit"})
                    event = ws.receive_json()
                    assert event["type"] == "input.accepted", event
                    assert event.get("reused_tokens") == expected
                    while (event := ws.receive_json())["type"] == "delta":
                        pass
                    assert event["type"] == "done"

            base = "t1t2" * 17
            turn(base, "t4", None)
            turn(base, "t4", 0)
            turn(base, "<so_embedding>t5", 32, True)
            turn(base, "t6", 32)
            turn("t7" + base, "t6", 0)
            turn("t1", "t3" * 70, 0)
            turn("t1", "t3" * 70, 0)
        assert not server.held
    finally:
        server.close()


def test_replace_image_at_audio_commit(tmp_path, monkeypatch):
    import base64
    import io
    import threading

    from PIL import Image
    from starlette.testclient import TestClient

    from trio_engine.api import create_app
    from trio_engine.server import Server

    def image(width, red):
        out = io.BytesIO()
        Image.new("RGB", (width, 32), (red, 0, 0)).save(out, format="PNG")
        return {"url": "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()}

    live_checkpoint(
        tmp_path, "{{ messages[0].content }}{% if messages|length > 1 %}t3<image><so_embedding>t4{% endif %}"
    )
    monkeypatch.setattr(Encoder, "bind", LiveFeed.bind)
    monkeypatch.setattr(Encoder, "step", LiveFeed.step)
    monkeypatch.setattr(Encoder, "fit", lambda self, h, w: (h, w))
    server = Server(str(tmp_path), "cpu", 32 << 20, pipeline="nemotron", recipe=START)
    step, start = server.served.lm.step, server.engine.start_live
    admitted = []
    ready = threading.Event()

    def capture(sid, tokens, media, **kw):
        admitted.append((sid, tokens, media))
        return start(sid, tokens, media, **kw)

    def compute(steps):
        result = step(steps)
        if any(-1 in row.tokens for row in steps):
            ready.set()
        return result

    monkeypatch.setattr(server.served.lm, "step", compute)
    monkeypatch.setattr(server.engine, "start_live", capture)
    pcm = np.arange(-800, 800, dtype="<i2").tobytes()
    system = "t1t2" * 17
    server.start()
    try:
        with TestClient(create_app(server)) as client:

            def turn(initial, defer=False, **update):
                with client.websocket_connect("/v1/duplex") as ws:
                    ready.clear()
                    parts = [{"type": "image_url", "image_url": initial}, {"type": "audio"}]
                    ws.send_json(
                        dict(
                            type="start",
                            messages=[dict(role="system", content=system), dict(role="user", content=parts)],
                            stream_audio=True,
                            defer_image=defer,
                            cache_system=True,
                            temperature=0,
                            ignore_eos=True,
                            max_tokens=4,
                        )
                    )
                    opened = ws.receive_json()
                    assert opened["replace_image"] is True
                    assert opened.get("image_deferred", False) == defer
                    ws.send_bytes(pcm[:1024])
                    if not defer:
                        assert ready.wait(5)
                    ws.send_bytes(pcm[1024:])
                    ws.send_json({"type": "audio.commit", **update})
                    first = ws.receive_json()
                    if first["type"] == "error":
                        return first
                    assert first["first_position"] == 0 and first["reused_tokens"] == 32
                    assert first.get("image_replaced", False) == bool(update)
                    result = []
                    while (event := ws.receive_json())["type"] == "delta":
                        result.append(event)
                    assert event["type"] == "done"
                    return result

            old, latest = image(32, 5), image(64, 80)
            result = turn(old, image_url=latest)
            assert len(admitted) == 2
            before, after = admitted
            assert before[0] != after[0]
            assert after[1] == [1, 2] * 17 + [3, 19, -1, -1, 20, 28, -1, -1, 29, 4]
            pixels, audio = after[2]
            assert pixels[0][1][8:] == bytes([80, 0, 0]) * (64 * 32)
            assert audio == (("bytes", bytes(8) + pcm), 2)
            assert turn(latest) == result
            assert len(admitted) == 3
            assert turn(old, defer=True, image_url=latest) == result
            assert len(admitted) == 4 and admitted[-1][1:] == ([1, 2] * 17 + [3], [])
            assert turn(latest, defer=True) == result
            assert len(admitted) == 5
            assert turn(old, image_url={})["type"] == "error"
        assert not server.held
    finally:
        server.close()


@pytest.mark.parametrize("mode", ["default", "finish", "budget", "cancel"])
def test_live_eos_boundary(tmp_path, monkeypatch, mode):
    from starlette.testclient import TestClient

    from trio_engine.api import create_app
    from trio_engine.server import Server

    live_checkpoint(tmp_path, "t1t2t3")
    monkeypatch.setattr(Encoder, "bind", lambda self, b: None)
    server = Server(str(tmp_path), "cpu", 32 << 20, pipeline="nemotron", recipe=START)
    server.served.eos = list(range(32))
    calls = []
    step = server.served.lm.step

    def record(steps):
        calls.extend(list(s.tokens) for s in steps)
        return step(steps)

    server.served.lm.step = record
    server.start()
    try:
        with TestClient(create_app(server)) as client, client.websocket_connect("/v1/duplex") as ws:
            req = {"type": "start", "messages": [], "temperature": 0, "max_tokens": 2 if mode == "budget" else 4}
            if mode != "default":
                req["pause_on_eos"] = True
            ws.send_json(req)
            admitted = ws.receive_json()
            assert admitted["first_position"] == 0
            if mode == "default":
                assert "pause_on_eos" not in admitted
                assert ws.receive_json()["type"] == "done"
            else:
                assert admitted["pause_on_eos"] is True
                assert ws.receive_json() == {"type": "paused", "position": 0, "input_id": 0}
                if mode == "cancel":
                    ws.send_json({"type": "cancel"})
                    assert ws.receive()["type"] == "websocket.close"
                else:
                    ws.send_json({"type": "append", "input_id": 1, "content": [{"type": "text", "text": "t4"}]})
                    assert ws.receive_json() == {"type": "input.accepted", "input_id": 1, "first_position": 1}
                    if mode == "finish":
                        assert ws.receive_json() == {"type": "paused", "position": 1, "input_id": 1}
                        ws.send_json({"type": "finish", "input_id": 1})
                    assert ws.receive_json() == {"type": "done", "finish_reason": "stop", "input_id": 1}
                    assert len(calls) == 2 and calls[0] == [1, 2, 3] and len(calls[1]) == 2 and calls[1][-1] == 4
        assert not server.held
    finally:
        server.close()


def test_live_image_budget(tmp_path, monkeypatch):
    import base64
    import io

    from PIL import Image
    from starlette.testclient import TestClient

    from trio_engine.api import _image, create_app
    from trio_engine.server import Server

    live_checkpoint(tmp_path, "t1t2t3")
    monkeypatch.setattr(Encoder, "bind", LiveFeed.bind)
    monkeypatch.setattr(Encoder, "step", LiveFeed.step)
    server = Server(str(tmp_path), "cpu", 32 << 20, pipeline="nemotron", recipe=START)
    server.served.eos = list(range(32))
    got = []
    step = server.served.lm.step

    def record(rows):
        got.extend((len(r.embeds), list(r.tokens)) for r in rows)
        return step(rows)

    server.served.lm.step = record
    stream = io.BytesIO()
    Image.new("RGB", (640, 400), "white").save(stream, "PNG")
    url = "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()
    server.start()
    try:
        encoder = server.served.encoder
        assert encoder.fit(400, 640) == (416, 608)
        for budget in (64, 128, 256):
            for h, w in ((400, 640), (200, 200), (20, 80), (80, 20), (99, 81)):
                x, y = encoder.fit(h, w, max_patches=budget)
                assert x % 32 == y % 32 == 0
                assert 0 < x * y <= budget * 1024
        for invalid in (None, -1, 0, 32, 257, True, 64.0, "64", {}):
            with pytest.raises(ValueError, match="budget"):
                _image(server, {"url": url, "max_patches": invalid})
        with TestClient(create_app(server)) as client, client.websocket_connect("/v1/duplex") as ws:
            ws.send_json(
                {
                    "type": "start",
                    "messages": [],
                    "pause_on_eos": True,
                    "image_patch_budgets": True,
                    "temperature": 0,
                    "max_tokens": 2,
                }
            )
            assert ws.receive_json()["image_patch_budgets"] == [64, 128, 256]
            assert ws.receive_json()["type"] == "paused"
            image = {"type": "image_url", "image_url": {"url": url, "max_patches": 64}}
            ws.send_json({"type": "append", "input_id": 1, "content": [image]})
            assert ws.receive_json()["type"] == "input.accepted"
            assert ws.receive_json()["type"] == "done"
            assert len(got) == 2
            assert got[1][0] == 60 and got[1][1][1:] == [19] + [-1] * 60 + [20]
    finally:
        server.close()


@pytest.mark.parametrize("in_flight", [False, True])
def test_live_pause_retains_hybrid_state(tmp_path, in_flight):
    """Cut a decode, prefill without sampling, then continue on the same pages."""
    checkpoint(tmp_path)
    events = []
    with Engine(START, "cpu", memory=32 << 20) as engine:
        engine.add(LiveFeed())
        lm = Nemotron(tmp_path, 64)
        engine.add(lm)
        sid = engine.open(
            pipeline.llm("lm", "encoder", buffer=128),
            {"lm": ("tokens", [])},
            {"lm": {"max_new": 4, "eos": [], "temperature": 0.0}},
            on_event=events.append,
        )

        def hold():
            assert engine.inject(sid, [], [], limit=128, prefill_only=True) == 1
            assert engine.inject(sid, [4, 5], [], limit=128, prefill_only=True) == 1

        def outputs():
            return [e[5][1][0] for e in events if e[0] == "output"]

        with pytest.raises(ValueError):
            engine.inject(sid, [], [], limit=128, prefill_only=True)
        assert engine.inject(sid, [1, 2, 3], [], limit=128) == 0
        step = lm.step

        def pause(rows):
            lm.step = step
            hold()
            return step(rows)

        if in_flight:
            lm.step = pause
        while not outputs():
            assert engine.step()
        if not in_flight:
            hold()
        while engine.step():
            pass
        assert len(outputs()) == 1
        assert engine.inject(sid, [6], [], limit=128) == 1
        while engine.step():
            pass
    first, *rest = outputs()
    assert rest == generate(tmp_path, [[1, 2, 3, first, 4, 5, 6]], 64)[0][:3]


def test_retained_speech_and_images(tmp_path, monkeypatch):
    import base64
    import io
    import threading

    from PIL import Image
    from starlette.testclient import TestClient

    from trio_engine.api import create_app
    from trio_engine.server import Server

    live_checkpoint(tmp_path, "t1t2t3<so_embedding>t4")
    monkeypatch.setattr(Encoder, "bind", LiveFeed.bind)
    monkeypatch.setattr(Encoder, "step", LiveFeed.step)
    server = Server(str(tmp_path), "cpu", 32 << 20, pipeline="nemotron", recipe=START)
    server.served.eos = list(range(32))
    sessions, computed = set(), []
    step = server.served.lm.step
    heard = threading.Event()

    def record(rows):
        for row in rows:
            sessions.add(row.session)
            computed.extend(row.tokens)
        if computed and computed[-1] == 29:
            heard.set()
        return step(rows)

    server.served.lm.step = record
    stream = io.BytesIO()
    Image.new("RGB", (32, 32), "blue").save(stream, "PNG")
    url = "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()
    start = dict(type="start", messages=[], stream_audio=True, pause_on_eos=True, retain=True, max_tokens=5)
    parts = [{"type": "text", "text": "t5"}, {"type": "audio"}, {"type": "text", "text": "t6"}]
    server.start()
    try:
        with TestClient(create_app(server)) as client:
            with client.websocket_connect("/v1/duplex") as ws:
                ws.send_json(start)
                opened = ws.receive_json()
                assert opened["retain"] and opened["input_id"] == 0
                assert opened["audio_flush"] and opened["audio_images"] == 12
                ws.send_bytes(bytes(20480))
                ws.send_json({"type": "audio.image", "image_url": {"url": url, "max_patches": 64}})
                ws.send_json({"type": "audio.flush"})
                assert heard.wait(5)
                prefix = [1, 2, 3, 19] + [-1] * 64 + [20, 28] + [-1] * 8 + [29]
                assert computed == prefix
                ws.send_json({"type": "audio.commit"})
                admitted = ws.receive_json()
                assert admitted["context_limit"] == 128
                assert admitted["context_used"] == len(prefix) + 1
                assert admitted["output_remaining"] == 5
                assert admitted["context_remaining"] == 128 - len(prefix) - 1 - 5
                assert ws.receive_json() == {"type": "paused", "input_id": 0, "position": 0}
                ws.send_json({"type": "interrupt", "input_id": 0})
                assert ws.receive_json() == {
                    "type": "interrupted",
                    "input_id": 0,
                    "needs_eos": False,
                    "first_position": 1,
                }
                ws.send_json({"type": "append", "input_id": 1, "stream_audio": True, "content": parts})
                assert ws.receive_json()["input_id"] == 1
                ws.send_bytes(bytes(3200))
                ws.send_json({"type": "audio.commit"})
                admitted = ws.receive_json()
                assert (admitted["input_id"], admitted["first_position"]) == (1, 1)
                assert admitted["context_used"] == len(prefix) + 8
                assert admitted["output_remaining"] == 4
                assert ws.receive_json() == {"type": "paused", "input_id": 1, "position": 1}
                ws.send_json({"type": "append", "input_id": 2, "content": [{"type": "text", "text": "t7"}]})
                assert ws.receive_json()["first_position"] == 2
                assert ws.receive_json() == {"type": "paused", "input_id": 2, "position": 2}
                ws.send_json({"type": "finish", "input_id": 2})
                assert ws.receive_json()["type"] == "done"
            assert len(sessions) == 1
            assert computed[: len(prefix) + 1] == prefix + [4]
            assert computed[len(prefix) + 2 : -2] == [5, 28, -1, -1, 29, 6]
            assert computed[-1] == 7
            for bad in ({"type": "audio.flush"}, {"type": "audio.commit", "image_url": {"url": url}}):
                with client.websocket_connect("/v1/duplex") as ws:
                    ws.send_json(start)
                    assert ws.receive_json()["type"] == "audio.open"
                    ws.send_bytes(bytes(3200))
                    ws.send_json(bad)
                    assert ws.receive_json()["type"] == "error"
            assert not server.held
    finally:
        server.close()


def test_retained_interrupt_in_flight(tmp_path, monkeypatch):
    """No queued token of the cut answer can be decoded into the next one."""
    import threading

    from starlette.testclient import TestClient

    from trio_engine.api import create_app
    from trio_engine.server import Server

    live_checkpoint(tmp_path, "t1t2t3")
    monkeypatch.setattr(Encoder, "bind", LiveFeed.bind)
    monkeypatch.setattr(Encoder, "step", LiveFeed.step)
    server = Server(str(tmp_path), "cpu", 32 << 20, pipeline="nemotron", recipe=START)
    # Use an unreachable stop to keep the engine sampling while the interrupt arrives.
    server.served.eos = [99]
    step = server.served.lm.step
    inject = server.engine.inject
    launched = threading.Event()
    interrupted = threading.Event()
    computed = []
    sessions = set()

    def hold(rows):
        for row in rows:
            computed.extend(row.tokens)
            sessions.add(row.session)
        if not launched.is_set():
            launched.set()
            assert interrupted.wait(5)
        return step(rows)

    def cut(sid, tokens, *args, **kwargs):
        first = inject(sid, tokens, *args, **kwargs)
        if not tokens:
            interrupted.set()
        return first

    server.served.lm.step = hold
    server.engine.inject = cut
    server.start()
    try:
        with TestClient(create_app(server)) as client, client.websocket_connect("/v1/duplex") as ws:
            ws.send_json(dict(type="start", messages=[], temperature=0, max_tokens=4, pause_on_eos=True, retain=True))
            assert ws.receive_json()["input_id"] == 0
            assert launched.wait(5)
            ws.send_json({"type": "interrupt", "input_id": 0})
            assert ws.receive_json() == {"type": "interrupted", "input_id": 0, "first_position": 1, "needs_eos": True}
            ws.send_json(dict(type="append", input_id=1, prefill_only=True, content=[{"type": "text", "text": "t4"}]))
            ack = ws.receive_json()
            assert ack["prefill_only"] and ack["first_position"] == 1
            ws.send_json(
                {
                    "type": "append",
                    "input_id": 2,
                    "stream_audio": True,
                    "content": [{"type": "text", "text": "t5"}, {"type": "audio"}, {"type": "text", "text": "t6"}],
                }
            )
            assert ws.receive_json()["type"] == "audio.open"
            ws.send_bytes(bytes(3200))
            ws.send_json({"type": "audio.commit"})
            assert ws.receive_json()["first_position"] == 1
            while (event := ws.receive_json())["type"] == "delta":
                assert event["input_id"] == 2 and event["position"] > 0
            assert event == {"type": "done", "input_id": 2, "finish_reason": "length"}
            assert computed[:3] == [1, 2, 3] and computed[4:11] == [4, 5, 28, -1, -1, 29, 6]
            assert len(sessions) == 1
        assert not server.held
    finally:
        interrupted.set()
        server.close()


def test_retained_observations_before_and_between_answers(tmp_path, monkeypatch):
    """The LM computes each silent frame before any request to sample."""
    import base64
    import io
    import threading

    from PIL import Image
    from starlette.testclient import TestClient

    from trio_engine.api import create_app
    from trio_engine.server import Server

    live_checkpoint(
        tmp_path, "t1{% if messages|length > 1 %}t2<image>t3{% endif %}{% if add_generation_prompt %}t9{% endif %}"
    )
    monkeypatch.setattr(Encoder, "bind", LiveFeed.bind)
    monkeypatch.setattr(Encoder, "step", LiveFeed.step)
    monkeypatch.setattr(Encoder, "fit", lambda *args: (32, 32))
    server = Server(str(tmp_path), "cpu", 32 << 20, pipeline="nemotron", recipe=START)
    server.served.eos = list(range(32))
    sessions, computed, samples = set(), [], []
    step = server.served.lm.step
    reached = {n: threading.Event() for n in (6, 10, 21)}

    def record(rows):
        for row in rows:
            sessions.add(row.session)
            computed.extend(row.tokens)
            if row.sample:
                samples.append(len(computed))
        result = step(rows)
        if len(computed) in reached:
            reached[len(computed)].set()
        return result

    server.served.lm.step = record
    stream = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(stream, "PNG")
    url = "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()
    image = {"type": "image_url", "image_url": {"url": url}}
    messages = [{"role": "system", "content": "t1"}, {"role": "user", "content": [image]}]
    start = dict(
        type="start",
        messages=messages,
        prefill_only=True,
        pause_on_eos=True,
        retain=True,
        cache_system=True,
        temperature=0,
        max_tokens=5,
    )

    def observation(ws, message, n, pos):
        ws.send_json(message)
        ack = ws.receive_json()
        assert ack["type"] == "input.accepted" and ack["prefill_only"] and ack["retain"]
        assert ack["input_id"] == message.get("input_id", 0) and ack["first_position"] == pos
        assert ack["context_used"] == n and ack["output_remaining"] == 5 - pos
        assert reached[n].wait(5)
        assert len(samples) == pos

    server.start()
    try:
        with TestClient(create_app(server)) as client:
            with client.websocket_connect("/v1/duplex") as ws:
                observation(ws, start, 6, 0)
                observation(
                    ws,
                    dict(type="append", input_id=1, prefill_only=True, content=[{"type": "text", "text": "t4"}, image]),
                    10,
                    0,
                )
                assert computed == [1, 2, 19, -1, 20, 3, 4, 19, -1, 20]
                ws.send_json({"type": "interrupt", "input_id": 1})
                assert ws.receive_json() == {
                    "type": "interrupted",
                    "first_position": 0,
                    "needs_eos": False,
                    "input_id": 1,
                }
                parts = [{"type": "text", "text": "t5"}, {"type": "audio"}, {"type": "text", "text": "t6"}]
                ws.send_json(dict(type="append", input_id=2, stream_audio=True, content=parts))
                assert ws.receive_json()["type"] == "audio.open"
                ws.send_bytes(bytes(3200))
                ws.send_json({"type": "audio.commit"})
                assert ws.receive_json()["first_position"] == 0
                assert ws.receive_json() == {"type": "paused", "position": 0, "input_id": 2}
                observation(
                    ws,
                    dict(type="append", input_id=3, prefill_only=True, content=[{"type": "text", "text": "t7"}, image]),
                    21,
                    1,
                )
                assert computed[10:16] == [5, 28, -1, -1, 29, 6]
                assert computed[17:] == [7, 19, -1, 20]
                ws.send_json(dict(type="append", input_id=4, content=[{"type": "text", "text": "t8"}]))
                assert ws.receive_json()["first_position"] == 1
                assert ws.receive_json() == {"type": "paused", "position": 1, "input_id": 4}
                ws.send_json({"type": "finish", "input_id": 4})
                assert ws.receive_json()["type"] == "done"
            assert samples == [16, 22] and len(sessions) == 1
            for bad in (dict(retain=False), dict(stream_audio=True), dict(prefill_only="true")):
                with client.websocket_connect("/v1/duplex") as ws:
                    ws.send_json(start | bad)
                    assert ws.receive_json()["type"] == "error"
            assert not server.held
    finally:
        server.close()
