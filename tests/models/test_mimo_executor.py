"""CPU contract tests for Trio's optional V1 MXFP4 execution path."""

import asyncio
import base64
import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from trio_engine.models.mimo_executor import MimoExecutor


def delta(text, ids, finish=None, cached=128):
    output = SimpleNamespace(text=text, token_ids=ids, finish_reason=finish)
    return SimpleNamespace(prompt_token_ids=range(153), num_cached_tokens=cached, outputs=[output])


class Engine:
    def __init__(self):
        self.renderer = self
        self.closed = []
        self.stopped = False
        self.started = asyncio.Event()

    async def render_cmpl_async(self, messages):
        (self.inputs,) = messages
        return [{"type": "multimodal"}]

    async def generate(self, rendered, params, request_id):
        self.started.set()
        self.params = params
        assert rendered == {"type": "multimodal"}
        try:
            if request_id == "waiting":
                await asyncio.Event().wait()
            if request_id == "broken":
                raise ValueError("invalid audio")
            if request_id == "dropped":
                return
            if request_id == "rejected":
                yield delta("invalid", [36], "error")
                return
            if request_id == "coalesced":
                yield delta("你好", [31, 32, params.stop_token_ids[-1]], "stop")
                return
            if params.max_tokens == 1:
                yield delta("uncommitted", [3], "length")
                return
            yield delta("你好", [31, 32])
            yield delta("", [151645], "stop")
        except (GeneratorExit, asyncio.CancelledError):
            # This is where AsyncLLM.generate aborts the worker request.
            self.closed.append(request_id)
            raise

    def shutdown(self):
        self.stopped = True


@pytest.fixture
def launch(monkeypatch, tmp_path):
    folder = tmp_path / "audio_tokenizer"
    folder.mkdir()
    for f in ("config.json", "model.safetensors"):
        (folder / f).touch()
    engine = Engine()

    def build(args):
        engine.config = args
        return engine

    modules = {
        "vllm.engine.arg_utils": dict(AsyncEngineArgs=SimpleNamespace),
        "vllm.sampling_params": dict(SamplingParams=SimpleNamespace, RequestOutputKind=SimpleNamespace(DELTA="delta")),
        "vllm.v1.engine.async_llm": dict(AsyncLLM=SimpleNamespace(from_engine_args=build)),
    }
    for name, fields in modules.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**fields))

    def create(*, tp=1, eager=True, **kwargs):
        return MimoExecutor.create(str(tmp_path), tp=tp, context=16384, memory=0.9, max_seqs=4, eager=eager, **kwargs)

    return create


def test_launch_does_not_override_mixed_checkpoint_quantization(launch, tmp_path):
    executor = launch(tp=2, eager=False, moe_backend="marlin")
    args = executor.engine.config
    assert args.tensor_parallel_size == 2
    assert args.moe_backend == "marlin"
    assert args.enable_prefix_caching and args.enable_chunked_prefill
    assert not args.enable_flashinfer_autotune
    assert args.limit_mm_per_prompt["video"] == 0
    assert args.compilation_config == {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
    assert args.cudagraph_capture_sizes == [1, 2, 4]
    assert not hasattr(args, "quantization")
    assert not hasattr(launch().engine.config, "cudagraph_capture_sizes")
    with pytest.raises(ValueError):
        launch(tp=3)
    (tmp_path / "audio_tokenizer" / "model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="audio_tokenizer"):
        launch()


def test_media_identities_delta_accounting_and_silent_warmup(launch):
    executor = launch()
    media = {"image": [Image.new("RGB", (32, 32))], "audio": [(np.zeros(4096, dtype=np.float32), 16000)]}
    ids = {"image": ["picture-hash"], "audio": ["audio-hash"]}

    async def run():
        data = executor.generate("template", media, ids, request_id="one", limit=32)
        assert [step async for step in data] == [("你好", 2), ("", 1)]
        assert executor.engine.inputs["multi_modal_data"] is media
        assert executor.engine.inputs["multi_modal_uuids"] is ids
        assert executor.engine.params.output_kind == "delta"
        stats = executor.stats["one"]
        assert stats["prompt_tokens"] == 153
        assert stats["cached_tokens"] == 128
        assert stats["generated_tokens"] == 3
        assert stats["finish_reason"] == "stop"
        assert 0 <= stats["render_ms"] <= stats["first_token_ms"] <= stats["elapsed_ms"]
        coalesced = executor.generate("template", media, ids, request_id="coalesced", limit=32)
        assert [step async for step in coalesced] == [("你好", 2), ("", 1)]
        assert executor.stats["coalesced"]["generated_tokens"] == 3
        warm = executor.generate("prefix", {}, {}, request_id="warm", limit=0, prefill_only=True)
        assert [step async for step in warm] == []
        assert executor.engine.inputs == {"prompt": "prefix"}
        assert executor.engine.params.max_tokens == 1
        assert executor.stats["warm"]["generated_tokens"] == 1
        with pytest.raises(ValueError, match="content ID"):
            await anext(executor.generate("bad", media, {"image": []}, request_id="mismatch", limit=8))
        assert not executor.engine.closed

    asyncio.run(run())
    executor.shutdown()
    assert executor.engine.stopped


def test_worker_timestamps_survive_coalescing_and_exclude_consumer_delay(launch, monkeypatch):
    executor = launch()
    # Distinct clocks. Only the engine core knows how far apart its tokens were.
    now = 5.0
    monkeypatch.setattr("trio_engine.models.mimo_executor.perf_counter", lambda: now)

    async def generate(rendered, params, request_id):
        nonlocal now
        now += 0.25
        update = delta("hi", [31, 32, 151645], "stop")
        if request_id == "with-stats":
            update.metrics = SimpleNamespace(
                queued_ts=400.0, scheduled_ts=400.015, first_token_ts=400.1, last_token_ts=400.118
            )
        yield update

    executor.engine.generate = generate

    async def run():
        nonlocal now
        for key in ("with-stats", "without-stats"):
            output = executor.generate("test", {}, {}, request_id=key, limit=5)
            assert await anext(output) == ("hi", 2)
            now += 2
            assert [item async for item in output] == [("", 1)]
            stats = executor.stats[key]
            assert stats["engine_elapsed_ms"] == 250 and stats["elapsed_ms"] == 2250
        stats = executor.stats["with-stats"]
        assert stats["engine_queue_ms"] == pytest.approx(15)
        assert stats["engine_prefill_ms"] == pytest.approx(85)
        assert stats["decode_ms"] == pytest.approx(18)
        assert "decode_ms" not in executor.stats["without-stats"]

    asyncio.run(run())


def test_early_close_cancellation_and_independent_request_ids(launch):
    executor = launch()

    def request(name):
        return executor.generate("template", {}, {}, request_id=name, limit=8)

    async def run():
        task = asyncio.create_task(anext(request("waiting")))
        await executor.engine.started.wait()
        with pytest.raises(ValueError, match="unique active"):
            await anext(request("waiting"))
        turn = request("other")
        assert await anext(turn) == ("你好", 2)
        await turn.aclose()
        assert executor.engine.closed == ["other"]
        assert executor.stats["other"]["finish_reason"] == "abort"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert executor.engine.closed == ["other", "waiting"]
        assert executor.stats["waiting"]["finish_reason"] == "abort"
        with pytest.raises(ValueError, match="invalid audio"):
            await anext(request("broken"))
        assert executor.stats["broken"]["finish_reason"] == "error"
        assert [step async for step in request("waiting2")] == [("你好", 2), ("", 1)]

    asyncio.run(run())


def test_stats_are_bounded(launch):
    executor = launch()

    async def run():
        for idx in range(280):
            turn = executor.generate("prefix", {}, {}, request_id=str(idx), limit=1)
            assert [step async for step in turn] == [("uncommitted", 1)]

    asyncio.run(run())
    assert len(executor.stats) == 256
    assert "0" not in executor.stats
    assert executor.stats["279"]["finish_reason"] == "length"


@pytest.mark.parametrize("request_id", ["dropped", "rejected"])
def test_worker_failure_cannot_finish_a_turn(launch, request_id):
    executor = launch()

    async def run():
        with pytest.raises(RuntimeError, match="MiMo worker ended"):
            await anext(executor.generate("template", {}, {}, request_id=request_id, limit=8))
        assert executor.stats[request_id]["finish_reason"] == "error"

    asyncio.run(run())


@pytest.mark.skipif(not os.getenv("TRIO_MIMO"), reason="Set TRIO_MIMO to a MiMo-V2.6-Flash-RL snapshot")
def test_live_media_positions_match_the_v1_processor():
    """Requires only config.json and tokenizer.json. No CUDA device or model download."""
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast
    from vllm.transformers_utils.processors.mimo_v2_omni import MiMoOmniProcessor

    from trio_engine.models.mimo_input import ANSWER, AUDIO, END, IMAGE, Prompt, picture, sound

    folder = Path(os.environ["TRIO_MIMO"])
    config = SimpleNamespace(**json.loads((folder / "config.json").read_text()))
    tokenizer_json = str(folder / "tokenizer.json")
    raw = Tokenizer.from_file(tokenizer_json)
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_json, pad_token="<|endoftext|>", eos_token=END)
    processor = MiMoOmniProcessor.from_hf_config(tokenizer, config)
    prompt = Prompt("<|im_start|>system\n测试" + END)
    images, clips = [], []
    for size, samples in [((1024, 662), 16000), ((960, 640), 24000), ((800, 480), 32000), ((288, 288), 1024)]:
        buffer = io.BytesIO()
        Image.new("RGB", size, "green").save(buffer, "JPEG")
        frame = picture({"url": "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()})
        audio = sound(bytes(2 * samples))
        prompt += Prompt("<|im_start|>user\n" + IMAGE + "请回答" + AUDIO + END + ANSWER, (frame, audio))
        images.append(frame.value)
        # The V1 input parser resamples the 16 kHz mono zeros to 24 kHz.
        clips.append(np.zeros(samples * 3 // 2, dtype=np.float32))
        reference = processor(text=prompt.text, images=images, audio=clips, return_tensors="pt")["input_ids"][0]
        expected = []
        items = iter(prompt.items)
        for token in raw.encode(prompt.text, add_special_tokens=False).ids:
            n = next(items).positions if token in (config.image_token_id, config.audio_token_id) else 1
            expected.extend([token] * n)
        assert len(reference) == prompt.size(raw)
        assert reference.tolist() == expected
        prompt += Prompt("收到！" + END)
