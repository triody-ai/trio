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
