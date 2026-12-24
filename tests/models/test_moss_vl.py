"""Small CPU oracles for streaming MOSS-VL. No checkpoint or remote code needed."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from trio_engine.models.moss_vl import Decoder, MossVL, Segment, image_layout, positions
from trio_engine.moss import Stream


def test_positions():
    text, vision, end = positions(5, 11, 2, 2, 3)
    assert text.tolist() == [[[11, 12, 16, 17, 18]]] * 3
    assert vision[:, 0].tolist() == [[13] * 6 + [16], [13, 13, 13, 14, 14, 14, 16], [13, 14, 15] * 2 + [16]]
    tail, empty, end = positions(1, end, None, 0, 0)
    assert tail.tolist() == [[[19]]] * 3 and empty is None and end == 20


@pytest.mark.parametrize("size,marker", [(1, 0), (4, 2), (5, 3), (8, 6), (11, 9), (12, 10), (17, 0)])
def test_grouped_attention_reads_only_visible_keys(size, marker):
    torch.manual_seed(5)
    dim = 8
    decoder = Decoder(torch.device("cpu"))
    module = SimpleNamespace(
        head_dim=dim,
        q_proj=nn.Identity(),
        q_norm=nn.RMSNorm(dim, eps=1e-6),
        k_norm=nn.RMSNorm(dim, eps=1e-6),
        k_proj=nn.Linear(32, 16),
        v_proj=nn.Linear(32, 16),
        o_proj=nn.Identity(),
    )
    module.q_norm.variance_epsilon = module.k_norm.variance_epsilon = 1e-6
    hidden, source = torch.randn(size, 32), torch.randn(6, 32)
    cache = torch.full((2, 12, 2, dim), float("nan"))
    lengths = torch.where(torch.arange(size) < marker, 2, 6)
    layout = image_layout(lengths, marker, torch.arange(size + 1), torch.zeros(size, 1, dtype=torch.long))

    def angles(n):
        phase = torch.randn(n, 1, dim)
        return phase.cos(), phase.sin()

    q_angles, k_angles = angles(size), angles(6)

    def heads(x, norm=None, angles=None):
        x = x.reshape(len(x), -1, dim)
        if angles:
            x = norm(x)
            x = x * angles[0] + torch.cat((-x[..., 4:], x[..., :4]), -1) * angles[1]
        return x.transpose(0, 1).repeat_interleave(4 // x.shape[1], dim=0)

    ref = F.scaled_dot_product_attention(
        heads(hidden, module.q_norm, q_angles),
        heads(module.k_proj(source), module.k_norm, k_angles),
        heads(module.v_proj(source)),
        attn_mask=torch.arange(6) < lengths[:, None],
    )
    with torch.no_grad():
        actual = decoder.attention(module, hidden, source, cache, torch.arange(6), q_angles, k_angles, layout)
        cached = decoder.attention(module, hidden, None, cache, None, q_angles, None, layout)
    torch.testing.assert_close(actual, ref.transpose(0, 1).flatten(1))
    torch.testing.assert_close(cached, actual)


class Toy(MossVL):
    def __init__(self):
        self.model = nn.Module()
        self.model.lm_head = nn.Linear(1, 8)
        rotary = SimpleNamespace(rope_init_fn=lambda *args: (torch.ones(2), 1))
        self.model.model = SimpleNamespace(language_model=SimpleNamespace(rotary_emb=rotary))
        self.model.config = SimpleNamespace(
            text_config=SimpleNamespace(
                num_hidden_layers=2, cross_attention_layers=[1], head_dim=4, num_key_value_heads=1
            )
        )
        self.tokenizer = SimpleNamespace(encode=lambda s, **kw: [2, 3, 4] if "image_pad" in s else [1])
        self.processor = lambda **kw: {"pixel_values": torch.zeros(16, 8), "image_grid_thw": torch.tensor([[1, 4, 4]])}
        self.image, self.merge, self.silence, self.exclude = 3, 2, 7, None
        self.text, self.vision, self.graphs = 64, 10, False
        self.trace = []

    def begin(self, system, question):
        return Segment([1])

    def encode(self, pixels, grid):
        return torch.zeros((5, 8))

    def forward(self, ids, positions, offsets, features=None, spatial=None):
        self.trace.append((ids.tolist(), offsets.tolist()))
        token = 5 if features is not None else self.silence
        return torch.eye(8)[token : token + 1]


def test_stream_accepts_a_frame_mid_reply_and_restarts_cleanly():
    from PIL import Image

    model = Toy()
    stream = Stream(model, device="cpu", memory=32 << 20)
    image = Image.new("RGB", (64, 64))
    assert stream.start("s", "q") == 7
    with pytest.raises(ValueError, match="waiting"):
        stream.step()
    with pytest.raises(ValueError, match="timestamp"):
        stream.step(image, timestamp=float("nan"))
    assert stream.step(image, timestamp=1) == 5
    with pytest.raises(ValueError, match="backwards"):
        stream.step(image, timestamp=0)
    assert stream.step(image, timestamp=1.1) == 5
    assert stream.step() == 7
    assert model.trace == [([1], [0, 0, 0]), ([7, 2, 3, 4], [1, 0, 2]), ([5, 2, 3, 4], [5, 5, 2]), ([5], [9, 10, 0])]
    with pytest.raises(RuntimeError, match="cache full"):
        stream.step(image, timestamp=2)
    assert stream.start("s", "q") == 7
    assert model.trace[-1] == ([1], [0, 0, 0])
    stream.close()


def test_frame_carries_a_simultaneous_prompt():
    from PIL import Image

    model = Toy()
    model.tokenizer.encode = lambda text, **kwargs: [text]
    segment = model.prepare(Image.new("RGB", (64, 64)), 2.47, "Subtitle: hello")
    assert segment.grid == (4, 4)
    assert segment.ids == [
        "<|im_end|>\n<|im_start|>user\nSubtitle: hello<|im_end|>\n<|im_start|>assistant\n<|silence|>"
        "<|vision_start|><|time_start|>2.5 seconds<|time_end|><|image_pad|><|vision_end|>"
    ]
