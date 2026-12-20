"""The Qwen3-Omni thinker with sound and pictures against transformers."""

import pytest
import torch

from support.qwen3_omni import chat, multimodal
from trio_engine import pipeline
from trio_engine.engine import Engine, chunk_for
from trio_engine.models.qwen3_omni import Encoder, ThinkerOnly
from trio_engine.recipe import START


def inputs(path, samples):
    from PIL import Image
    from transformers import WhisperFeatureExtractor
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil

    clip = torch.randn(samples).numpy()
    rgb = torch.randint(0, 256, (96, 128, 3), dtype=torch.uint8).numpy()
    feat = WhisperFeatureExtractor.from_pretrained(path)(
        clip, sampling_rate=16000, padding="max_length", return_attention_mask=True, return_tensors="pt"
    )
    image = Qwen2VLImageProcessorPil.from_pretrained(path)(images=[Image.fromarray(rgb)], return_tensors="pt")
    return (
        clip,
        rgb,
        dict(
            input_features=feat.input_features,
            feature_attention_mask=feat.attention_mask,
            pixel_values=image.pixel_values,
            image_grid_thw=image.image_grid_thw,
        ),
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("chunk,samples", [(128, 17040), (7, 3200)])
def test_mixed_prompt(tmp_path, device, chunk, samples):
    """The image spans a chunk boundary, and the clip may cross the 100-mel-frame window."""
    model = multimodal(tmp_path, head_dim=16)
    clip, rgb, extra = inputs(tmp_path, samples)
    enc = Encoder(str(tmp_path), dtype=torch.float32)
    lm = ThinkerOnly(str(tmp_path), dtype=torch.float32, max_num_batched_tokens=chunk, max_batch_size=4)
    media = [enc.image(rgb), enc.clip(clip)]
    assert media[0].tokens == 12
    assert media[1].tokens == (14 if samples == 17040 else 3)
    prompt = chat(("user", [17, 253, *([251] * 12), 248, 42, 254, *([250] * media[1].tokens), 249, 9]))
    with torch.no_grad():
        ref = model.thinker.generate(input_ids=torch.tensor([prompt]), max_new_tokens=6, do_sample=False, **extra)
    wanted = ref[0, len(prompt) :].tolist()
    engine = Engine(START, device, memory=64 << 20, chunk_bytes=chunk_for([enc, lm]))
    for stepper in (enc, lm):
        engine.add(stepper)
    assert lm.manifest.emit == 0
    events = []
    engine.open(
        pipeline.llm("thinker", "encoder"),
        {"thinker": ("tokens", [-1 if token in (250, 251) else token for token in prompt])},
        {"thinker": {"max_new": 6, "temperature": 0.0}},
        conds={"thinker": ("tokens", [3, 4])},
        inputs={"media": [(("bytes", m.payload), m.tokens) for m in media]},
        on_event=events.append,
    )
    while engine.step():
        pass
    assert events[-1][0] == "finished", events[-1]
    assert [e[5][1][0] for e in events if e[0] == "output"] == wanted
