"""What a test of any layer may ask for by name."""

import pytest


def pytest_collection_modifyitems(config, items):
    """A test marked `gpu` needs a CUDA device: where there is none it is skipped, so `pytest` alone runs anywhere."""
    import torch

    if torch.cuda.is_available():
        return
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(pytest.mark.skip(reason="needs a CUDA device"))


@pytest.fixture(scope="module")
def calls(tmp_path_factory):
    """A server that holds two calls, and a client of it."""
    pytest.importorskip("moshi")  # asked for here and not above: a machine without it skips the calls, not the suite
    from support.calls import Heard, Said, server_of
    from support.moshi import CARD, checkpoint, tiny_lm, voice
    from trio_engine.models import moshi as pp

    path = tmp_path_factory.mktemp("personaplex")
    with pytest.MonkeyPatch.context() as patch:
        # The prompt's fixed frames are real Mimi codes; the tiny model's codebooks are smaller.
        patch.setattr(pp, "SINE", tuple(c % CARD for c in pp.SINE))
        patch.setattr(pp, "SILENCE", tuple(c % CARD for c in pp.SILENCE))
        patch.setattr(pp, "MimiEncoder", Heard)
        patch.setattr(pp, "MimiDecoder", Said)
        checkpoint(tiny_lm(), path)
        voice(path)
        with server_of(str(path)) as served:
            yield served


@pytest.fixture(scope="module")
def h3_checkpoint(tmp_path_factory):
    """A tiny random MiniMax-H3, laid out as the real one.  Without diffusers' H3, whoever asks is skipped."""
    from support import h3

    return h3.checkpoint(tmp_path_factory)


@pytest.fixture(scope="module")
def h3_fasth3(h3_checkpoint, tmp_path_factory):
    """FastH3 beside it: the student's bundle, and its weights fused."""
    from support import h3

    return h3.fasth3(h3_checkpoint, tmp_path_factory)
