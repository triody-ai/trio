"""What a test of any layer may ask for by name."""

import pytest

from cesium.models import moshi as pp
from support.calls import Heard, Said, server_of
from support.moshi import CARD, checkpoint, tiny_lm, voice


@pytest.fixture(scope="module")
def calls(tmp_path_factory):
    """A server that holds two calls, and a client of it."""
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
