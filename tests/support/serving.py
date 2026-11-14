"""What the serving tests share: a tokenizer of words for a tiny decoder, and the log a session leaves."""

import json
import logging
from contextlib import contextmanager

from tokenizers import Tokenizer, models, pre_tokenizers


def make_tokenizer(path):
    tok = Tokenizer(models.WordLevel({f"t{i}": i for i in range(128)}, unk_token="t0"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(path / "tokenizer.json"))
    cfg = {"eos_token": "t1", "chat_template": "{% for m in messages %}{{ m['content'] }} {% endfor %}"}
    (path / "tokenizer_config.json").write_text(json.dumps(cfg))


@contextmanager
def session_log():
    """The lines sessions leave as they are let go of, while this is open: each as the JSON it is."""
    lines, log, handler = [], logging.getLogger("cesium.sessions"), logging.Handler()
    handler.emit = lambda record: lines.append(json.loads(record.getMessage()))
    level = log.level
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        yield lines
    finally:
        log.removeHandler(handler)
        log.setLevel(level)
