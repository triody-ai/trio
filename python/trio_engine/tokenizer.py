"""Tokenization, chat templates and incremental detokenization."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import jinja2
from jinja2.ext import Extension
from tokenizers import Tokenizer as _Tokenizer


def _ids(value) -> set[int]:
    if value is None:
        return set()
    return {value} if isinstance(value, int) else set(value)


class Generation(Extension):
    """Templates mark spans for a training loss mask. Inference renders just the marked body."""

    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


class Tokenizer:
    def __init__(self, path: Path):
        if (path / "tokenizer.json").exists():
            self.tok = _Tokenizer.from_file(str(path / "tokenizer.json"))
        else:
            # Only vocab.json and merges.txt (Qwen3-Omni): transformers builds the same fast tokenizer from them.
            from transformers import AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(path).backend_tokenizer
        cfg = {}
        if (path / "tokenizer_config.json").exists():
            with open(path / "tokenizer_config.json") as f:
                cfg = json.load(f)
        self.eos: set[int] = set()
        for name in ("generation_config.json", "config.json"):
            if (path / name).exists():
                with open(path / name) as f:
                    self.eos |= _ids(json.load(f).get("eos_token_id"))
        if cfg.get("eos_token"):
            eos = cfg["eos_token"]
            eos = eos["content"] if isinstance(eos, dict) else eos
            self.eos |= _ids(self.tok.token_to_id(eos))
        template = cfg.get("chat_template")
        if template is None and (path / "chat_template.jinja").exists():
            template = (path / "chat_template.jinja").read_text()
        if template is None and (path / "chat_template.json").exists():
            with open(path / "chat_template.json") as f:
                template = json.load(f)["chat_template"]
        self.bos_token = cfg.get("bos_token")
        self.eos_token = cfg.get("eos_token")
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation])
        env.globals["raise_exception"] = _raise
        env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
        self.template = env.from_string(template) if template else None

    def encode(self, text: str, special: bool = False) -> list[int]:
        return self.tok.encode(text, add_special_tokens=special).ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    def chat(self, messages: list[dict], add_generation_prompt: bool = True, **kw) -> str:
        if self.template is None:
            raise ValueError("tokenizer has no chat template")
        bos = self.bos_token["content"] if isinstance(self.bos_token, dict) else self.bos_token
        eos = self.eos_token["content"] if isinstance(self.eos_token, dict) else self.eos_token
        return self.template.render(
            messages=messages,
            add_generation_prompt=add_generation_prompt,
            bos_token=bos or "",
            eos_token=eos or "",
            **kw,
        )


def _raise(msg: str):
    raise jinja2.TemplateError(msg)


class Detokenizer:
    """Turns a stream of tokens into text without splitting multi-token characters."""

    def __init__(self, tok: Tokenizer, skip_special: bool = True):
        self.tok = tok.tok
        self.skip_special = skip_special
        self.ids: list[int] = []
        self.prefix = 0
        self.read = 0

    def push(self, token: int) -> str:
        self.ids.append(token)
        before = self.tok.decode(self.ids[self.prefix : self.read], skip_special_tokens=self.skip_special)
        after = self.tok.decode(self.ids[self.prefix :], skip_special_tokens=self.skip_special)
        if len(after) > len(before) and not after.endswith("�"):
            self.prefix = self.read
            self.read = len(self.ids)
            return after[len(before) :]
        return ""
