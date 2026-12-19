"""MiMo-V2.6-Flash-RL chat fragments and content-addressed sensor input.

The text template contains a single pad per item. The executor expands that
pad after processing the item. Each snapshot shares already decoded arrays
with its parent. Never treat an untrusted URL as a place to read from.
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
import wave
from dataclasses import dataclass

import numpy as np
from PIL import Image

MODEL = "XiaomiMiMo/MiMo-V2.6-Flash-RL"
REVISION = "9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92"
IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"
AUDIO = "<|mimo_audio_start|><|audio_pad|><|mimo_audio_end|>"
END = "<|im_end|>"
ANSWER = "<|im_start|>assistant\n<think></think>"
RATE = 16_000
MAX_PCM = RATE * 2 * 30
MAX_IMAGE_BYTES = 8 << 20


def decode(value, limit):
    if not isinstance(value, str) or len(value) > 4 * ((limit + 2) // 3):
        raise ValueError("invalid or oversized base64 payload")
    data = base64.b64decode(value, validate=True)
    if not 0 < len(data) <= limit:
        raise ValueError("empty or oversized payload")
    return data


@dataclass(frozen=True)
class Item:
    kind: str
    key: str
    value: object
    positions: int


def picture(ref):
    if not isinstance(ref, dict) or not isinstance(ref.get("url"), str):
        raise ValueError("expected image_url object")
    mime, _, encoded = ref["url"].partition(",")
    if mime not in ("data:image/jpeg;base64", "data:image/png;base64"):
        raise ValueError("only inline JPEG or PNG images are supported")
    data = decode(encoded, MAX_IMAGE_BYTES)
    cap = ref.get("max_patches", 8192)
    if type(cap) is not int or not 8 <= cap <= 8192:
        raise ValueError("invalid image patch budget")
    with Image.open(io.BytesIO(data), formats=("JPEG", "PNG")) as source:
        w, h = source.size
        if w * h > 16_000_000 or max(h, w) > 200 * min(h, w):
            raise ValueError("invalid image size")
        # Match the official 16x16 patches and 2x2 spatial merge. Bound
        # previews before upload to the processor, never shrink the HD crop.
        factor = max(1, 32 / min(h, w))
        w, h = int(w * factor), int(h * factor)
        a, b = round(w / 32), round(h / 32)
        if a * b > cap:
            scale = math.sqrt(cap / (w * h))
            a, b = max(1, math.floor(w * scale)), max(1, math.floor(h * scale))
        elif a * b < 8:
            scale = math.sqrt(8 / (w * h))
            a, b = math.ceil(w * scale), math.ceil(h * scale)
        if a * b > cap:
            raise ValueError("image does not fit patch budget")
        img = source.convert("RGB")
        if img.size != (a * 32, b * 32) and cap < 8192:
            img = img.resize((a * 32, b * 32), Image.Resampling.BICUBIC)
    return Item("image", f"img-{cap}-" + hashlib.sha256(data).hexdigest(), img, a * b)


def sound(data, rate=RATE):
    if not data or len(data) % 2 or rate not in (16000, 24000) or len(data) > 60 * rate:
        raise ValueError("expected up to 30 seconds of mono PCM16")
    samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
    # 25 RVQ frames per second in groups of four. One complete clip
    # preserves convolution boundaries across arbitrary microphone packets.
    if samples.size <= rate // 50:
        samples = np.pad(samples, (0, rate // 50 + 1 - samples.size))
    # The tokenizer resamples before a centered 960-point STFT with hop
    # 240. The encoder and grouping compress the resulting frames 16:1.
    samples_24 = (samples.size * 24000 + rate - 1) // rate
    positions = samples_24 // 3840 + 1
    return Item("audio", f"pcm-{rate}-" + hashlib.sha256(data).hexdigest(), (samples, rate), positions)


def recording(ref):
    if not isinstance(ref, dict) or ref.get("format") != "wav":
        raise ValueError("expected input_audio in WAV format")
    try:
        with wave.open(io.BytesIO(decode(ref.get("data"), 2 << 20))) as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getnframes() > 720000:
                raise ValueError("expected a mono PCM16 WAV")
            return sound(wav.readframes(wav.getnframes()), wav.getframerate())
    except (EOFError, wave.Error) as exc:
        raise ValueError("invalid WAV") from exc


@dataclass(frozen=True)
class Prompt:
    text: str = ""
    items: tuple[Item, ...] = ()

    def __add__(self, other):
        return Prompt(self.text + other.text, self.items + other.items)

    def inputs(self):
        media, keys = {}, {}
        for item in self.items:
            media.setdefault(item.kind, []).append(item.value)
            keys.setdefault(item.kind, []).append(item.key)
        return media, keys

    def size(self, tokenizer):
        if len(self.text) > 1_000_000:
            raise ValueError("live context exhausted")
        ids = tokenizer.encode(self.text, add_special_tokens=False).ids
        return len(ids) + sum(item.positions - 1 for item in self.items)

    def parts(self, parts, *, framed=False, live=False):
        if isinstance(parts, str):
            parts = [{"type": "text", "text": parts}]
        if not isinstance(parts, list) or not parts or len(parts) > 128:
            raise ValueError("expected nonempty content")
        out, pending = self, None
        for part in parts:
            if not isinstance(part, dict):
                raise ValueError("expected content objects")
            kind = part.get("type")
            if kind == "text":
                value = part.get("text")
                if not isinstance(value, str) or any(
                    pad in value for pad in ("<|audio_pad|>", "<|image_pad|>", "<|video_pad|>")
                ):
                    raise ValueError("invalid text or embedded media placeholder")
                if not framed and ("<|im_start|>" in value or END in value):
                    raise ValueError("unexpected chat boundary")
                out += Prompt(value)
            elif kind == "image_url" and pending is None:
                out += Prompt(IMAGE, (picture(part.get("image_url")),))
            elif kind == "input_audio" and not live:
                out += Prompt(AUDIO, (recording(part.get("input_audio")),))
            elif kind == "audio" and live and pending is None:
                pending, out = out, Prompt()
            else:
                raise ValueError("unsupported or misplaced content part")
        return (out, None) if pending is None else (pending, out)


def fragment(body, start, silent):
    """Return (complete prompt, None) or prefix/suffix split at uncommitted PCM."""
    live = body.get("stream_audio") is True
    if not start:
        prefix, tail = Prompt().parts(body.get("content"), framed=True, live=live)
    else:
        messages = body.get("messages")
        if not isinstance(messages, list) or not 1 <= len(messages) <= 128:
            raise ValueError("expected chat messages")
        prefix, tail = Prompt(), None
        for i, msg in enumerate(messages):
            if not isinstance(msg, dict) or msg.get("role") not in ("user", "system", "assistant"):
                raise ValueError("expected chat role")
            role = msg["role"]
            prefix += Prompt(ANSWER if role == "assistant" else f"<|im_start|>{role}\n")
            prefix, tail = prefix.parts(msg.get("content"), live=live and i == len(messages) - 1)
            suffix = END + (ANSWER if not silent and i == len(messages) - 1 else "")
            if tail is None:
                prefix += Prompt(suffix)
            else:
                tail += Prompt(suffix)
    if live and tail is None:
        raise ValueError("missing live audio marker")
    return prefix, tail
