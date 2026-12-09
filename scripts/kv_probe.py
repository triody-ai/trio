"""What a call's KV can lose: PersonaPlex's temporal transformer, teacher-forced, with its KV kept worse.

A call of PersonaPlex holds 2048 frames of KV, a gigabyte, and reads all of it every 80 ms; that gigabyte is
what bounds the calls a card holds, in memory and in bandwidth both.  This probe asks what the model's outputs
lose when the KV is kept in fewer bytes: a shorter window, fewer bits for older frames, older frames merged,
a window a layer, only the top positions read.

It runs NVIDIA's own loop over a call once and records what went into the temporal transformer every frame
and what was sampled (`record`).  Then it runs the transformer over the same inputs in one pass, dense, with
the attention of every layer changed as a variant says (`probe`), and compares the text and audio logits of
every frame with the baseline's: the same inputs, so the difference is the variant's alone.  The out norm, the
text head and the depformer are the reference's own modules.

    python scripts/kv_probe.py selftest                             # CPU: the dense pass against kyutai's, tiny
    python scripts/kv_probe.py record --out rec.pt --seconds 240    # GPU, in a checkout of NVIDIA/personaplex
    python scripts/kv_probe.py probe --rec rec.pt --out kv.json     # GPU

Not measured here: what a listener hears (nothing is sampled under a variant), and the step time a smaller KV
buys (no kernel reads these formats yet).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

#: Entries a page of quantized KV holds, and the bits an element its scales cost (a min and a max, 16 bits
#: each: a channel of a page for keys, a head of an entry for values).
GROUP = 128
OVERHEAD = 32 / GROUP
WHOLE = (16, 16)


@dataclass(frozen=True)
class Band:
    """How conversation frames of age `lo` and more are kept, until an older band takes over."""

    lo: int
    bits: int = 16
    merge: int = 1
    #: Bits of the values, where they are not the keys'.
    vbits: int | None = None


@dataclass(frozen=True)
class Variant:
    name: str
    family: str
    bands: tuple[Band, ...] = (Band(0),)
    #: Conversation frames kept; a tuple is a window a layer; None is the model's.
    window: int | tuple[int, ...] | None = None
    #: The system prompt stays in front of the window (the reference); False is one sliding window over all.
    pin: bool = True
    #: (k, bits, drop): the k best positions by scores from keys of `bits` are read in full, the rest as they
    #: were scored, or not at all.
    topk: tuple[int, int, bool] | None = None


class Weights:
    """The temporal transformer's weights, out of the reference's module."""

    def __init__(self, lm):
        self.layers = []
        for layer in lm.transformer.layers:
            sa = layer.self_attn
            qkv, o = (
                (sa.in_projs[0].weight, sa.out_projs[0].weight)
                if hasattr(sa, "in_projs")
                else (sa.in_proj_weight, sa.out_proj.weight)
            )
            g = layer.gating
            self.layers.append(
                (
                    layer.norm1.alpha.view(-1),
                    qkv,
                    o,
                    layer.norm2.alpha.view(-1),
                    g.linear_in.weight,
                    g.linear_out.weight,
                )
            )
        first = lm.transformer.layers[0]
        self.heads = first.self_attn.num_heads
        self.eps = first.norm1.eps
        self.theta = float(getattr(first.self_attn.rope, "max_period", 10000.0))
        self.act = first.gating.activation
        self.context = first.self_attn.context


def rms(x: torch.Tensor, alpha: torch.Tensor, eps: float) -> torch.Tensor:
    y = x.float()
    return (y * (alpha.float() * torch.rsqrt(eps + y.pow(2).mean(-1, keepdim=True)))).to(x.dtype)


def rope(x: torch.Tensor, pos: torch.Tensor, theta: float | None) -> torch.Tensor:
    """x [H, T, D] rotated to positions `pos` [T] (or [H, T] broadcastable), neighbouring dimensions a pair."""
    if theta is None:
        return x
    d = x.shape[-1]
    freqs = torch.exp(torch.arange(d // 2, device=x.device, dtype=torch.float32) * (-math.log(theta) * 2 / d))
    ang = pos.float()[..., None] * freqs
    c, s = ang.cos(), ang.sin()
    r, i = x[..., 0::2], x[..., 1::2]
    return torch.stack((r * c - i * s, r * s + i * c), -1).flatten(-2)


def _uniform(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, bits: int) -> torch.Tensor:
    step = (hi - lo).clamp_min(1e-8) / (2**bits - 1)
    return ((x - lo) / step).round() * step + lo


def quant_k(k: torch.Tensor, bits: int) -> torch.Tensor:
    """Keys [H, N, D] at `bits`: a scale a channel over a page of GROUP entries (KIVI's choice for keys)."""
    if bits >= 16:
        return k
    h, n, d = k.shape
    full = -(-n // GROUP) * GROUP
    kp = torch.cat((k, k[:, -1:].expand(h, full - n, d)), 1).view(h, full // GROUP, GROUP, d)
    return _uniform(kp, kp.amin(2, keepdim=True), kp.amax(2, keepdim=True), bits).view(h, full, d)[:, :n]


def quant_v(v: torch.Tensor, bits: int) -> torch.Tensor:
    """Values [H, N, D] at `bits`: a scale an entry over its head's channels (KIVI's choice for values)."""
    if bits >= 16:
        return v
    return _uniform(v, v.amin(-1, keepdim=True), v.amax(-1, keepdim=True), bits)


@dataclass
class Plan:
    """What every query reads: positions kept whole by their bits, groups merged, and the prompt's shift."""

    unmerged: dict  # (key bits, value bits) -> mask [T, T]
    merged: list  # (merge, key bits, value bits, mask [T, G])
    first: int  # where the conversation's positions begin (the grid of the groups)
    prompt: int  # positions of pinned prompt, read from where the reference re-encodes them
    shift: torch.Tensor | None  # [T]: how far the pinned prompt has moved for each query
    topk: tuple | None
    bytes: float  # of the last query's conversation KV, in entries of 16 bits


def plan(T: int, P: int, W: int, v: Variant, window: int | None, dev) -> Plan:
    """The reference pins the prompt's P frames and slides W - P of conversation behind them, the prompt's keys
    re-encoded so that it sits just before the oldest of those.  A variant with a shorter window is that with a
    smaller capacity."""
    t = torch.arange(T, device=dev)[:, None]
    p = torch.arange(T, device=dev)[None, :]
    age = t - p
    first = P if v.pin else 0
    wc = (W - first) if window is None else window
    seen = (p >= first) & (age >= 0) & (age < wc)
    claimed = torch.zeros(T, T, dtype=torch.bool, device=dev)
    unmerged: dict = {}
    merged = []
    size = 0.0
    bands = sorted(v.bands, key=lambda b: -b.lo)
    assert bands[-1].lo == 0 and bands[-1].merge == 1, "the newest frames are kept one by one"
    for older, newer in zip(bands, bands[1:]):
        assert older.merge % newer.merge == 0, "an older band's groups are made of a newer band's"
    for band in bands:
        bits = (band.bits, band.bits if band.vbits is None else band.vbits)
        cost = sum(1.0 if b >= 16 else (b + OVERHEAD) / 16 for b in bits) / 2
        if band.merge == 1:
            mask = seen & (age >= band.lo) & ~claimed
            claimed |= mask
            unmerged[bits] = unmerged[bits] | mask if bits in unmerged else mask
            size += mask[-1].sum().item() * cost
            continue
        m = band.merge
        groups = (T - first) // m
        start = first + torch.arange(groups, device=dev)[None, :] * m
        last = start + m - 1
        old = (t - last >= band.lo) & ~claimed[:, start[0]]
        ok = old & (t - start < wc)
        # A group the window's end cuts through is gone with its oldest frame.
        gone = old & (t - start >= wc)
        claimed[:, first : first + groups * m] |= (ok | gone).repeat_interleave(m, dim=1)
        merged.append((m, *bits, ok))
        size += ok[-1].sum().item() * cost
    shift = None
    if v.pin and P:
        prompt = (p < P) & (age >= 0)
        unmerged[WHOLE] = unmerged[WHOLE] | prompt if WHOLE in unmerged else prompt
        shift = (torch.arange(T, device=dev) + 1 - (P + wc)).clamp_min(0)
    return Plan(unmerged, merged, first, P if v.pin else 0, shift, v.topk, size)


def attend(q, k, v, pos, pl: Plan, theta):
    """Attention of q, k, v [H, T, hd] (float32, not yet rotated) as `pl` says; the output [H, T, hd] and,
    where the plan is one whole matrix, the weights [H, T, T]."""
    H, T, hd = q.shape
    scale = hd**-0.5
    qr, kr = rope(q, pos, theta), rope(k, pos, theta)

    def scores(bits):
        kb = kr if bits >= 16 else rope(quant_k(k, bits), pos, theta)
        s = (qr @ kb.transpose(1, 2)) * scale
        if pl.shift is not None:
            # The pinned prompt, read where the reference re-encodes it: its keys moved by `shift` is the
            # query moved back by as much.  It is kept whole whatever the bits.
            q2 = rope(q, pos - pl.shift, theta)
            s[:, :, : pl.prompt] = (q2 @ kr[:, : pl.prompt].transpose(1, 2)) * scale
        return s

    if pl.topk:
        n, bits, drop = pl.topk
        mask = pl.unmerged[WHOLE]
        whole = scores(16).masked_fill(~mask, -torch.inf)
        coarse = whole if bits >= 16 else scores(bits).masked_fill(~mask, -torch.inf)
        best = torch.zeros_like(whole, dtype=torch.bool).scatter_(-1, coarse.topk(min(n, T), -1).indices, True) & mask
        if drop:
            a = torch.softmax(whole.masked_fill(~best, -torch.inf), -1)
            return a @ v, None
        a = torch.softmax(torch.where(best, whole, coarse), -1)
        vq = quant_v(v, bits)
        if pl.prompt:
            vq = torch.cat((v[:, : pl.prompt], vq[:, pl.prompt :]), 1)
        return (a * best) @ v + (a * ~best) @ vq, None

    s = torch.full((H, T, T), -torch.inf, device=q.device)
    for (kb, _), mask in pl.unmerged.items():
        s = torch.where(mask, scores(kb), s)
    parts, values = [s], []
    for m, kb, vb, ok in pl.merged:
        g = ok.shape[1]
        span = slice(pl.first, pl.first + g * m)
        km = kr[:, span].reshape(H, g, m, hd).mean(2)
        vm = v[:, span].reshape(H, g, m, hd).mean(2)
        # A merged key has no one position: it is quantized as it is read, rotated.
        km, vm = quant_k(km, kb), quant_v(vm, vb)
        parts.append(((qr @ km.transpose(1, 2)) * scale + math.log(m)).masked_fill(~ok, -torch.inf))
        values.append(vm)
    a = torch.softmax(torch.cat(parts, -1) if len(parts) > 1 else s, -1)
    whole = a[..., :T]
    out = 0
    for (_, vb), mask in pl.unmerged.items():
        out = out + (whole * mask) @ quant_v(v, vb)
    at = T
    for vm in values:
        out = out + a[..., at : at + vm.shape[1]] @ vm
        at += vm.shape[1]
    return out, (whole if not pl.merged and list(pl.unmerged) == [WHOLE] else None)


class Stats:
    """Where the baseline's attention goes, a layer at a time: by the age of the frame, to the prompt, and in
    how few positions.  Over the queries whose window is full."""

    def __init__(self, T: int, P: int, W: int, dev):
        self.P, self.wc = P, W - P
        self.queries = torch.arange(W - 1, T, device=dev)
        self.by_age, self.prompt, self.top90, self.top99 = [], [], [], []

    def add(self, a: torch.Tensor) -> None:
        if not len(self.queries):
            return
        rows = a[:, self.queries]  # [H, Q, T]
        cols = self.queries[:, None] - torch.arange(self.wc, device=a.device)[None, :]
        self.by_age.append(rows.gather(2, cols.expand(a.shape[0], -1, -1)).mean(1).cpu())
        self.prompt.append(rows[:, :, : self.P].sum(-1).mean(1).cpu())
        some = rows[:, :: max(1, len(self.queries) // 128)]
        mass = some.sort(-1, descending=True).values.cumsum(-1)
        self.top90.append(((mass < 0.9).sum(-1) + 1).flatten().float().cpu())
        self.top99.append(((mass < 0.99).sum(-1) + 1).flatten().float().cpu())

    def tail(self) -> torch.Tensor:
        """[L, wc + 1]: the attention a layer gives to conversation frames of age a and more (its heads' mean)."""
        by = torch.stack(self.by_age).mean(1)
        return F.pad(by.flip(-1).cumsum(-1).flip(-1), (0, 1))

    def windows(self, tau: float) -> tuple[int, ...]:
        """The window a layer needs to lose less than `tau` of its attention, in pages of 16 frames."""
        out = []
        for row in self.tail():
            first = int((row < tau).nonzero()[0])
            out.append(min(self.wc, max(16, -(-first // 16) * 16)))
        return tuple(out)

    def summary(self) -> list[dict]:
        tail = self.tail()
        far = torch.stack(self.by_age).flip(-1).cumsum(-1).flip(-1)  # [L, H, wc]
        rows = []
        for i, row in enumerate(tail):
            age = lambda keep: int((row < 1 - keep).nonzero()[0])  # noqa: E731
            rows.append(
                {
                    "layer": i,
                    "prompt_mass": round(self.prompt[i].mean().item(), 4),
                    "age50": age(0.5),
                    "age90": age(0.9),
                    "age99": age(0.99),
                    "age999": age(0.999),
                    # The head that looks furthest: the age beyond which it has under 1% of its attention.
                    "far_head_age99": int(
                        max(int((h < 0.01).nonzero()[0]) if (h < 0.01).any() else self.wc for h in far[i])
                    ),
                    "mass_beyond_250": round(row[min(250, self.wc)].item(), 4),
                    "mass_beyond_750": round(row[min(750, self.wc)].item(), 4),
                    "top90_median": int(self.top90[i].median()),
                    "top99_median": int(self.top99[i].median()),
                    "top99_p90": int(self.top99[i].quantile(0.9)),
                }
            )
        return rows


@torch.no_grad()
def forward(w: Weights, x: torch.Tensor, P: int, W: int, v: Variant, stats: Stats | None = None, theta="model"):
    """The temporal transformer over x [T, dim] in one pass, its attention as `v` says: the hidden states
    [T, dim] before the out norm, and the bytes of a call's conversation KV against the baseline's."""
    T = x.shape[0]
    pos = torch.arange(T, device=x.device)
    theta = w.theta if theta == "model" else theta
    plans: dict = {}
    size = 0.0
    for i, (ln1, qkv, o, ln2, gate_up, down) in enumerate(w.layers):
        window = v.window[i] if isinstance(v.window, tuple) else v.window
        if window not in plans:
            plans[window] = plan(T, P, W, v, window, x.device)
        pl = plans[window]
        size += pl.bytes
        q, k, val = F.linear(rms(x, ln1, w.eps), qkv).view(T, 3, w.heads, -1).permute(1, 2, 0, 3).float().unbind(0)
        out, a = attend(q, k, val, pos, pl, theta)
        x = x + F.linear(out.permute(1, 0, 2).reshape(T, -1).to(x.dtype), o)
        y = F.linear(rms(x, ln2, w.eps), gate_up).view(T, 2, -1)
        x = x + F.linear(w.act(y[:, 0]) * y[:, 1], down)
        if stats is not None and a is not None:
            stats.add(a)
        del out, a
    whole = len(w.layers) * (min(T, W) - (P if v.pin else 0))
    return x, size / max(whole, 1)


@torch.no_grad()
def heads(lm, h: torch.Tensor, text: torch.Tensor, codes: torch.Tensor, said: int = 8):
    """The text logits [n, V] and the logits of the codebooks the model says [said, n, card] for frames whose
    hidden state is h [n, dim], the depformer given the frame's own text and codes."""
    tl, al = [], []
    for at in range(0, h.shape[0], 256):
        out = lm.out_norm(h[None, at : at + 256])
        tl.append(lm.text_linear(out)[0].float())
        seq = torch.cat((text[None, at : at + 256], codes[at : at + 256].T))[None]
        al.append(lm.forward_depformer_training(seq, out)[0, :said].float())
    return torch.cat(tl), torch.cat(al, 1)


def _kl(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    la, lb = F.log_softmax(a, -1), F.log_softmax(b, -1)
    return (la.exp() * (la - lb)).sum(-1)


def _nll(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return -F.log_softmax(logits, -1).gather(-1, target[..., None])[..., 0]


def compare(base, var, text, codes, late, word) -> dict:
    """What `var` (hidden, text logits, audio logits) lost against `base`, in nats a frame."""
    (hb, tb, ab), (hv, tv, av) = base, var
    said = codes[:, : ab.shape[0]].T
    tk, ak = _kl(tb, tv), _kl(ab, av)

    def mean(x, m=None):
        return None if m is not None and not m.any() else round((x if m is None else x[..., m]).mean().item(), 6)

    return (
        tk,
        ak.mean(0),
        {
            "text_kl": mean(tk),
            "text_kl_word": mean(tk, word),
            "text_kl_late": mean(tk, late),
            "text_kl_p99": round(tk.quantile(0.99).item(), 6),
            "text_top1": mean((tb.argmax(-1) == tv.argmax(-1)).float()),
            "text_dnll": mean(_nll(tv, text) - _nll(tb, text)),
            "audio_kl": mean(ak),
            "audio_kl_cb0": mean(ak[0]),
            "audio_kl_late": mean(ak, late),
            "audio_top1": mean((ab.argmax(-1) == av.argmax(-1)).float()),
            "audio_dnll": mean(_nll(av, said) - _nll(ab, said)),
            "hidden_rel": mean((hv.float() - hb.float()).norm(dim=-1) / hb.float().norm(dim=-1)),
        },
    )


def variants(wc: int) -> list[Variant]:
    """What is tried, ages in frames of 80 ms: 125 is ten seconds."""
    B = Band
    out = [Variant("slide-all", "pin", pin=False)]
    out += [
        Variant(f"window-{n}", "evict", window=n) for n in (125, 250, 375, 750, 850, 950, 1024, 1100, 1500) if n < wc
    ]
    out += [Variant(f"all-{b}bit", "bits", bands=(B(0, b),)) for b in (8, 6, 5, 4, 3, 2)]
    out += [
        Variant(f"all-k{k}v{v}", "bits-kv", bands=(B(0, k, vbits=v),))
        for k, v in ((2, 16), (16, 2), (2, 4), (4, 2), (3, 4), (4, 3))
    ]
    out += [
        Variant(f"recent{r}-then-{b}bit", "bits-age", bands=(B(0), B(r, b)))
        for r, b in ((16, 4), (64, 4), (64, 3), (64, 2), (250, 4), (250, 3), (250, 2))
    ]
    out += [
        Variant("16|64:4|1000:3", "bits-age", bands=(B(0), B(64, 4), B(1000, 3))),
        Variant("16|64:4|500:3", "bits-age", bands=(B(0), B(64, 4), B(500, 3))),
    ]
    out += [
        Variant("16|250:8|1000:4", "bits-age", bands=(B(0), B(250, 8), B(1000, 4))),
        Variant("16|250:8|1000:2", "bits-age", bands=(B(0), B(250, 8), B(1000, 2))),
        Variant("16|125:8|500:4|1000:2", "bits-age", bands=(B(0), B(125, 8), B(500, 4), B(1000, 2))),
        Variant("16|64:8|250:4|750:2", "bits-age", bands=(B(0), B(64, 8), B(250, 4), B(750, 2))),
    ]
    out += [
        Variant(f"merge{m}-after-{a}", "merge", bands=(B(0), B(a, merge=m)))
        for a, m in ((250, 2), (250, 4), (250, 8), (750, 2), (750, 4))
    ]
    out += [
        Variant("merge 250:x2|1000:x4", "merge", bands=(B(0), B(250, merge=2), B(1000, merge=4))),
        Variant(
            "merge 125:x2|500:x4|1000:x8", "merge", bands=(B(0), B(125, merge=2), B(500, merge=4), B(1000, merge=8))
        ),
    ]
    out += [Variant(f"top{n}-only", "topk", topk=(n, 16, True)) for n in (16, 32, 64, 128, 256)]
    out += [
        Variant(f"top{n}-by-{b}bit", "topk", topk=(n, b, False))
        for n, b in ((64, 2), (128, 2), (256, 2), (64, 3), (32, 4), (64, 4))
    ]
    return out


def derived(stats: Stats, layers: int) -> list[Variant]:
    """Variants that need the baseline's attention: a window a layer, and the stacks on top of it."""
    B = Band
    out = []
    by_tau = {}
    for tau in (0.03, 0.01, 0.003, 0.001):
        by_tau[tau] = stats.windows(tau)
        out.append(Variant(f"layer-windows-{tau}", "layer-window", window=by_tau[tau]))
    low = tuple(250 if i < layers // 2 else stats.wc for i in range(layers))
    out.append(Variant("lower-half-250", "layer-window", window=low))
    for tau in (0.01, 0.003):
        w = by_tau[tau]
        out += [
            Variant(f"stack lw{tau} + 16|250:8|1000:4", "stack", window=w, bands=(B(0), B(250, 8), B(1000, 4))),
            Variant(
                f"stack lw{tau} + 16|250:8|1000:4x2",
                "stack",
                window=w,
                bands=(B(0), B(250, 8), B(1000, 4, merge=2)),
            ),
            Variant(
                f"stack lw{tau} + 16|125:8|500:4x2|1000:2x4",
                "stack",
                window=w,
                bands=(B(0), B(125, 8), B(500, 4, merge=2), B(1000, 2, merge=4)),
            ),
        ]
    return out


def probe(args) -> None:
    from huggingface_hub import hf_hub_download
    from moshi.models import loaders

    dev = "cuda"
    rec = torch.load(args.rec)
    lm = loaders.get_moshi_lm(hf_hub_download(loaders.DEFAULT_REPO, loaders.MOSHI_NAME), device=dev).eval()
    w = Weights(lm)
    P, W = rec["P"], w.context
    x = rec["x"][: args.frames].to(dev)
    T = x.shape[0]
    keep = (rec["frames"] >= P) & (rec["frames"] < T)
    frames, text, codes = rec["frames"][keep].to(dev), rec["text"][keep].to(dev), rec["codes"][keep].to(dev)
    late = frames >= W
    word = (text != 0) & (text != 3)
    print(
        f"{T} frames, {P} of prompt, context {W}; {len(frames)} scored, {int(late.sum())} past the window, {int(word.sum())} with a word"
    )

    def run(v: Variant, stats=None):
        h, size = forward(w, x, P, W, v, stats)
        h = h[frames]
        return (h, *heads(lm, h, text, codes)), size

    t0 = time.time()
    stats = Stats(T, P, W, dev)
    base, _ = run(Variant("baseline", "baseline"), stats)
    print(f"baseline in {time.time() - t0:.1f} s")
    out = {
        "meta": {
            "frames": T,
            "prompt": P,
            "context": W,
            "scored": len(frames),
            "late": int(late.sum()),
            "words": int(word.sum()),
        },
        "layers": stats.summary() if stats.by_age else [],
        "rows": [],
    }
    # What two implementations of the same model differ by: the reference's own stream, recorded, against the
    # dense pass.  A variant that loses less than this loses nothing a deployment would see.
    ref = rec["h"][:T].to(dev)[frames]
    row = {"name": "reference-stream", "family": "floor", "bytes": 1.0}
    per = {}
    *per[row["name"]], lost = compare(base, (ref, *heads(lm, ref, text, codes)), text, codes, late, word)
    out["rows"].append(row | lost)
    early = frames < W
    out["meta"]["floor_before_window_slides"] = compare(
        tuple(b[..., early, :] for b in base),
        tuple(b[..., early, :] for b in (ref, *heads(lm, ref, text, codes))),
        text[early],
        codes[early],
        late[early],
        word[early],
    )[2]
    print(json.dumps(out["rows"][-1]))
    todo = variants(W - P) + (derived(stats, len(w.layers)) if stats.by_age else [])
    for v in todo:
        t0 = time.time()
        try:
            got, size = run(v)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"{v.name}: out of memory, skipped")
            continue
        row = {"name": v.name, "family": v.family, "bytes": round(size, 4)}
        if v.topk:
            n, bits, drop = v.topk
            row["bytes"] = None
            row["read"] = round(n / (W - P) + (0 if drop else (bits + OVERHEAD) / 16), 4)
        if isinstance(v.window, tuple):
            row["windows"] = list(v.window)
        *per[v.name], lost = compare(base, got, text, codes, late, word)
        out["rows"].append(row | lost)
        row = out["rows"][-1]
        print(f"{time.time() - t0:5.1f}s {json.dumps(row)}", flush=True)
        Path(args.out).write_text(json.dumps(out, indent=1))
        del got
    if stats.by_age:
        torch.save({"by_age": torch.stack(stats.by_age).half()}, Path(args.out).with_suffix(".attention.pt"))
    # Every frame's own loss, text and audio, a row a variant: where in a call a variant costs.
    torch.save(
        {
            "names": list(per),
            "text_kl": torch.stack([t.half().cpu() for t, _ in per.values()]),
            "audio_kl": torch.stack([a.half().cpu() for _, a in per.values()]),
            "frames": frames.cpu(),
            "text": text.cpu(),
        },
        Path(args.out).with_suffix(".frames.pt"),
    )
    Path(args.out).write_text(json.dumps(out, indent=1))


def call_wav(out: Path, seconds: float, assets: Path) -> None:
    """A caller for `seconds`: the reference's two test clips in turn, six seconds of silence between."""
    import wave

    clips = []
    for name in ("input_assistant.wav", "input_service.wav"):
        with wave.open(str(assets / name)) as f:
            assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (24000, 1, 2), name
            clips.append(f.readframes(f.getnframes()))
    pause = b"\0" * (2 * 24000 * 6)
    want = int(seconds * 24000) * 2
    pcm = b""
    while len(pcm) < want:
        for clip in clips:
            pcm += clip + pause
    with wave.open(str(out), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(24000)
        f.writeframes(pcm[:want])


def record(args) -> None:
    """NVIDIA's `moshi.offline` over the call, sampling as its server does, with what went into the temporal
    transformer and what was said kept.  CUDA graphs are off so that the hooks are run."""
    os.environ["NO_CUDA_GRAPH"] = "1"
    os.environ["NO_TORCH_COMPILE"] = "1"
    from moshi import offline
    from moshi.models import LMGen

    rec = {"x": [], "h": [], "frames": [], "text": [], "codes": [], "n": 0, "P": None}

    def clear():
        for key in ("x", "h", "frames", "text", "codes"):
            rec[key].clear()
        rec["n"] = 0

    init, reset, prompts, depformer = (
        LMGen.__init__,
        LMGen.reset_streaming,
        LMGen.step_system_prompts,
        LMGen.depformer_step,
    )

    def __init__(self, *a, **k):
        init(self, *a, **k)

        def hook(module, inputs, output):
            rec["x"].append(inputs[0][0].detach().cpu())
            rec["h"].append(output[0].detach().cpu())
            rec["n"] += inputs[0].shape[1]

        self.lm_model.transformer.register_forward_hook(hook)

    def reset_streaming(self, *a, **k):
        clear()  # the warmup's frames are not the call's
        return reset(self, *a, **k)

    def step_system_prompts(self, *a, **k):
        got = prompts(self, *a, **k)
        rec["P"] = rec["n"]
        return got

    def depformer_step(self, text_token, transformer_out, audio_tokens, audio_provided):
        got = depformer(self, text_token, transformer_out, audio_tokens, audio_provided)
        tokens = got[0] if isinstance(got, tuple) else got
        rec["frames"].append(rec["n"] - 1)
        rec["text"].append(text_token[0].cpu())
        rec["codes"].append(torch.where(audio_provided, audio_tokens, tokens)[0].cpu())
        return got

    LMGen.__init__, LMGen.reset_streaming = __init__, reset_streaming
    LMGen.step_system_prompts, LMGen.depformer_step = step_system_prompts, depformer_step

    out = Path(args.out)
    wav = out.with_suffix(".in.wav")
    if args.wav:
        wav = Path(args.wav)
    else:
        call_wav(wav, args.seconds, Path(args.assets))
    sys.argv = [
        "moshi.offline",
        "--voice-prompt",
        f"{args.voice}.pt",
        "--input-wav",
        str(wav),
        "--output-wav",
        str(out.with_suffix(".out.wav")),
        "--output-text",
        str(out.with_suffix(".text.json")),
        "--seed",
        "42424242",
    ]
    t0 = time.time()
    with torch.no_grad():
        offline.main()
    torch.save(
        {
            "x": torch.cat(rec["x"]),
            "h": torch.cat(rec["h"]),
            "P": rec["P"],
            "frames": torch.tensor(rec["frames"]),
            "text": torch.stack(rec["text"]),
            "codes": torch.stack(rec["codes"]),
        },
        out,
    )
    words = [t for t in json.loads(out.with_suffix(".text.json").read_text()) if t not in ("PAD", "EPAD")]
    print(
        f"{rec['n']} frames ({rec['P']} of prompt) in {time.time() - t0:.0f} s; the model said: {''.join(words)[:600]}"
    )


def selftest(args) -> None:
    """On a tiny random Moshi: the dense pass is kyutai's transformer, and a variant that changes nothing
    changes nothing."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tests.support.moshi import CARD, TEXT_CARD, tiny_lm

    torch.manual_seed(0)
    lm = tiny_lm(context=64)
    w = Weights(lm)
    T, P, W = 150, 10, w.context
    x = torch.randn(T, lm.dim) * 0.5
    ref = lm.transformer(x[None])[0]
    got, size = forward(w, x, P, W, Variant("slide", "pin", pin=False))
    err = (got - ref).abs().max().item()
    print(f"dense against kyutai's, one sliding window of {W}: max difference {err:.2e}, bytes {size}")
    assert err < 1e-4 and size == 1.0

    base, size = forward(w, x, P, W, Variant("baseline", "baseline"))
    assert size == 1.0
    same, _ = forward(w, x, P, W, Variant("bands", "x", bands=(Band(0), Band(7), Band(20), Band(40))))
    assert (same - base).abs().max() < 1e-5
    # Before the window slides the pinned prompt has not moved, and the two readings are one.
    assert (base[: W - 1] - got[: W - 1]).abs().max() < 1e-4 and (base[W:] - got[W:]).abs().max() > 1e-3

    # Merged frames whose keys and values are equal are those frames: the count is the bias.
    H, hd = 4, 16
    q = torch.randn(H, T, hd)
    k = torch.randn(H, T // 4, 1, hd).expand(-1, -1, 4, -1).reshape(H, -1, hd)[:, :T]
    k = torch.cat((k, torch.randn(H, T - k.shape[1], hd)), 1)
    val = k.flip(-1) * 0.7
    pos = torch.arange(T)
    plain = Variant("plain", "x", pin=False)
    one, _ = attend(q, k, val, pos, plan(T, 0, 10**6, plain, None, "cpu"), None)
    for bands in (
        (Band(0), Band(9, merge=2)),
        (Band(0), Band(9, merge=2), Band(30, merge=4)),
        (Band(0), Band(5, merge=4)),
    ):
        pl = plan(T, 0, 10**6, Variant("merged", "x", bands=bands, pin=False), None, "cpu")
        two, _ = attend(q, k, val, pos, pl, None)
        assert (one - two).abs().max() < 1e-4, bands
        print(f"merge {[(b.lo, b.merge) for b in bands]}: bytes {pl.bytes / T:.3f}, same output")

    # Every variant runs, costs what it says and loses more the less it keeps.
    n = T - P
    frames = torch.arange(P, T)
    text = torch.randint(0, TEXT_CARD, (n,))
    codes = torch.randint(0, CARD, (n, 16))
    late, word = frames >= W, text > 3
    b = (base[frames], *heads(lm, base[frames], text, codes))
    assert compare(b, b, text, codes, late, word)[2]["text_kl"] == 0
    stats = Stats(T, P, W, "cpu")
    forward(w, x, P, W, Variant("baseline", "baseline"), stats)
    print("layer windows at 1%:", stats.windows(0.01), "tail:", [round(v, 3) for v in stats.tail()[0, ::9].tolist()])
    tiny = [
        Variant("window-20", "evict", window=20),
        Variant("all-8bit", "bits", bands=(Band(0, 8),)),
        Variant("all-2bit", "bits", bands=(Band(0, 2),)),
        Variant("all-k2v16", "bits-kv", bands=(Band(0, 2, vbits=16),)),
        Variant("recent10-then-2bit", "bits-age", bands=(Band(0), Band(10, 2))),
        Variant("merge2-after-10", "merge", bands=(Band(0), Band(10, merge=2))),
        Variant("top8-only", "topk", topk=(8, 16, True)),
        Variant("top64-only", "topk", topk=(64, 16, True)),
        Variant("top8-by-2bit", "topk", topk=(8, 2, False)),
        Variant("lw", "layer-window", window=stats.windows(0.01)),
        Variant("stack", "stack", window=stats.windows(0.01), bands=(Band(0), Band(8, 8), Band(24, 4, merge=2))),
    ]
    rows = {}
    for v in tiny:
        h, size = forward(w, x, P, W, v)
        rows[v.name] = compare(b, (h[frames], *heads(lm, h[frames], text, codes)), text, codes, late, word)[2]
        print(
            f"{v.name:22s} bytes {size:.3f}  text_kl {rows[v.name]['text_kl']:.4f}  audio_kl {rows[v.name]['audio_kl']:.4f}"
        )
    assert rows["all-8bit"]["text_kl"] < rows["all-k2v16"]["text_kl"] < rows["all-2bit"]["text_kl"]
    assert rows["recent10-then-2bit"]["text_kl"] < rows["all-2bit"]["text_kl"]
    assert rows["top64-only"]["text_kl"] < 1e-9 < rows["top8-only"]["text_kl"]
    print("ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("record")
    r.add_argument("--out", required=True)
    r.add_argument("--seconds", type=float, default=240.0)
    r.add_argument("--assets", default="assets/test")
    r.add_argument("--voice", default="NATF2")
    r.add_argument("--wav", help="the caller's audio, instead of the test clips in turn")
    p = sub.add_parser("probe")
    p.add_argument("--rec", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=None)
    args = ap.parse_args()
    {"selftest": selftest, "record": record, "probe": probe}[args.cmd](args)
