"""Run the forced QA reply prefix in one 9B forward pass.

Only the final token's logits are used by AmphionLive. The physical cache
row is a graph input because upstream compacts rows when callers hang up.
"""

import torch
import torch.nn.functional as F

from .amphion_delta import delta


class ReplyHeader:
    def __init__(self, thinker, tokens):
        self.t = thinker
        self.tokens = list(tokens)
        self.width = min(2048, thinker.max_len)
        self.batches = {}
        self.count = 0

    def _attention(self, layer, i, x, rows, pos, cos, sin):
        from amphionlive1.batched_thinker import _rope

        t = self.t
        b, n = pos.shape
        q, k, v, gate = t._project_attention(layer, x)
        q, k = _rope(q, k, cos, sin)
        cache = []
        for target, src in ((t.K[i], k), (t.V[i], v)):
            target[rows[:, None], :, pos] = src.transpose(1, 2).to(target.dtype)
            cache.append(target[:, :, : self.width].index_select(0, rows))
        keys, values = cache
        # Each slot sees the existing context and its own causal prefix.
        group = t.n_heads // t.n_kv
        q = q.reshape(b * t.n_kv, group * n, t.head_dim).to(keys.dtype)
        scores = torch.bmm(q, keys.flatten(0, 1).transpose(1, 2)).float() * layer.scaling
        visible = torch.arange(self.width, device=x.device)[None, None, :] <= pos[:, :, None]
        scores = scores.view(b, t.n_heads, n, -1).masked_fill(~visible[:, None], float("-inf"))
        probs = scores.softmax(-1).to(values.dtype).reshape(b * t.n_kv, group * n, -1)
        y = torch.bmm(probs, values.flatten(0, 1)).reshape(b, t.n_heads, n, -1)
        y = y.transpose(1, 2).reshape(b, n, -1)
        return layer.o_proj(y if gate is None else y * gate.sigmoid())

    def _linear(self, layer, i, x, rows, active):
        t = self.t
        b, n = x.shape[:2]
        conv = t.conv[i]
        mixed = layer.in_proj_qkv(x).transpose(1, 2)
        window = torch.cat([conv.index_select(0, rows), mixed.to(conv.dtype)], dim=-1)
        conv.index_copy_(0, rows, window[:, :, -conv.shape[-1] :])
        mixed = F.silu(F.conv1d(window.to(layer.conv1d.weight.dtype), layer.conv1d.weight, groups=layer.conv_dim))
        q, k, v, g, beta = t._qkvgb(layer, mixed.transpose(1, 2), layer.in_proj_b(x), layer.in_proj_a(x), b, n)
        y = delta(t.rec[i], q, k, v, g, beta, active, rows)
        z = layer.in_proj_z(x).reshape(b, n, -1, layer.head_v_dim)
        return t._linear_out(layer, y, z, b, n)

    def forward(self, slots, tokens):
        t = self.t
        rows = slots[0]
        active = torch.ones_like(rows, dtype=torch.bool)
        with t._autocast():
            e = t.causal.get_input_embeddings()(tokens)
            hist = t.zhist.index_select(0, rows)
            x, z = t.model.fusion(e, torch.zeros_like(e), torch.zeros_like(tokens, dtype=torch.bool), history=hist)
            t.zhist.index_copy_(0, rows, torch.cat([hist, z.to(hist.dtype)], dim=1)[:, -t.hist_len :])
            x = x.to(e.dtype)
            pos = slots[1, :, None] + torch.arange(tokens.shape[1], device=x.device)
            cos, sin = t.lm.rotary_emb(x, pos + t.rope_off.index_select(0, rows)[:, None])
            for i, layer in enumerate(t.lm.layers):
                h = layer.input_layernorm(x)
                if t.types[i] == "full_attention":
                    h = self._attention(layer.self_attn, i, h, rows, pos, cos, sin)
                else:
                    h = self._linear(layer.linear_attn, i, h, rows, active)
                x = x + h
                x = x + layer.mlp(layer.post_attention_layernorm(x))
            logits = t.causal.lm_head(t.lm.norm(x[:, -1]))
            logits[:, t.pad_id] = float("-inf")
            return logits.argmax(-1)

    @torch.no_grad()
    def capture(self):
        t = self.t
        for b in (1, 2, 4, 8):
            if b > t.max_rows:
                break
            slots = torch.stack([torch.arange(b), torch.zeros(b, dtype=torch.long)]).to(t.device)
            tokens = torch.tensor([self.tokens] * b, device=t.device)
            side = torch.cuda.Stream(t.device)
            side.wait_stream(torch.cuda.current_stream(t.device))
            with torch.cuda.stream(side):
                for _ in range(2):
                    self.forward(slots, tokens)
            torch.cuda.current_stream(t.device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side, capture_error_mode="thread_local"):
                out = self.forward(slots, tokens)
            self.batches[b] = (graph, slots, tokens, out)
            for r in range(b):
                t.reset_row(r)

    def accepts(self, s):
        tool = s.tool
        return (
            tool is not None
            and tool.get("first_word")
            and tool.get("forced") == self.tokens[:-1]
            and self.t.pos[s.row] + len(self.tokens) <= min(self.t.max_len - 1, self.width)
        )

    def run(self, sessions):
        """Emit only reply events. The opening microphone frame was already receipted."""
        while sessions:
            b = max(n for n in self.batches if n <= len(sessions))
            batch, sessions = sessions[:b], sessions[b:]
            rows = [s.row for s in batch]
            graph, slots, _, out = self.batches[b]
            slots.copy_(torch.tensor([rows, [self.t.pos[r] for r in rows]]), non_blocking=True)
            graph.replay()
            words = out.tolist()
            self.count += b
            for s, word in zip(batch, words, strict=True):
                self.t.pos[s.row] += len(self.tokens)
                yield s, word

    @torch.no_grad()
    def verify(self, snapshot):
        """Validate first-word selection on identical prompt state before opening the socket."""
        t = self.t
        if snapshot["pos"] + len(self.tokens) > self.width:
            return False
        # The word step suppresses padding. Earlier predictions are discarded.
        t.restore(0, snapshot)
        for token in self.tokens:
            row = dict(row=0, token=token, yield_in=False, user=None, closed=False, bias=float("-inf"))
            expected = t.step([row], 1)[0][0]
        graph, slots, _, out = self.batches[1]
        t.restore(0, snapshot)
        slots.copy_(torch.tensor([[0], [snapshot["pos"]]]))
        graph.replay()
        actual = out.item()
        t.reset_row(0)
        return actual == expected
