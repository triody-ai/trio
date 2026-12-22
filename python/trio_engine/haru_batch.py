"""One position per live Haru-4B conversation. Physical rows survive batch changes."""

import torch
import torch.nn.functional as F


class Backbone:
    """Qwen3.5 decode with direct indexing into the session's recurrent and KV state."""

    def __init__(self, lm, slots, length):
        self.lm = lm
        like = lm.embed_tokens.weight
        self.timeline = torch.arange(length, device=like.device)
        self.cos, self.sin = (x[0] for x in lm.rotary_emb(like, self.timeline[None]))
        self.state = []
        self.prefix = []
        for block in lm.layers:
            if hasattr(block, "linear_attn"):
                a = block.linear_attn
                conv = like.new_zeros(slots, a.conv_dim, a.conv_kernel_size - 1)
                rec = like.new_zeros(slots, a.num_v_heads, a.head_k_dim, a.head_v_dim, dtype=torch.float32)
                self.state.append((conv, rec))
            else:
                a = block.self_attn
                shape = (slots, length, a.k_proj.out_features // a.head_dim, a.head_dim)
                self.state.append((like.new_zeros(shape), like.new_zeros(shape)))

    def save_prefix(self, n):
        # Only copy the valid K/V prefix. Later positions are masked, including after reuse.
        self.prefix = []
        for layer, pair in zip(self.lm.layers, self.state, strict=True):
            for target in pair:
                view = target if hasattr(layer, "linear_attn") else target[:, :n]
                if view.numel():
                    self.prefix.append((view, view[:1].clone()))

    def reset(self, rows):
        for view, saved in self.prefix:
            view.index_copy_(0, rows, saved.expand(len(rows), *saved.shape[1:]))

    def _linear(self, a, state, x, rows, active):
        conv, rec = state
        window = torch.cat((conv.index_select(0, rows), a.in_proj_qkv(x).unsqueeze(-1)), -1)
        conv.index_copy_(0, rows, window[..., 1:])
        mixed = F.silu((window.float() * a.conv1d.weight[:, 0].float()).sum(-1)).to(x.dtype)
        q, k, v = mixed.split((a.key_dim, a.key_dim, a.value_dim), -1)
        repeat = a.num_v_heads // a.num_k_heads
        q, k = (t.view(len(x), 1, -1, a.head_k_dim).repeat_interleave(repeat, 2) for t in (q, k))
        v = v.view(len(x), 1, -1, a.head_v_dim)
        g = -a.A_log.float().exp() * F.softplus(a.in_proj_a(x).float() + a.dt_bias)
        beta = a.in_proj_b(x).sigmoid()
        if x.is_cuda:
            from .amphion_delta import delta

            y = delta(rec, q, k, v, g, beta, active, rows)
        else:
            q, k = (t[:, 0].float() for t in (q, k))
            q, k = (t * (t.square().sum(-1, keepdim=True) + 1e-6).rsqrt() for t in (q, k))
            s = rec.index_select(0, rows) * g.exp()[:, :, None, None]
            diff = (v[:, 0].float() - (s * k[..., None]).sum(-2)) * beta[..., None]
            s = s + k[..., None] * diff.unsqueeze(-2)
            rec.index_copy_(0, rows, s)
            y = ((s * q[..., None]).sum(-2) * (a.head_k_dim**-0.5)).to(x.dtype)
        z = a.in_proj_z(x).reshape(-1, a.head_v_dim)
        return a.out_proj(a.norm(y.reshape_as(z), z).view(len(x), -1))

    def _full(self, a, state, x, rows, pos, cos, sin, mask):
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

        b, d = len(x), a.head_dim
        q, gate = a.q_proj(x).view(b, -1, 2 * d).chunk(2, -1)
        k = a.k_norm(a.k_proj(x).view(b, -1, d))
        q, k = apply_rotary_pos_emb(a.q_norm(q)[:, :, None], k[:, :, None], cos, sin)
        keys, values = state
        keys[rows, pos] = k[:, :, 0]
        values[rows, pos] = a.v_proj(x).view(b, -1, d)
        if x.is_cuda:
            from .kernels.paged import attention

            # A slot is one page. Gather only live positions in the attention kernel,
            # never materialize two full-context copies per call and attention layer.
            cu = torch.arange(b + 1, device=x.device, dtype=torch.int32)
            y = attention(
                q[:, :, 0].contiguous(),
                keys[None],
                values[None],
                cu,
                (pos + 1).int(),
                rows[:, None].int(),
                keys.size(1),
                a.scaling,
                1,
            )
            return a.o_proj((y * gate.sigmoid()).flatten(1))
        heads = keys.size(2)
        grouped = q.reshape(b, heads, -1, d)
        scores = grouped @ keys.index_select(0, rows).permute(0, 2, 3, 1)
        weights = (scores.float() * a.scaling).masked_fill(mask, -torch.inf).softmax(-1)
        y = weights.to(x.dtype) @ values.index_select(0, rows).transpose(1, 2)
        return a.o_proj((y.reshape_as(gate) * gate.sigmoid()).flatten(1))

    def step(self, x, rows, pos):
        cos, sin = (t.index_select(0, pos)[:, None] for t in (self.cos, self.sin))
        mask = (self.timeline[None] > pos[:, None])[:, None, None]
        active = torch.ones_like(rows, dtype=torch.bool)
        for layer, state in zip(self.lm.layers, self.state, strict=True):
            h = layer.input_layernorm(x)
            if hasattr(layer, "linear_attn"):
                h = self._linear(layer.linear_attn, state, h, rows, active)
            else:
                h = self._full(layer.self_attn, state, h, rows, pos, cos, sin, mask)
            x = x + h
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.lm.norm(x)


class Codec:
    """Keep each causal convolution's history by slot, independent of the replay bucket."""

    def __init__(self, layers, slots, device):
        self.layers = layers
        self.history = [torch.zeros(slots, *shape, device=device, dtype=torch.bfloat16) for _, _, shape in layers]

    def run(self, x, rows, opening, *, encode):
        from haru.codec_triton.stream import _run

        state = [s.index_select(0, rows).masked_fill_(opening, 0) for s in self.history]
        updated = [torch.empty_like(s) for s in state]
        output = _run(self.layers, x.to(torch.bfloat16).contiguous(), state, updated)
        for s, new in zip(self.history, updated, strict=True):
            # The discarded first packet must not enter the microphone history.
            s.index_copy_(0, rows, new.masked_fill_(opening, 0) if encode else new)
        return output


class Frames:
    """One graph from microphone samples to PCM16. Spare rows are never live sessions."""

    def __init__(self, model, slots, length, card, buckets):
        from haru.codec_triton.stream import _codec_layers
        from haru.prompt import build_prompt

        self.model = model
        self.slots = slots
        self.buckets = sorted(set(buckets))
        if not self.buckets or self.buckets[0] < 1 or self.buckets[-1] > slots:
            raise ValueError("invalid graph buckets")
        capacity = slots + max(b - (a + 1) for a, b in zip([0] + self.buckets, self.buckets))
        self.lm = Backbone(model.lm, capacity, length)
        self.encoder, self.decoder = (Codec(layers, capacity, model.device) for layers in _codec_layers(model.codec))
        self.tokens = torch.zeros(capacity, device=model.device, dtype=torch.long)
        self.latents = torch.zeros(capacity, model.config.latent_dim, device=model.device)
        self.stream_ids = self.tokens.new_tensor([model.config.pad_token_id, model.config.eop_token_id])
        prompt = build_prompt(model.config, model.codec, model.tokenizer, card)
        inputs = model.embed(
            prompt.tokens, prompt.model_latents, prompt.user_latents, prompt.model_mask, prompt.user_mask
        )
        # A deployment serves a fixed character. Its deterministic prefix is shared; the
        # last position, noise, token sampling and all subsequent state are per caller.
        self.offset = prompt.length - 1
        self.limit = length - self.offset
        if self.limit <= 1:
            raise ValueError("card exceeds context")
        self.last = inputs[-1:]
        for i in range(self.offset):
            self.lm.step(inputs[i : i + 1], self.tokens[:1], self.tokens.new_tensor([i]))
        self.lm.save_prefix(self.offset)
        self.graphs = {}
        pool = torch.cuda.graph_pool_handle()
        for b in self.buckets:
            index = torch.stack((torch.arange(b), torch.zeros(b, dtype=torch.long))).to(model.device)
            mic = torch.zeros(b, 3200, device=model.device)
            for _ in range(2):
                self.forward(index, mic)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                output = self.forward(index, mic)
            self.graphs[b] = graph, index, mic, output

    def forward(self, index, mic):
        model = self.model
        rows, steps = index.unbind()
        opening = steps[:, None, None] == 0
        mean = self.encoder.run(mic.unsqueeze(-1), rows, opening, encode=True)
        user = model.codec.sample(mean).float()
        x = model.embed(self.tokens.index_select(0, rows), self.latents.index_select(0, rows), user[:, 0])
        x = torch.where(opening[:, 0], self.last, x)
        h = self.lm.step(x, rows, steps + self.offset)
        logits = model.logits(h)
        logits[:, self.stream_ids] = model.logits_fp32(h, self.stream_ids)
        values, ids = torch.topk(logits, 25, dim=-1)
        # Gumbel-max draws from the top-k distribution without a host-side multinomial check.
        choice = (values / 0.7 - torch.empty_like(values).exponential_().log()).argmax(-1, keepdim=True)
        token = ids.gather(-1, choice).flatten()
        noise = torch.randn((len(rows), model.config.latent_dim), device=h.device, dtype=model.dtype)
        latent = model.unscale_latents(model.head.sample(h, noise, 1.5))
        self.latents.index_copy_(0, rows, latent)
        self.tokens.index_copy_(0, rows, token)
        audio = self.decoder.run(latent[:, None], rows, opening, encode=False).view(len(rows), 3200)
        return (audio.float().clamp(-1, 1) * 32767).round().short(), token

    @torch.no_grad()
    def run(self, requests):
        import numpy as np

        n = len(requests)
        size = next(b for b in self.buckets if b >= n)
        graph, index, mic, output = self.graphs[size]
        first = [r.slot for r in requests if r.step == 0]
        if first:
            self.lm.reset(self.tokens.new_tensor(first))
        rows = [r.slot for r in requests] + list(range(self.slots, self.slots + size - n))
        steps = [r.step for r in requests] + [0] * (size - n)
        index.copy_(torch.tensor([rows, steps]))
        mic[:n].copy_(torch.from_numpy(np.stack([r.audio for r in requests])))
        graph.replay()
        pcm, tokens = output
        return list(zip(pcm[:n].cpu().numpy(), tokens[:n].tolist(), strict=True))
