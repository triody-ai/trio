"""Batched, right-padded Haru prefixes. Each request owns one physical row."""

import torch
import torch.nn.functional as F


def clip_tail(x, samples, stride):
    """Reproduce the codec's zero padding before *each* strided convolution."""
    valid = torch.arange(x.size(1), device=x.device)[None] < samples[:, None]
    return x.masked_fill(~valid[..., None], 0), (samples + stride - 1) // stride


def _linear(a, state, x, rows, lengths):
    conv, rec = state
    b, t, _ = x.shape
    taps = conv.size(-1)
    # The last taps *before each individual end* seed the streaming convolution.
    projected = F.pad(a.in_proj_qkv(x), (0, 0, taps, 0))
    idx = lengths[:, None] + torch.arange(taps, device=x.device)
    history = projected.gather(1, idx[..., None].expand(-1, -1, projected.size(2)))
    conv.index_copy_(0, rows, history.transpose(1, 2))
    mixed = F.silu(F.conv1d(projected.transpose(1, 2), a.conv1d.weight, groups=a.conv_dim)).transpose(1, 2)
    q, k, v = mixed.split((a.key_dim, a.key_dim, a.value_dim), -1)
    repeat = a.num_v_heads // a.num_k_heads
    q, k = (u.reshape(b, t, -1, a.head_k_dim).repeat_interleave(repeat, 2) for u in (q, k))
    v = v.reshape(b, t, -1, a.head_v_dim)
    g = -a.A_log.float().exp() * F.softplus(a.in_proj_a(x).float() + a.dt_bias)
    beta = a.in_proj_b(x).sigmoid()
    if x.is_cuda:
        from .haru_cuda import prefix_delta

        y = prefix_delta(rec, q, k, v, g, beta, rows, lengths)
    else:
        from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule

        pad = (torch.arange(t)[None] >= lengths[:, None])[..., None]
        y, final = torch_recurrent_gated_delta_rule(
            q,
            k,
            v,
            g.masked_fill(pad, 0),
            beta.masked_fill(pad, 0),
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        rec.index_copy_(0, rows, final)
    z = a.in_proj_z(x).reshape(-1, a.head_v_dim)
    return a.out_proj(a.norm(y.reshape_as(z), z).view(b, t, -1))


def _full(a, state, x, rows, cos, sin):
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    b, t, _ = x.shape
    d = a.head_dim
    q, gate = a.q_proj(x).view(b, t, -1, 2 * d).chunk(2, -1)
    k = a.k_norm(a.k_proj(x).view(b, t, -1, d))
    q, k = apply_rotary_pos_emb(a.q_norm(q), k, cos[None, :t], sin[None, :t], unsqueeze_dim=2)
    v = a.v_proj(x).view(b, t, -1, d)
    # Causality hides the suffix here. Decode overwrites each position before reading it.
    state[0][:, :t].index_copy_(0, rows, k)
    state[1][:, :t].index_copy_(0, rows, v)
    y = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        is_causal=True,
        scale=a.scaling,
        enable_gqa=True,
    )
    return a.o_proj((y.transpose(1, 2) * gate.sigmoid()).flatten(2))


def prefill(lm, x, rows, lengths):
    """Write KV, convolution and GDN state directly, without a temporary HF cache."""
    for layer, state in zip(lm.lm.layers, lm.state, strict=True):
        h = layer.input_layernorm(x)
        if hasattr(layer, "linear_attn"):
            h = _linear(layer.linear_attn, state, h, rows, lengths)
        else:
            h = _full(layer.self_attn, state, h, rows, lm.cos, lm.sin)
        x = x + h
        x = x + layer.mlp(layer.post_attention_layernorm(x))


class PromptBatch:
    """A fixed graph for short prompts. Longer prompts keep native Haru processing."""

    def __init__(self, prompts, batch, scratch, codec=None):
        self.prompts = prompts
        self.batch_size = batch
        self.scratch = scratch
        self.codec = codec
        model = prompts.model
        self.width = min(48, len(prompts.lm.timeline) - 1)
        self.frames = min(24, self.width)
        self.samples = self.frames * model.config.frame_samples
        self.meta = torch.zeros(batch, self.width + 5, dtype=torch.long, device=model.device)
        self.meta[:, 0] = torch.arange(batch, device=model.device)
        self.audio = torch.zeros(batch, self.samples, device=model.device)
        self.graph = None
        if self.audio.is_cuda:
            self.forward()
            self.forward()
            self.graph = torch.cuda.CUDAGraph()
            # The admission graph owns its scratch space independently of the frame graph buckets.
            with torch.cuda.graph(self.graph):
                self.forward()

    def forward(self):
        p = self.prompts
        model = p.model
        rows, starts, lengths, samples = self.meta[:, :4].unbind(1)
        tokens = self.meta[:, 4:]
        batch = torch.arange(self.batch_size, device=tokens.device)
        if self.codec is None:
            encoder = model.codec.encoder
            mean = self.audio[:, None]
            for layer, state in zip(encoder.sequence(), encoder.init_state(self.batch_size), strict=True):
                if getattr(layer, "stride", 1) > 1:
                    masked, samples = clip_tail(mean.transpose(1, 2), samples, layer.stride)
                    mean = masked.transpose(1, 2)
                mean, _ = layer(mean, state)
            mean = mean.transpose(1, 2)
        else:
            opening = torch.ones(self.batch_size, 1, 1, device=tokens.device, dtype=torch.bool)
            mean = self.codec.run(self.audio.unsqueeze(-1), batch, opening, encode=True, samples=samples)
        # Reference audio occupies only the model channel, immediately after the card.
        latent = model.codec.sample(mean).float()
        pos = torch.arange(self.width + 1, device=tokens.device)
        idx = pos[None] - starts[:, None]
        audio = latent[batch[:, None], idx.clamp(0, self.frames - 1)]
        inputs = model.embed(tokens, audio, model_mask=(idx >= 0) & (pos[None] <= lengths[:, None]))
        p.openings.index_copy_(0, rows, inputs[batch, lengths])
        p.offsets.index_copy_(0, rows, lengths)
        prefill(p.lm, inputs[:, :-1].contiguous(), rows, lengths)

    def run(self, requests):
        """Return frame limits, per-call validation errors or None for native prefill."""
        from haru.prompt import reference_ids, system_prompt_ids

        p = self.prompts
        model = p.model
        cfg = model.config
        context = len(p.lm.timeline)
        meta = torch.zeros_like(self.meta, device="cpu")
        audio = torch.zeros_like(self.audio, device="cpu")
        results = []
        fast = []
        for slot, card, ref in requests:
            ids = system_prompt_ids(model.tokenizer, card)
            samples = 0 if ref is None else len(ref)
            n = (samples + cfg.frame_samples - 1) // cfg.frame_samples
            length = len(ids) + n
            if length >= context:
                results.append(ValueError("session prompt exceeds context"))
            elif not length or length > self.width + 1 or samples > self.samples:
                # Do not run a series of long native prefills inside one GPU job.
                # The empty prompt also needs Haru's special silence embeddings.
                results.append(None)
            else:
                i = len(fast)
                fast.append(slot)
                tokens = ids + reference_ids(n, cfg.pad_token_id, cfg.eop_token_id)
                meta[i, : 4 + length] = torch.tensor([slot, len(ids), length - 1, samples, *tokens])
                if samples:
                    audio[i, :samples].copy_(ref)
                results.append(context - length + 1)
        if fast:
            # Spare rows are disjoint from both live calls and decode's bucket padding.
            meta[len(fast) :, 0] = torch.arange(self.batch_size - len(fast)) + self.scratch
            self.meta.copy_(meta)
            self.audio.copy_(audio)
            if self.graph is None:
                self.forward()
            else:
                self.graph.replay()
            p.custom.update(fast)
        return results
