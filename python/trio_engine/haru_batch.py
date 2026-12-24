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
        # Qwen3.5 uses (1 + weight.float()). Cache it once for the fused residual kernels.
        norms = [lm.norm]
        for block in lm.layers:
            norms.extend((block.input_layernorm, block.post_attention_layernorm))
            if hasattr(block, "linear_attn"):
                a = block.linear_attn
                conv = like.new_zeros(slots, a.conv_dim, a.conv_kernel_size - 1)
                rec = like.new_zeros(slots, a.num_v_heads, a.head_k_dim, a.head_v_dim, dtype=torch.float32)
                self.state.append((conv, rec))
            else:
                a = block.self_attn
                shape = (slots, length, a.k_proj.out_features // a.head_dim, a.head_dim)
                self.state.append((like.new_zeros(shape), like.new_zeros(shape)))

        self.gains = {norm: norm.weight.detach().float() + 1 for norm in norms} if like.is_cuda else {}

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

    def install_prefix(self, slot, cache, n):
        """Transfer one native Haru prefill into a reserved row, leaving the shared snapshot intact."""
        for i, (layer, state) in enumerate(zip(self.lm.layers, self.state, strict=True)):
            if hasattr(layer, "linear_attn"):
                conv, rec = state
                # A one-position prompt runs entirely in the opening replay.
                if not n:
                    conv[slot].zero_()
                    rec[slot].zero_()
                else:
                    # HF stores a full convolution window. Decode needs only the preceding taps.
                    conv[slot].copy_(cache.get_conv_state(i)[0, :, -conv.size(-1) :])
                    rec[slot].copy_(cache.get_recurrent_state(i)[0])
            elif n:
                # HF stores [heads, time, dim]. The paged kernel reads [time, heads, dim].
                keys, values = state
                keys[slot, :n].copy_(cache.layers[i].keys[0].transpose(0, 1))
                values[slot, :n].copy_(cache.layers[i].values[0].transpose(0, 1))

    def _linear(self, a, state, x, rows, active):
        conv, rec = state
        projected = a.in_proj_qkv(x)
        weight = a.conv1d.weight[:, 0]
        if x.is_cuda and conv.size(-1) == 3:
            from .haru_cuda import causal_conv

            mixed = causal_conv(projected, conv, weight, rows)
        else:
            window = torch.cat((conv.index_select(0, rows), projected.unsqueeze(-1)), -1)
            conv.index_copy_(0, rows, window[..., 1:])
            mixed = F.silu((window.float() * weight.float()).sum(-1)).to(x.dtype)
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
        active = torch.ones_like(rows, dtype=torch.bool)
        if x.is_cuda:
            from .kernels.paged import add_rms_norm, rms_norm

            # Preserve caller-owned embeddings, including the prompt used at startup.
            x = x.clone()
            mask = None
            norm = self.lm.layers[0].input_layernorm
            h = rms_norm(x, self.gains[norm], norm.eps)
        else:
            mask = (self.timeline[None] > pos[:, None])[:, None, None]
        for i, (layer, state) in enumerate(zip(self.lm.layers, self.state, strict=True)):
            if not x.is_cuda:
                h = layer.input_layernorm(x)
            if hasattr(layer, "linear_attn"):
                h = self._linear(layer.linear_attn, state, h, rows, active)
            else:
                h = self._full(layer.self_attn, state, h, rows, pos, cos, sin, mask)
            if x.is_cuda:
                norm = layer.post_attention_layernorm
                x, h = add_rms_norm(x, h, self.gains[norm], norm.eps)
                norm = self.lm.layers[i + 1].input_layernorm if i + 1 < len(self.state) else self.lm.norm
                x, h = add_rms_norm(x, layer.mlp(h), self.gains[norm], norm.eps)
            else:
                x = x + h
                x = x + layer.mlp(layer.post_attention_layernorm(x))
        return h if x.is_cuda else self.lm.norm(x)


class Codec:
    """Keep each causal convolution's history by slot, independent of the replay bucket."""

    def __init__(self, layers, slots, device):
        self.layers = layers
        self.history = [torch.zeros(slots, *shape, device=device, dtype=torch.bfloat16) for _, _, shape in layers]

    def run(self, x, rows, opening, *, encode, samples=None):
        from haru.codec_triton import kernels

        from .haru_cuda import narrow_block

        x = x.to(torch.bfloat16).contiguous()
        normed = None
        for i, ((op, params, _), s) in enumerate(zip(self.layers, self.history, strict=True)):
            state = s.index_select(0, rows).masked_fill_(opening, 0)
            new = torch.empty_like(state)
            following = self.layers[i + 1] if i + 1 < len(self.layers) else None
            block = following[1] if following and following[0] is kernels.block else None
            norm = block["norm_w"] if block else None
            if op is kernels.block:
                if x.size(-1) in (32, 64) and x.size(1) >= state.size(1):
                    op = narrow_block
                x, normed = op(params, x, state, new, normed, norm)
            else:
                if samples is not None and params["stride"] > 1:
                    from .haru_prefill import clip_tail

                    x, samples = clip_tail(x, samples, params["stride"])
                x, normed = op(params, x, state, new, norm, block["eps"] if block else 0.0, None)
            # The discarded first packet must not enter the microphone history.
            s.index_copy_(0, rows, new.masked_fill_(opening, 0) if encode else new)
        return x


def pack_microphones(requests):
    """Pack contiguous 3,200-sample f32 wire frames in scheduled order."""
    # NumPy stack can yield the GIL once per row to a busy socket thread.
    # Join the validated buffers in one pass. The tensor owns a reference to
    # the new writable buffer until the host-to-device copy is finished.
    data = bytearray().join(r.audio for r in requests)
    return torch.frombuffer(data, dtype=torch.float32).view(len(requests), 3200)


class SessionPrompts:
    """Optional slot-local opening embeddings and positions, stable across graph replays."""

    def __init__(self, model, lm, capacity, offset, last):
        self.model = model
        self.lm = lm
        self.offset = offset
        self.last = last
        self.offsets = torch.full((capacity,), offset, device=last.device, dtype=torch.long)
        self.openings = last.expand(capacity, -1).clone()
        self.custom = set()
        self.batch = None

    def capture(self, encoder, size, scratch):
        from .haru_prefill import PromptBatch

        self.stream = torch.cuda.Stream()
        self.batch = PromptBatch(self, size, scratch, Codec(encoder.layers, size, self.model.device))
        # Warmup uses the first physical rows before the listener starts.
        self.openings[:size].copy_(self.last.expand(size, -1))
        self.offsets[:size].fill_(self.offset)

    @torch.no_grad()
    def prepare_batch(self, requests):
        with torch.cuda.stream(self.stream):
            # A recycled row may still have a reset queued on the decode stream.
            self.stream.wait_stream(self.decode_stream)
            try:
                return self.batch.run(requests)
            finally:
                # Publish only fully installed rows, including on cancellation or error.
                self.stream.synchronize()

    @torch.no_grad()
    def prepare(self, slot, card, reference):
        from haru.prompt import build_prompt, prompt_length

        model = self.model
        samples = 0 if reference is None else len(reference)
        length = len(self.lm.timeline)
        n = prompt_length(model.tokenizer, card, samples, False, model.config.frame_samples)
        if n >= length:
            raise ValueError("session prompt exceeds context")
        prompt = build_prompt(model.config, model.codec, model.tokenizer, card, reference)
        if prompt.length != n:
            raise ValueError("unexpected Haru prompt length")
        inputs = model.embed(
            prompt.tokens, prompt.model_latents, prompt.user_latents, prompt.model_mask, prompt.user_mask
        )
        # Process the prefix as a sequence, without running the audio decoder or
        # sampling text. The last position produces frame zero in the usual batch.
        offset = n - 1
        cache = model.new_cache()
        if offset:
            model(inputs[None, :-1], cache)
        self.lm.install_prefix(slot, cache, offset)
        self.openings[slot].copy_(inputs[-1])
        self.offsets[slot] = offset
        self.custom.add(slot)
        return length - offset

    def release(self, slot):
        if slot in self.custom:
            self.custom.remove(slot)
            self.openings[slot].copy_(self.last[0])
            self.offsets[slot] = self.offset


class Frames:
    """One graph from microphone samples to PCM16. Spare rows are never live sessions."""

    def __init__(self, model, slots, length, card, buckets, *, session_prompts=False):
        from haru.prompt import build_prompt

        self.model = model
        self.slots = slots
        self.buckets = sorted(set(buckets))
        if not self.buckets or self.buckets[0] < 1 or self.buckets[-1] > slots:
            raise ValueError("invalid graph buckets")
        capacity = slots + max(b - (a + 1) for a, b in zip([0] + self.buckets, self.buckets))
        self.prompt_batch = min(16, slots) if session_prompts else 0
        total = capacity + max(0, self.prompt_batch - 1)
        self.lm = Backbone(model.lm, total, length)
        self.tokens = torch.zeros(capacity, device=model.device, dtype=torch.long)
        self.latents = torch.zeros(capacity, model.config.latent_dim, device=model.device)
        self.stream_ids = self.tokens.new_tensor([model.config.pad_token_id, model.config.eop_token_id])
        prompt = build_prompt(model.config, model.codec, model.tokenizer, card)
        inputs = model.embed(
            prompt.tokens, prompt.model_latents, prompt.user_latents, prompt.model_mask, prompt.user_mask
        )
        # The default character's deterministic prefix is shared. The
        # last position, noise, token sampling and all subsequent state are per caller.
        self.offset = prompt.length - 1
        self.limit = length - self.offset
        if self.limit <= 1:
            raise ValueError("card exceeds context")
        self.last = inputs[-1:]
        for i in range(self.offset):
            self.lm.step(inputs[i : i + 1], self.tokens[:1], self.tokens.new_tensor([i]))
        self.lm.save_prefix(self.offset)
        self.prompts = SessionPrompts(model, self.lm, total, self.offset, self.last) if session_prompts else None
        self._capture(capacity)

    def _capture(self, capacity):
        from haru.codec_triton.stream import _codec_layers

        model = self.model
        self.encoder, self.decoder = (Codec(layers, capacity, model.device) for layers in _codec_layers(model.codec))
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
        if self.prompts is not None:
            self.prompts.capture(self.encoder, self.prompt_batch, capacity)

    def forward(self, index, mic):
        model = self.model
        rows, steps = index.unbind()
        opening = steps[:, None, None] == 0
        mean = self.encoder.run(mic.unsqueeze(-1), rows, opening, encode=True)
        user = model.codec.sample(mean).float()
        x = model.embed(self.tokens.index_select(0, rows), self.latents.index_select(0, rows), user[:, 0])
        # This branch is resolved at capture. The default graph has no per-slot gathers here.
        last, offset = self.last, self.offset
        if self.prompts is not None:
            last = self.prompts.openings.index_select(0, rows)
            offset = self.prompts.offsets.index_select(0, rows)
        x = torch.where(opening[:, 0], last, x)
        h = self.lm.step(x, rows, steps + offset)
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
        n = len(requests)
        size = next(b for b in self.buckets if b >= n)
        graph, index, mic, output = self.graphs[size]
        first = [r.slot for r in requests if r.step == 0]
        if first:
            if self.prompts is not None:
                first = [slot for slot in first if slot not in self.prompts.custom]
            if first:
                self.lm.reset(self.tokens.new_tensor(first))
        rows = [r.slot for r in requests] + list(range(self.slots, self.slots + size - n))
        steps = [r.step for r in requests] + [0] * (size - n)
        index.copy_(torch.tensor([rows, steps]))
        mic[:n].copy_(pack_microphones(requests))
        graph.replay()
        pcm, tokens = output
        return list(zip(pcm[:n].cpu().numpy(), tokens[:n].tolist(), strict=True))
