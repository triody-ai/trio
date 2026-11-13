"""FastVideo's video sparse attention, written out: the oracle of cesium's."""

import math

import torch
import torch.nn.functional as F

TILE = (4, 4, 4)


def fastvideo_geometry(segments: tuple) -> tuple:
    """FastVideo's `_h3_segment_tile_geometry` (64-row tiles), from its `get_tile_partition_indices`,
    `construct_variable_block_sizes` and `get_non_pad_index`: (tile_partition_indices, variable_block_sizes,
    untile_combined_index, num_prefix_tiles, video_tile_spans)."""
    elems = math.prod(TILE)
    prefix_sizes, prefix_rows, video, cursor = [], [], [], 0
    for segment in segments:
        if isinstance(segment, tuple):
            video.append((cursor, segment))
            cursor += math.prod(segment)
            continue
        full, rem = divmod(segment, elems)
        prefix_sizes += [elems] * full + ([rem] if rem else [])
        prefix_rows.append(torch.arange(cursor, cursor + segment))
        cursor += segment
    parts, sizes, spans, at = [], [], [], len(prefix_sizes)
    for start, (T, H, W) in video:
        ts, hs, ws = TILE
        indices = torch.arange(T * H * W).reshape(T, H, W)
        ls, region = [], []
        for t in range(math.ceil(T / ts)):
            for h in range(math.ceil(H / hs)):
                for w in range(math.ceil(W / ws)):
                    cube = indices[
                        t * ts : min(t * ts + ts, T), h * hs : min(h * hs + hs, H), w * ws : min(w * ws + ws, W)
                    ]
                    ls.append(cube.flatten())
                    region.append(cube.numel())
        parts.append(torch.cat(ls) + start)
        sizes.append(torch.tensor(region))
        spans.append((at, at + len(region)))
        at += len(region)
    partition = torch.cat(prefix_rows + parts)
    block_sizes = torch.cat([torch.tensor(prefix_sizes, dtype=torch.long)] + sizes)
    n = block_sizes.numel()
    pad = torch.arange(n)[:, None] * elems + torch.arange(elems)[None, :]
    non_pad = pad[torch.arange(elems)[None, :] < block_sizes[:, None]]
    return partition, block_sizes, non_pad[torch.argsort(partition)], len(prefix_sizes), tuple(spans)


def fastvideo_block_mask(scores, num_prefix_tiles, sparsity, spans):
    """`_build_block_mask`, exempt: every query keeps the prefix columns and its top-k of the video's; prefix rows
    stay dense."""
    mask = torch.zeros_like(scores, dtype=torch.bool)
    for start, end in spans:
        k = max(1, min(math.ceil((1 - sparsity) * (end - start)), end - start))
        mask.scatter_(-1, scores[..., start:end].topk(k, dim=-1).indices + start, True)
    mask[..., :num_prefix_tiles] = True
    mask[:, :, :num_prefix_tiles, :] = True
    return mask


def fastvideo_vsa(q, k, v, gate, segments, sparsity):
    """FastVideo's H3 VSA over q, k, v, gate [S, heads, d] in packed order -> [S, heads, d] in packed order: tiled
    into a zero-padded buffer, pooled (sum over a tile's 64 slots / its size), scored, masked, a block-sparse
    attention whose keys past a tile's size are masked, then `addcmul` of the compressed attention and the
    gate, untiled."""
    _, block_sizes, untile, prefix, spans = fastvideo_geometry(segments)
    n, heads, d = block_sizes.numel(), q.shape[1], q.shape[2]

    def tile(x):
        buf = x.new_zeros((n * 64, heads, d))
        buf[untile] = x
        return buf

    tq, tk, tv, tg = (tile(x) for x in (q, k, v, gate))

    def pool(x):
        return (x.view(n, 64, heads, d).sum(dim=1, dtype=torch.float32) / block_sizes.view(-1, 1, 1)).permute(1, 0, 2)

    scores = pool(tq) @ pool(tk).transpose(-2, -1) / d**0.5
    mask = fastvideo_block_mask(scores[None], prefix, sparsity, spans)[0]
    token_tile = torch.arange(n).repeat_interleave(64)
    valid = (torch.arange(64)[None, :] < block_sizes[:, None]).reshape(-1)
    full = mask[:, token_tile][:, :, token_tile] & valid[None, None, :]
    o = F.scaled_dot_product_attention(*(x.transpose(0, 1)[None] for x in (tq, tk, tv)), attn_mask=full[None])
    out = o[0].transpose(0, 1).to(q.dtype)
    compressed = (torch.softmax(scores, dim=-1) @ pool(tv)).permute(1, 0, 2).to(out.dtype)
    out = torch.addcmul(out.view(n, 64, heads, d), compressed.unsqueeze(1), tg.view(n, 64, heads, d))
    return out.view(n * 64, heads, d)[untile]
