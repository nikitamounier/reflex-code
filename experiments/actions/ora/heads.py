"""Figures 16, 18. Factor decoder attention and transplant a head's values."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class Trace:
    x: torch.Tensor
    attn: torch.Tensor
    v: torch.Tensor
    y: torch.Tensor


def begin(c, x, encoder):
    m = c.encoder if encoder else c.decoder
    if encoder:
        lat = m.input(c._compand(x)) + m.frame_positions
        q = m.latent_queries
    else:
        lat = c.quantizer.features_from_ids(x.view(-1, 5, 1)) + m.latent_positions_embed
        q = m.frame_queries
    return torch.cat((q.expand(len(x), -1, -1), lat), 1)


def core(block, x):
    t = block.norm_attention(x)
    z = F.linear(t, block.attention.in_proj_weight, block.attention.in_proj_bias)
    q, k, v = z.view(len(x), 10, 3, 8, 64).permute(2, 0, 3, 1, 4).unbind(0)
    a = (q @ k.transpose(-1, -2) / 8.0).softmax(-1)
    return Trace(x, a, v, a @ v)


def project(block, t, y):
    x = t.x + block.attention.out_proj(y.transpose(1, 2).reshape(len(y), 10, 512))
    return x + block.mlp(block.norm_mlp(x))


def read(c, x, encoder):
    m = c.encoder if encoder else c.decoder
    q = m.norm(x[:, :5])
    if encoder:
        return c.quantizer._bound(q)[:, :, 0]
    return m.output(q)


def forward(c, x, enc):
    r = begin(c, x, enc)
    tr = []
    for b in (c.encoder if enc else c.decoder).blocks:
        t = core(b, r)
        r = project(b, t, t.y)
        tr.append(t)
    return read(c, r, enc), tr


def response(out, enc, hand):
    # Mean over temporal queries for the decoder. In the encoder the second
    # latent's high digit has reversed polarity for right-gripper closure.
    if enc:
        return out[..., 1, 1:3].mean(-1) if hand == 0 else -out[..., 1, 0]
    return out[..., 9 + 10 * hand].mean(-1)


def hybrid(t, src, mode, enc):
    if mode in ("query", "all", "latent"):
        return src.y
    if mode == "weights":
        return src.attn @ t.v
    if mode == "values":
        return t.attn @ src.v
    if mode == "direct":
        # Source values only. Encoder sources are the five action frames.
        # Decoder source is the second latent row, after the five queries.
        ix = slice(5, 10) if enc else slice(6, 7)
        return t.y + t.attn[:, :, :, ix] @ (src.v[:, :, ix] - t.v[:, :, ix])
    raise KeyError(mode)


def single(c, enc, base, src, layer, mode):
    """Vectorize eight independent, one-head transplants at the same layer."""
    mod = c.encoder if enc else c.decoder
    t = base[layer]
    alt = hybrid(t, src[layer], mode, enc)
    which = torch.arange(10, device=alt.device)
    rows = which < 5 if mode != "latent" else which >= 5
    if mode == "all":
        rows = which >= 0
    y = t.y.expand(8, -1, -1, -1, -1).clone()
    ix = torch.arange(8, device=y.device)
    y[ix, :, ix] = torch.where(
        rows[None, None, :, None], alt.permute(1, 0, 2, 3), t.y.permute(1, 0, 2, 3)
    )
    x = t.x.repeat(8, 1, 1)
    b = mod.blocks[layer]
    x = x + b.attention.out_proj(y.flatten(0, 1).transpose(1, 2).reshape(len(x), 10, 512))
    x = x + b.mlp(b.norm_mlp(x))
    for b in mod.blocks[layer + 1 :]:
        buf = core(b, x)
        x = project(b, buf, buf.y)
    return read(c, x, enc).view(8, len(t.x), 5, -1)
