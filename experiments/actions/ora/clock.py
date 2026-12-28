"""Figure 19. Reverse time-only reads or isolate their linear component."""

import torch
import torch.nn.functional as F

from .heads import begin, core, project, read


def intervention(codec, ids, mode):
    x = begin(codec, ids, False)
    block, *rest = codec.decoder.blocks
    trace = core(block, x)
    attn = trace.attn[:, :, :5, :5]
    mass = attn.sum(-1, keepdim=True)
    time = (attn / mass) @ trace.v[:, :, :5]
    y = trace.y.clone()
    if mode == "reverse":
        y[:, :, :5] += mass * (time.flip(2) - time)
    x = x + block.attention.out_proj(y.transpose(1, 2).reshape(len(x), 10, 512))
    if mode in ("keep", "remove"):
        t = x.new_tensor([-2, -1, 0, 1, 2])
        slope = torch.einsum("bhtc,t->bhc", time, t).flatten(1)
        d = F.normalize(F.linear(slope, block.attention.out_proj.weight), dim=-1)
        mean = x[:, :5].mean(1, keepdim=True)
        component = ((x[:, :5] - mean) * d[:, None]).sum(-1, keepdim=True) * d[:, None]
        x[:, :5] = mean + component if mode == "keep" else x[:, :5] - component
    elif mode not in ("reverse", "native"):
        raise ValueError(mode)
    x = x + block.mlp(block.norm_mlp(x))
    for block in rest:
        trace = core(block, x)
        x = project(block, trace, trace.y)
    return codec._uncompand(codec._bound_output(read(codec, x, False)))
