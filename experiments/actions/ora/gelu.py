"""Figure 20. Remove the time-varying gain on a shared action input."""

from contextlib import ExitStack

import torch
from torch.nn.functional import gelu


def equalize(a, b):
    dx = b - a
    small = dx.abs() < 1e-7
    derivative = (
        0.5 * (1 + torch.erf(a / 2**0.5)) + a * torch.exp(-0.5 * a * a) / (2 * torch.pi) ** 0.5
    )
    g = torch.where(small, derivative, (gelu(b) - gelu(a)) / dx.masked_fill(small, 1))
    return gelu(b) - (g - g.mean(1, keepdim=True)) * dx.mean(1, keepdim=True)


def intervene(codec, left, right):
    from .clock import intervention

    def hook(module, inputs, out):
        a, b = inputs[0].chunk(2)
        result = out.clone()
        result[len(a) :, :5] = equalize(a[:, :5], b[:, :5])
        return result

    with ExitStack() as stack:
        modules = [m for m in codec.decoder.modules() if isinstance(m, torch.nn.GELU)]
        if len(modules) != 4:
            raise ValueError("expected four decoder GELUs")
        for m in modules:
            stack.enter_context(m.register_forward_hook(hook))
        return intervention(codec, torch.cat([left, right]), "native").chunk(2)
