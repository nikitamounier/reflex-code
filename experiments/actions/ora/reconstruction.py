"""Note 16. Greedy one-level FSQ improvements with a fixed decoder."""

import math

import numpy as np
import torch
from torch.nn.functional import normalize as unit

from experiments.common.codec import denorm, normalize

N_STEPS = 8


def normal(x):
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return torch.as_tensor(normalize(x.reshape(-1, 5, 20)), device="cuda", dtype=torch.float32)


def affine():
    y = denorm(np.stack([np.zeros(20, dtype="f"), np.ones(20, dtype="f")]))
    off, top = torch.as_tensor(y, dtype=torch.float32, device="cuda")
    return off, top - off


def physical(z, af):
    a, b = af
    return (a + b * z).reshape(*z.shape[:-1], 2, 10)


def matrix(a):
    x = unit(a[..., 3:6], dim=-1)
    v = a[..., 6:9]
    y = unit(v - (v * x).sum(-1, keepdim=True) * x, dim=-1)
    return torch.stack([x, y, torch.linalg.cross(x, y)], -1)


def distance(x, y):
    d = (x[..., :3] - y[..., :3]).square().sum(-1) / (0.010**2)
    a = (matrix(x) - matrix(y)).square().sum((-2, -1))
    # ||R-Q||_F^2 = 8 sin^2(theta / 2)
    angle = (torch.asin((a / 8).clamp(0.0, 1.0).sqrt()) * (2 / math.radians(5))).square()
    claw = (x[..., 9] - y[..., 9]).square() / 0.01
    return torch.stack([d, angle, claw], -1).mean((-3, -2))


def latent(c, x):
    return c.quantizer._bound(c.encoder(c._compand(x))).reshape(-1, 5, 4)


def rounded(c, codes):
    # Even number of levels. All centers are half integers around zero.
    return torch.round(codes + c.quantizer.grid_shift) - c.quantizer.grid_shift


def numbers(c, codes):
    return ((codes + 3.5).round().long() * c.quantizer.radix).sum(-1)


def read_cont(c, codes):
    z = c.decoder(c.quantizer.out_proj(codes))
    return c._uncompand(c._bound_output(z))


def decode_many(c, x, af):
    ys = []
    for t in x.reshape(-1, 5, 4).split(512):
        ys.append(physical(read_cont(c, t), af))
    return torch.cat(ys).view(*x.shape[:-2], 5, 2, 10)


def choose(v, k):
    return v[torch.arange(len(v), device=v.device), k]


def search(codec, target):
    q = rounded(codec, latent(codec, normal(target)))
    basis = torch.eye(20, device=q.device).view(20, 5, 4)
    steps = torch.cat([basis[:1] * 0, basis, -basis])
    reference = torch.as_tensor(target, device=q.device)
    af = affine()
    for _ in range(N_STEPS):
        candidates = q[:, None] + steps
        valid = (candidates.abs() <= 3.5).all((-2, -1))
        pred = decode_many(codec, candidates.clamp(-3.5, 3.5), af)
        loss = distance(pred, reference[:, None]).sum(-1)
        ix = loss.masked_fill(~valid, math.inf).argmin(-1)
        q = choose(candidates, ix)
        yield numbers(codec, q), choose(pred, ix)
