"""Figure 14. Exchange temporal modes between independent Gaussian draws."""

import math

import torch

from experiments.common.reflex import noise, solve


def modes(e):
    d = e.device
    t = torch.arange(1, 21, dtype=torch.float32, device=d)
    ramp = t / t.norm()
    last = torch.eye(20, device=d)[-1]
    const = torch.ones_like(t) / math.sqrt(20)
    dct = torch.cos(math.pi * (t - 0.5) / 20) / math.sqrt(10)
    gen = torch.Generator(device=d).manual_seed(927014)
    rnd = torch.randn(20, generator=gen, device=d)
    rnd = rnd / rnd.norm()
    orth = const - ramp * (ramp @ const)
    orth /= orth.norm()

    def project(q):
        return (e * q[None, :, None, None]).sum(1, keepdim=True) * q[None, :, None, None]

    r = project(ramp)
    typ = torch.arange(10, device=d)
    yield "ramp", r
    yield "ramp_xyz", r * (typ < 3)
    yield "ramp_rotation", r * ((typ >= 3) & (typ < 9))
    yield "ramp_grip", r * (typ == 9)
    yield "constant", project(const)
    yield "last", project(last)
    yield "random", project(rnd)
    yield "orthogonal", project(orth)
    yield "low2", project(const) + project(dct)
    yield "first10", e * (t <= 10)[None, :, None, None]
    yield "last10", e * (t > 10)[None, :, None, None]
    yield "xyz", e * (typ < 3)
    yield "rotation", e * ((typ >= 3) & (typ < 9))
    yield "grip", e * (typ == 9)


def design(e):
    a, b = e.chunk(2)
    names = ["left_draw", "right_draw", "repeat", "antithetic"]
    x = [a, b, a, -a]
    for k, step in modes(b - a):
        names.append(k)
        x.append(a + step)
        # Pairwise conservation for a projector, without solving the complement twice.
        assert torch.allclose(
            (step * (b - a - step)).sum((1, 2, 3)), step.new_zeros(len(step)), atol=0.0002
        )
    names.append("ramp_only")
    x.append(next(modes(a))[1])
    return names, torch.cat(x, 0)


@torch.no_grad()
def sample(model, cache, cutoff, index, pairs=12):
    eps = noise(2 * pairs, index, seed=829167, device=next(model.parameters()).device)
    names, x = design(eps)
    y = torch.cat([solve(model, cache, chunk, cutoff) for chunk in x.split(12)])
    return dict(zip(names, y.chunk(len(names)), strict=True))


def effect(samples):
    ref = samples["left_draw"][..., :3]
    mse = {k: (x[..., :3] - ref).square().mean() for k, x in samples.items()}
    return {k: v / mse["right_draw"] for k, v in mse.items()}
