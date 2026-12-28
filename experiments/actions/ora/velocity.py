"""Figure 17. Separate displacement, internal velocity and orientation."""

import torch

from .reconstruction import affine, latent, normal, physical, read_cont, rounded


def roundtrip(codec, chunks, quantize=True):
    codes = latent(codec, normal(chunks))
    if quantize:
        codes = rounded(codec, codes)
    return physical(read_cont(codec, codes), affine()).reshape(chunks.shape)


def slope(x):
    t = x.new_tensor([-2, -1, 0, 1, 2])
    return torch.einsum("...thc,t->...hc", x[..., :3], t) / 10


def variants(x):
    flat = x.mean(-3, keepdim=True).expand_as(x).clone()
    flat[..., 3:9] = x[..., 2:3, :, 3:9]
    yield "stationary", flat
    for name, key in [("position", slice(0, 3)), ("orientation", slice(3, 9))]:
        a = flat.clone()
        a[..., key] = x[..., key]
        yield name, a
    a = flat.clone()
    a[..., :3] = 0
    yield "zero_displacement", a


def perturb(codec, x, quantize=True):
    y = roundtrip(codec, x, quantize)
    for basis in ([1] * 5, [-2, -1, 0, 1, 2]):
        d = x.new_tensor(basis)
        d = 0.008 * d / d.square().mean().sqrt()
        for hand in range(2):
            for axis in range(3):
                a = x.clone()
                a[:, :, hand, axis] += d
                delta = roundtrip(codec, a, quantize) - y
                yield (delta[:, :, hand, axis] @ d) / d.square().sum()
