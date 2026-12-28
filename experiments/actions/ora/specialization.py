"""Figure 16. Conditional variance under each slot's T=1 distribution."""

import torch

from .tokens import sweep


def centered(codec, ids, logits):
    for values, logit in zip(sweep(codec, ids), logits, strict=True):
        p = logit[:4096].double().softmax(0).reshape(-1, 1, 1, 1)
        yield values - (p * values).sum(0), p


def variance(codec, ids, logits):
    return torch.stack([(p * x.square()).sum((0, 1)) for x, p in centered(codec, ids, logits)])


def share(variances):
    v = variances.sum(0)
    return v / v.sum(0).clamp_min(1e-20)
