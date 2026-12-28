"""Fit on 256 conditional draws, score on the next 256."""

import numpy as np
import torch

from experiments.common.reflex import noise, solve


@torch.no_grad()
def trajectories(model, cache, cutoff, index):
    eps = noise(512, index, seed=837291, device=next(model.parameters()).device)
    return torch.cat([solve(model, cache, x, cutoff) for x in eps.split(16)])[..., :3].cpu().numpy()


def moments(samples):
    train, test = np.split(np.asarray(samples, dtype=float).reshape(512, 120), 2)
    return np.cov(train.T), np.cov(test.T)


def axes(cov, n=4):
    return np.linalg.eigh(cov)[1][:, ::-1][:, :n]


def scores(train, test, index, others=None):
    basis = axes(train)
    rng = np.random.default_rng(927011 + index)
    # The control first permutes all 400 outputs, then the 120 wrist coordinates.
    rng.permutation(400)
    rng.choice([-1, 1], (400, 1))
    shuffled = basis[rng.permutation(120)] * rng.choice([-1, 1], (120, 1))
    variants = dict(within=basis, scrambled=shuffled)
    if others is not None:
        norm = others / np.trace(others, axis1=1, axis2=2)[:, None, None]
        variants["cross"] = axes(norm.mean(0))
    return {name: np.trace(w.T @ test @ w) / np.trace(test) for name, w in variants.items()}


def panel(moments, groups):
    train, test = map(np.stack, zip(*moments, strict=True))
    groups = np.asarray(groups)
    if len(groups) != len(train):
        raise ValueError("one source group per history required")
    for i, group in enumerate(groups):
        other = train[groups % 2 != group % 2]
        yield scores(train[i], test[i], i, other if len(other) else None)
