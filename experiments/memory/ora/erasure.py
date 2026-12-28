"""Notes 38–39. Hold decay and new writes fixed while masking selective erasure."""

import torch


def replay(state, q, k, v, g, beta, enabled):
    """[B,T,H,D] queries, keys and values. enabled is a T-vector."""

    def norm(x):
        return x.float() * torch.rsqrt(x.float().square().sum(-1, keepdim=True) + 1e-6)

    q = norm(q) / q.shape[-1] ** 0.5
    k = norm(k)
    rows = []
    r = state.float()
    for t in range(k.shape[1]):
        h = k[:, t, :, :, None]
        r = r * g[:, t, :, None, None].float().exp()
        correction = (h.transpose(-1, -2) @ r) * enabled[t]
        r = r + h * beta[:, t, :, None, None] * (v[:, t, :, None, :].float() - correction)
        rows.append((q[:, t, :, None, :] @ r).squeeze(-2))
    return torch.stack(rows, 1), r


def conditions(changed):
    return {
        "all": torch.ones_like(changed),
        "none": torch.zeros_like(changed),
        "changed": changed,
        "unchanged": ~changed,
    }


def score(delta):
    ref = delta["all"] - delta["none"]
    return {k: ((x - delta["none"]) * ref).sum() / ref.square().sum() for k, x in delta.items()}
