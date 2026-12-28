"""Notes 45–46. Replay all four intervening choices under all four histories."""

import torch


def grid(net, histories, previous, current):
    chosen = [net.action(h.fork(), previous)[1]["ids"] for h in histories]
    for i, h in enumerate(histories):
        for j, y in enumerate(chosen):
            s, _ = net.teacher(h.fork(), previous, y, evict=True)
            out = net.action(s, current)[1]
            yield i, j, out["scores"][:, 0, :4096].softmax(-1), out["ids"]


def project(grid):
    """Symmetric indirect effect projected onto total change."""
    num = den = 0
    for i, j in torch.combinations(torch.arange(4)):
        delta = grid[:, j, j] - grid[:, i, i]
        via = 0.5 * (grid[:, i, j] - grid[:, i, i] + grid[:, j, j] - grid[:, j, i])
        num += (via * delta).sum()
        den += delta.square().sum()
    return num / den
