"""Note 13. Nearest cosine neighbor in each action vocabulary."""

import torch
from torch.nn.functional import normalize

from .tokens import digits


def neighbors(weight):
    x = normalize(weight.float(), dim=-1)
    if len(x) != 4096:
        raise ValueError("pass only the 4096 action rows")
    sim = x @ x.T
    nearest = sim.fill_diagonal_(-torch.inf).argmax(-1)
    grid = digits(torch.arange(len(x), device=x.device))
    return (grid[nearest] - grid).abs().sum(-1) == 1
