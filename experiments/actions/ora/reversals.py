"""Figure 17. Compare two origins with the same absolute target trajectory."""

import torch

from .velocity import roundtrip, slope


def compare(codec, x, previous_endpoint):
    offset = x.new_zeros(x.shape)
    offset[..., :3] = previous_endpoint[:, None]
    displacement = x[..., :3].mean(1)
    v = slope(x)
    eligible = (v.norm(dim=-1) >= 0.001) & (displacement.norm(dim=-1) >= 0.005)
    returning = (displacement * v).sum(-1) < 0

    def score(y):
        return (slope(y) * v).sum(-1) > 0

    both = torch.stack([score(roundtrip(codec, x)), score(roundtrip(codec, x - offset) + offset)])
    return both[:, eligible & returning], both[:, eligible & ~returning]
