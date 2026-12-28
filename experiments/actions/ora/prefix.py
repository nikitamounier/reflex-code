"""Figure 21. Paired continuations sharing zero through five tokens."""

import torch

from experiments.common.codec import BASE

from .tokens import decode


def paired(net, context, first, noise, prefix):
    draws = len(noise)
    state = context.fork(draws * 2)
    h = first.expand(draws * 2, -1)
    ids = []
    for k in range(5):
        g = noise[:, :, k].clone()
        if k < prefix:
            g[:, 1] = g[:, 0]
        token = (net.scores(h) + g.flatten(0, 1)).argmax(-1)
        ids.append(token)
        if k < 4:
            state, h = net.forward(state, net.tokens(token[:, None] + BASE))
    return torch.stack(ids, -1).reshape(draws, 2, 5)


@torch.no_grad()
def remaining(net, codec, context, first, seed, trials=288, batch=16):
    gen = torch.Generator(device=first.device).manual_seed(seed)
    sums = first.new_zeros((6, 5, 2, 3), dtype=torch.float64)
    for i in range(0, trials, batch):
        g = (
            -torch.empty((min(trials - i, batch), 2, 5, 4096), device=first.device)
            .exponential_(generator=gen)
            .log()
        )
        for k in range(6):
            y = decode(codec, paired(net, context, first, g, k))
            sums[k] += (y[:, 0, ..., :3] - y[:, 1, ..., :3]).square().sum(0)
    return sums / (2 * trials)
