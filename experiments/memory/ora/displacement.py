"""Figure 23. Cross old state and incoming values in a pair of recurrent heads."""

import torch

from experiments.common.hooks import kernel, recurrent


def shifted(state, mm=1.0, hand=0, axis=0):
    state = state.copy()
    state[10 * hand + axis] += mm / 1000
    return state


@torch.no_grad()
def patch(net, context, obs, previous=None, current=None, heads=(4, 5), layer=9):
    state = context.fork()
    if previous is not None:
        recurrent(state, layer)[:, list(heads)] = recurrent(previous, layer)[:, list(heads)]
    captured = {}

    def hook(i, fn, q, k, v, g, beta, **kwargs):
        if i == layer:
            captured["v"] = v.detach().clone()
            if current is not None:
                v = v.clone()
                v[:, :, list(heads)] = current[:, :, list(heads)]
        return fn(q, k, v, g=g, beta=beta, **kwargs)

    with kernel(net, hook):
        after, h = net.forward(state, obs)
    return after, h, captured["v"]


def contrast(before, earlier, current):
    return torch.nn.functional.cosine_similarity(earlier - before, current - before, dim=-1)
