"""Figure 24. Split each gated delta update into surviving state and new writes."""

import torch

from experiments.common.hooks import kernel, recurrent


def capture(net, context, block):
    writes = {}

    def hook(i, fn, q, k, v, g, beta, **kw):
        cfg = {**kw, "initial_state": None, "output_final_state": True}
        writes[i] = fn(q, k, v, g=g, beta=beta, **cfg)[1]
        return fn(q, k, v, g=g, beta=beta, **kw)

    with kernel(net, hook):
        state, _ = net.forward(context.fork(), block)
    return state, writes


@torch.no_grad()
def transplant(state, writes, donor):
    result = state.fork()
    for i, b in writes.items():
        recurrent(result, i).add_(donor[i] - b)
    return result
