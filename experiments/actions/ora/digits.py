"""Note 14. Fit additive digit effects at token A. Read out C with B fixed."""

import torch

from experiments.common.codec import BASE
from experiments.common.hooks import output

from .tokens import digits


def fit(hidden):
    d = digits(torch.arange(4096, device=hidden.device))
    return torch.stack(
        [torch.stack([hidden[col == i].float().mean(0) for i in range(8)]) for col in d.T]
    )


def effect(table, old, new):
    i = torch.arange(4, device=table.device)
    return (table[i, digits(new)] - table[i, digits(old)]).sum(-2)


@torch.no_grad()
def third(net, context, ids, layer=0, shift=None):
    block = net.tokens(ids[:, :2].long() + BASE)
    cache = context.fork(len(ids))
    if layer == 0:
        if shift is not None:
            block.emb[:, 0] += shift.to(block.emb)
        _, last = net.forward(cache, block)
    else:

        def edit(x):
            if shift is None:
                return x
            h = x[0] if isinstance(x, tuple) else x
            h = h.clone()
            h[:, 0] += shift.to(h)
            return (h, *x[1:]) if isinstance(x, tuple) else h

        with output(net.text.layers[layer - 1], edit):
            _, last = net.forward(cache, block)
    return net.scores(last).softmax(-1)


def reference(net, context, layer, batch=32):
    from experiments.common.hooks import output

    values = []

    def record(x):
        hidden = x[0] if isinstance(x, tuple) else x
        values.append(hidden[:, 0].detach().clone())
        return x

    with torch.no_grad():
        for ids in torch.arange(4096, device=net.embed.weight.device).split(batch):
            tokens = net.tokens(ids[:, None] + BASE)
            if layer == 0:
                record(tokens.emb)
            else:
                with output(net.text.layers[layer - 1], record):
                    net.forward(context.fork(len(ids)), tokens)
    return fit(torch.cat(values))
