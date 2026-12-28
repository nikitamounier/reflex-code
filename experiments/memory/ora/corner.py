"""Figure 25. Copy a corner value into the common AB run with fixed Q and K."""

import torch

from experiments.common.hooks import output


def pairs(a, b):
    return dict(ab=(a, b), ba=(b, a), aa=(a, a), bb=(b, b))


def receive(net, context, obs, index, donor=None, layer=11, head=6):
    attn = net.text.layers[layer].self_attn
    kv_head = head // (net.text.config.num_attention_heads // net.text.config.num_key_value_heads)
    part = slice(kv_head * attn.head_dim, (kv_head + 1) * attn.head_dim)
    saved = []

    def change(v):
        saved.append(v[:, index, part].clone())
        if donor is None:
            return v
        v = v.clone()
        v[:, index, part] = donor
        return v

    if donor is None:
        with output(attn.v_proj, change):
            _, h = net.forward(context.fork(), obs)
    else:
        # GQA shares V. Extract the selected head after gating and replay only
        # that head's contribution at the final query in the unmodified run.
        target = slice(head * attn.head_dim, (head + 1) * attn.head_dim)
        selected = []

        def record(module, args):
            selected.append(args[0][:, -1, target].clone())

        def patch(module, args):
            x = args[0].clone()
            x[:, -1, target] = selected[0]
            return (x,)

        with output(attn.v_proj, change), attn.o_proj.register_forward_pre_hook(record):
            net.forward(context.fork(), obs)
        with attn.o_proj.register_forward_pre_hook(patch):
            _, h = net.forward(context.fork(), obs)
    return saved[0], net.scores(h).softmax(-1)


@torch.no_grad()
def probe(net, runs, index):
    base = runs["ab"]
    p = {}
    for name, args in runs.items():
        donor, _ = receive(net, *args, index)
        _, p[name] = receive(net, *base, index, donor)

    def tv(a, b):
        return 0.5 * (p[a] - p[b]).abs().sum(-1)

    return tv("ab", "ba"), tv("bb", "aa")
