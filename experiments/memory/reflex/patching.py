"""Figure 28. Exchange history values at selected query heads before attention."""

import torch

from experiments.common.reflex import Tiles, make_query, solve

HEADS = ((16, 12), (18, 15), (12, 4), (14, 12))
CONTROL = tuple((layer, (head + 1) % 16) for layer, head in HEADS)


class PatchedAttention:
    def __init__(self, model, base, donor, query, indices, heads=None):
        self.base, self.donor = base, donor
        self.indices = indices
        self.heads = heads
        self.depth = len(base.layers)
        self.layer = 0
        self.plan = Tiles(base.meta, query, window=model.cfg.history_seconds)
        self.group = model.cfg.query_heads // model.cfg.kv_heads

    def __call__(self, q, k, v):
        layer = self.layer
        self.layer = (layer + 1) % self.depth
        idx = self.indices
        values = self.donor.layers[layer][1]
        patched = v.clone()
        patched[:, :, idx] = values[:, :, idx]
        changed = self.plan(q, k, patched)
        if self.heads is None:
            return changed
        normal = self.plan(q, k, v)
        for layer_id, h in self.heads:
            if layer_id == layer:
                normal[:, h] = changed[:, h]
        return normal


def run(model, base, donor, noise, cutoff, heads=None):
    if not torch.equal(base.order, donor.order):
        raise ValueError("history token order changed")
    # The final two physical state rows are the latest left/right packet.
    indices = base.order.topk(2).indices
    _, query = model.inputs.queries(make_query(noise, cutoff))
    plan = PatchedAttention(model, base, donor, query, indices, heads)
    return solve(model, base, noise, cutoff, plan=plan)[:, 3, :, :3]


@torch.inference_mode()
def compare(model, history, origin, forecast, cutoff, index):
    """Bidirectional changes in normalized wrist XYZ at 200 ms."""
    from experiments.common.reflex import noise, prefill

    from .history import counterfactual

    actual = prefill(model, history)
    shifted = prefill(model, counterfactual(history, origin, forecast))
    x = noise(8, index, seed=225882, device=history.states.device)

    def predict(cache):
        return solve(model, cache, x, cutoff)[:, 3, :, :3]

    a, b = predict(actual), predict(shifted)
    changes = {"full": torch.stack([b - a, a - b])}
    for key, heads in (("current", None), ("selected", HEADS), ("control", CONTROL)):
        changes[key] = torch.stack(
            [
                run(model, actual, shifted, x, cutoff, heads) - a,
                run(model, shifted, actual, x, cutoff, heads) - b,
            ]
        )
    return changes
