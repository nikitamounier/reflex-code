"""Figure 22. Inject uniform independent tokens before eviction."""

import numpy as np
import torch

from experiments.common.hooks import recurrent

from .readout import features


@torch.no_grad()
def capture(net, context, obs, seed, n=256, batch=32):
    ids = np.random.default_rng(seed).integers(4096, size=(n, 5))
    for labels in torch.as_tensor(ids, device=obs.ids.device).split(batch):
        s, _ = net.teacher(context.fork(len(labels)), obs.expand(len(labels)), labels, evict=True)
        yield features(s), recurrent(s, 0).float(), labels
