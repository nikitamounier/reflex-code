"""Figure 26. Decode 3D motion of both wrists from two recurrent outputs."""

import numpy as np

from experiments.common.hooks import kernel


def capture(net, state, obs, index):
    saved = []

    def hook(i, fn, *args, **kw):
        out = fn(*args, **kw)
        if i == 9:
            saved.append(out[0][:, index, [4, 5]].flatten(1).float())
        return out

    with kernel(net, hook):
        net.forward(state.fork(), obs)
    return saved[0]


def ridge(x, y, lam=0.01):
    gram = x @ x.T
    gram = gram + lam * np.trace(gram) * np.eye(len(x)) / len(x)
    return x.T @ np.linalg.solve(gram, y.reshape(len(x), 6))


def score(x, w, y):
    err = x @ w - y.reshape(-1, 6)
    return 1 - np.square(err.reshape(-1, 2, 3)).sum((0, 2)) / np.square(y.reshape(-1, 2, 3)).sum(
        (0, 2)
    )
