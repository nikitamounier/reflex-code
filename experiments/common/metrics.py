"""Projection, reconstruction and paired uncertainty."""

import numpy as np


def projection(change, reference):
    a, b = np.asarray(change, float), np.asarray(reference, float)
    return (a * b).sum() / np.square(b).sum()


def recovery(prediction, reference):
    return 1 - np.square(np.asarray(prediction) - reference).sum() / np.square(reference).sum()


def total_variation(a, b):
    return 0.5 * np.abs(a - b).sum(-1)


def bootstrap(rows, statistic, groups, seed=171226, repeats=2000):
    """Resample independent source groups, keeping paired trials together."""
    rng = np.random.default_rng(seed)
    units = [np.flatnonzero(np.asarray(groups) == g) for g in np.unique(groups)]

    def draw():
        idx = np.concatenate([units[i] for i in rng.integers(len(units), size=len(units))])
        return statistic(rows[idx])

    return np.quantile([draw() for _ in range(repeats)], [0.025, 0.975], axis=0)
