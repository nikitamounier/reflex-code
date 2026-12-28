"""Note 47. Leave one task out. Share temporal weights across both wrists and XYZ."""

import numpy as np


def gram(x, y):
    """Signed contrasts [cases,...,5,2,3]. Pool dates and sources within each case."""
    if x.shape != y.shape or x.shape[-3:] != (5, 2, 3):
        raise ValueError("expected matched five-step wrist trajectories")
    z = np.concatenate((x, y), axis=-3).astype(float).reshape(len(x), -1, 10, 6)
    return np.einsum("ntic,ntjc->nij", z, z)


def compare(moments, tasks, weights=None, penalty=0.001):
    tasks = np.asarray(tasks)
    if len(np.unique(tasks)) < 2:
        raise ValueError("at least two tasks required")
    if weights is not None:
        moments = moments * np.asarray(weights)[:, None, None]
    totals = moments.sum(0)
    explained = np.zeros(2)
    for task in np.unique(tasks):
        hold = moments[tasks == task].sum(0)
        train = totals - hold
        for j, start in enumerate((4, 0)):
            cov = train[start:5, start:5]
            ridge = max(1e-10, penalty * cov.trace() / len(cov))
            w = np.linalg.solve(cov + ridge * np.eye(len(cov)), train[start:5, 5:])
            pred = w.T @ hold[start:5, start:5] @ w
            explained[j] += np.trace(2 * w.T @ hold[start:5, 5:] - pred)
    return explained / totals[5:, 5:].trace()
