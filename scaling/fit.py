"""Fit loss against log windows at fixed compute, then log loss against log FLOPs."""

from pathlib import Path

import numpy as np

RESULTS = Path(__file__).parent / "results"
C0 = 5.770496963805184e16
FLOPS_PER_WINDOW = 54.99e12


def load(name):
    return np.genfromtxt(
        RESULTS / f"{name}.csv", delimiter=",", names=True, dtype=None, encoding="utf-8"
    )


def fit(grid):
    curves = {}
    for budget in (16, 32, 64):
        rows = grid[grid["budget"] == budget]
        a, b, c = np.polyfit(np.log(rows["windows"]), rows["loss"], 2)
        if a <= 0:
            raise ValueError(f"No minimum at {budget} C0")
        curves[budget] = (a, b, c)
    minima = [c - b * b / (4 * a) for a, b, c in curves.values()]
    slope, offset = np.polyfit(np.log(list(curves)), np.log(minima), 1)
    return curves, slope, offset


def evaluate():
    grid = load("isoflop")
    _, slope, offset = fit(grid)
    validation = load("validation")
    endpoint = validation[validation["step"] == 114000].item()
    holdout = grid[grid["budget"] == 128]["loss"].item()
    for budget, loss in [(128, holdout), (endpoint[1] * FLOPS_PER_WINDOW / C0, endpoint[3])]:
        predicted = np.exp(offset + slope * np.log(budget))
        yield budget / 64, predicted, loss, 100 * (loss / predicted - 1)


if __name__ == "__main__":
    print(f"exponent {fit(load('isoflop'))[1]:.6f}")
    for ratio, predicted, loss, gap in evaluate():
        print(f"{ratio:.2f}×  predicted {predicted:.8f}  observed {loss:.8f}  gap {gap:+.2f}%")
