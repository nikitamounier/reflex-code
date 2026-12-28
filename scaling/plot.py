from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scaling.fit import C0, evaluate, fit, load


def plot(folder=Path("figures")):
    folder.mkdir(exist_ok=True, parents=True)
    grid = load("isoflop")
    curves, slope, offset = fit(grid)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    colors = ["#42669a", "#7865b2", "#168578"]
    for (budget, coeff), color in zip(curves.items(), colors, strict=True):
        rows = grid[grid["budget"] == budget]
        w = rows["windows"]
        x = np.linspace(np.log(w.min()), np.log(w.max()))
        left.plot(np.exp(x) / 900, np.polyval(coeff, x), color=color, label=f"{budget} C₀")
        left.scatter(w / 900, rows["loss"], color=color, marker="s")
        a, b, c = coeff
        right.scatter(budget * C0, c - b * b / (4 * a), color=color, marker="s")
    left.set(xscale="log", xlabel="UMI hours", ylabel="Validation loss")
    left.legend(frameon=False)
    x = np.geomspace(16, 22000)
    right.plot(x * C0, np.exp(offset) * x**slope, "--", color="#506879")
    for mult, _, loss, gap in evaluate():
        right.scatter(mult * 64 * C0, loss, color="#d59e32", marker="s")
        right.annotate(
            f"{mult:.0f}×  {gap:+.2f}%",
            (mult * 64 * C0, loss),
            xytext=(-28, 12),
            textcoords="offset points",
        )
    right.set(xscale="log", yscale="log", xlabel="Policy FLOPs", ylabel="Validation loss")
    fig.savefig(folder / "scaling.svg")
    train, val = load("pretraining"), load("validation")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    left.plot(train["step"], train["loss"], color=colors[0], lw=0.35, rasterized=True)
    for k, color in zip(("prefix_0", "prefix_6"), colors[:2], strict=True):
        right.plot(val["step"], val[k], label=k.replace("_", " "), color=color)
    left.set(xlabel="Update", ylabel="Training loss", yscale="log")
    right.set(xlabel="Update", ylabel="Validation loss")
    right.legend(frameon=False)
    fig.savefig(folder / "training.svg")


if __name__ == "__main__":
    plot()
