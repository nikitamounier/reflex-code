"""Render action and memory measurements without model weights."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from .report import asset, rows

BLUE, TEAL = "#42669a", "#168578"


def layout():
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    return fig, axes.flat


def actions():
    fig, (a, b, c, d, e, f) = layout()
    data = rows("trajectories")
    energy = np.array([[float(r[f"dct_{k}"]) for k in range(1, 21)] for r in data])
    a.plot(range(1, 21), energy.mean(0), color=BLUE)
    a.set(title="Position variance", xlabel="DCT terms per coordinate", ylim=(0, 1.05))
    swaps = {r["mode"]: float(r["position"]) for r in rows("noise")}
    names = ["ramp", "constant", "last", "random"]
    b.bar(names, [swaps[k] for k in names], color=BLUE)
    b.set(title="Noise swaps", ylim=(0, 1))
    share = np.asarray(asset("codec")["share"])
    for j, (label, color) in enumerate([("Left", BLUE), ("Right", TEAL)]):
        c.bar(
            np.arange(1, 6) + 0.36 * (j - 0.5), share[:, j, 2], width=0.36, label=label, color=color
        )
    c.legend(frameon=False)
    c.set(title="Grip variance", xlabel="Token")
    d.bar(
        ["Measured", "Previous target"],
        [int(r["correct"]) / int(r["total"]) for r in rows("reversals")],
        color=TEAL,
    )
    d.set(title="Reversal accuracy", ylim=(0, 1))
    e.imshow(asset("decoder")["attention"], vmin=0, vmax=1, cmap="Blues", aspect="auto")
    e.set(
        title="Decoder attention",
        xlabel="Timestep 1–5  /  Token 1–5",
        ylabel="Head",
        yticks=range(8),
    )
    e.yaxis.set_major_formatter("{x:.0f}")
    f.bar(range(1, 6), [float(r["credit"]) for r in rows("prefix")], color=TEAL)
    f.set(title="First target variance", xlabel="Token")
    return fig


def memory():
    fig, (a, b, c, d, e, f) = layout()
    for r in rows("recall"):
        rate = [int(r[k]) / int(r["total"]) for k in ("round", "128", "near", "range", "refine")]
        a.plot(rate, label=f"{r['source']} {r['tokens']}", marker=".", lw=1.5)
    a.set(
        title="Exact token recovery",
        xticks=range(5),
        xticklabels=["Round", "128", "Near", "Range", "Final"],
    )
    a.legend(frameon=False, fontsize=7)
    h = asset("history")
    for key, color in zip(("observed", "translated"), (BLUE, TEAL), strict=True):
        b.plot(h["lead_ms"], h["mse_mm2"][key], label=key, color=color)
    b.yaxis.set_major_formatter("{x:.0f}")
    b.set(title="Wrist MSE (mm²)", xlabel="Forecast horizon (ms)")
    b.legend(frameon=False)
    patch = asset("patching")
    for key, label, color in [("front", "Selected", BLUE), ("control", "Control", TEAL)]:
        c.plot(patch["lead_ms"], patch["passage"][key], label=label, color=color)
    c.set(title="Value swaps", xlabel="Forecast horizon (ms)")
    c.legend(frameon=False)
    data = asset("branches")
    for ax, key, title in [
        (d, "action_share", "Earlier action share"),
        (e, "mediated_share", "Mediated share"),
    ]:
        mean, low, high = np.asarray(data[key]).T
        ax.bar(
            ["Decision 3", "Decision 4"],
            mean,
            yerr=[mean - low, high - mean],
            color=BLUE,
            capsize=3,
        )
        ax.set(title=title, ylim=(0, 1.05))
    stats = asset("endpoints")
    mean, low, high = np.asarray([stats[k] for k in ("endpoint", "path")]).T
    f.bar(["Endpoint", "Full path"], mean, yerr=[mean - low, high - mean], color=TEAL, capsize=3)
    f.set(title="Explained change", ylim=(0, 1))
    return fig


if __name__ == "__main__":
    folder = Path("figures")
    folder.mkdir(exist_ok=True)
    for plot in (actions, memory):
        fig = plot()
        fig.savefig(folder / f"{plot.__name__}.svg")
        plt.close(fig)
