"""Fit the digit readout and layer-zero prior on a separate training panel."""

import argparse

import numpy as np
import torch

from . import readout


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: torch.from_numpy(data[k]).cuda() for k in ("features", "state", "ids", "tail")}


@torch.inference_mode()
def reconstruct(train, test):
    if not torch.equal(train["tail"], test["tail"]):
        raise ValueError("the observation suffix must be constant across panels")
    cfg = readout.ZeroLayer(train["tail"])
    probe = readout.fit_digits(train["features"].float(), train["ids"])
    prior = readout.prior_fit(cfg, train["ids"], train["state"].float())
    digits = readout.propose(test["features"].float(), probe)
    return torch.cat(
        [
            readout.refine(cfg, state.float(), d, prior)
            for state, d in zip(test["state"].split(16), digits.split(16), strict=True)
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    args = parser.parse_args()
    train, test = load(args.train), load(args.test)
    guesses = reconstruct(train, test)
    hits = (guesses == test["ids"][:, None]).all(-1).sum(0)
    for name, n in zip(("round", "128", "near", "range", "refine"), hits.tolist(), strict=True):
        print(f"{name:10} {n}/{len(guesses)}")


if __name__ == "__main__":
    main()
