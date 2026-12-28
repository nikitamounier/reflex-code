"""Measure trajectory variance and noise swaps on one or more bimanual recordings."""

import argparse
import csv
import sys
from pathlib import Path

import torch
import yaml

from experiments.common.reflex import Cache, sort_history
from experiments.report import ROOT, rows
from reflex.policy import LivePolicy
from sample import read_history

from . import dct, noise, pca


def sorted_cache(cache):
    meta, order = sort_history(cache.meta)
    layers = tuple(tuple(t.index_select(2, order) for t in pair) for pair in cache.layers)
    return Cache(meta, layers, order)


@torch.inference_mode()
def measure(policy, recordings, groups=None, study="both", start=0, cutoffs=None):
    moments = []
    for index, path in enumerate(recordings, start):
        prompt, packets = read_history(path)
        if cutoffs is not None:
            cutoff = cutoffs[index]
            packets = [x for x in packets if x.time <= cutoff + 1e-7]
            if not packets:
                raise ValueError(f"{path} has no observations before {cutoff}")
        else:
            cutoff = packets[-1].time
        policy.reset(prompt)
        for packet in packets:
            policy.observe(packet)
        if not packets[-1].valid.all():
            raise ValueError("the trajectory panel requires both hands")
        cache = sorted_cache(policy.cache)
        if study != "noise":
            draws = pca.trajectories(policy.model, cache, cutoff, index)
            scores = dct.retained(draws[256:])
            for k, score in enumerate(scores, 1):
                yield index, f"dct_{k}", score
            moments.append(pca.moments(draws))
        if study == "trajectories":
            continue
        swaps = noise.sample(policy.model, cache, cutoff, index)
        for name, value in noise.effect(swaps).items():
            yield index, name, value.item()
        for name in ("ramp_only", "right_draw"):
            delta = (swaps[name] - swaps["left_draw"])[..., :3]
            yield (
                index,
                name + "_mm",
                delta.norm(dim=-1).mean().item() * policy.normalizer.position_scale * 1000,
            )

    if not moments:
        return
    for index, row in enumerate(
        pca.panel(moments, range(len(moments)) if groups is None else groups)
    ):
        for name, value in row.items():
            yield start + index, "pca_" + name, value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--study", choices=["both", "trajectories", "noise"], default="both")
    parser.add_argument(
        "--panel", type=Path, help="directory of recordings named by four-digit history index"
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--groups",
        type=lambda s: list(map(int, s.split(","))),
        help="comma-separated source IDs in recording order",
    )
    parser.add_argument("recordings", nargs="*")
    args = parser.parse_args()
    cutoffs = None
    if args.panel:
        if args.recordings or args.study == "both":
            parser.error("--panel requires one --study and no positional recordings")
        manifest = yaml.safe_load((ROOT.parent / "manifest.yaml").read_text())
        args.start, end = manifest["reflex"][args.study]["indices"]
        selected = [r for r in rows("histories") if args.start <= int(r["index"]) <= end]
        cutoffs = {int(r["index"]): float(r["cutoff_s"]) for r in selected}
        args.groups = [int(r["group_id"]) for r in selected]
        args.recordings = [args.panel / f"{i:04d}.npz" for i in cutoffs]
    if not args.recordings:
        parser.error("provide recordings or a panel")
    policy = LivePolicy.from_pretrained(args.checkpoint, device=args.device)
    writer = csv.writer(sys.stdout)
    writer.writerow(["index", "metric", "value"])
    with torch.autocast(
        policy.device.type, dtype=torch.bfloat16, enabled=policy.device.type == "cuda"
    ):
        writer.writerows(
            measure(policy, args.recordings, args.groups, args.study, args.start, cutoffs)
        )


if __name__ == "__main__":
    main()
