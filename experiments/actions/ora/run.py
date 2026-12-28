"""Decode the token edit and measure all five conditional substitutions."""

import argparse

import numpy as np
import torch

from experiments.common.codec import gpu_codec

from . import clock, gelu, heads, specialization, temporal, tokens


@torch.inference_mode()
def measure(codec, ids, logits):
    _, traces = heads.forward(codec, ids, False)
    yield "attention", torch.stack([t.attn[:, :, :5].mean((0, 2)) for t in traces])
    yield "reverse", clock.intervention(codec, ids, "reverse")
    yield "native", clock.intervention(codec, ids, "native")
    yield "equalized", gelu.intervene(codec, ids, ids.roll(1, 0))[1]
    if logits is not None:
        if logits.shape != (len(ids), 5, 4096):
            raise ValueError("expected action logits [N,5,4096]")
        v = []
        freq = []
        for row, z in zip(ids, logits, strict=True):
            v.append(specialization.variance(codec, row, z))
            freq.append(temporal.decompose(codec, row, z))
        yield "variance", torch.stack(v)
        yield "share", specialization.share(torch.stack(v))
        yield "temporal", torch.stack(freq)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", help="NPZ containing ids and conditional logits")
    parser.add_argument("--output", default="ora.npz")
    args = parser.parse_args()
    codec = gpu_codec()
    logits = None
    if args.panel:
        with np.load(args.panel, allow_pickle=False) as f:
            ids = torch.as_tensor(f["ids"], device="cuda", dtype=torch.long)
            logits = torch.as_tensor(f["logits"], device="cuda")
    else:
        ids = torch.tensor([tokens.EXAMPLE, tokens.EXAMPLE], device="cuda")
        ids[1, 1] = 3608
    results = dict(measure(codec, ids, logits))
    results.update(ids=ids, actions=tokens.decode(codec, ids))
    np.savez_compressed(args.output, **{k: v.cpu().numpy() for k, v in results.items()})


if __name__ == "__main__":
    main()
