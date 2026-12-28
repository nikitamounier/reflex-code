"""Figure 15. Change exactly one token in each five-token chunk."""

import numpy as np
import torch

from experiments.common.codec import denorm

EXAMPLE = [1764, 536, 710, 4047, 1472]


def digits(ids):
    return (ids.long()[..., None] // ids.new_tensor([512, 64, 8, 1]).long()) % 8


@torch.no_grad()
def decode(codec, ids):
    output = torch.cat([codec.decode_policy_tokens(x) for x in ids.reshape(-1, 5).split(512)])
    return torch.as_tensor(np.asarray(denorm(output.cpu().numpy())), device=ids.device).reshape(
        *ids.shape[:-1], 5, 2, 10
    )


def edit(codec, device="cuda"):
    ids = torch.tensor([EXAMPLE, EXAMPLE], device=device)
    ids[1, 1] = 3608
    return decode(codec, ids)


def sweep(codec, ids):
    for slot in range(5):
        row = ids.reshape(1, 5).expand(4096, 5).clone().long()
        row[:, slot] = torch.arange(4096, device=row.device)
        yield decode(codec, row)
