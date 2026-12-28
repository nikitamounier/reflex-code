"""Note 15. Constant through quartic contributions to wrist variance."""

import torch

from .specialization import centered


def decompose(codec, ids, logits):
    t = torch.arange(-2, 3, dtype=torch.double, device=ids.device)
    q, _ = torch.linalg.qr(torch.vander(t, increasing=True))
    out = []
    for diff, p in centered(codec, ids, logits):
        coeff = torch.einsum("tk,bthc->bkhc", q, diff[..., :3])
        out.append((p * coeff.square()).sum((0, 2, 3)))
    return torch.stack(out)
