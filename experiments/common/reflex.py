"""Memory-bounded SDPA on the released Reflex blocks with explicit packet/query masks.

Sort valid history tokens by packet, preserving the within-packet order. For
each query tile, gather the union of eligible keys. The exact eligibility rule
is then applied within the tile. No attention window approximation. We check
against the native dense reference (including multi-anchor and commitment).
"""

from dataclasses import dataclass, fields, replace

import numpy as np
import torch
from torch.nn import functional as F

from reflex.attention import TokenMeta, dense_mask
from reflex.batch import Queries


def make_query(x, cutoff, flow=0.0, hz=20.0):
    # x [N,20,2,10] = N independent predictions for a single history.
    n, h = x.shape[:2]
    ct = torch.as_tensor(cutoff, dtype=torch.float32, device=x.device).expand(n)
    times = (ct[:, None] + torch.arange(1, h + 1, device=x.device)[None] / hz)[..., None].expand(
        n, h, 2
    )
    st = torch.as_tensor(flow, device=x.device, dtype=torch.float32).expand(n, h, 2)
    return Queries(
        x[None], st[None], times[None], ct[None], torch.ones_like(st, dtype=torch.bool)[None]
    )


def noise(n, j, seed=20261217, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed + j * 131071)
    return torch.randn(n, 20, 2, 10, generator=g, device=device)


def take(meta, idx):
    return TokenMeta(*(getattr(meta, k.name)[:, idx] for k in fields(meta)))


def sort_history(meta):
    assert meta.group.shape[0] == 1
    p = meta.packet[0]
    static = meta.group[0] == -2
    # Data-loader packet IDs are monotone FP64 bits of publication times.
    idx = torch.argsort(torch.where(static, -1, p), stable=True)
    idx = idx[meta.valid[0, idx]]
    m = take(meta, idx)
    return m, idx


@dataclass
class Cache:
    meta: TokenMeta
    layers: tuple
    order: torch.Tensor

    @property
    def n(self):
        return self.meta.time.shape[1]

    def trim(self, keep):
        ix = torch.where(keep)[0] if keep.dtype == torch.bool else keep
        return Cache(
            take(self.meta, ix),
            tuple(tuple(t.index_select(2, ix) for t in pair) for pair in self.layers),
            self.order[ix],
        )


class Tiles:
    """All queries valid. For qmode history has been removed from the left of the query tensor."""

    def __init__(self, h, q=None, width=1024, window=4.0, check=False):
        self.tiles = []
        dev = h.time.device
        assert h.valid.shape[0] == 1
        g = h.group[0].cpu().numpy()
        a = h.available[0].cpu().numpy()
        n = len(g)
        s = int((g == -2).sum())
        assert np.all(g[:s] == -2) and np.all(g[s:] == -1) and np.all(np.diff(a[s:]) >= 0)
        if q is None:
            total = n
            qa = a
        else:
            qa = q.available[0].cpu().numpy()
            qg = q.group[0].cpu().numpy()
            total = len(qa)
            # Do not split a forty-token hand × horizon group.
            width = max(40, 40 * (width // 40))
            assert total % 40 == 0 and np.array_equal(qg, np.arange(total) // 40)
        if check:
            full = dense_mask(
                q if q is not None else h, TokenMeta.cat(h, q) if q is not None else h, window
            )[0]
            rec = torch.zeros_like(full)
        for lo in range(0, total, width):
            hi = min(lo + width, total)
            b = qa[lo:hi]
            lo_key = np.searchsorted(a[s:], b.min() - np.float32(window)) + s
            u = np.searchsorted(a[s:], b.max(), side="right") + s
            r = np.r_[0:s, lo_key:u]
            r = torch.as_tensor(r, dtype=torch.long, device=dev)
            kt = h.available[0, r][None, :]
            qt = (h if q is None else q).available[0, lo:hi, None]
            allow = (kt >= qt - window) & (kt <= qt)
            mask = None
            if q is None:
                allow &= (kt < qt) | (h.packet[0, r][None, :] <= h.packet[0, lo:hi, None])
                allow &= h.group[0, lo:hi, None] != -2
                allow[:, :s] = True
            else:
                allow[:, :s] = True
                r = torch.cat([r, torch.arange(n + lo, n + hi, device=dev)])
                allow = torch.cat([allow, q.group[0, lo:hi, None] == q.group[0, None, lo:hi]], 1)
            if check:
                rec[lo:hi, r] = allow
            if q is not None and hi - lo == 40 and b.min() == b.max():
                mask = None
            else:
                # Aligned leading stride for the memory-efficient SDPA kernel.
                extra = (-allow.shape[-1]) % 16
                mask = F.pad(allow, (0, extra), value=False)[None, None, :, : allow.shape[-1]]
            self.tiles.append((lo, hi, r, mask))
        if check:
            assert torch.equal(full, rec), int((full != rec).sum())

    def __call__(self, q, k, v):
        outs = []
        copies = q.shape[1] // k.shape[1]
        for lo, hi, r, mask in self.tiles:
            kk = k.index_select(2, r)
            vv = v.index_select(2, r)
            if mask is not None and copies > 1:
                kk = kk.repeat_interleave(copies, dim=1)
                vv = vv.repeat_interleave(copies, dim=1)
            y = F.scaled_dot_product_attention(
                q[:, :, lo:hi], kk, vv, attn_mask=mask, enable_gqa=mask is None
            )
            outs.append(y)
        return torch.cat(outs, dim=2) if len(outs) > 1 else outs[0]


def prefill(model, hist, width=1024, check=False, transform=None, hooks=None):
    x, meta = model.inputs.history(hist)
    m, order = sort_history(meta)
    x = x.index_select(1, order)
    if transform is not None:
        x, m = transform(x, m, order)
    plan = Tiles(m, width=width, window=model.cfg.history_seconds, check=check)
    kvs = []
    for i, b in enumerate(model.layers):
        if hooks is not None:
            x = hooks(i, x, m, order)
        x, kv = b(x, m, plan)
        kvs.append(kv)
    return Cache(m, tuple(kvs), order)


def velocity(model, cache, q, plan=None, check=False, hook=None):
    x, m = model.inputs.queries(q)
    if plan is None:
        plan = Tiles(cache.meta, m, window=model.cfg.history_seconds, check=check)
    for i, (b, kv) in enumerate(zip(model.layers, cache.layers, strict=True)):
        if hook is not None:
            x = hook(i, x, m)
        x, _ = b(x, m, plan, kv)
    if hook is not None:
        x = hook(len(model.layers), x, m)
    return model._readout(x, q)[0].float()


def solve(
    model,
    cache,
    init,
    at,
    *,
    steps=5,
    truth=None,
    prefix=0,
    hz=20.0,
    traces=False,
    hook=None,
    plan=None,
):
    # init [n,20,2,10]. Each element has its own cutoff and commitment length.
    n, h = init.shape[:2]
    q = make_query(init, at, hz=hz)
    d = torch.as_tensor(prefix, device=init.device).expand(n)
    mask = (torch.arange(h, device=init.device)[None, :] < d[:, None])[:, :, None].expand(n, h, 2)
    if truth is None:
        assert isinstance(prefix, int) and prefix == 0
        truth = init
    x = torch.where(mask[..., None], truth, init)
    states = [x]
    if plan is None:
        _, meta = model.inputs.queries(q)
        plan = Tiles(cache.meta, meta, window=model.cfg.history_seconds)
    for step in range(steps):
        qq = replace(q, actions=x[None], flow_time=torch.where(mask, 1.0, step / steps)[None])
        flow = velocity(
            model,
            cache,
            qq,
            plan,
            hook=(None if hook is None else lambda i, x, m, step=step: hook(step, i, x, m)),
        )
        x = torch.where(mask[..., None], truth, x + flow / steps)
        if traces:
            states.append(x)
    return torch.stack(states) if traces else x
