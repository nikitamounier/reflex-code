"""Figure 22. Decode 20 digits, then score hypotheses against layer-zero writes."""

import torch
from safetensors import safe_open
from torch.nn import functional as F

from experiments.common.codec import BASE, IMEND, ORA, SIZE, obs_adapter

RADIX = [512, 64, 8, 1]


def features(stream):
    from experiments.common.hooks import recurrent

    return (
        torch.stack([recurrent(stream, layer_id)[:, h] for layer_id, h in [(8, 19), (10, 27)]], 1)
        .flatten(1)
        .float()
    )


def ridge(x, y, lam):
    x = x.double()
    y = y.double()
    g = x.transpose(-2, -1) @ x
    h = x.transpose(-2, -1) @ y
    g.diagonal(dim1=-2, dim2=-1).add_(lam * g.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True))
    return torch.linalg.solve(g, h).float()


def make(x, y, how, lam=0.003, steps=12):
    k = x.shape[-1]
    s = y.shape[1]
    # Cross moment provides an initializer. Per-slot key is shared by
    # the four digits. In the stricter model the readout V is also
    # shared by all four slots handled by head 8.19.
    init = (y.flatten(1).T @ x.flatten(1)).reshape(s, 4, k, k)
    cov = init.transpose(1, 2).reshape(s, k, -1)
    a = torch.linalg.eigh(cov @ cov.transpose(-1, -2)).eigenvectors[..., -1]
    share = how == "tied"
    if share and s > 1:
        dir = torch.einsum("sk,sdki->sdi", a, init)
        flip = torch.sign((dir * dir[:1]).sum((1, 2)))
        a *= flip[:, None]
    Y = y.transpose(0, 1).contiguous()

    def read(a):
        m = (a @ x).transpose(0, 1)
        if share:
            return ridge(m.flatten(0, 1), Y.flatten(0, 1), lam).expand(s, -1, -1)
        return ridge(m, Y, lam)

    for _r in range(steps):
        V = read(a)
        z = (x.unsqueeze(0) @ V[:, None]).transpose(-2, -1)
        a = ridge(z.flatten(1, 2), Y.flatten(1).unsqueeze(-1), lam)[..., 0]
        a = F.normalize(a, dim=-1)
    return a, read(a)


def full(x, y, lam=0.01):
    a = x.flatten(1).float()
    k = (a @ a.T).double()
    k.diagonal().add_(lam * k.diagonal().mean())
    u = torch.linalg.solve(k, y.flatten(1).double())
    return (a.double().T @ u).float().view(*x.shape[1:], *y.shape[1:])


def learn(x, u, how):
    k = x.shape[-1]
    z = x.float().mean(0)
    x = x.float() - z
    radix = torch.as_tensor(RADIX, device=x.device)
    d = ((u[..., None] // radix) % 8).float()
    b = d.mean(0)
    y = d - b
    W = x.new_zeros(2, k, k, 5, 4)
    keys = x.new_zeros(5, k)
    vals = x.new_zeros(5, k, 4)
    for j, s in enumerate([slice(4), slice(4, 5)]):
        if how == "full":
            W[j, :, :, s] = full(x[:, j], y[:, s])
        else:
            a, v = make(x[:, j], y[:, s], how)
            keys[s] = a
            vals[s] = v
            W[j, :, :, s] = torch.einsum("sk,sid->kisd", a, v)
    return dict(W=W, keys=keys, V=vals, mu=z, b=b)


def fit_digits(x, ids):
    return learn(x.reshape(-1, 2, 128, 128), ids, "slot")


def propose(features, fit):
    return (features.flatten(1) - fit["mu"].flatten()) @ fit["W"].reshape(-1, 20) + fit[
        "b"
    ].flatten()


class ZeroLayer:
    def __init__(self, observation_ids):
        prev = observation_ids.flatten()[-3:].tolist()
        (nl,) = obs_adapter().processor.tokenizer.encode("\n", add_special_tokens=False)
        self.prev = prev
        syms = prev + [IMEND, nl]
        self.ends = syms[3:]
        self.tag = torch.tensor([SIZE + i for i in range(5)], device="cuda")
        with safe_open(str(ORA / "model.safetensors"), framework="pt", device="cpu") as f:
            p = "model.language_model."
            e = f.get_slice(p + "embed_tokens.weight")
            emb = (
                torch.cat([e[BASE : BASE + SIZE]] + [e[i : i + 1] for i in syms]).cuda().bfloat16()
            )

            def r(s):
                return f.get_tensor(p + "layers.0." + s + ".weight").cuda().bfloat16()

            def g(s):
                return f.get_tensor(p + "layers.0.linear_attn." + s).cuda().bfloat16()

            x = emb.float()
            norm = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
            norm = (norm * (1 + r("input_layernorm").float())).bfloat16()

            def proj(s):
                return F.linear(norm, g("in_proj_" + s + ".weight"))

            self.z = proj("qkv")
            self.b = proj("b").sigmoid()
            self.g = -g("A_log").float().exp() * F.softplus(proj("a").float() + g("dt_bias"))
            self.w = g("conv1d.weight")
            # Neutral filler is the lexical mean at the indicated layer.
            for name in ["z", "b", "g"]:
                t = getattr(self, name)
                setattr(self, name, torch.cat([t, t[:SIZE].float().mean(0, keepdim=True).to(t)]))

    def stamps(self, ids):
        assert ids.shape[1:] == (5,)
        n = ids.shape[0]
        idx = torch.cat([self.tag[:3].expand(n, -1), ids, self.tag[3:].expand(n, -1)], 1)
        z = self.z[idx].transpose(1, 2)
        z = F.silu(F.conv1d(z, self.w, groups=8192)).transpose(1, 2)
        _, k, v = z.split([2048, 2048, 4096], -1)
        k = k.reshape(n, 7, 16, 128)
        k = k.float()
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        return (
            k.repeat_interleave(2, 2).float(),
            v.reshape(n, 7, 32, 128).float(),
            self.b[idx[:, 3:]].float(),
            self.g[idx[:, 3:]].exp(),
        )

    def write(self, ids, prior=None, ablate=None):
        k, v, b, a = self.stamps(ids)
        n = len(k)
        r = k.new_zeros(n, 32, 128, 128) if prior is None else prior
        for j in range(7):
            if ablate == "no-tail" and j >= 5:
                break
            h = k[:, j, ..., None]
            r = r * a[:, j, :, None, None]
            corr = v[:, j, ..., None, :] - (h.transpose(-1, -2) @ r)
            r = r + (h * b[:, j, :, None, None]) * corr
        return r


def bits(u):
    return ((u[..., None] // u.new_tensor(RADIX)) % 8).flatten(-2)


def combine(y):
    return (y.long().unflatten(-1, (5, 4)) * y.new_tensor(RADIX, dtype=torch.long)).sum(-1)


def prior_fit(cfg, u, x):
    # Fit the one constant prior that best predicts the observed matrix
    # after the sequence. Mean propagated by each candidate's own keys.
    B = torch.eye(128, device="cuda").expand(32, 128, 128).contiguous()
    ss = torch.zeros_like(B, dtype=torch.double)
    xt = ss.clone()
    for i in range(0, len(u), 72):
        uid = u[i : i + 72]
        n = len(uid)
        r0 = cfg.write(uid)
        P = cfg.write(uid, B.expand(n, -1, -1, -1)) - r0

        def stack(z):
            return z.transpose(0, 1).reshape(32, -1, 128)

        a = stack(P)
        ss += (a.transpose(1, 2) @ a).double()
        xt += (a.transpose(1, 2) @ stack(x[i : i + n] - r0)).double()
    ss.diagonal(dim1=-2, dim2=-1).add_(1.0e-5 * ss.diagonal(dim1=-2, dim2=-1).mean(1, keepdim=True))
    prior = torch.linalg.solve(ss, xt).float()
    q = torch.zeros_like(ss)
    r = q.clone()
    for i in range(0, len(u), 72):
        uid = u[i : i + 72]
        err = cfg.write(uid, prior[None]) - x[i : i + len(uid)]
        a = stack(err)
        b = stack(err.transpose(-2, -1))
        q += (a.transpose(1, 2) @ a).double()
        r += (b.transpose(1, 2) @ b).double()

    def scaler(M, c):
        a, v = torch.linalg.eigh(M)
        a = a.clamp_min(0)
        scale = a.mean(1, keepdim=True)
        return ((v * (a / scale + c)[:, None, :].rsqrt()) @ v.transpose(-1, -2)).float()

    scale = q.diagonal(dim1=-1, dim2=-2).sum(1).float() / len(x)
    return prior, scale, scaler(r, 0.003), scaler(q, 0.003)


def error(cfg, ids, R, owner, fit, keys=(), power=0):
    prior, scale, L, H = fit
    rows = []
    for j in range(0, len(ids), 144):
        h = cfg.write(ids[j : j + 144], prior[None])
        e = h - R[owner[j : j + 144]]

        def reduce(t):
            a = t.square().sum((-2, -1)) / scale
            return a.sum(-1)

        if power == 0:
            z = reduce(e)
        elif power == 1:
            z = reduce((L @ e) @ H)
        elif power == 2:
            z = reduce(L @ e)
        elif power == 3:
            z = reduce(e @ H)
        else:
            z = torch.stack([reduce(t) for t in [e, (L @ e) @ H, L @ e, e @ H]], 1)
        rows.append(z)
    return torch.cat(rows)


def candidates(y, width):
    n, d = y.shape
    p = y[:, 0:1] * 0
    index = torch.zeros(n, 1, 0, device=y.device, dtype=torch.long)
    x = torch.arange(8, device=y.device)
    for i in range(d):
        e = (p[:, :, None] + (y[:, i : i + 1, None] - x) ** 2).flatten(1)
        p, a = torch.topk(e, min(width, e.shape[1]), dim=-1, largest=False, sorted=True)
        back = index.gather(1, (a // 8)[:, :, None].expand(-1, -1, i))
        index = torch.cat([back, (a % 8)[:, :, None]], -1)
    return combine(index)


def search(cfg, R, v, fit, span):
    n = len(v)
    ids = candidates(v, span[-1])
    owner = torch.arange(n, device=v.device).repeat_interleave(span[-1])
    s = error(cfg, ids.flatten(0, 1), R, owner, fit, power=1).reshape(n, -1)
    p = torch.stack([s[:, :k].argmin(1) for k in span], 1)
    return ids.gather(1, p[:, :, None].expand(-1, -1, 5)), ids, s


def moves(path, breadth):
    eye = torch.eye(20, device=path.device, dtype=torch.long)
    one = torch.cat([eye, -eye])
    if breadth == "one":
        return one
    if breadth == "full":
        return torch.cat([eye * j for j in range(-7, 8) if j])
    i, j = torch.triu_indices(40, 40, offset=1, device=path.device)
    return torch.cat([one, one[i] + one[j]])


def refine(cfg, R, digits, fit):
    """Five estimates per observation. Only post-eviction state enters scoring."""
    top, _, loss = search(cfg, R, digits, fit, [1, 128])
    out = list(top.unbind(1))
    path = bits(out[-1])
    cost = loss.min(1).values
    active = torch.arange(len(path), device=path.device)
    for j, breadth in enumerate(("two", "full", "one", "one", "one", "one")):
        if len(active):
            step = moves(path, breadth)
            choices = path[active, None] + step
            valid = ((choices >= 0) & (choices < 8)).all(-1) & step.any(-1)[None]
            row, col = valid.nonzero(as_tuple=True)
            values = torch.full(valid.shape, torch.inf, device=path.device)
            values[row, col] = error(cfg, combine(choices[row, col]), R, active[row], fit, power=1)
            best, ix = values.min(-1)
            improved = best < cost[active] - 1e-5
            changed = active[improved]
            path[changed] = choices[improved, ix[improved]]
            cost[changed] = best[improved]
            if j >= 1:
                active = changed
        if j in (0, 1, 5):
            out.append(combine(path))
    return torch.stack(out, 1)
