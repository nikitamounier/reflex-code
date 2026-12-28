import importlib
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments import report
from experiments.actions.ora import tokens
from experiments.actions.reflex import dct, noise, pca
from experiments.memory.ora import erasure, mediation, readout


def test_imports():
    for path in Path("experiments").rglob("*.py"):
        importlib.import_module(".".join(path.with_suffix("").parts))


def test_tables():
    data = dict(report.metrics())
    assert data["Reflex dct_2"] == pytest.approx(0.96626766)
    assert data["Reflex ramp"] == pytest.approx(0.939020692)
    assert data["Ora sim immediate"] == 1727 / 1728
    assert data["Ora sim random"] == 2040 / 2048
    assert data["Ora abc immediate"] == 1479 / 1485
    assert data["Ora abc random"] == 2015 / 2048
    assert round(data["Ora token 5 credit"] * 100, 1) == 44.4
    a, b = report.rows("reversals")
    assert int(b["correct"]) - int(a["correct"]) == 361
    assert np.isclose(sum(float(r["credit"]) for r in report.rows("prefix")), 1, atol=0.005)


def test_swaps():
    eps = torch.randn(24, 20, 2, 10)
    names, x = noise.design(eps)
    groups = dict(zip(names, x.chunk(len(names)), strict=True))
    ramp = next(noise.modes(eps))[1]
    torch.testing.assert_close(groups["ramp_only"], ramp[:12])
    torch.testing.assert_close(groups["ramp"], eps[:12] + ramp[12:] - ramp[:12])


def test_axes():
    x = np.random.default_rng(42).standard_normal((512, 1, 2, 3)) * np.ones((1, 20, 1, 1))
    assert dct.retained(x)[0] == pytest.approx(1)
    r = list(pca.panel([pca.moments(x)] * 2, [0, 1]))
    assert r[0]["within"] == pytest.approx(r[1]["cross"])


def test_digits():
    ids = torch.arange(4096)
    assert torch.equal(tokens.digits(ids), readout.bits(ids[:, None]))
    x = torch.randint(4096, (8, 5))
    proposals = readout.candidates(readout.bits(x).float(), 128)
    torch.testing.assert_close(proposals[:, 0], x)


def test_mediation():
    vals = torch.randn(2, 1, 4, 6).expand(-1, 4, -1, -1)
    assert torch.isclose(mediation.project(vals), torch.tensor(1.0))
    assert torch.isclose(mediation.project(vals.transpose(1, 2)), torch.tensor(0.0))


def test_erasure():
    q = torch.randn(2, 5, 4, 8)
    b = torch.ones(2, 5, 4)
    s = torch.zeros(2, 4, 8, 8)
    changed = torch.tensor([True, False, True, True, False])
    _, state = erasure.replay(s, q, q, q, b * 0, b, erasure.conditions(changed)["none"])
    k = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(state, torch.einsum("bthd,bthv->bhdv", k, q))


def test_forecast_alignment(config):
    from dataclasses import replace

    from experiments.memory.reflex.history import counterfactual
    from reflex.synthetic import synthetic_batch

    h = synthetic_batch(config.model).history
    time = torch.arange(6).repeat_interleave(2)[None] * 0.08
    h = replace(h, state_events=replace(h.state_events, time=time, available=time))
    origin = torch.zeros(1, 2, 3)
    y = torch.arange(1.0, 5.0)[None, :, None, None].expand(1, -1, 2, 3)
    alt = counterfactual(h, origin, y)
    torch.testing.assert_close(alt.states[:, -6:-4, :3], h.states[:, -2:, :3] - 3.2)
    torch.testing.assert_close(alt.states[:, -4:-2, :3], h.states[:, -2:, :3] - 1.6)
    torch.testing.assert_close(alt.states[:, -2:], h.states[:, -2:])
    torch.testing.assert_close(alt.states[..., 3:], h.states[..., 3:])


def test_endpoint_transfer():
    from experiments.memory.ora.endpoints import compare, gram

    x = np.random.default_rng(42).standard_normal((16, 4, 5, 2, 3))
    y = np.broadcast_to(x[:, :, -1:], x.shape)
    end, path = compare(gram(x, y), np.arange(len(x)) % 8)
    assert end > 0.999 and path > 0.999
