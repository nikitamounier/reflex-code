from dataclasses import replace

import pytest
import torch

from reflex import Reflex, Trainer
from reflex.optim import Experiment
from reflex.progress import committed_windows
from scaling import fit, pretrain, sweep, transfer


def test_forecast():
    a, b = fit.evaluate()
    assert a[0] == 2
    assert round(a[-1], 2) == 0.31
    assert round(b[-1], 2) == 1.20
    assert round(fit.fit(fit.load("isoflop"))[1], 6) == -0.080631
    val = fit.load("validation")
    assert val[-1]["windows"] == 7788 * 1024 + (114000 - 7788) * 128


def test_recipes(tmp_path):
    sweep.generate(tmp_path / "grid")
    transfer.generate(tmp_path / "transfer")
    pretrain.generate(tmp_path / "start.yaml")
    paths = list(tmp_path.rglob("*.yaml"))
    assert len(paths) == len(fit.load("isoflop")) + len(fit.load("transfer")) + 1
    for p in paths:
        exp = Experiment.load(p)
        with torch.device("meta"):
            model = Reflex(exp.config.model)
        if p.parent.name == "grid":
            params = sum(x.numel() for x in model.parameters())
            rows = fit.load("isoflop")
            assert params == rows[rows["model"] == p.stem.split("-", 1)[1]]["parameters"][0]


def test_batch_change(config, tmp_path):
    def make(batch, lr):
        cfg = replace(config, training=replace(config.training, learning_rate=lr))
        return Trainer(Reflex(cfg.model), cfg, global_batch=batch)

    start = make(1024, 0.0012)
    start.save_elastic(tmp_path / "latest.pt")
    new = make(128, 0.0006)
    with pytest.raises(ValueError):
        new.resume_elastic(tmp_path / "latest.pt", change_batch=True)
    new.resume_elastic(tmp_path / "latest.pt", change_batch=True, change_lr=True)
    torch.testing.assert_close(start.module.state_dict(), new.module.state_dict())
    assert new.optimizer.param_groups[0]["lr"] == 0.0006
    assert new.scheduler.base_lrs[0] == 0.0006
    assert (
        committed_windows(dict(step=7789, batch_start_step=7788, batch_start_windows=7974912), 128)
        == 7975040
    )
