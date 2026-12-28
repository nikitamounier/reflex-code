"""Short episodes and terminal repair through the shared data/model/training path."""

from dataclasses import fields, replace

import numpy as np
import pytest

from reflex.data.geometry import Normalizer
from reflex.data.windows import WindowConfig, WindowDataset

from .conftest import MemorySource


def crop(episode, frames):
    def stream(value):
        return replace(
            value,
            **{
                f.name: getattr(value, f.name)[:frames]
                for f in fields(value)
                if isinstance(getattr(value, f.name), np.ndarray)
            },
        )

    return replace(
        episode,
        uid=f"short/{frames}",
        states=stream(episode.states),
        targets=stream(episode.targets),
        cameras=tuple(stream(c) for c in episode.cameras),
    )


def test_short_startup_uses_real_full_horizons_and_actual_exposure(episode, data_config):
    cfg = replace(data_config.model, horizon=20)
    windows = WindowConfig(image_hz=5, state_hz=5)
    dataset = WindowDataset(MemorySource([crop(episode, 59), episode]), cfg, windows, Normalizer())
    assert dataset.index == [(0, 0.0), (1, 0.0)]
    short, longer = dataset[0], dataset[1]
    assert len(short.cutoff) == 7 and len(longer.cutoff) == 16
    assert short.valid.all() and short.targets.shape == (7, 20, 2, 10)
    assert short.target_time.max() <= 2.32
    assert float.fromhex(short.key.context_start) == 0
    assert float.fromhex(short.key.stop) == pytest.approx(2.2)
    # Neither padding nor a partially supervised horizon is inserted in the example.
    assert short.cutoff[0] == 0 and short.cutoff[-1] == pytest.approx(1.2)


def test_prediction_padding_cannot_hide_an_empty_row_or_interior_point(config, batch):
    valid = batch.valid.clone()
    valid[0] = False
    with pytest.raises(ValueError, match="at least one"):
        replace(batch, valid=valid).validate(config.model)
    valid = batch.valid.clone()
    valid[0, 0] = False
    with pytest.raises(ValueError, match="trailing"):
        replace(batch, valid=valid).validate(config.model)
