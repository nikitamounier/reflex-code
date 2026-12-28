from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from reflex import Reflex
from reflex.data.geometry import Normalizer
from reflex.policy import ActionChunk, LivePolicy, Observation
from rollout import rollout
from sample import read_history


class Encoder:
    def text_features(self, prompt):
        return torch.zeros(3, 16)


def packet(t):
    x = np.zeros((2, 15), np.float32)
    x[:, [3, 7]] = 1.0
    x[:, 0] = t
    return Observation(t, x, np.ones(2, bool), ())


@pytest.fixture
def live(config):
    model = Reflex(replace(config.model, horizon=20)).eval()
    return LivePolicy(model, Encoder(), Normalizer())


def test_export(live, tmp_path):
    model = live.model
    model.normalizer_stats = asdict(live.normalizer)
    model.layers[0].residual_scale = model.layers[1].residual_scale = 0.25
    model.save_pretrained(tmp_path / "weights")
    new = Reflex.from_pretrained(tmp_path / "weights")
    torch.testing.assert_close(model.state_dict(), new.state_dict(), rtol=0, atol=0)
    assert new.normalizer_stats == model.normalizer_stats
    assert new.layers[-1].residual_scale == 0.25
    assert not new.training


def test_commitment(live):
    live.reset("move")
    live.observe(packet(0.0))
    assert live.steps == 5
    first = live.predict(0.0)
    live.observe(packet(0.05))
    prefix = ActionChunk(first.time[1:4], first.values[1:4])
    second = live.predict(0.05, committed=prefix)
    np.testing.assert_array_equal(second.values[:3], prefix.values)
    with pytest.raises(ValueError, match="commitment"):
        live.predict(0.1, committed=prefix)


def test_rollout(live):
    class World:
        def reset(self, history):
            self.calls = []

        def step(self, chunk):
            self.calls.append(len(chunk.time))
            return [packet(float(chunk.time[-1]))]

    world = World()
    turns = list(rollout(live, world, [packet(0.0)], "move", steps=3))
    assert world.calls == [1, 3] * 3
    np.testing.assert_allclose(np.concatenate([t.time for t, _ in turns]), np.arange(1, 13) / 20)
    assert live.packet == 7


def test_episode(tmp_path):
    path = tmp_path / "example.npz"
    np.savez(
        path,
        instruction="move",
        time=[0.0],
        states=packet(0.0).states[None],
        images=np.zeros((1, 2, 8, 8, 3), np.uint8),
    )
    prompt, history = read_history(path)
    assert prompt == "move"
    assert len(history[0].images) == 2


@torch.inference_mode()
def test_tiled_sampler(live):
    from experiments.actions.reflex.run import sorted_cache
    from experiments.common.reflex import make_query, solve, velocity
    from experiments.memory.reflex.patching import run

    live.reset("move")
    live.observe(packet(0.0))
    live.observe(packet(0.1))
    cache = sorted_cache(live.cache)
    x = torch.randn(2, 20, 2, 10)
    q = make_query(x, 0.1)
    v = velocity(live.model, cache, q, check=True)
    assert v.shape == x.shape
    predicted = solve(live.model, cache, x, 0.1)
    torch.testing.assert_close(predicted[:, 3, :, :3], run(live.model, cache, cache, x, 0.1))
    fixed = solve(live.model, cache, x, 0.1, truth=predicted, prefix=3)
    torch.testing.assert_close(fixed[:, :3], predicted[:, :3])
