from dataclasses import replace
from itertools import islice

import numpy as np
import pytest
import torch

from reflex.data.episode import TargetStream
from reflex.data.geometry import Normalizer
from reflex.data.windows import (
    OccurrenceSampler,
    WindowConfig,
    WindowDataset,
    build_window,
    sample_asof,
)


def test_sampling_is_asof_not_future_or_interpolated():
    time = np.arange(11) / 25
    indices, released = sample_asof(time, time, 0, 0.4, 20, 0.1)
    np.testing.assert_array_equal(indices, [0, 1, 2, 3, 5, 6, 7, 8, 10])
    assert (time[indices] <= released).all()
    assert indices[1] == 1 and released[1] == 0.05  # capture .04, published .05
    indices, _ = sample_asof(time, time + 0.03, 0, 0.4, 20, 0.1)
    assert indices[0] == 0
    assert len(sample_asof([], [], 0, 1, 20, 0.1)[0]) == 0


def test_latest_visible_anchor_and_independent_target_stream(episode, window_config, data_config):
    commanded = episode.targets.values.copy()
    commanded[..., 0] += 10  # robot-style commands differ from realized future states
    episode = replace(
        episode, targets=TargetStream(episode.targets.time, commanded, episode.targets.valid)
    )
    window = build_window(episode, 0.2, window_config, data_config.model, Normalizer(1))
    np.testing.assert_allclose(window.targets[0, 0, :, 0], [10.05, 10.1], atol=1e-6)
    np.testing.assert_allclose(window.targets[1, 0, :, 0], [10.05, 10.1], atol=1e-6)
    assert window.cutoff.tolist() == pytest.approx([0.2, 0.4])
    assert window.image_events.time[1] == pytest.approx(0.04)
    assert window.image_events.available[1] == pytest.approx(1 / 15)
    assert not window.states[..., 10:].any()


def test_targets_need_not_have_future_measured_state_coverage(sources, window_config, data_config):
    source = sources[0]
    episode = source[0]
    states = replace(
        episode.states,
        **{
            k: getattr(episode.states, k)[:11]
            for k in ("time", "available", "packet", "values", "valid")
        },
    )
    source.episodes[0] = replace(episode, states=states)
    dataset = WindowDataset(source, data_config.model, window_config, Normalizer())
    assert len(dataset) == 2  # startup plus continuation; observations stop at cutoff=.4


def test_invalid_hand_is_whole_token_masked(episode, window_config, data_config):
    valid = episode.targets.valid.copy()
    valid[:, 0] = False
    episode = replace(episode, targets=replace(episode.targets, valid=valid))
    window = build_window(episode, 0, window_config, data_config.model, Normalizer())
    assert not window.valid[..., 0].any() and window.valid[..., 1].all()
    assert not window.targets[..., 0, :].any()


def test_ragged_feature_collation(episode, window_config, data_config, encoder):
    first = build_window(episode, 0, window_config, data_config.model, Normalizer())
    second = build_window(
        replace(episode, cameras=(), instruction="move"),
        0,
        window_config,
        data_config.model,
        Normalizer(),
    )
    batch = encoder([first, second])
    batch.validate(data_config.model)
    assert batch.history.images.dtype == torch.bfloat16
    assert batch.history.images.shape[0] == 2
    assert not batch.history.image_events.valid[1].any()
    assert not batch.history.images[1].any()
    assert batch.history.text_valid.sum(-1).tolist() == [4, 2]
    assert batch.targets.shape == (2, 2, 4, 2, 10)
    assert len(encoder.text_cache) == 2
    encoder.text_features("third instruction")
    assert len(encoder.text_cache) == 2 and first.instruction not in encoder.text_cache
    with pytest.raises(ValueError, match="token budget"):
        encoder.text_features("word " * 20)


def test_occurrence_resume_and_distributed_sharding():
    full = list(islice(OccurrenceSampler(20, 7), 60))
    left = list(islice(OccurrenceSampler(20, 7, rank=0, world_size=2), 30))
    right = list(islice(OccurrenceSampler(20, 7, rank=1, world_size=2), 30))
    assert [i for pair in zip(left, right, strict=True) for i in pair] == full
    resumed = list(islice(OccurrenceSampler(20, 7, start=7, rank=1, world_size=2), 23))
    assert resumed == right[7:]
    assert len(set(full[:20])) == 20


def test_anchor_matches_latest_state_in_tensor_clock(episode, window_config, data_config):
    for start in np.arange(30) / 10:
        window = build_window(episode, start, window_config, data_config.model, Normalizer(1))
        for point, cutoff in enumerate(window.cutoff):
            for hand in range(2):
                visible = (window.state_hand == hand) & (window.state_events.available <= cutoff)
                latest = window.states[visible][-1, 0]
                absolute = float(window.target_time[point, 0, hand]) * (hand + 1) + hand
                assert window.targets[point, 0, hand, 0] == pytest.approx(
                    absolute - float(latest), abs=2e-6
                )


def test_persisted_window_index_skips_state_scan_and_keys_configuration(
    sources, window_config, data_config, tmp_path, monkeypatch
):
    source = sources[0]
    first = WindowDataset(
        source, data_config.model, window_config, Normalizer(), index_root=tmp_path
    )

    def unexpected_scan(*args):
        raise AssertionError("cached index must not scan episodes")

    with monkeypatch.context() as patch:
        patch.setattr(WindowDataset, "build_index", unexpected_scan)
        second = WindowDataset(
            source, data_config.model, window_config, Normalizer(), index_root=tmp_path
        )
    assert first.index == second.index and first.groups == second.groups
    WindowDataset(
        source,
        data_config.model,
        replace(window_config, stride_seconds=1),
        Normalizer(),
        index_root=tmp_path,
    )
    assert len(list(tmp_path.glob("*.json"))) == 2


@pytest.mark.parametrize("warmup,stride", [(0.0, 0.4), (0.2, 0.4), (0.4, 0.2)])
def test_startup_is_one_ordinary_window_and_continuations_keep_context(
    sources, window_config, data_config, warmup, stride
):
    cfg = replace(window_config, prediction_start_seconds=warmup, stride_seconds=stride)
    dataset = WindowDataset(sources[0], data_config.model, cfg, Normalizer())
    starts = [start for _, start in dataset.index]
    assert starts.count(0.0) == 1
    assert starts == sorted(set(starts))
    first = dataset[0]
    assert first.cutoff.tolist() == pytest.approx([0.0, 0.2])
    assert first.target_time[0, :, 0].tolist() == pytest.approx([0.05, 0.1, 0.15, 0.2])
    assert first.state_events.available.min() == 0
    assert first.state_events.available.max() <= first.cutoff[-1]
    assert first.key.context_start == (0.0).hex()
    assert float.fromhex(first.key.stop) == pytest.approx(0.4)
    for index, start in enumerate(starts[1:], 1):
        # Exactly the original supervised blocks, now on the continuous episode clock.
        assert start == pytest.approx(warmup + (index - (warmup > 0)) * stride)
        window = dataset[index]
        torch.testing.assert_close(window.cutoff, torch.tensor(start + np.arange(2) / 5).float())
        assert float.fromhex(window.key.context_start) == cfg.context_start(
            start, data_config.model
        )
        assert float.fromhex(window.key.stop) == pytest.approx(start + 0.4)
    assert len({dataset[i].key.uid for i in range(len(dataset))}) == len(dataset)


@pytest.mark.parametrize("seconds", [9, 13])
def test_default_episode_gets_startup_and_original_continuation(sources, data_config, seconds):
    source = sources[0]
    episode = source[0]
    time = np.arange(seconds * 25 + 1) / 25
    values = np.zeros((len(time), 2, 15), np.float32)
    values[..., 3] = values[..., 7] = 1
    values[:, 0, 0], values[:, 1, 0] = time, 1 + 2 * time
    valid = np.ones((len(time), 2), bool)
    state = replace(
        episode.states,
        time=time,
        available=time,
        packet=np.arange(len(time)),
        values=values,
        valid=valid,
    )
    source.episodes[0] = replace(
        episode,
        states=state,
        targets=TargetStream(time, values[..., :10], valid),
        cameras=tuple(
            replace(c, time=time, available=time, packet=np.arange(len(time)), valid=valid[:, 0])
            for c in episode.cameras
        ),
    )
    model = replace(data_config.model, horizon=20)
    dataset = WindowDataset(source, model, WindowConfig(), Normalizer())
    assert dataset.index == [(0, start) for start in (range(0, seconds - 4, 4))]
    startup, continuation = dataset[0], dataset[1]
    torch.testing.assert_close(startup.cutoff, torch.arange(20) / 5)
    torch.testing.assert_close(continuation.cutoff, 4 + torch.arange(20) / 5)
    assert startup.targets.shape == continuation.targets.shape == (20, 20, 2, 10)
    assert startup.valid.all() and continuation.valid.all()
    assert startup.target_time[-1, -1, 0] == pytest.approx(4.8)
    assert continuation.target_time[-1, -1, 0] == pytest.approx(8.8)
    assert len(startup.images) < len(continuation.images)
    if seconds == 13:
        later = dataset[2]
        torch.testing.assert_close(later.cutoff, 8 + torch.arange(20) / 5)
        assert float.fromhex(later.key.context_start) == 4
        assert float.fromhex(later.key.stop) == pytest.approx(12.8)


def test_short_episode_can_supply_only_startup_and_gaps_remain_invalid(
    sources, data_config, window_config
):
    source = sources[0]
    episode = source[0]
    source.episodes[0] = replace(
        episode,
        targets=replace(
            episode.targets,
            **{k: getattr(episode.targets, k)[:11] for k in ("time", "values", "valid")},
        ),
    )
    dataset = WindowDataset(source, data_config.model, window_config, Normalizer())
    assert dataset.index == [(0, 0.0)]
    assert dataset[0].valid.all()
    source.episodes[0] = replace(
        episode, states=replace(episode.states, available=episode.states.available + 0.03)
    )
    dataset = WindowDataset(source, data_config.model, window_config, Normalizer())
    assert all(start > 0 for _, start in dataset.index)  # no state visible at zero; never peek


def test_old_cached_index_is_not_reused(sources, window_config, data_config, tmp_path):
    import hashlib
    import json
    from dataclasses import asdict

    source = sources[0]
    identity = {
        "version": 2,
        "source": source.provenance,
        "window": asdict(window_config),
        "horizon": data_config.model.horizon,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    old = tmp_path / f"{key}.json"
    old.write_text("old index must be ignored")
    dataset = WindowDataset(
        source, data_config.model, window_config, Normalizer(), index_root=tmp_path
    )
    assert dataset[0].cutoff[0] == 0
    assert old.read_text() == "old index must be ignored"
    assert len(list(tmp_path.glob("*.json"))) == 2
