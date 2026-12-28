from dataclasses import fields, replace
from itertools import islice
from threading import Event

import numpy as np
import pytest
import torch

from reflex.batch import BatchGroup, Events, History, PolicyBatch
from reflex.config import AttentionConfig, Config
from reflex.data.features import ImageCollator
from reflex.data.geometry import Normalizer
from reflex.data.loader import LoaderConfig, PolicyLoader
from reflex.data.packing import EpisodeSampler, PackingConfig, plan_update, positions
from reflex.data.prefetch import FeaturePrefetch
from reflex.data.windows import WindowConfig, WindowDataset, build_sample, sample_asof
from reflex.flow import corrupt, corrupt_points, flow_loss
from reflex.model import Reflex
from reflex.trainer import Trainer
from reflex.validation import fixed_corruption


def long_episode(episode, seconds=35):
    time = np.arange(seconds * 25 + 1) / 25
    values = np.zeros((len(time), 2, 15), np.float32)
    values[..., 3] = values[..., 7] = 1
    values[..., 0] = np.sin(time[:, None] * np.array([1, 2]))
    values[..., 9] = 0.5 + 0.1 * np.cos(time[:, None])
    valid = np.ones((len(time), 2), bool)
    state = replace(
        episode.states,
        time=time,
        available=time,
        packet=np.arange(len(time)),
        values=values,
        valid=valid,
    )
    targets = replace(episode.targets, time=time, values=values[..., :10], valid=valid)
    cameras = tuple(
        replace(c, time=time, available=time, packet=state.packet, valid=valid[:, 0])
        for c in episode.cameras
    )
    return replace(episode, states=state, targets=targets, cameras=cameras)


def tensors(window, cfg):
    """Cheap deterministic pre-merger features, preserving capture identity across crops."""
    images = (
        window.image_events.time[None, :, None, None, None]
        .expand(1, -1, cfg.image_dim, cfg.patch_grid, cfg.patch_grid)
        .clone()
    )
    history = History(
        torch.ones(1, 2, cfg.text_dim),
        torch.ones(1, 2, dtype=torch.bool),
        torch.zeros(1, dtype=torch.long),
        images,
        window.image_hand[None],
        Events(**{f.name: getattr(window.image_events, f.name)[None] for f in fields(Events)}),
        window.states[None],
        window.state_hand[None],
        Events(**{f.name: getattr(window.state_events, f.name)[None] for f in fields(Events)}),
    )
    batch = PolicyBatch(
        history, *[getattr(window, n)[None] for n in ("targets", "target_time", "cutoff", "valid")]
    )
    batch.validate(cfg)
    return batch


def test_global_sampling_deduplicates_before_non_grid_crop():
    time = np.array([0, 0.45, 0.85, 1.25])
    full_i, full_t = sample_asof(time, time, 0, 1.4, 5, 1)
    crop_i, crop_t = sample_asof(time, time, 0.51, 1.4, 5, 1)
    keep = full_t.astype(np.float32) >= np.float32(0.51)
    np.testing.assert_array_equal(crop_i, full_i[keep])
    np.testing.assert_array_equal(crop_t, full_t[keep])
    assert 0 not in crop_i  # never republish the old observation at the new boundary


def test_distinct_publications_keep_order_when_fp32_clocks_tie(episode, config):
    from reflex.attention import dense_mask

    cfg = WindowConfig(prediction_points=2, state_hz=15.000000001, image_hz=15)
    window = build_sample(episode, np.array([0.2, 0.4]), cfg, config.model, Normalizer())
    model = Reflex(config.model)
    _, meta = model.inputs.history(tensors(window, config.model).history)
    available = window.state_events.available[2]
    # State publication is just earlier than image publication, although their
    # representable availability is identical. History must respect packet order.
    assert available == window.image_events.available[1]
    assert window.state_events.packet[2] < window.image_events.packet[1]
    state = (meta.group[0] == -1) & (meta.packet[0] == window.state_events.packet[2])
    image = (meta.group[0] == -1) & (meta.packet[0] == window.image_events.packet[1])
    mask = dense_mask(meta, meta, 4)[0]
    assert not mask[state][:, image].any() and mask[image][:, state].all()


def test_exact_cones_preserve_outputs_all_gradients_and_labels(episode, config):
    episode = long_episode(episode)
    cfg = replace(config.model, layers=3, history_seconds=0.7)
    window_cfg = WindowConfig(prediction_points=2, image_hz=5, state_hz=5)
    cutoffs = np.array([0, 0.2, 12.6, 12.8, 30.4, 30.6])
    full = tensors(build_sample(episode, cutoffs, window_cfg, cfg, Normalizer()), cfg)
    crops = [
        tensors(build_sample(episode, points, window_cfg, cfg, Normalizer()), cfg)
        for points in cutoffs.reshape(3, 2)
    ]
    assert crops[-1].history.state_events.available.min() > 28
    assert crops[-1].cutoff.min() > 8
    torch.testing.assert_close(
        torch.cat([b.targets for b in crops], 1), full.targets, atol=0, rtol=0
    )
    seeds = torch.arange(6, dtype=torch.long)[None] + 1234
    plan = corrupt_points(full, config.flow, seeds)
    pieces = [
        corrupt_points(b, config.flow, s) for b, s in zip(crops, seeds.split(2, 1), strict=True)
    ]
    counts = plan.loss_mask.sum((0, 1, 2))
    reference, actual = Reflex(cfg), Reflex(cfg)
    actual.load_state_dict(reference.state_dict())
    expected = reference(full.history, plan.queries)
    flow_loss(expected, plan).mean(counts).backward()
    outputs = []
    for batch, piece in zip(crops, pieces, strict=True):
        output = actual(batch.history, piece.queries)
        outputs.append(output)
        flow_loss(output, piece).mean(counts).backward()
    torch.testing.assert_close(torch.cat(outputs, 1), expected, atol=2e-6, rtol=2e-5)
    for (name, p), q in zip(reference.named_parameters(), actual.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, atol=3e-6, rtol=3e-5, msg=name)
    # Tokens have globally stable packet IDs, including coincident image/state ticks.
    all_events = full.history.image_events
    for batch in crops:
        e = batch.history.image_events
        lookup = {
            float(t): int(p)
            for t, p in zip(all_events.available[0], all_events.packet[0], strict=True)
        }
        assert [int(p) for p in e.packet[0]] == [lookup[float(t)] for t in e.available[0]]
    with pytest.raises(ValueError, match="full L-layer"):
        replace(window_cfg, context_seconds=cfg.history_seconds).validate(cfg)


def test_crop_and_depth_do_not_change_validation_noise(sources, config):
    cfg = replace(config.model, layers=2, history_seconds=0.3)
    windows = WindowConfig(prediction_points=2, prediction_start_seconds=1, image_hz=5, state_hz=5)
    a = WindowDataset(sources[0], cfg, windows, Normalizer())
    b = WindowDataset(sources[0], replace(cfg, layers=4), windows, Normalizer())
    first, second = a[1], b[1]
    assert first.key.uid != second.key.uid and first.key.labels == second.key.labels
    left = fixed_corruption(tensors(first, cfg), [first.key], config.flow, seed=19)
    right = fixed_corruption(tensors(second, cfg), [second.key], config.flow, seed=19)
    for f in fields(left.queries):
        torch.testing.assert_close(
            getattr(left.queries, f.name), getattr(right.queries, f.name), atol=0, rtol=0
        )
    torch.testing.assert_close(left.velocity, right.velocity, atol=0, rtol=0)


def test_episode_sampler_fixed_exposure_sharding_and_resume():
    index = [(e, float(t)) for e, n in enumerate([2, 5, 1, 3]) for t in range(n)]

    def take(rank=0, world=1, consumed=0, n=24):
        return list(
            islice(
                EpisodeSampler(
                    index, 8, consumed=consumed, rank=rank, world_size=world, partition_size=3
                ),
                n,
            )
        )

    full = take(n=48)
    ranks = [take(r, 2) for r in range(2)]
    joined = [
        x for update in range(8) for rank in ranks for x in rank[update * 3 : (update + 1) * 3]
    ]
    assert joined == full
    assert sorted(i for i, _ in full[: len(index)]) == list(range(len(index)))
    assert take(1, 2, 6, 18) == ranks[1][6:]
    with pytest.raises(ValueError, match="update-boundary"):
        EpisodeSampler(index, 8, consumed=1, rank=0, world_size=1, partition_size=3)


def test_packing_split_preserves_corruption_optimizer_and_units(
    sources, encoder, data_config, window_config
):
    dataset = WindowDataset(sources[0], data_config.model, window_config, Normalizer())
    occurrences = [(0, 7), (1, 8)]
    full = plan_update(dataset, occurrences, PackingConfig(), seed=19, logical_microbatches=2)
    budget = max(
        positions([dataset.select((i,), decode_images=False)], dataset) for i, _ in occurrences
    )
    split = plan_update(
        dataset, occurrences, PackingConfig(max_tokens=budget), seed=19, logical_microbatches=2
    )
    assert len(full.batches) == 1 and len(split.batches) == 2
    assert full.logical_keys == split.logical_keys

    def group(plan):
        return plan.group(
            iter(encoder([dataset.select(r) for r in b.requests]) for b in plan.batches)
        )

    left = Trainer(Reflex(data_config.model), data_config)
    right = Trainer(Reflex(data_config.model), data_config)
    right.module.load_state_dict(left.module.state_dict())
    first, second = left.update(group(full)), right.update(group(split))
    assert first["supervised_blocks"] == second["supervised_blocks"] == 2
    assert first["episode_rows"] == 1 and second["episode_rows"] == 2
    assert left.state.consumed == right.state.consumed == 2
    assert left.state.windows == right.state.windows == 2
    assert first["loss"] == pytest.approx(second["loss"], rel=1e-6)
    for p, q in zip(left.module.parameters(), right.module.parameters(), strict=True):
        torch.testing.assert_close(p, q, atol=2e-7, rtol=2e-5)
    with pytest.raises(ValueError, match="never silently truncated"):
        plan_update(
            dataset, occurrences, PackingConfig(max_tokens=1), seed=19, logical_microbatches=2
        )


@pytest.mark.parametrize("depth", [0, 2])
def test_packed_loader_resume_uses_logical_cursor(
    sources, encoder, data_config, window_config, tmp_path, depth
):
    loader = PolicyLoader(
        *sources,
        data_config.model,
        Normalizer(),
        encoder,
        LoaderConfig(
            window=window_config, workers=1, prefetch_batches=depth, packing=PackingConfig()
        ),
        seed=0,
    )
    trainer = Trainer(Reflex(data_config.model), data_config, provenance=loader.provenance)
    stream = loader.training_groups(2, consumed=0)
    try:
        trainer.update(next(stream))
        assert trainer.state.consumed == 2 and trainer.state.microbatches == 1
        path = tmp_path / "packed.pt"
        trainer.save(path, data_state={"consumed": trainer.state.consumed})
        expected = trainer.update(next(stream))
    finally:
        stream.close()
    resumed = Trainer(Reflex(data_config.model), data_config, provenance=loader.provenance)
    cursor = resumed.resume(path)
    stream = loader.training_groups(2, consumed=cursor["consumed"])
    try:
        actual = resumed.update(next(stream))
    finally:
        stream.close()
    assert actual == expected
    for p, q in zip(trainer.module.parameters(), resumed.module.parameters(), strict=True):
        torch.testing.assert_close(p, q, atol=0, rtol=0)


def test_planned_prefetch_publishes_metadata_before_decoding_and_bounds_pixels(
    sources, encoder, data_config, window_config
):
    dataset = WindowDataset(sources[0], data_config.model, window_config, Normalizer())
    prepared = ImageCollator(encoder.image_processor, 2)([dataset[0]])
    decoded, overflow = Event(), Event()
    calls = 0

    def batches():
        nonlocal calls
        for _ in range(8):
            calls += 1
            (overflow if calls > 2 else decoded).set()
            yield prepared

    group = BatchGroup([prepared.supervision] * 8, batches())
    with FeaturePrefetch([group], encoder.encode, None, 2, "cpu") as stream:
        metadata = next(iter(stream))
        assert len(metadata.supervision) == 8 and decoded.wait(5)
        assert not overflow.wait(0.2)


def test_legacy_config_migration_and_dense_limit(config, batch):
    values = config.to_dict()
    values["model"].update(epoch_seconds=8, attention="sdpa", activation_checkpointing=True)
    migrated = Config.from_dict(values)
    assert migrated.model.activation_checkpointing == "full"
    assert "epoch_seconds" not in migrated.to_dict()["model"]
    assert WindowConfig.from_dict({"warmup_seconds": 4}).prediction_start_seconds == 4
    with pytest.raises(ValueError, match="divisible"):
        AttentionConfig(block_size=(64, 64), query_tile=128)
    cfg = replace(config.model, attention=AttentionConfig(max_dense_elements=1))
    with pytest.raises(ValueError, match="FlexAttention"):
        Reflex(cfg)(batch.history, corrupt(batch, config.flow).queries)


def test_lazy_validation_preserves_fixed_points_under_budget_splits(
    sources, encoder, data_config, window_config, monkeypatch
):
    cfg = replace(data_config, model=replace(data_config.model, history_seconds=0.3))
    window = replace(window_config, state_hz=5, image_hz=5)
    common = LoaderConfig(window=window, workers=0, batch_size=3, validation_batches=2)
    full = PolicyLoader(
        *sources, cfg.model, Normalizer(), encoder, replace(common, packing=PackingConfig()), seed=4
    )
    budget = max(
        positions([full.validation.select((i,), decode_images=False)], full.validation)
        for i in range(len(full.validation))
    )
    split = PolicyLoader(
        *sources,
        cfg.model,
        Normalizer(),
        encoder,
        replace(common, packing=PackingConfig(max_tokens=budget)),
        seed=4,
    )
    original, calls = encoder.encode, []

    def encode(prepared):
        calls.append(len(prepared.instructions))
        return original(prepared)

    monkeypatch.setattr(encoder, "encode", encode)
    left, right = full.validation_batches(), split.validation_batches()
    assert calls == [] and len(left) == 1 and len(right) > 1
    assert sum(int(s.valid.any(dim=(-1, -2)).sum()) for s in left.supervision) == sum(
        int(s.valid.any(dim=(-1, -2)).sum()) for s in right.supervision
    )
    # The same panel can serve both prefix evaluations without caching its features.
    model = Reflex(cfg.model)
    trainer = Trainer(model, cfg)
    for prefix in (0, cfg.flow.max_prefix):
        a = trainer.evaluate(left, prefix=prefix, keys=left.keys)
        b = trainer.evaluate(right, prefix=prefix, keys=right.keys)
        for name in ("loss", "translation", "rotation", "gripper", "suffix_tokens"):
            assert a[name] == pytest.approx(b[name], rel=3e-6, abs=1e-6)
    assert len(calls) == 2 * (len(left) + len(right))
    assert full.validation_keys() == left.keys and len(calls) == 2 * (len(left) + len(right))


def test_validation_releases_features_before_requesting_next_batch(config, batch):
    import weakref
    from collections.abc import Sequence

    class Panel(Sequence):
        def __len__(self):
            return 3

        def __getitem__(self, index):
            if index >= len(self):
                raise IndexError(index)
            if index:
                assert refs[-1]() is None
            result = replace(
                batch, history=replace(batch.history, images=batch.history.images.clone())
            )
            refs.append(weakref.ref(result))
            return result

    refs = []
    Trainer(Reflex(config.model), config).evaluate(Panel())
    assert all(ref() is None for ref in refs)
