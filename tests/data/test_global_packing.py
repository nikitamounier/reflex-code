from collections import Counter
from dataclasses import replace
from itertools import islice
from types import SimpleNamespace

import pytest
import torch

from reflex.data.cache import RemoteFile
from reflex.data.geometry import Normalizer
from reflex.data.loader import LoaderConfig, PolicyLoader
from reflex.data.packing import (
    GlobalEpisodeSampler,
    PackingConfig,
    PackingMeasurement,
    plan_global_update,
    positions,
)
from reflex.data.staging import BlockSchedule, StorageConfig
from reflex.data.windows import WindowDataset


def test_file_local_global_order_preserves_whole_episodes_and_exact_resume():
    index = [(episode, float(block)) for episode in range(12) for block in range(episode % 4 + 1)]
    files = [RemoteFile(f"https://example.test/{i}", 4, f"{i:064x}") for i in range(3)]
    schedule = BlockSchedule(
        [(files[episode // 4],) for episode, _ in index],
        StorageConfig(cache_gb=24e-9, block_gb=8e-9, shuffle_groups=2),
        17,
        shuffle_windows=False,
    )
    actual = list(islice(GlobalEpisodeSampler(index, 17, schedule=schedule), 3 * len(index)))
    expected = [i for i, _ in actual]
    assert [occurrence for _, occurrence in actual] == list(range(len(expected)))
    assert expected[: len(index)] != expected[len(index) : 2 * len(index)]
    for cycle in range(3):
        rows = expected[cycle * len(index) : (cycle + 1) * len(index)]
        assert sorted(rows) == list(range(len(index)))
        for episode in range(12):
            offsets = [j for j, i in enumerate(rows) if index[i][0] == episode]
            assert offsets == list(range(min(offsets), max(offsets) + 1))
        offset = 0
        for block in schedule.cycle(cycle):
            # Episodes mix within a bounded file working set; shuffle and
            # topology never expand that block's compressed-video requirement.
            assert set(rows[offset : offset + len(block.indices)]) == set(block.indices)
            offset += len(block.indices)
    for cursor in (0, 7, len(index), 2 * len(index) + 3):
        resumed = list(
            islice(
                GlobalEpisodeSampler(index, 17, start=cursor, schedule=schedule),
                len(expected) - cursor,
            )
        )
        assert resumed == actual[cursor:]


@pytest.mark.parametrize("prefetch", [0, 1])
def test_streaming_global_loader_preserves_order_without_staging_barrier(
    prefetch, sources, episode, encoder, data_config, window_config, monkeypatch
):
    source = type(sources[0])([replace(episode, uid=f"fixture/{i}") for i in range(12)])
    files = [RemoteFile(f"https://example.test/{i}", 4, f"{i:064x}") for i in range(3)]
    monkeypatch.setattr(source, "dependencies", lambda i: (files[i // 4],), raising=False)
    storage = StorageConfig(cache_gb=24e-9, block_gb=8e-9, shuffle_groups=2)
    data = PolicyLoader(
        source,
        sources[1],
        data_config.model,
        Normalizer(),
        encoder,
        LoaderConfig(
            window=window_config,
            workers=0,
            prefetch_batches=prefetch,
            storage=storage,
            packing=PackingConfig(max_tokens=60000, max_rows=16),
        ),
        seed=17,
    )
    schedule = BlockSchedule(
        [source.dependencies(ep) for ep, _ in data.train.index],
        storage,
        17,
        shuffle_windows=False,
    )

    def forbidden_staging(*_args, **_kwargs):
        raise AssertionError("request lookahead must not wait for whole-group downloads")

    data.staging = SimpleNamespace(
        schedule=schedule,
        cache=SimpleNamespace(warm=forbidden_staging),
    )
    order = list(islice(GlobalEpisodeSampler(data.train.index, 17, schedule=schedule), 12))
    try:
        for cursor, world in ((0, 2), (4, 3), (8, 2)):
            expected = plan_global_update(
                data.train,
                order[cursor : cursor + 4],
                data.config.packing,
                seed=17,
                world_size=world,
            )
            for rank in range(world):
                stream = data.global_training_groups(
                    4, consumed=cursor, rank=rank, world_size=world
                )
                try:
                    actual = next(stream)
                    assert actual.logical_keys == expected.ranks[rank].logical_keys
                    assert actual.global_start == cursor and actual.global_batch == 4
                    list(actual.batches)
                finally:
                    stream.close()
    finally:
        data.close()


def test_global_b1024_exposure_seeds_geometry_and_resume_all_topologies(
    sources, episode, data_config, window_config
):
    source = type(sources[0])([replace(episode, uid=f"fixture/{i}") for i in range(160)])
    dataset = WindowDataset(source, data_config.model, window_config, Normalizer())
    occurrences = tuple(islice(GlobalEpisodeSampler(dataset.index, 19), 1024))
    expected = Counter()
    expected_keys = []
    for index, occurrence in occurrences:
        window = dataset.select((index,), decode_images=False)
        expected_keys.append(window.key)
        expected.update(
            window.key.point_seed(float(c), "training", seed=19, replicate=occurrence)
            for c in window.cutoff
        )
    for world in (8, 12, 16, 20, 24, 28, 32):
        config = PackingConfig(max_tokens=60000, max_rows=16)
        plan = plan_global_update(dataset, occurrences, config, seed=19, world_size=world)
        assert plan.start == 0 and plan.stop == 1024
        assert sum(len(p.logical_keys) for p in plan.ranks) == 1024
        assert Counter(k for p in plan.ranks for k in p.logical_keys) == Counter(expected_keys)
        actual, owners = Counter(), {}
        for rank, local in enumerate(plan.ranks):
            for batch in local.batches:
                windows = [dataset.select(row, decode_images=False) for row in batch.requests]
                assert batch.positions == positions(windows, dataset) <= config.max_tokens
                assert len(batch.requests) <= config.max_rows
                for row, window, seeds in zip(batch.requests, windows, batch.seeds, strict=True):
                    ep = dataset.index[row[0]][0]
                    assert ep not in owners  # every selected episode is one indivisible row
                    owners[ep] = rank
                    actual.update(seeds[: len(window.cutoff)].tolist())
        assert actual == expected
        again = plan_global_update(dataset, occurrences, config, seed=19, world_size=world)
        assert [b.requests for p in plan.ranks for b in p.batches] == [
            b.requests for p in again.ranks for b in p.batches
        ]
    stream = iter(GlobalEpisodeSampler(dataset.index, 19))
    list(islice(stream, 1024))
    assert list(islice(stream, 1024)) == list(
        islice(GlobalEpisodeSampler(dataset.index, 19, start=1024), 1024)
    )


@pytest.mark.parametrize("depth", [0, 2])
@pytest.mark.parametrize("workers", [0, 2])
def test_global_loader_idle_rank_and_topology_independent_validation(
    sources, encoder, data_config, window_config, depth, workers
):
    data = PolicyLoader(
        *sources,
        data_config.model,
        Normalizer(),
        encoder,
        LoaderConfig(
            window=window_config,
            workers=workers,
            prefetch_batches=depth,
            packing=PackingConfig(),
            global_validation_blocks=5,
        ),
        seed=4,
    )
    groups = data.global_training_groups(4, consumed=0, rank=1, world_size=3)
    try:
        group = next(groups)
        assert group.global_start == 0 and group.global_batch == 4 and group.idle
        assert group.units == 0
        batches = list(group.batches)
        assert batches and not batches[0].valid.any()
    finally:
        groups.close()
    for world in (1, 3, 8):
        panel = [data.global_validation_batches(rank=r, world_size=world) for r in range(world)]
        assert sum(int(s.valid.any(dim=(-1, -2)).sum()) for p in panel for s in p.supervision) == 10
        for prefix in (0, data_config.flow.max_prefix):
            counts = sum(
                (s.valid[:, :, prefix:].sum((0, 1, 2)) for p in panel for s in p.supervision),
                torch.zeros(2, dtype=torch.long),
            )
            assert all(p.global_suffix_counts[prefix] == tuple(counts.tolist()) for p in panel)


def test_global_planner_rejects_truncation_and_discontinuous_cursor(
    sources, data_config, window_config
):
    dataset = WindowDataset(sources[0], data_config.model, window_config, Normalizer())
    occurrences = list(islice(GlobalEpisodeSampler(dataset.index, 0), 4))
    with pytest.raises(ValueError, match="whole episode"):
        plan_global_update(dataset, occurrences, PackingConfig(max_tokens=1), seed=0, world_size=2)
    with pytest.raises(ValueError, match="contiguous"):
        plan_global_update(dataset, [(0, 0), (1, 2)], PackingConfig(), seed=0, world_size=2)


def test_public_worker_pool_reopens_exact_global_plans_after_topology_and_validation(
    sources, encoder, data_config, window_config
):
    common = LoaderConfig(
        window=window_config,
        workers=2,
        prefetch_batches=2,
        packing=PackingConfig(),
        global_validation_blocks=5,
    )
    data = PolicyLoader(*sources, data_config.model, Normalizer(), encoder, common, seed=4)
    reference = PolicyLoader(
        *sources,
        data_config.model,
        Normalizer(),
        encoder,
        replace(common, workers=0, prefetch_batches=0),
        seed=4,
    )
    try:
        for consumed, rank, world in ((0, 0, 2), (4, 1, 3), (8, 0, 2)):
            streams = [
                loader.global_training_groups(4, consumed=consumed, rank=rank, world_size=world)
                for loader in (data, reference)
            ]
            try:
                actual, expected = [next(stream) for stream in streams]
                assert (actual.global_start, actual.global_batch, actual.idle) == (
                    expected.global_start,
                    expected.global_batch,
                    expected.idle,
                )
                assert actual.keys == expected.keys and actual.logical_keys == expected.logical_keys
                for a, b in zip(actual.seeds, expected.seeds, strict=True):
                    assert torch.equal(a, b)
                batches = [list(group.batches) for group in (actual, expected)]
                for a, b in zip(*batches, strict=True):
                    torch.testing.assert_close(a.history.images, b.history.images, atol=0, rtol=0)
                    torch.testing.assert_close(a.targets, b.targets, atol=0, rtol=0)
                    torch.testing.assert_close(a.valid, b.valid, atol=0, rtol=0)
            finally:
                for stream in streams:
                    stream.close()
            # Validation takes the frontend only after the producer and CPU
            # lookahead drain; the following training segment uses the same pool.
            assert list(data.global_validation_batches(rank=rank, world_size=world))
    finally:
        data.close()
        reference.close()


@pytest.mark.parametrize("world", [2, 4, 8])
def test_global_planner_mixes_length_dependent_row_counts(
    sources, episode, data_config, window_config, world
):
    long = replace(
        episode,
        states=replace(
            episode.states, time=episode.states.time * 2, available=episode.states.available * 2
        ),
        targets=replace(episode.targets, time=episode.targets.time * 2),
        cameras=tuple(
            replace(c, time=c.time * 2, available=c.available * 2) for c in episode.cameras
        ),
    )
    episodes = [replace(e, uid=f"length/{i}") for i, e in enumerate([episode] * 8 + [long] * 8)]
    dataset = WindowDataset(
        type(sources[0])(episodes), data_config.model, window_config, Normalizer()
    )
    occurrences = tuple((i, 3072 + i) for i in range(len(dataset.index)))
    config = PackingConfig(max_tokens=100000, max_rows=8)
    reference = plan_global_update(
        dataset, occurrences, replace(config, max_rows=1), seed=7, world_size=world
    )
    lengths = sorted({b.positions for p in reference.ranks for b in p.batches})
    assert len(lengths) == 2
    short, long = lengths
    # A uniform row cap cannot achieve this feasible six-pass, cost-six plan:
    # two short four-row passes and four long two-row passes, each costing one.
    measurements = tuple(
        PackingMeasurement(length, rows, seconds)
        for length, points in (
            (short, ((1, 3), (2, 10), (4, 1), (8, 2))),
            (long, ((1, 3), (2, 1), (4, 20), (8, 40))),
        )
        for rows, seconds in points
    )
    plan = plan_global_update(
        dataset, occurrences, config, seed=7, world_size=world, measurements=measurements
    )
    assert plan.start == 3072 and plan.stop == 3072 + len(occurrences)
    assert max(plan.costs) <= (6 + world - 1) // world
    assert sum(plan.costs) <= 6
    assert Counter(k for p in plan.ranks for k in p.logical_keys) == Counter(
        k for p in reference.ranks for k in p.logical_keys
    )
    assert Counter(
        s
        for p in plan.ranks
        for b in p.batches
        for row, seeds in zip(b.requests, b.seeds, strict=True)
        for s in seeds[: sum(len(dataset.block_metadata(i)[1]) for i in row)].tolist()
    ) == Counter(
        s for p in reference.ranks for b in p.batches for seeds in b.seeds for s in seeds.tolist()
    )
