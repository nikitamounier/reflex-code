from itertools import islice

import numpy as np
import pytest

from reflex.data.cache import FileCache
from reflex.data.staging import BlockSchedule, Staging, StorageConfig

from .test_cache import remote, transfers  # noqa: F401


def schedule():
    files = [remote(bytes([i + 1]) * 4) for i in range(7)]
    return BlockSchedule(
        [(f,) for i, f in enumerate(files) for _ in range(i + 1)],
        StorageConfig(cache_gb=24e-9, block_gb=8e-9, shuffle_groups=2),
        17,
    )


def take(schedule, n, *, consumed=0, rank=0, world_size=1):
    return list(
        islice(
            (
                int(i)
                for b in schedule.blocks(consumed=consumed, rank=rank, world_size=world_size)
                for i in b.indices
            ),
            n,
        )
    )


def test_block_coverage_size_bounds_shuffle_and_rank_resume():
    plan = schedule()
    for cycle in range(3):
        blocks = list(plan.cycle(cycle))
        assert sorted(np.concatenate([b.indices for b in blocks])) == list(range(plan.size))
        assert all(sum(f.size for f in b.files) <= plan.limit for b in blocks)
    assert take(plan, plan.size) != take(plan, plan.size, consumed=plan.size)
    global_order = take(plan, 120)
    ranks = [take(plan, 40, rank=r, world_size=3) for r in range(3)]
    assert [x for batch in zip(*ranks, strict=True) for x in batch] == global_order
    for rank in range(3):
        assert take(plan, 29, consumed=11, rank=rank, world_size=3) == ranks[rank][11:]


def test_staging_turnovers_and_resume_are_independent_of_cache(tmp_path, transfers):  # noqa: F811
    plan = schedule()
    cache = FileCache(tmp_path / "cache", 24)
    stage = Staging(cache, plan)
    with stage.blocks(consumed=0, rank=0, world_size=2) as stream:
        actual = np.concatenate(list(islice(stream, 8))).tolist()
        assert actual == take(plan, len(actual), world_size=2)
        assert cache.reserved_bytes <= 24
    # A fresh cache changes transfer work, never the scheduled windows.
    cold = Staging(FileCache(tmp_path / "cold", 24), plan)
    with cold.blocks(consumed=7, rank=1, world_size=2) as stream:
        actual = np.concatenate(list(islice(stream, 5))).tolist()
    assert actual == take(plan, len(actual), consumed=7, rank=1, world_size=2)


def test_staging_propagates_download_failure(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("network unavailable")

    monkeypatch.setattr("reflex.data.cache.download", fail)
    stage = Staging(FileCache(tmp_path / "cache", 64), schedule())
    with (
        pytest.raises(OSError, match="network"),
        stage.blocks(consumed=0, rank=0, world_size=1) as stream,
    ):
        next(stream)


def test_storage_budget_validation():
    with pytest.raises(ValueError):
        StorageConfig(cache_gb=1, block_gb=2)
    with pytest.raises(ValueError, match="file group"):
        BlockSchedule([(remote(b"too big"),)], StorageConfig(cache_gb=20e-9, block_gb=2e-9), 0)


def test_close_cancels_inflight_and_queued_lookahead(tmp_path, monkeypatch):
    from concurrent.futures import CancelledError
    from threading import Event

    plan = schedule()
    first_files = {f.key for f in next(plan.cycle(0)).files}
    started, cancelled = Event(), Event()

    def fetch(file, path, *, cancel=None):
        if file.key in first_files:
            path.write_bytes(bytes.fromhex(file.url.rsplit("/", 1)[1]))
            return
        started.set()
        assert cancel.wait(5), "lookahead cancellation did not reach downloader"
        cancelled.set()
        raise CancelledError()

    monkeypatch.setattr("reflex.data.cache.download", fetch)
    cache = FileCache(tmp_path / "cache", 24)
    with Staging(cache, plan).blocks(consumed=0, rank=0, world_size=1) as stream:
        next(stream)
        assert started.wait(5)
    assert cancelled.is_set()
    assert not list(cache.root.glob("*.part"))
