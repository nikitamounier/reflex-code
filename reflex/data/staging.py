"""Deterministic, locality-aware window order and bounded compressed-file lookahead."""

from collections import defaultdict
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from itertools import count
from threading import Event

import numpy as np

from .cache import FileCache, RemoteFile


@dataclass(frozen=True)
class StorageConfig:
    cache_gb: float = 1000.0
    block_gb: float = 200.0
    shuffle_groups: int = 32
    download_workers: int = 4

    def __post_init__(self):
        if not np.isfinite([self.cache_gb, self.block_gb]).all() or not (
            0 < self.block_gb < self.cache_gb
        ):
            raise ValueError("storage requires 0 < block_gb < cache_gb, both finite")
        for name in ("shuffle_groups", "download_workers"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class Block:
    indices: np.ndarray
    files: tuple[RemoteFile, ...]


class BlockSchedule:
    """Shuffle file groups, then all their windows together; one visit/window/cycle.

    The entire global order depends only on the manifest, settings, seed and cycle.
    Rank partitioning happens afterwards, never according to download completion.
    """

    def __init__(
        self,
        dependencies: list[tuple[RemoteFile, ...]],
        config: StorageConfig,
        seed: int,
        *,
        shuffle_windows: bool = True,
    ):
        if not dependencies:
            raise ValueError("a block schedule needs windows")
        groups = defaultdict(list)
        self.files = {}
        for index, files in enumerate(dependencies):
            keys = tuple(sorted({f.key for f in files}))
            groups[keys].append(index)
            self.files.update((f.key, f) for f in files)
        self.groups = sorted(groups.items())
        self.size, self.config, self.seed = len(dependencies), config, seed
        self.shuffle_windows = shuffle_windows
        self.limit = int(config.block_gb * 1e9)
        if any(sum(self.files[k].size for k in keys) > self.limit for keys in groups):
            raise ValueError("a window's file group exceeds block_gb; increase the block budget")

    def cycle(self, cycle: int):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, cycle]))
        indices, files, groups = [], {}, 0
        for i in rng.permutation(len(self.groups)):
            keys, windows = self.groups[i]
            proposed = {**files, **{k: self.files[k] for k in keys}}
            if groups and (
                groups == self.config.shuffle_groups
                or sum(f.size for f in proposed.values()) > self.limit
            ):
                yield Block(
                    rng.permutation(indices) if self.shuffle_windows else np.asarray(indices),
                    tuple(files.values()),
                )
                indices, files, groups = [], {}, 0
                proposed = {k: self.files[k] for k in keys}
            indices.extend(windows)
            files, groups = proposed, groups + 1
        if indices:
            yield Block(
                rng.permutation(indices) if self.shuffle_windows else np.asarray(indices),
                tuple(files.values()),
            )

    def blocks(self, *, consumed: int, rank: int, world_size: int):
        if consumed < 0 or not 0 <= rank < world_size:
            raise ValueError("invalid block schedule cursor/rank")
        first = consumed * world_size + rank
        first_cycle = first // self.size
        for cycle in count(first_cycle):
            offset = cycle * self.size
            for block in self.cycle(cycle):
                stop = offset + len(block.indices)
                begin = max(first, offset)
                begin += (rank - begin) % world_size
                if begin < stop:
                    yield Block(block.indices[begin - offset :: world_size], block.files)
                offset = stop


class Staging:
    def __init__(self, cache: FileCache, schedule: BlockSchedule):
        self.cache, self.schedule = cache, schedule

    @contextmanager
    def blocks(
        self,
        *,
        consumed: int,
        rank: int,
        world_size: int,
        cancel: Event | None = None,
    ):
        # Each rank may protect a different block at a boundary. Leave one whole
        # block of headroom for in-flight transfers; speculation never holds leases.
        if (world_size + 1) * self.schedule.limit > self.cache.max_bytes:
            raise ValueError("cache_gb must cover (world_size + 1) * block_gb")
        blocks = iter(self.schedule.blocks(consumed=consumed, rank=rank, world_size=world_size))
        workers = self.schedule.config.download_workers
        cancel = cancel if cancel is not None else Event()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="file-lookahead") as pool:
            pending = None

            def iterate():
                nonlocal pending
                current = next(blocks)
                while True:
                    if pending is not None:
                        pending.result()  # Do not hide a failed speculative download.
                    self.cache.warm(list(current.files), workers, cancel=cancel)
                    with ExitStack() as leases:
                        for file in sorted(current.files, key=lambda f: f.key):
                            leases.enter_context(
                                self.cache.acquire(file, wait_seconds=60, cancel=cancel)
                            )
                        following = next(blocks)
                        pending = pool.submit(
                            self.cache.warm, list(following.files), workers, cancel=cancel
                        )
                        yield current.indices
                    current = following

            iterator = iterate()
            try:
                yield iterator
            finally:
                cancel.set()
                iterator.close()
                if pending is not None:
                    try:
                        pending.result()
                    except CancelledError:
                        pass
