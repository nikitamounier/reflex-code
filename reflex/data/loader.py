"""A source-independent loader: episodes -> causal windows -> frozen features -> PolicyBatch."""

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from importlib.metadata import version
from itertools import islice, tee
from pathlib import Path
from threading import Event, Lock

import numpy as np
import torch
import yaml

from ..batch import BatchGroup, PolicyBatch, Supervision
from ..config import ModelConfig
from .episode import EpisodeSource
from .features import BatchEncoder, ImageCollator, pad
from .geometry import Normalizer
from .identity import WindowKey
from .packing import (
    EpisodeSampler,
    GlobalEpisodeSampler,
    PackingConfig,
    plan_global_update,
    plan_update,
)
from .prefetch import FeaturePrefetch
from .staging import BlockSchedule, Staging, StorageConfig
from .windows import OccurrenceSampler, WindowConfig, WindowDataset
from .workers import BatchWorkers


@dataclass(frozen=True)
class LoaderConfig:
    window: WindowConfig = field(default_factory=WindowConfig)
    batch_size: int = 1
    workers: int = 2
    encoder_minibatch: int = 16
    validation_batches: int = 4
    prefetch_batches: int = 2
    prefetch_bytes: int | None = None
    global_validation_blocks: int = 32
    packing: PackingConfig | None = None
    storage: StorageConfig | None = None
    t5_revision: str = "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1"
    dino_revision: str = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"

    def __post_init__(self):
        for name in (
            "batch_size",
            "encoder_minibatch",
            "validation_batches",
            "global_validation_blocks",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("workers", "prefetch_batches"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.prefetch_bytes is not None and (
            type(self.prefetch_bytes) is not int or self.prefetch_bytes < 1
        ):
            raise ValueError("prefetch_bytes must be a positive integer")

    @classmethod
    def load(cls, path: str | Path):
        path = Path(path)
        values = (
            json.loads(path.read_text())
            if path.suffix == ".json"
            else yaml.safe_load(path.read_text())
        )
        values = dict(values)
        if "window" in values:
            values["window"] = WindowConfig.from_dict(values["window"])
        if values.get("storage") is not None:
            values["storage"] = StorageConfig(**values["storage"])
        if values.get("packing") is not None:
            values["packing"] = PackingConfig(**values["packing"])
        return cls(**values)


@dataclass(frozen=True)
class ValidationPanel(Sequence[PolicyBatch]):
    """A reusable fixed selection; only the active batch has encoded features.

    Supervision and identities are available without decoding. Reiteration
    regenerates deterministic frozen features instead of retaining the panel
    on GPU or materializing all its images on the host.
    """

    requests: tuple[tuple[tuple[int, ...], ...], ...]
    supervision: tuple[Supervision, ...]
    keys: tuple[tuple[WindowKey, ...], ...]
    load: Callable[[tuple[tuple[int, ...], ...]], PolicyBatch]
    global_suffix_counts: tuple[tuple[int, int], ...] = ()

    def __len__(self):
        return len(self.requests)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        return self.load(self.requests[index])


class PolicyLoader:
    def __init__(
        self,
        train: EpisodeSource,
        validation: EpisodeSource,
        model: ModelConfig,
        normalizer: Normalizer,
        encoder: BatchEncoder,
        config: LoaderConfig,
        *,
        seed: int,
        staging: Staging | None = None,
        index_root: Path | None = None,
    ):
        self.config, self.encoder, self.seed = config, encoder, seed
        self.train = WindowDataset(train, model, config.window, normalizer, index_root=index_root)
        self.validation = WindowDataset(
            validation, model, config.window, normalizer, index_root=index_root
        )
        self.staging = staging
        if self.train.groups & self.validation.groups:
            raise ValueError("train and validation source groups overlap")
        self._workers = BatchWorkers(
            self.train,
            ImageCollator(encoder.image_processor, config.encoder_minibatch),
            workers=config.workers,
            pin_memory=str(encoder.device).startswith("cuda"),
        )
        loader_provenance = asdict(config)
        if config.storage is None:
            loader_provenance.pop("storage")  # Omit inactive storage settings.
        self.provenance = {
            "pipeline_version": 6,
            "clock": "episode-physical-seconds-v1",
            "context": {"layers": model.layers, "history_seconds": model.history_seconds},
            "train": train.provenance,
            "validation": validation.provenance,
            "normalizer": asdict(normalizer),
            "loader": loader_provenance,
            "features": encoder.provenance,
            "versions": {
                name: version(name)
                for name in (
                    "numpy",
                    "scipy",
                    "av",
                    "pyarrow",
                    "transformers",
                    "torchvision",
                    "pillow",
                )
            },
        }

    def _prepared_batches(self, *, consumed: int, rank: int, world_size: int, cancel=None):
        if self.staging is not None:
            yield from self._staged_batches(
                consumed=consumed, rank=rank, world_size=world_size, cancel=cancel
            )
            return
        sampler = OccurrenceSampler(
            len(self.train), self.seed, start=consumed, rank=rank, world_size=world_size
        )
        yield from self._decode_batches(_batches(sampler, self.config.batch_size), rank)

    def _decode_batches(self, batches, rank: int):
        iterator = self._workers.batches(batches, seed=self.seed + rank)
        try:
            yield from iterator
        finally:
            iterator.close()

    def close(self):
        """Release decoding workers after closing every active training stream."""
        self._workers.close()

    def _staged_batches(self, *, consumed: int, rank: int, world_size: int, cancel=None):
        """Protect each block until its workers finish; carry partial batches across blocks."""
        batch_size, remainder = self.config.batch_size, None
        with self.staging.blocks(
            consumed=consumed, rank=rank, world_size=world_size, cancel=cancel
        ) as blocks:
            for indices in blocks:
                first = batch_size - (len(remainder.instructions) if remainder else 0)
                iterator = self._decode_batches(_batches(indices, batch_size, first), rank)
                try:
                    for prepared in iterator:
                        if remainder is not None:
                            prepared = remainder.concatenate(prepared)
                            if str(self.encoder.device).startswith("cuda"):
                                prepared = prepared.pin_memory()
                            remainder = None
                        if len(prepared.instructions) == batch_size:
                            yield prepared
                        else:
                            remainder = prepared
                finally:
                    iterator.close()

    def training_groups(self, size: int, *, consumed: int, rank: int = 0, world_size: int = 1):
        """Stream ordered features while exposing each group's small targets in advance.

        Prefetch is bounded and spans update boundaries. Only the trainer's consumed
        cursor is checkpointed; decoded or encoded lookahead is regenerated on resume.
        A depth of zero is the synchronous reference path.
        """
        if size < 1:
            raise ValueError("group size must be positive")
        if self.config.packing is not None:
            yield from self._packed_groups(
                size, consumed=consumed, rank=rank, world_size=world_size
            )
            return
        cancel = Event()
        source = self._prepared_batches(
            consumed=consumed, rank=rank, world_size=world_size, cancel=cancel
        )

        def identify_occurrences(source):
            local = consumed
            for prepared in source:
                count = len(prepared.instructions)
                occurrences = tuple((local + offset) * world_size + rank for offset in range(count))
                local += count
                yield replace(prepared, occurrences=occurrences)

        source = identify_occurrences(source)
        try:
            if self.config.prefetch_batches:
                with FeaturePrefetch(
                    source,
                    self.encoder.encode,
                    size,
                    self.config.prefetch_batches,
                    self.encoder.device,
                    max_bytes=self.config.prefetch_bytes,
                    estimate_bytes=self.encoder.feature_bytes,
                ) as stream:
                    try:
                        yield from stream
                    finally:
                        # Wake staging before FeaturePrefetch joins its producer thread.
                        cancel.set()
            else:
                while prepared := list(islice(source, size)):
                    yield BatchGroup(
                        [p.supervision for p in prepared],
                        map(self.encoder.encode, prepared),
                        [p.keys for p in prepared],
                        [p.occurrences for p in prepared],
                    )
        finally:
            cancel.set()
            source.close()

    def _packed_groups(self, size: int, *, consumed: int, rank: int, world_size: int):
        """Plan labels before pixels; bound both CPU worker and frozen-feature lookahead."""
        units = size * self.config.batch_size

        def plans():
            sampler = iter(
                EpisodeSampler(
                    self.train.index,
                    self.seed,
                    consumed=consumed,
                    rank=rank,
                    world_size=world_size,
                    partition_size=units,
                    schedule=self.staging.schedule if self.staging else None,
                )
            )
            while True:
                yield plan_update(
                    self.train,
                    list(islice(sampler, units)),
                    self.config.packing,
                    seed=self.seed,
                    logical_microbatches=size,
                )

        # Independent deterministic plans let one persistent worker pool look ahead
        # without retaining every update's pixels or advancing the committed cursor.
        def requests():
            for plan in plans():
                yield from (b.requests for b in plan.batches)

        decoded = self._decode_batches(requests(), rank)

        def groups():
            try:
                for plan in plans():
                    yield plan.group(islice(decoded, len(plan.batches)))
            finally:
                decoded.close()

        source = groups()
        try:
            if self.config.prefetch_batches:
                with FeaturePrefetch(
                    source,
                    self.encoder.encode,
                    None,
                    self.config.prefetch_batches,
                    self.encoder.device,
                    max_bytes=self.config.prefetch_bytes,
                    estimate_bytes=self.encoder.feature_bytes,
                ) as stream:
                    yield from stream
            else:
                for group in source:
                    yield replace(group, batches=map(self.encoder.encode, group.batches))
        finally:
            source.close()

    def global_training_groups(
        self, batch: int, *, consumed: int, rank: int, world_size: int, measurements=()
    ):
        """Reusable workers and bounded features for a stable membership segment.

        Close/recreate this stream only when membership changes or an uncommitted
        update is retried. Workers survive these drained stream replacements;
        speculative work never advances the global cursor.
        """
        if self.config.packing is None or consumed % batch:
            raise ValueError("global training requires packing and an update-boundary cursor")
        if not 0 <= rank < world_size:
            raise ValueError("invalid global loader topology")
        cancel = Event()

        def plans():
            sampler = iter(
                GlobalEpisodeSampler(
                    self.train.index,
                    self.seed,
                    start=consumed,
                    schedule=self.staging.schedule if self.staging is not None else None,
                )
            )
            while True:
                plan = plan_global_update(
                    self.train,
                    islice(sampler, batch),
                    self.config.packing,
                    seed=self.seed,
                    world_size=world_size,
                    measurements=measurements,
                )
                local = plan.ranks[rank]
                if not local.batches:
                    # A real collective forward with zero supervision; no fake
                    # block identity or duplicated gradient enters the update.
                    index = plan.occurrences[0][0]
                    local = plan_update(
                        self.train,
                        [(index, plan.start)],
                        self.config.packing,
                        seed=self.seed,
                        logical_microbatches=1,
                    )
                    local = replace(
                        local,
                        logical_keys=(),
                        batches=tuple(
                            replace(
                                b,
                                supervision=replace(
                                    b.supervision, valid=torch.zeros_like(b.supervision.valid)
                                ),
                            )
                            for b in local.batches
                        ),
                    )
                yield plan.start, local

        # DataLoader requests can run ahead of the committed group consumer.
        # Share each plan once; the ordinary worker/prefetch limits bound lag.
        # Guard tee advancement because encoding may use a producer thread.
        request_plans, group_plans = tee(plans())
        plan_lock = Lock()

        def shared(iterator):
            while not cancel.is_set():
                with plan_lock:
                    item = next(iterator)
                yield item

        def requests():
            for _, local in shared(request_plans):
                # DataLoader asks for its next index before returning a ready
                # batch. Downloads here would block delivery on future files.
                # Decode workers acquire and verify their own required files.
                yield from (b.requests for b in local.batches)

        decoded = self._decode_batches(requests(), rank)

        def groups():
            try:
                for start, local in shared(group_plans):

                    def batches(local=local):
                        for planned in local.batches:
                            yield replace(next(decoded), supervision=planned.supervision)

                    yield replace(
                        local.group(batches()),
                        global_start=start,
                        global_batch=batch,
                        idle=not local.logical_keys,
                    )
            finally:
                decoded.close()

        source = groups()
        try:
            if self.config.prefetch_batches:
                with FeaturePrefetch(
                    source,
                    self.encoder.encode,
                    None,
                    self.config.prefetch_batches,
                    self.encoder.device,
                    max_bytes=self.config.prefetch_bytes,
                    estimate_bytes=self.encoder.feature_bytes,
                ) as stream:
                    try:
                        yield from stream
                    finally:
                        cancel.set()
            else:
                for group in source:
                    yield replace(group, batches=map(self.encoder.encode, group.batches))
        finally:
            cancel.set()
            source.close()

    def global_validation_batches(self, *, rank: int, world_size: int):
        """A fixed global panel, independent of topology and physical batch size."""
        indices = np.random.default_rng(self.seed + 1).permutation(len(self.validation))[
            : self.config.global_validation_blocks
        ]
        plan = plan_global_update(
            self.validation,
            [(int(i), o) for o, i in enumerate(indices)],
            self.config.packing,
            seed=self.seed,
            world_size=world_size,
        )
        # Derive the global denominators independently of device collectives.
        # Entry p counts the valid hand targets after a fixed prefix of p steps.
        counts = torch.zeros(self.validation.model.horizon, 2, dtype=torch.long)
        for owner in plan.ranks:
            for batch in owner.batches:
                counts += batch.supervision.valid.sum((0, 1))
        suffix_counts = tuple(map(tuple, counts.flip(0).cumsum(0).flip(0).tolist()))
        local = plan.ranks[rank]
        if not local.batches:
            local = plan_update(
                self.validation,
                [(int(indices[0]), 0)],
                self.config.packing,
                seed=self.seed,
                logical_microbatches=1,
            )
            local = replace(
                local,
                batches=tuple(
                    replace(
                        b,
                        supervision=replace(
                            b.supervision, valid=torch.zeros_like(b.supervision.valid)
                        ),
                    )
                    for b in local.batches
                ),
            )
        supervision = tuple(b.supervision for b in local.batches)
        requests = tuple(b.requests for b in local.batches)
        keys = tuple(b.keys for b in local.batches)
        targets = dict(zip(requests, supervision, strict=True))

        def load(request):
            return replace(
                self._validation_batch(request),
                **{
                    n: getattr(targets[request], n)
                    for n in ("targets", "target_time", "cutoff", "valid")
                },
            )

        return ValidationPanel(requests, supervision, keys, load, suffix_counts)

    def training_batches(self, *, consumed: int, rank: int = 0, world_size: int = 1):
        """Convenience interface for callers consuming individual PolicyBatches."""
        groups = self.training_groups(1, consumed=consumed, rank=rank, world_size=world_size)
        try:
            for group in groups:
                yield from group.batches
        finally:
            groups.close()

    def validation_batches(self, *, rank: int = 0, world_size: int = 1) -> ValidationPanel:
        """Same fixed logical panel, with bounded physical batches and lazy features."""
        indices = self._validation_indices(rank, world_size)
        if self.config.packing is not None:
            plan = plan_update(
                self.validation,
                [(int(i), occurrence) for occurrence, i in enumerate(indices.flat)],
                self.config.packing,
                seed=self.seed,
                logical_microbatches=1,
            )
            requests = tuple(b.requests for b in plan.batches)
            supervision = tuple(b.supervision for b in plan.batches)
            keys = tuple(b.keys for b in plan.batches)
        else:
            requests = tuple(tuple((int(i),) for i in batch) for batch in indices)
            windows = [
                [self.validation.select(r, decode_images=False) for r in batch]
                for batch in requests
            ]
            supervision = tuple(
                Supervision(
                    *[
                        pad([getattr(w, n) for w in batch])
                        for n in ("targets", "target_time", "cutoff", "valid")
                    ]
                )
                for batch in windows
            )
            keys = tuple(tuple(w.key for w in batch) for batch in windows)
        return ValidationPanel(requests, supervision, keys, self._validation_batch)

    def _validation_batch(self, requests):
        # CPU metadata stays small; encoded features live only until this forward.
        return self.encoder([self.validation[r] for r in requests])

    def validation_keys(self, *, rank: int = 0, world_size: int = 1):
        return self.validation_batches(rank=rank, world_size=world_size).keys

    def _validation_indices(self, rank: int, world_size: int):
        if not 0 <= rank < world_size:
            raise ValueError("invalid validation topology")
        batch_size = self.config.batch_size
        count = min(
            self.config.validation_batches, len(self.validation) // (batch_size * world_size)
        )
        if not count:
            raise ValueError("validation needs at least one complete microbatch per rank")
        indices = np.random.default_rng(self.seed + 1).permutation(len(self.validation))
        indices = indices[: count * batch_size * world_size].reshape(count, world_size, batch_size)
        return indices[:, rank]


def from_manifest(
    manifest: Path,
    model: ModelConfig,
    config: LoaderConfig,
    *,
    device: str,
    seed: int,
    validation_split: str = "validation",
) -> PolicyLoader:
    """Source selection is isolated here. Other adapters use the same PolicyLoader constructor."""
    from .cache import FileCache
    from .hifi import HiFiSource

    config.window.validate(model)
    cache = (
        FileCache(manifest.parent / "video-cache", int(config.storage.cache_gb * 1e9))
        if config.storage
        else None
    )
    train, validation = (
        HiFiSource(manifest, split, cache=cache) for split in ("train", validation_split)
    )
    if config.storage is not None and not train.remote_files:
        raise ValueError("storage settings require a streaming manifest")
    index_root = manifest.parent / "window-index" if cache else None
    # Build/reuse the compact index before loading frozen models onto the GPU.
    if index_root is not None:
        for source in (train, validation):
            WindowDataset(source, model, config.window, train.normalizer, index_root=index_root)
    encoder = BatchEncoder.from_pretrained(
        model,
        t5_revision=config.t5_revision,
        dino_revision=config.dino_revision,
        device=device,
        minibatch=config.encoder_minibatch,
    )
    loader = PolicyLoader(
        train,
        validation,
        model,
        train.normalizer,
        encoder,
        config,
        seed=seed,
        index_root=index_root,
    )
    if cache is not None:
        schedule = BlockSchedule(
            [train.dependencies(i) for i, _ in loader.train.index],
            config.storage,
            seed,
            shuffle_windows=config.packing is None,
        )
        loader.staging = Staging(cache, schedule)
    return loader


def _batches(indices, size: int, first: int | None = None):
    indices = iter(indices)
    batch = list(islice(indices, first if first is not None else size))
    while batch:
        yield batch
        batch = list(islice(indices, size))
