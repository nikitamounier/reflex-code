"""Source-independent causal windows and occurrence-based sampling."""

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from itertools import chain, count
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from ..batch import Events
from ..config import ModelConfig
from .episode import Episode, EpisodeSource
from .geometry import Normalizer, interpolate_targets, relative_actions, target_validity
from .identity import WindowKey, digest
from .images import ImageSequence

WINDOW_VERSION = 4


@dataclass(frozen=True)
class WindowConfig:
    prediction_start_seconds: float = 4.0  # first continuation block; startup always begins at 0
    context_seconds: float | None = None  # None derives the exact L-layer dependency bound
    prediction_points: int = 20
    prediction_hz: float = 5.0
    action_hz: float = 20.0
    state_hz: float = 15.0
    image_hz: float = 15.0
    stride_seconds: float = 4.0
    max_state_age: float = 0.1
    max_label_gap: float = 0.08

    def __post_init__(self):
        if type(self.prediction_points) is not int or self.prediction_points < 1:
            raise ValueError("prediction_points must be a positive integer")
        for name, value in asdict(self).items():
            if (
                name != "prediction_points"
                and not (name == "context_seconds" and value is None)
                and (type(value) not in (float, int) or not np.isfinite(value))
            ):
                raise ValueError(f"{name} must be a finite number")
        if self.prediction_start_seconds < 0 or (
            self.context_seconds is not None and self.context_seconds < 0
        ):
            raise ValueError("prediction start and context must be nonnegative")
        if (
            min(
                self.prediction_hz,
                self.action_hz,
                self.state_hz,
                self.image_hz,
                self.stride_seconds,
                self.max_state_age,
                self.max_label_gap,
            )
            <= 0
        ):
            raise ValueError("window rates, stride, and gap bounds must be positive")

    def validate(self, model: ModelConfig) -> None:
        if self.context_seconds is not None and self.context_seconds < model.context_seconds:
            raise ValueError("context_seconds must cover the full L-layer history dependency")
        if self.state_hz < self.prediction_hz or self.image_hz < self.prediction_hz:
            raise ValueError("sensor sampling rates must cover the prediction cadence")

    @property
    def cutoffs(self) -> np.ndarray:
        """Episode cutoffs in the first complete continuation block."""
        return (
            self.prediction_start_seconds + np.arange(self.prediction_points) / self.prediction_hz
        )

    def timeline(self, start: float, model: ModelConfig) -> tuple[float, np.ndarray]:
        """Raw context lower bound and absolute episode cutoffs; never rebase the clock."""
        if not np.isfinite(start) or start < 0:
            raise ValueError("prediction start must be finite and nonnegative")
        origin = self.context_start(start, model)
        cutoffs = start + np.arange(self.prediction_points) / self.prediction_hz
        return origin, cutoffs

    def context_start(self, cutoff: float, model: ModelConfig) -> float:
        # Repeated subtraction matches the eligibility rule's FP32 boundaries.
        # Real-valued c-LW can round *above* a reachable boundary by one ULP.
        lower = np.float32(cutoff)
        for _ in range(model.layers):
            lower = np.float32(lower - np.float32(model.history_seconds))
        if self.context_seconds is not None:
            lower = min(lower, np.float32(cutoff - self.context_seconds))
        return max(0.0, float(lower))

    @classmethod
    def from_dict(cls, values: dict) -> "WindowConfig":
        values = dict(values)
        if "warmup_seconds" in values:
            if "prediction_start_seconds" in values:
                raise ValueError("use only prediction_start_seconds, not legacy warmup_seconds")
            values["prediction_start_seconds"] = values.pop("warmup_seconds")
        return cls(**values)


@dataclass(frozen=True)
class Window:
    """CPU example before frozen feature extraction; no source-specific fields."""

    instruction: str
    embodiment: int
    images: Sequence[np.ndarray]  # lazily read uint8 RGB, possibly different camera resolutions
    image_hand: torch.Tensor
    image_events: Events  # unbatched [F] until feature collation
    states: torch.Tensor
    state_hand: torch.Tensor
    state_events: Events  # unbatched [S]
    targets: torch.Tensor
    target_time: torch.Tensor
    cutoff: torch.Tensor
    valid: torch.Tensor
    key: WindowKey | None = None


def sample_asof(time, available, start: float, stop: float, hz: float, max_age: float):
    if not len(time):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    # Deduplicate the global publication stream BEFORE cropping. Restarting this
    # grid at a crop boundary republishes old samples and changes packet contents.
    ticks = np.arange(int(np.ceil(float(np.float32(stop)) * hz)) + 1) / hz
    ticks = ticks[ticks.astype(np.float32) <= np.float32(stop)]
    indices = np.searchsorted(available, ticks, side="right") - 1
    known = indices >= 0
    known &= ticks - time[np.maximum(indices, 0)] <= max_age
    indices, ticks = indices[known], ticks[known]
    # A repeated old sample is not a new observation. Keep its first publication only.
    first = np.concatenate(([True], np.diff(indices) != 0)) if len(indices) else np.empty(0, bool)
    indices, ticks = indices[first], ticks[first]
    keep = ticks.astype(np.float32) >= np.float32(start)
    return indices[keep], ticks[keep]


def episode_timeline(episode: Episode, start: float, cfg: WindowConfig, model: ModelConfig):
    """Keep only prediction points with a complete horizon inside the episode."""
    origin, cutoffs = cfg.timeline(start, model)
    latest = min(episode.states.time[-1], episode.targets.time[-1] - model.horizon / cfg.action_hz)
    return origin, cutoffs[cutoffs <= latest + 1e-9]


def plan_window(episode: Episode, start: float, cfg: WindowConfig, model: ModelConfig):
    _, cutoffs = episode_timeline(episode, start, cfg, model)
    return plan_sample(episode, cutoffs, cfg, model)


def plan_sample(episode: Episode, cutoffs: np.ndarray, cfg: WindowConfig, model: ModelConfig):
    if not len(cutoffs):
        raise ValueError("window has no complete action horizon")
    origin = cfg.context_start(float(np.min(cutoffs)), model)
    targets = cutoffs[:, None] + np.arange(1, model.horizon + 1)[None] / cfg.action_hz
    indices, release = sample_asof(
        episode.states.time,
        episode.states.available,
        0.0,
        float(np.max(cutoffs)),
        cfg.state_hz,
        cfg.max_state_age,
    )
    anchor = np.zeros((len(cutoffs), 2), dtype=np.int64)
    anchor_valid = np.zeros_like(anchor, dtype=bool)
    # Anchors are label inputs, independent of the chosen raw-history crop.
    visible_release = release.astype(np.float32)
    visible_cutoffs = cutoffs.astype(np.float32)
    for hand in range(2):
        usable = np.flatnonzero(episode.states.valid[indices, hand])
        if not len(usable):
            continue
        latest = np.searchsorted(visible_release[usable], visible_cutoffs, side="right") - 1
        chosen = indices[usable[np.maximum(latest, 0)]]
        anchor[:, hand] = chosen
        anchor_valid[:, hand] = (latest >= 0) & (
            cutoffs - episode.states.time[chosen] <= cfg.max_state_age
        )
    _, _, valid = target_validity(episode.targets, targets, cfg.max_label_gap)
    valid &= anchor_valid[:, None]
    keep = visible_release >= np.float32(origin)
    return indices[keep], release[keep], anchor, anchor_valid, targets, valid


def build_window(
    episode: Episode, start: float, cfg: WindowConfig, model: ModelConfig, normalizer: Normalizer
) -> Window:
    _, cutoffs = episode_timeline(episode, start, cfg, model)
    return build_sample(episode, cutoffs, cfg, model, normalizer)


def build_sample(
    episode: Episode,
    cutoffs: np.ndarray,
    cfg: WindowConfig,
    model: ModelConfig,
    normalizer: Normalizer,
    *,
    decode_images: bool = True,
) -> Window:
    """Encode selected independent snapshots, sharing one exact causal history crop."""
    cfg.validate(model)
    cutoffs = np.asarray(cutoffs, dtype=np.float64)
    if (
        cutoffs.ndim != 1
        or not len(cutoffs)
        or not np.isfinite(cutoffs).all()
        or (cutoffs < 0).any()
    ):
        raise ValueError("cutoffs must be a nonempty vector of finite episode times")
    latest = min(episode.states.time[-1], episode.targets.time[-1] - model.horizon / cfg.action_hz)
    if (cutoffs > latest + 1e-9).any():
        raise ValueError("every selected cutoff needs a complete action horizon")
    origin = cfg.context_start(float(np.min(cutoffs)), model)
    indices, release, anchor_idx, anchor_valid, times, valid = plan_sample(
        episode, cutoffs, cfg, model
    )
    if not valid.any(axis=(1, 2)).all():
        raise ValueError("window has a prediction point without an observed anchor/valid target")
    targets, interpolated_valid = interpolate_targets(episode.targets, times, cfg.max_label_gap)
    valid &= interpolated_valid
    anchors = episode.states.values[anchor_idx, np.arange(2), :10]
    identity = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0], dtype=np.float32)
    anchors = np.where(anchor_valid[..., None], anchors, identity)
    safe_targets = np.where(valid[..., None], targets, identity)
    targets = relative_actions(anchors[:, None], safe_targets)
    targets = np.where(valid[..., None], normalizer.encode(targets), 0)

    image_selections, image_hand, image_time, image_release = [], [], [], []
    stop = float(np.max(cutoffs))
    for camera in episode.cameras:
        selected, published = sample_asof(
            camera.time,
            camera.available,
            origin,
            stop,
            cfg.image_hz,
            max_age=1 / cfg.image_hz + cfg.max_state_age,
        )
        keep = camera.valid[selected]
        selected, published = selected[keep], published[keep]
        if not len(selected):
            continue
        if decode_images:
            image_selections.append((camera, selected))
        image_hand.extend([camera.hand] * len(selected))
        image_time.extend(camera.time[selected])
        image_release.extend(published)

    state_valid = episode.states.valid[indices].reshape(-1)
    states = normalizer.encode(episode.states.values[indices]).reshape(-1, 15)
    states = np.where(state_valid[:, None], states, 0)
    state_time = np.repeat(episode.states.time[indices], 2)
    state_release = np.repeat(release, 2)

    def events(time, available, valid):
        return Events(
            torch.as_tensor(np.asarray(time), dtype=torch.float32),
            torch.as_tensor(np.asarray(available), dtype=torch.float32),
            # Nonnegative FP64 bits preserve global publication order, even when
            # distinct ticks round to the same FP32 availability. IDs survive crops.
            torch.from_numpy(
                np.asarray(available, dtype=np.float64).view(np.uint64).astype(np.int64)
            ),
            torch.as_tensor(valid, dtype=torch.bool),
        )

    return Window(
        episode.instruction,
        episode.embodiment,
        ImageSequence(tuple(image_selections)),
        torch.tensor(image_hand, dtype=torch.long),
        events(image_time, image_release, np.ones(len(image_hand), bool)),
        torch.from_numpy(states),
        torch.arange(2).repeat(len(indices)),
        events(state_time, state_release, state_valid),
        torch.from_numpy(targets),
        torch.from_numpy(np.repeat(times[..., None], 2, -1).astype(np.float32)),
        torch.from_numpy(cutoffs.astype(np.float32)),
        torch.from_numpy(valid),
    )


class WindowDataset(Dataset):
    """A finite deterministic index of valid windows; adapters never sample or silently retry."""

    def __init__(
        self,
        source: EpisodeSource,
        model: ModelConfig,
        config: WindowConfig,
        normalizer: Normalizer,
        *,
        index_root: Path | None = None,
    ):
        config.validate(model)
        self.source, self.model, self.config, self.normalizer = source, model, config, normalizer
        self._episodes = OrderedDict()
        provenance = source.provenance
        self.source_key = digest(
            {
                k: provenance[k]
                for k in ("source", "adapter", "conversion_version")
                if k in provenance
            }
            or provenance
        )
        label_config = asdict(config)
        label_config.pop("context_seconds")
        self.index_identity = {
            "window_version": WINDOW_VERSION,
            "window": label_config,
            "horizon": model.horizon,
        }
        # Exposure bounds carry the actual crop. Architecture and optional larger
        # context do not alter the identity when the loaded example is identical.
        self.window_key = digest(self.index_identity)
        labels = {
            name: getattr(config, name)
            for name in ("action_hz", "state_hz", "max_state_age", "max_label_gap")
        }
        self.label_key = digest({"version": WINDOW_VERSION, **labels, "horizon": model.horizon})
        if index_root is not None:
            from .index import cached_index

            self.index, self.groups = cached_index(self, index_root)
        else:
            self.index, self.groups = self.build_index()

    def build_index(self):
        source, config, model = self.source, self.config, self.model
        self.index = []
        self.groups = set()
        prediction_span = (config.prediction_points - 1) / config.prediction_hz
        target_span = prediction_span + model.horizon / config.action_hz
        for index in range(len(source)):
            episode = self.episode(index)
            episode.validate()
            self.groups.add(episode.group)
            latest = min(
                episode.states.time[-1] - prediction_span,
                episode.targets.time[-1] - target_span,
            )
            size = max(
                0,
                int(np.floor((latest - config.prediction_start_seconds) / config.stride_seconds))
                + 1,
            )
            continuation = config.prediction_start_seconds + np.arange(size) * config.stride_seconds
            startup = episode.targets.time[-1] >= model.horizon / config.action_hz
            starts = chain(
                [0.0] if startup and (config.prediction_start_seconds > 0 or not size) else [],
                continuation,
            )
            for start in starts:
                *_, valid = plan_window(episode, float(start), config, model)
                if len(valid) and valid.any(axis=(1, 2)).all():
                    self.index.append((index, float(start)))
        if not self.index:
            raise ValueError(
                "source has no valid windows under this temporal/validity configuration"
            )
        return self.index, self.groups

    def __len__(self):
        return len(self.index)

    def __getstate__(self):
        return {**self.__dict__, "_episodes": OrderedDict()}

    def episode(self, index: int) -> Episode:
        """Bounded immutable metadata reuse during planning and within worker batches."""
        if index not in self._episodes:
            self._episodes[index] = self.source[index]
            if len(self._episodes) > 2:
                self._episodes.popitem(last=False)
        self._episodes.move_to_end(index)
        return self._episodes[index]

    def __getitem__(self, index: int | tuple[int, ...]) -> Window:
        return self.select((int(index),) if isinstance(index, (int, np.integer)) else index)

    def block_metadata(self, index: int) -> tuple[WindowKey, np.ndarray]:
        """Logical identity and FP32 cutoffs without interpolating action tensors."""
        episode_index, start = self.index[index]
        episode = self.episode(episode_index)
        cutoffs = episode_timeline(episode, start, self.config, self.model)[1]
        key = self.key(
            episode.uid, episode.group, float(cutoffs.min()), prediction_points=len(cutoffs)
        )
        # Match build_sample's supervised cutoff representation before hashing
        # flow seeds; float64 timeline values can have different identities.
        return key, cutoffs.astype(np.float32)

    def select(self, indices: tuple[int, ...], *, decode_images: bool = True) -> Window:
        if not indices or len({self.index[i][0] for i in indices}) != 1:
            raise ValueError("a packed row must select blocks from one episode")
        episode = self.episode(self.index[indices[0]][0])
        cutoffs = np.concatenate(
            [
                episode_timeline(episode, self.index[i][1], self.config, self.model)[1]
                for i in indices
            ]
        )
        window = build_sample(
            episode, cutoffs, self.config, self.model, self.normalizer, decode_images=decode_images
        )
        key = self.key(
            episode.uid, episode.group, float(cutoffs.min()), prediction_points=len(cutoffs)
        )
        if len(indices) > 1:
            key = replace(
                key,
                window=digest([self.window_key, cutoffs.tolist()]),
                stop=float(cutoffs.max() + self.model.horizon / self.config.action_hz).hex(),
            )
        return replace(window, key=key)

    def key(
        self, episode: str, group: str, start: float, *, prediction_points: int | None = None
    ) -> WindowKey:
        origin, cutoffs = self.config.timeline(start, self.model)
        if prediction_points is not None:
            cutoffs = cutoffs[:prediction_points]
        stop = cutoffs[-1] + self.model.horizon / self.config.action_hz
        return WindowKey(
            self.source_key,
            episode,
            group,
            float(start).hex(),
            self.window_key,
            context_start=float(origin).hex(),
            stop=float(stop).hex(),
            labels=self.label_key,
        )


class OccurrenceSampler(Sampler[int]):
    """Shuffled cycles, sharded by consumed occurrence; prefetch never advances the saved cursor."""

    def __init__(self, size: int, seed: int, *, start: int = 0, rank: int = 0, world_size: int = 1):
        if size < 1 or start < 0 or not 0 <= rank < world_size:
            raise ValueError("invalid occurrence sampler shape/cursor")
        self.size, self.seed, self.start, self.rank, self.world_size = (
            size,
            seed,
            start,
            rank,
            world_size,
        )

    def __iter__(self):
        previous, permutation = -1, None
        for occurrence in count(self.start * self.world_size + self.rank, self.world_size):
            cycle, offset = divmod(occurrence, self.size)
            if cycle != previous:
                permutation = np.random.default_rng(
                    np.random.SeedSequence([self.seed, cycle])
                ).permutation(self.size)
                previous = cycle
            yield int(permutation[offset])
