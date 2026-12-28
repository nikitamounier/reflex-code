"""The dataset-independent boundary: normalized tensors and explicit timing metadata.

Each batch row contains selected prediction points from one episode. Time is in
seconds on its fixed episode clock. Frozen encoder features may be supplied from a cache.
No dataset paths, decoding, normalization fitting, or geometric conversion live here.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Self

import torch
from torch import Tensor

from .config import ModelConfig

if TYPE_CHECKING:
    from .data.identity import WindowKey


class TensorRecord:
    def to(self, device: str | torch.device, *, non_blocking: bool = False) -> Self:
        return replace(
            self,
            **{
                f.name: getattr(self, f.name).to(device, non_blocking=non_blocking)
                for f in fields(self)
            },
        )

    def pin_memory(self) -> Self:
        values = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, TensorRecord) or value.device.type == "cpu":
                value = value.pin_memory()
            values[f.name] = value
        return replace(self, **values)

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Keep tensors alive until the consuming CUDA stream has finished using them."""
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, TensorRecord) or value.is_cuda:
                value.record_stream(stream)


def finite_valid(values: Tensor, valid: Tensor, name: str) -> None:
    finite = torch.isfinite(values)
    if values.ndim > valid.ndim:
        finite = finite.flatten(valid.ndim).all(-1)
    if not (finite | ~valid.to(values.device, non_blocking=True)).all():
        raise ValueError(f"{name} contains nonfinite valid values")


def clean(values: Tensor, valid: Tensor) -> Tensor:
    """Zero invalid values BEFORE projections; NaN multiplied by zero is still NaN."""
    mask = valid.reshape(*valid.shape, *((1,) * (values.ndim - valid.ndim)))
    return torch.where(mask, values, 0)


@dataclass(frozen=True)
class Events(TensorRecord):
    time: Tensor  # [B, N], physical capture/measurement time
    available: Tensor  # [B, N], completed packet availability time
    packet: Tensor  # [B, N], nonnegative ID; orders simultaneous packets
    valid: Tensor  # [B, N], bool

    def validate(self, shape: tuple[int, int]) -> None:
        if any(getattr(self, f.name).shape != shape for f in fields(self)):
            raise ValueError("event metadata must match [batch, events]")
        if self.valid.dtype != torch.bool or self.packet.dtype != torch.long:
            raise ValueError("valid must be bool and packet must be int64")
        if not self.time.is_floating_point() or not self.available.is_floating_point():
            raise ValueError("timestamps must be floating-point seconds")
        finite_valid(self.time, self.valid, "event times")
        finite_valid(self.available, self.valid, "availability")
        if ((self.available < self.time) & self.valid).any():
            raise ValueError("observations cannot be available before capture")
        if ((self.packet < 0) & self.valid).any():
            raise ValueError("valid history packets need nonnegative IDs")


@dataclass(frozen=True)
class History(TensorRecord):
    text: Tensor  # [B, L, text_dim], frozen T5 outputs, including EOS
    text_valid: Tensor  # [B, L]
    embodiment: Tensor  # [B]
    images: Tensor  # [B, F, image_dim, grid, grid], pre-merger DINO features
    image_hand: Tensor  # [B, F], 0=left, 1=right
    image_events: Events
    states: Tensor  # [B, S, 15], normalized pose9/gripper1/joints5
    state_hand: Tensor  # [B, S]
    state_events: Events

    @property
    def batch_size(self) -> int:
        return self.text.shape[0]

    def validate(self, cfg: ModelConfig) -> None:
        if self.text.ndim != 3 or self.text.shape[-1] != cfg.text_dim:
            raise ValueError("text must be [B, L, text_dim] encoder features")
        b = self.batch_size
        if b == 0:
            raise ValueError("history batch must not be empty")
        if self.text.shape[1] > cfg.max_text_tokens:
            raise ValueError("text exceeds the configured token budget; do not silently truncate")
        if self.text_valid.shape != self.text.shape[:2] or self.text_valid.dtype != torch.bool:
            raise ValueError("text validity must be a [B, L] bool tensor")
        if self.embodiment.shape != (b,) or self.embodiment.dtype != torch.long:
            raise ValueError("embodiment must be [B] int64")
        if ((self.embodiment < 0) | (self.embodiment >= cfg.embodiments)).any():
            raise ValueError("embodiment ID outside configured vocabulary")
        if (
            self.images.ndim != 5
            or self.images.shape[0] != b
            or self.images.shape[2:] != (cfg.image_dim, cfg.patch_grid, cfg.patch_grid)
        ):
            raise ValueError("images must contain pre-merger spatial features")
        if self.states.ndim != 3 or self.states.shape[0] != b or self.states.shape[-1] != 15:
            raise ValueError("states must be [B, S, 15]")
        self.image_events.validate(self.images.shape[:2])
        self.state_events.validate(self.states.shape[:2])
        for hand, events in (
            (self.image_hand, self.image_events),
            (self.state_hand, self.state_events),
        ):
            if hand.shape != events.valid.shape or hand.dtype != torch.long:
                raise ValueError("hand IDs must match event dimensions and be int64")
            if (((hand < 0) | (hand > 1)) & events.valid).any():
                raise ValueError("hand ID must be 0=left or 1=right")
        finite_valid(self.text, self.text_valid, "text")
        finite_valid(self.images, self.image_events.valid, "image features")
        finite_valid(self.states, self.state_events.valid, "states")
        for value in (self.text, self.images, self.states):
            if not value.is_floating_point():
                raise ValueError("encoder features and states must be floating-point tensors")
        # A completed packet has one availability boundary, even across modalities.
        packet = torch.cat((self.image_events.packet, self.state_events.packet), 1)
        available = torch.cat((self.image_events.available, self.state_events.available), 1)
        valid = torch.cat((self.image_events.valid, self.state_events.valid), 1)
        if ((available < 0) & valid).any():
            raise ValueError("history availability must be nonnegative episode time")
        # Sorting makes members of each packet adjacent; compare them in one operation.
        order = torch.where(valid, packet, torch.iinfo(packet.dtype).max).argsort(dim=1)
        packet, available, valid = (value.gather(1, order) for value in (packet, available, valid))
        same = valid[:, 1:] & valid[:, :-1] & (packet[:, 1:] == packet[:, :-1])
        if (same & (available[:, 1:] != available[:, :-1])).any():
            raise ValueError("members of a packet must have identical availability")


@dataclass(frozen=True)
class Queries(TensorRecord):
    actions: Tensor  # [B, A, H, 2, 10], noisy or clean committed payloads
    flow_time: Tensor  # [B, A, H, 2], 0=noise, 1=clean
    time: Tensor  # [B, A, H, 2], intended target times
    cutoff: Tensor  # [B, A], observation snapshot times, NOT prefix end
    valid: Tensor  # [B, A, H, 2]

    def validate(self, cfg: ModelConfig, batch_size: int) -> None:
        _validate_actions(self.actions, self.time, self.cutoff, self.valid, cfg, batch_size)
        if self.flow_time.shape != self.valid.shape or not self.flow_time.is_floating_point():
            raise ValueError("flow time must be floating-point [B, A, H, 2]")
        finite_valid(self.flow_time, self.valid, "flow time")
        if (((self.flow_time < 0) | (self.flow_time > 1)) & self.valid).any():
            raise ValueError("flow time must lie in [0, 1]")


def _validate_actions(
    actions: Tensor,
    time: Tensor,
    cutoff: Tensor,
    valid: Tensor,
    cfg: ModelConfig,
    batch_size: int,
    allow_empty: bool = False,
) -> None:
    if actions.ndim != 5 or actions.shape[2:] != (cfg.horizon, 2, 10):
        raise ValueError("actions/targets must be [B, A, horizon, 2, 10]")
    b, a = actions.shape[:2]
    if b != batch_size or a == 0:
        raise ValueError("actions/targets must match history batch and contain prediction points")
    shape = actions.shape[:-1]
    if valid.shape != shape or valid.dtype != torch.bool:
        raise ValueError("target validity must be [B, A, H, 2] bool")
    if time.shape != shape or cutoff.shape != (b, a):
        raise ValueError("target timestamps/cutoffs do not match targets")
    if any(not x.is_floating_point() for x in (actions, time, cutoff)):
        raise ValueError("actions and timestamps must be floating-point")
    finite_valid(actions, valid, "actions/targets")
    finite_valid(time, valid, "target times")
    if not torch.isfinite(cutoff).all():
        raise ValueError("cutoffs must be finite")
    if (cutoff < 0).any():
        raise ValueError("query cutoffs must be nonnegative episode time")
    if ((time <= cutoff[..., None, None]) & valid).any():
        raise ValueError("target times must be strictly after their observation cutoff")
    # Compare with the last valid time, including across padding holes.
    masked_time = torch.where(valid, time, float("-inf"))
    previous = masked_time.cummax(dim=2).values[:, :, :-1]
    if ((time[:, :, 1:] <= previous) & valid[:, :, 1:]).any():
        raise ValueError("valid trajectory times must increase")
    active = valid.any(dim=(-1, -2))
    if (not allow_empty and not active.any(-1).all()) or (active[:, 1:] & ~active[:, :-1]).any():
        raise ValueError("each row needs at least one valid target and only trailing point padding")


@dataclass(frozen=True)
class PolicyBatch(TensorRecord):
    """Unified supervised policy interface, shared by pretraining and post-training."""

    history: History
    targets: Tensor  # [B, A, H, 2, 10], normalized, anchor-relative labels
    target_time: Tensor  # [B, A, H, 2]
    cutoff: Tensor  # [B, A]
    valid: Tensor  # [B, A, H, 2], complete hand-token validity

    @property
    def supervision(self) -> "Supervision":
        return Supervision(self.targets, self.target_time, self.cutoff, self.valid)

    def validate(self, cfg: ModelConfig, *, allow_empty: bool = False) -> None:
        self.history.validate(cfg)
        _validate_actions(
            self.targets,
            self.target_time,
            self.cutoff,
            self.valid,
            cfg,
            self.history.batch_size,
            allow_empty=allow_empty,
        )


@dataclass(frozen=True)
class Supervision(TensorRecord):
    """The small, feature-independent part of PolicyBatch, available before encoding."""

    targets: Tensor
    target_time: Tensor
    cutoff: Tensor
    valid: Tensor

    def validate(self, cfg: ModelConfig, *, allow_empty: bool = False) -> None:
        _validate_actions(
            self.targets,
            self.target_time,
            self.cutoff,
            self.valid,
            cfg,
            len(self.targets),
            allow_empty=allow_empty,
        )


@dataclass(frozen=True)
class BatchGroup:
    """An ordered, single-use stream of PolicyBatches with supervision known in advance.

    The source must yield one batch per supervision entry, with identical targets
    and ordering. This allows exact accumulated loss normalization before features
    are ready. Neither the model nor the loss depends on how features are produced.
    """

    supervision: Sequence[Supervision]
    batches: Iterator[PolicyBatch]
    keys: Sequence[Sequence["WindowKey | None"]] | None = None
    occurrences: Sequence[Sequence[int]] | None = None
    seeds: Sequence[Tensor] | None = None  # [B, A], stable per prediction point
    logical_keys: Sequence["WindowKey"] | None = None  # original supervised blocks
    logical_microbatches: int | None = None
    global_start: int | None = None  # explicit elastic update boundary
    global_batch: int | None = None
    idle: bool = False  # a zero-loss DDP forward, never logical exposure

    @property
    def units(self) -> int:
        """Logical supervised blocks, independent of physical episode packing."""
        return (
            len(self.logical_keys)
            if self.logical_keys is not None
            else sum(len(s.targets) for s in self.supervision)
        )
