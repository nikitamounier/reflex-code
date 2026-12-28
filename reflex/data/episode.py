"""Canonical, unnormalized episode streams. Source semantics end at this boundary."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class StateStream:
    time: NDArray  # [T], physical measurement seconds within the episode
    available: NDArray  # [T], completed packet availability
    packet: NDArray  # [T], common IDs across modalities where packets coincide
    values: NDArray  # [T,2,15], xyz(m), rotation rows6, gripper, measured joints(rad)
    valid: NDArray  # [T,2], complete hand-token validity


@dataclass(frozen=True)
class TargetStream:
    time: NDArray  # [T], intended target time; need not equal state time
    values: NDArray  # [T,2,10], absolute Cartesian pose/gripper targets
    valid: NDArray  # [T,2]


class ImageReader(Protocol):
    def __call__(self, indices: NDArray) -> NDArray:
        """Return uint8 [N,H,W,3] RGB images at exact source-frame indices."""
        ...


@dataclass(frozen=True)
class Camera:
    hand: int
    time: NDArray
    available: NDArray
    packet: NDArray
    valid: NDArray
    read: ImageReader


@dataclass(frozen=True)
class Episode:
    uid: str
    group: str
    instruction: str
    states: StateStream
    targets: TargetStream
    cameras: tuple[Camera, ...]
    embodiment: int = 0

    def validate(self) -> None:
        from .geometry import rotation_from_rows

        if not self.uid or not self.group or not self.instruction.strip():
            raise ValueError("episodes need stable identity, split group, and instruction")
        for stream, width in ((self.states, 15), (self.targets, 10)):
            n = len(stream.time)
            if n < 2 or stream.values.shape != (n, 2, width) or stream.valid.shape != (n, 2):
                raise ValueError("invalid canonical physical stream shape")
            if stream.valid.dtype != np.bool_ or not np.isfinite(stream.time).all():
                raise ValueError("physical stream validity/timestamps are invalid")
            if not (np.diff(stream.time) > 0).all():
                raise ValueError("physical stream times must increase strictly")
            if not np.isfinite(stream.values[stream.valid]).all():
                raise ValueError("valid physical tokens must be finite")
            _, rotation_valid = rotation_from_rows(stream.values[..., 3:9])
            if not (rotation_valid | ~stream.valid).all():
                raise ValueError("valid physical tokens need nondegenerate rotations")
        if self.states.available.shape != self.states.time.shape:
            raise ValueError("state availability must match measurements")
        for stream in (self.states, *self.cameras):
            n = len(stream.time)
            if stream.available.shape != (n,) or stream.packet.shape != (n,):
                raise ValueError("packet metadata does not match stream")
            if not np.isfinite(stream.available).all() or (stream.available < stream.time).any():
                raise ValueError("invalid packet availability")
            if (np.diff(stream.available) < 0).any() or (stream.packet < 0).any():
                raise ValueError("source streams must be ordered by availability")
        if len({c.hand for c in self.cameras}) != len(self.cameras):
            raise ValueError("one selected wrist camera per hand is supported")
        for camera in self.cameras:
            if (
                camera.hand not in (0, 1)
                or camera.valid.shape != camera.time.shape
                or camera.valid.dtype != np.bool_
                or not np.isfinite(camera.time).all()
                or not (np.diff(camera.time) > 0).all()
            ):
                raise ValueError("invalid camera identity or validity")


class EpisodeSource(Protocol):
    """The only source-specific runtime API. No UMI or training-phase flags."""

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> Episode: ...

    @property
    def provenance(self) -> dict: ...
