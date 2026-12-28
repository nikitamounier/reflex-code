"""Shared Cartesian conversion and interpolation; no source or robot dependencies."""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .episode import TargetStream


def rotation_from_rows(code: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode first-two-row 6D codes, reporting nonfinite/degenerate inputs."""
    finite = np.isfinite(code).all(-1)
    a, b = np.split(np.where(finite[..., None], code, 0), 2, axis=-1)
    length = np.linalg.norm(a, axis=-1, keepdims=True)
    first = a / np.maximum(length, 1e-8)
    b = b - (first * b).sum(-1, keepdims=True) * first
    other = np.linalg.norm(b, axis=-1, keepdims=True)
    second = b / np.maximum(other, 1e-8)
    valid = finite & (length[..., 0] > 1e-8) & (other[..., 0] > 1e-8)
    matrix = np.stack((first, second, np.cross(first, second)), axis=-2)
    return np.where(valid[..., None, None], matrix, np.eye(3)), valid


def relative_actions(anchor: np.ndarray, absolute: np.ndarray) -> np.ndarray:
    """inverse(anchor) @ target; gripper remains absolute. Inputs end in [2,10]."""
    ar, av = rotation_from_rows(anchor[..., 3:9])
    tr, tv = rotation_from_rows(absolute[..., 3:9])
    if not av.all() or not tv.all():
        raise ValueError("relative conversion requires valid rotations")
    inverse = ar.swapaxes(-1, -2)
    xyz = (inverse @ (absolute[..., :3] - anchor[..., :3])[..., None])[..., 0]
    rotation = inverse @ tr
    return np.concatenate(
        (xyz, rotation[..., :2, :].reshape(*xyz.shape[:-1], 6), absolute[..., 9:10]), -1
    )


def absolute_actions(anchor: np.ndarray, relative: np.ndarray) -> np.ndarray:
    ar, av = rotation_from_rows(anchor[..., 3:9])
    rr, rv = rotation_from_rows(relative[..., 3:9])
    if not av.all() or not rv.all():
        raise ValueError("absolute reconstruction requires valid rotations")
    xyz = (ar @ relative[..., :3, None])[..., 0] + anchor[..., :3]
    rotation = ar @ rr
    return np.concatenate(
        (xyz, rotation[..., :2, :].reshape(*xyz.shape[:-1], 6), relative[..., 9:10]), -1
    )


def target_validity(stream: TargetStream, times: np.ndarray, max_gap: float):
    left = np.searchsorted(stream.time, times, side="right") - 1
    inside = (times >= stream.time[0]) & (times <= stream.time[-1])
    left = np.clip(left, 0, len(stream.time) - 1)
    exact = np.abs(stream.time[left] - times) < 1e-8
    right = np.where(exact, left, np.minimum(left + 1, len(stream.time) - 1))
    gap = stream.time[right] - stream.time[left]
    valid = stream.valid[left] & stream.valid[right] & (inside & (gap <= max_gap))[..., None]
    return left, right, valid


def interpolate_targets(stream: TargetStream, times: np.ndarray, max_gap: float):
    """Linear xyz/gripper and SO(3) SLERP. Never bridge invalid samples or long gaps."""
    left, right, valid = target_validity(stream, times, max_gap)
    denominator = stream.time[right] - stream.time[left]
    alpha = np.divide(
        times - stream.time[left], denominator, out=np.zeros_like(times), where=denominator > 0
    )
    values = np.where(stream.valid[..., None], stream.values, 0)
    output = (1 - alpha[..., None, None]) * values[left] + alpha[..., None, None] * values[right]
    matrices, rotation_valid = rotation_from_rows(values[..., 3:9])
    valid &= rotation_valid[left] & rotation_valid[right]
    clipped = np.clip(times, stream.time[0], stream.time[-1])
    for hand in range(2):
        slerp = Slerp(stream.time, Rotation.from_matrix(matrices[:, hand]))
        rotation = slerp(clipped.reshape(-1)).as_matrix().reshape(*times.shape, 3, 3)
        output[..., hand, 3:9] = rotation[..., :2, :].reshape(*times.shape, 6)
    return np.where(valid[..., None], output, 0).astype(np.float32), valid


@dataclass(frozen=True)
class Normalizer:
    """Shared invertible units: isotropic position scale, pooled gripper affine, raw rotation rows.

    Joint slots are measured radians or normalized-space zero for absent joints.
    Gripper statistics are fitted to valid TRAIN observations only, pooled across hands.
    """

    position_scale: float = 0.25
    gripper_center: float = 0.0
    gripper_scale: float = 1.0

    def __post_init__(self):
        if not np.isfinite(list(asdict(self).values())).all():
            raise ValueError("normalization parameters must be finite")
        if self.position_scale <= 0 or self.gripper_scale <= 0:
            raise ValueError("normalization scales must be positive")

    def encode(self, values: np.ndarray) -> np.ndarray:
        output = values.astype(np.float32, copy=True)
        output[..., :3] /= self.position_scale
        output[..., 9] = (output[..., 9] - self.gripper_center) / self.gripper_scale
        return output

    def decode(self, values: np.ndarray) -> np.ndarray:
        output = values.astype(np.float32, copy=True)
        output[..., :3] *= self.position_scale
        output[..., 9] = output[..., 9] * self.gripper_scale + self.gripper_center
        return output
