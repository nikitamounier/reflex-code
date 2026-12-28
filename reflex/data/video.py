"""Bounded contiguous video decoding, with explicit concatenated-episode offsets."""

from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np

from .cache import FileCache, RemoteFile


@dataclass(frozen=True)
class CachedVideoReader:
    cache: FileCache
    file: RemoteFile
    offset: float
    frames: int
    fps: float

    def __call__(self, indices):
        with self.cache.acquire(self.file, wait_seconds=60) as path:
            return VideoReader(path, self.offset, self.frames, self.fps)(indices)

    def iter_batches(self, indices, size: int):
        # Hold a shared compressed-file lease until this bounded decode is finished.
        with self.cache.acquire(self.file, wait_seconds=60) as path:
            yield from VideoReader(path, self.offset, self.frames, self.fps).iter_batches(
                indices, size
            )


@dataclass(frozen=True)
class VideoReader:
    path: Path
    offset: float
    frames: int
    fps: float
    timeout_seconds: float | None = None

    def __call__(self, indices: np.ndarray) -> np.ndarray:
        self._validate(indices)
        unique, inverse = np.unique(indices, return_inverse=True)
        return np.stack(list(self._frames(unique)))[inverse]

    def _validate(self, indices):
        if indices.ndim != 1 or not len(indices) or not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("video reads require a nonempty list of source frame indices")
        if (indices < 0).any() or (indices >= self.frames).any():
            raise ValueError("video read crosses an episode boundary")

    def iter_batches(self, indices: np.ndarray, size: int):
        self._validate(indices)
        if size < 1 or (np.diff(indices) <= 0).any():
            raise ValueError(
                "streamed video reads need ascending distinct indices and a positive size"
            )
        chunk = []
        for image in self._frames(indices):
            chunk.append(image)
            if len(chunk) == size:
                yield chunk
                chunk = []
        if chunk:
            yield chunk

    def _frames(self, indices):
        wanted = self.offset + indices / self.fps
        tolerance = 0.1 / self.fps  # strict enough never to substitute a neighboring frame
        decoded = 0
        options = {} if self.timeout_seconds is None else {"timeout": self.timeout_seconds}
        with av.open(str(self.path), **options) as container:
            stream = container.streams.video[0]
            if stream.average_rate is None or abs(float(stream.average_rate) - self.fps) > 1e-6:
                raise ValueError("video frame rate does not match the source clock")
            stream.thread_count = 1  # DataLoader controls parallelism, not every decoder.
            container.seek(
                int(wanted[0] / float(stream.time_base)),
                stream=stream,
                backward=True,
                any_frame=False,
            )
            for frame in container.decode(stream):
                if frame.pts is None:
                    raise ValueError("video frame has no presentation timestamp")
                actual = float(frame.pts * stream.time_base)
                target = wanted[decoded]
                if actual < target - tolerance:
                    continue
                if abs(actual - target) > tolerance:
                    raise ValueError(
                        f"video alignment error: expected {target:.6f}, got {actual:.6f}"
                    )
                decoded += 1
                yield frame.to_ndarray(format="rgb24")
                if decoded == len(wanted):
                    break
        if decoded != len(wanted):
            raise ValueError("video ended before all requested episode frames were decoded")
