"""Selected episode frames, decoded lazily in bounded processor minibatches."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .episode import Camera


@dataclass(frozen=True)
class ImageSequence(Sequence[np.ndarray]):
    selections: tuple[tuple[Camera, np.ndarray], ...]

    def __len__(self):
        return sum(len(indices) for _, indices in self.selections)

    def __getitem__(self, item):
        selected = np.arange(len(self))[item]
        scalar = np.ndim(selected) == 0
        selected = np.atleast_1d(selected)
        result, order, offset = [], [], 0
        for camera, indices in self.selections:
            positions = np.flatnonzero((selected >= offset) & (selected < offset + len(indices)))
            local = selected[positions] - offset
            if len(local):
                result.extend(camera.read(indices[local]))
                order.extend(positions)
            offset += len(indices)
        # Restore slicing order, including a negative step across cameras.
        if len(selected):
            result = [result[i] for i in np.argsort(order, kind="stable")]
        return result[0] if scalar else result

    def batches(self, size: int):
        for camera, indices in self.selections:
            reader = camera.read
            if hasattr(reader, "iter_batches"):
                yield from reader.iter_batches(indices, size)
            else:
                for start in range(0, len(indices), size):
                    yield reader(indices[start : start + size])
