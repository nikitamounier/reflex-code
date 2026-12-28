"""Content identities for windows; sampling occurrences are deliberately separate."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass

import torch


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def point_seeds(cutoffs, keys, namespace: str, *, seed: int = 0, replicate: int = 0):
    """CPU seed table shared by fixed validation; padding draws are unused."""
    if len(keys) != len(cutoffs) or not keys:
        raise ValueError("point seeds require one identity per batch row")
    return torch.tensor(
        [
            [key.point_seed(c, namespace, seed=seed, replicate=replicate) for c in times]
            for key, times in zip(keys, cutoffs.cpu().tolist(), strict=True)
        ],
        dtype=torch.long,
    )


@dataclass(frozen=True)
class WindowKey:
    source: str  # digest of the immutable source and adapter version, never a subset manifest
    episode: str
    group: str
    start: str  # float.hex(), exact episode-relative prediction start
    window: str  # digest of temporal/validity settings and action horizon
    context_start: str | None = None  # actual exposure interval, including preceding context
    stop: str | None = None  # last future target; legacy keys use the runner's fixed span
    labels: str | None = None  # label/cadence identity, independent of context depth/crop

    def __post_init__(self):
        if not all((self.source, self.episode, self.group, self.window)):
            raise ValueError("window identity fields must be nonempty")
        value = float.fromhex(self.start)
        if not math.isfinite(value) or value < 0 or value.hex() != self.start:
            raise ValueError("window start must be canonical, finite, nonnegative float.hex()")
        if (self.context_start is None) != (self.stop is None):
            raise ValueError("window exposure requires both context_start and stop")
        if self.context_start is not None:
            lo, hi = float.fromhex(self.context_start), float.fromhex(self.stop)
            if (
                not math.isfinite(lo)
                or not math.isfinite(hi)
                or not 0 <= lo <= value < hi
                or lo.hex() != self.context_start
                or hi.hex() != self.stop
            ):
                raise ValueError(
                    "window exposure must be canonical and contain its prediction start"
                )

    @property
    def uid(self) -> str:
        values = {k: v for k, v in asdict(self).items() if v is not None}
        return digest(
            {
                "version": 3
                if self.labels is not None
                else 2
                if self.context_start is not None
                else 1,
                **values,
            }
        )

    def point_seed(
        self, cutoff: float, namespace: str, *, seed: int = 0, replicate: int = 0
    ) -> int:
        """One corruption identity per label point; packing/cropping cannot change it."""
        if not math.isfinite(cutoff) or cutoff < 0 or min(seed, replicate) < 0:
            raise ValueError("point time, seed and replicate must be finite/nonnegative")
        key = digest(
            [
                "point-rng-v1",
                self.source,
                self.episode,
                self.labels or self.window,
                float(cutoff).hex(),
                namespace,
                seed,
                replicate,
            ]
        )
        return int(key[:16], 16) % (2**63)

    def seed(self, namespace: str, *, seed: int = 0, replicate: int = 0) -> int:
        if min(seed, replicate) < 0:
            raise ValueError("seed and replicate must be nonnegative")
        key = digest(["window-rng-v1", self.uid, namespace, seed, replicate])
        return int(key[:16], 16) % (2**63)
