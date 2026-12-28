"""Fixed logical exposure, episode-local sharing, and exact dependency-cone splitting.

Planning reads small state/label metadata only. Pixel decoding remains a lazy,
bounded stream; token budgets alter execution, never labels or corruption draws.
"""

from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from itertools import count
from math import log

import numpy as np
import torch

from ..batch import BatchGroup, Supervision
from .features import pad
from .identity import WindowKey
from .windows import Window, WindowDataset


@dataclass(frozen=True)
class PackingConfig:
    max_tokens: int = 262144  # padded policy positions per physical forward
    max_rows: int = 1

    def __post_init__(self):
        for name in ("max_tokens", "max_rows"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"packing {name} must be a positive integer")


class EpisodeSampler:
    """Shuffle episodes, visit every original block once/cycle, shard update-sized chunks.

    A batch still counts supervised blocks. Contiguous per-rank partitions retain
    within-episode sharing instead of sending every neighboring block to another rank.
    Resume is exact at update boundaries with the same topology and logical batch.
    """

    def __init__(
        self,
        index,
        seed: int,
        *,
        consumed: int,
        rank: int,
        world_size: int,
        partition_size: int,
        schedule=None,
        shuffle_episodes: bool = False,
    ):
        if (
            not index
            or partition_size < 1
            or consumed < 0
            or consumed % partition_size
            or not 0 <= rank < world_size
        ):
            raise ValueError("invalid episode sampler topology or update-boundary cursor")
        self.size, self.seed = len(index), seed
        self.consumed, self.rank, self.world_size, self.partition_size = (
            consumed,
            rank,
            world_size,
            partition_size,
        )
        groups = defaultdict(list)
        for i, (episode, _) in enumerate(index):
            groups[episode].append(i)
        self.groups = list(groups.values())
        self.schedule = schedule
        self.index, self.shuffle_episodes = index, shuffle_episodes

    def cycle(self, cycle: int) -> np.ndarray:
        if self.schedule is not None:
            if not self.shuffle_episodes:
                return np.concatenate([block.indices for block in self.schedule.cycle(cycle)])
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, cycle]))
            order = []
            for block in self.schedule.cycle(cycle):
                groups = defaultdict(list)
                for i in block.indices:
                    groups[self.index[int(i)][0]].append(i)
                rows = list(groups.values())
                order.extend(rows[i] for i in rng.permutation(len(rows)))
            return np.concatenate(order)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, cycle]))
        return np.concatenate([self.groups[i] for i in rng.permutation(len(self.groups))])

    def __iter__(self):
        previous, order = -1, None
        for local in count(self.consumed):
            update, within = divmod(local, self.partition_size)
            occurrence = (update * self.world_size + self.rank) * self.partition_size + within
            cycle, offset = divmod(occurrence, self.size)
            if cycle != previous:
                order, previous = self.cycle(cycle), cycle
            yield int(order[offset]), occurrence


@dataclass(frozen=True)
class PlannedBatch:
    requests: tuple[tuple[int, ...], ...]
    supervision: Supervision
    keys: tuple[WindowKey, ...]
    seeds: torch.Tensor
    positions: int
    geometry: tuple[int, int, int] = (0, 0, 0)  # image frames, state samples, cutoffs


@dataclass(frozen=True)
class UpdatePlan:
    batches: tuple[PlannedBatch, ...]
    logical_keys: tuple[WindowKey, ...]
    logical_microbatches: int

    def group(self, batches) -> BatchGroup:
        return BatchGroup(
            [b.supervision for b in self.batches],
            batches,
            keys=[b.keys for b in self.batches],
            seeds=[b.seeds for b in self.batches],
            logical_keys=self.logical_keys,
            logical_microbatches=self.logical_microbatches,
        )


def positions(windows: list[Window], dataset: WindowDataset) -> int:
    """Conservative padded allocation size; text uses the configured upper bound."""
    model = dataset.model
    return len(windows) * (
        1
        + model.max_text_tokens
        + max(len(w.image_hand) for w in windows) * (model.patch_grid // 2) ** 2
        + max(len(w.states) for w in windows)
        + max(len(w.cutoff) for w in windows) * model.horizon * 2
    )


def plan_update(
    dataset: WindowDataset,
    occurrences,
    config: PackingConfig,
    *,
    seed: int,
    logical_microbatches: int,
    whole_episodes: bool = False,
) -> UpdatePlan:
    """Greedily share history within episodes, splitting only at logical block boundaries."""
    occurrences = tuple(occurrences)
    episodes = defaultdict(list)
    for order, (index, occurrence) in enumerate(occurrences):
        episodes[dataset.index[index][0]].append((order, index, occurrence))
    logical_keys = {}
    rows = []
    for selected in episodes.values():
        blocks = []
        for order, index, occurrence in selected:
            if whole_episodes:
                key, cutoffs = dataset.block_metadata(index)
                window = None
            else:
                window = dataset.select((index,), decode_images=False)
                key, cutoffs = window.key, window.cutoff
            logical_keys[order] = key
            seeds = torch.tensor(
                [
                    key.point_seed(float(c), "training", seed=seed, replicate=occurrence)
                    for c in cutoffs
                ],
                dtype=torch.long,
            )
            blocks.append((index, window, seeds))
        if whole_episodes:
            indices = tuple(i for i, _, _ in blocks)
            window = dataset.select(indices, decode_images=False)
            if positions([window], dataset) > config.max_tokens:
                raise ValueError(
                    "whole episode history exceeds the token budget; use a validated larger budget"
                )
            rows.append((indices, window, torch.cat([s for _, _, s in blocks])))
            continue
        indices, point_seeds, current = [], [], None
        for index, single, seeds in blocks:
            candidate = (
                dataset.select(tuple([*indices, index]), decode_images=False) if indices else single
            )
            if positions([candidate], dataset) > config.max_tokens:
                if current is not None:
                    rows.append((tuple(indices), current, torch.cat(point_seeds)))
                indices, point_seeds, candidate = [], [], single
                required = positions([single], dataset)
                if required > config.max_tokens:
                    raise ValueError(
                        f"exact history for cutoff {float(single.cutoff[0]):g}s needs {required} "
                        f"positions, exceeding packing.max_tokens={config.max_tokens}; "
                        "increase the budget (history is never silently truncated)"
                    )
            indices.append(index)
            point_seeds.append(seeds)
            current = candidate
        if current is not None:
            rows.append((tuple(indices), current, torch.cat(point_seeds)))
    batches, pending = [], []

    def flush():
        windows = [w for _, w, _ in pending]
        batches.append(
            PlannedBatch(
                tuple(request for request, _, _ in pending),
                Supervision(
                    *[
                        pad([getattr(w, name) for w in windows])
                        for name in ("targets", "target_time", "cutoff", "valid")
                    ]
                ),
                tuple(w.key for w in windows),
                pad([s for _, _, s in pending]),
                positions(windows, dataset),
                (
                    max(len(w.image_hand) for w in windows),
                    max(len(w.states) for w in windows),
                    max(len(w.cutoff) for w in windows),
                ),
            )
        )

    for row in rows:
        windows = [w for _, w, _ in [*pending, row]]
        if pending and (
            len(windows) > config.max_rows or positions(windows, dataset) > config.max_tokens
        ):
            flush()
            pending = []
        pending.append(row)
    if pending:
        flush()
    if not batches:
        raise ValueError("cannot plan an empty optimizer update")
    return UpdatePlan(
        tuple(batches),
        tuple(logical_keys[i] for i in range(len(occurrences))),
        logical_microbatches,
    )


@dataclass(frozen=True)
class PackingMeasurement:
    """Measured policy time for a rectangular shape, excluding peer waiting.

    Interpolation is only a placement estimate. The explicitly configured token
    budget remains the memory admission guard; this table never certifies a fit.
    """

    row_positions: int
    rows: int
    seconds: float

    def __post_init__(self):
        if (
            type(self.row_positions) is not int
            or type(self.rows) is not int
            or self.row_positions < 1
            or self.rows < 1
            or not np.isfinite(self.seconds)
            or self.seconds <= 0
        ):
            raise ValueError("packing measurements require positive geometry and finite seconds")


@dataclass(frozen=True)
class GlobalPlan:
    start: int
    occurrences: tuple[tuple[int, int], ...]
    ranks: tuple[UpdatePlan, ...]
    costs: tuple[float, ...]
    cost_unit: str

    @property
    def stop(self):
        return self.start + len(self.occurrences)


class GlobalEpisodeSampler:
    """Topology-independent episode order; the cursor counts committed global blocks."""

    version = 1

    def __init__(self, index, seed: int, *, start: int = 0, schedule=None):
        if start < 0:
            raise ValueError("global cursor must be nonnegative")
        self.sampler = EpisodeSampler(
            index,
            seed,
            consumed=start,
            rank=0,
            world_size=1,
            partition_size=1,
            schedule=schedule,
            shuffle_episodes=schedule is not None,
        )

    def __iter__(self):
        return iter(self.sampler)


def _shape_cost(positions: int, rows: int, measurements: tuple[PackingMeasurement, ...]) -> float:
    if not measurements:
        return float(positions)
    length = positions / rows
    # Nearest shape in log space; scale by padded positions. Record that this
    # extrapolates rather than presenting an estimate as a fresh measurement.
    point = min(
        measurements,
        key=lambda p: abs(log(length / p.row_positions)) + abs(log(rows / p.rows)),
    )
    return point.seconds * positions / (point.rows * point.row_positions)


def plan_global_update(
    dataset: WindowDataset,
    occurrences,
    config: PackingConfig,
    *,
    seed: int,
    world_size: int,
    measurements: tuple[PackingMeasurement, ...] = (),
) -> GlobalPlan:
    """Select first, share whole episode history, bucket locally, then balance time.

    No length sorting crosses an optimizer boundary. Compare uniform row caps
    with length-dependent partitions from the small measured shape palette.
    Bounded dynamic programs trade total policy cost against pass size; LPT
    placement scores their actual predicted rank makespan. This is a heuristic,
    not a certificate of optimal distributed execution or device memory fit.
    Tie breaks use stable input order; sampling and point seeds never depend on
    world size, cost measurements, worker count, or packing limits.
    """
    from dataclasses import replace

    occurrences = tuple(occurrences)
    if not occurrences or world_size < 1:
        raise ValueError("global planning needs exposure and a positive world size")
    start = occurrences[0][1]
    if tuple(o for _, o in occurrences) != tuple(range(start, start + len(occurrences))):
        raise ValueError("global update occurrences must form one contiguous interval")
    # max_rows=1 produces the indivisible episode rows. The legacy helper may
    # split an over-budget history, so explicitly reject that in this contract.
    single = plan_update(
        dataset,
        occurrences,
        replace(config, max_rows=1),
        seed=seed,
        logical_microbatches=1,
        whole_episodes=True,
    )
    episode_rows = defaultdict(list)
    for batch in single.batches:
        episode_rows[dataset.index[batch.requests[0][0]][0]].append(batch)
    if any(len(rows) != 1 for rows in episode_rows.values()):
        raise ValueError(
            "whole episode history exceeds the token budget; use a validated larger budget"
        )
    ordered = sorted(single.batches, key=lambda b: (b.positions, b.requests))
    logical = defaultdict(list)
    for key in single.logical_keys:
        logical[key.episode].append(key)

    def geometry(batches):
        return tuple(max(b.geometry[i] for b in batches) for i in range(3))

    def allocation(batches):
        frames, states, cutoffs = geometry(batches)
        return len(batches) * (
            1
            + dataset.model.max_text_tokens
            + frames * (dataset.model.patch_grid // 2) ** 2
            + states
            + cutoffs * dataset.model.horizon * 2
        )

    def combine(batches):
        return PlannedBatch(
            tuple(b.requests[0] for b in batches),
            Supervision(
                *[
                    pad([getattr(b.supervision, n)[0] for b in batches])
                    for n in ("targets", "target_time", "cutoff", "valid")
                ]
            ),
            tuple(b.keys[0] for b in batches),
            pad([b.seeds[0] for b in batches]),
            allocation(batches),
            geometry(batches),
        )

    # Different streams may have their maxima on different rows.
    limit = min(config.max_rows, len(ordered), config.max_tokens // ordered[0].positions)
    caps = sorted(
        {
            1,
            limit,
            *[2**k for k in range(limit.bit_length())],
            *[p.rows for p in measurements if p.rows <= limit],
        }
    )

    @cache
    def cost(positions, rows):
        return _shape_cost(positions, rows, measurements)

    candidates = []

    def consider(batches, cap):
        costs, assignment, local_groups = (
            [0.0] * world_size,
            [[] for _ in range(world_size)],
            [set() for _ in range(world_size)],
        )
        for batch in sorted(
            batches, key=lambda b: (-cost(b.positions, len(b.requests)), b.requests)
        ):
            groups = {key.group for key in batch.keys}
            rank = min(
                range(world_size), key=lambda r: (costs[r], -len(local_groups[r] & groups), r)
            )
            assignment[rank].append(batch)
            costs[rank] += cost(batch.positions, len(batch.requests))
            local_groups[rank].update(groups)
        candidates.append(
            (max(costs), sum(costs), sum(b.positions for b in batches), cap, assignment, costs)
        )

    # Keep all uniform-cap candidates so calibration cannot regress their
    # predicted makespan. A partition may use a different cap at each length.
    for cap in caps:
        batches, pending = [], []
        for batch in ordered:
            if pending and (
                len(pending) == cap or allocation([*pending, batch]) > config.max_tokens
            ):
                batches.append(combine(pending))
                pending = []
            pending.append(batch)
        if pending:
            batches.append(combine(pending))
        consider(batches, cap)

    if measurements and limit > 1:
        # Metadata-only edges: materialize target/seed padding only for selected
        # partitions. O(rows * maximum admissible cap), independent of pixels.
        edges = [[] for _ in range(len(ordered) + 1)]
        minimax = [0.0] + [float("inf")] * len(ordered)
        for stop in range(1, len(edges)):
            extent = [0, 0, 0]
            for rows in range(1, min(limit, stop) + 1):
                begin = stop - rows
                extent = [max(a, b) for a, b in zip(extent, ordered[begin].geometry, strict=True)]
                frames, states, cutoffs = extent
                positions = rows * (
                    1
                    + dataset.model.max_text_tokens
                    + frames * (dataset.model.patch_grid // 2) ** 2
                    + states
                    + cutoffs * dataset.model.horizon * 2
                )
                if positions > config.max_tokens:
                    break
                if rows in caps:
                    seconds = cost(positions, rows)
                    edges[stop].append((begin, seconds))
                    minimax[stop] = min(minimax[stop], max(minimax[begin], seconds))

        def partition(bound):
            totals = [(0.0, 0)] + [(float("inf"), 0)] * len(ordered)
            previous = [-1] * len(edges)
            for stop in range(1, len(edges)):
                for start, seconds in edges[stop]:
                    candidate = (totals[start][0] + seconds, totals[start][1] + 1)
                    if seconds <= bound and candidate < totals[stop]:
                        totals[stop], previous[stop] = candidate, start
            if previous[-1] < 0:
                return None
            groups, stop = [], len(ordered)
            while stop:
                start = previous[stop]
                groups.append(combine(ordered[start:stop]))
                stop = start
            return groups[::-1], totals[-1][0]

        best = partition(float("inf"))
        consider(best[0], 0)
        lower = max(best[1] / world_size, minimax[-1])
        upper = min(c[0] for c in candidates)
        bounds = {lower, upper}
        while lower < upper:
            lower *= 2
            if lower < upper:
                bounds.add(lower)
        for bound in sorted(bounds):
            result = partition(bound)
            if result is not None:
                consider(result[0], 0)

    _, _, _, _, assignment, costs = min(candidates, key=lambda c: c[:4])
    ranks = []
    for batches in assignment:
        keys = tuple(key for b in batches for row_key in b.keys for key in logical[row_key.episode])
        ranks.append(UpdatePlan(tuple(batches), keys, 1))
    return GlobalPlan(
        start,
        occurrences,
        tuple(ranks),
        tuple(costs),
        "estimated_seconds" if measurements else "padded_positions",
    )
