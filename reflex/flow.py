"""Conditional flow matching with clean, contiguous RTC prefixes. No robot machinery."""

import hashlib
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from .batch import PolicyBatch, Queries, Supervision, TensorRecord, clean
from .config import FlowConfig

LOSS_VERSION = "rtc-flow-equal-hand-group-v1"


@dataclass(frozen=True)
class FlowSample(TensorRecord):
    queries: Queries
    velocity: Tensor
    loss_mask: Tensor
    prefix_length: Tensor


def prefix_mask(lengths: Tensor, horizon: int) -> Tensor:
    step = torch.arange(horizon, device=lengths.device)
    return (step[None, None, :, None] < lengths[..., None, None]).expand(-1, -1, -1, 2)


def feasible_prefixes(valid: Tensor, maximum: int) -> Tensor:
    """[B, A, d]: all first d hand tokens valid, and at least one valid suffix token."""
    complete_steps = valid.all(-1)
    prefix = torch.cat((torch.ones_like(complete_steps[..., :1]), complete_steps.cumprod(-1)), -1)
    suffix = valid.any(-1).flip(-1).cumsum(-1).flip(-1) > 0
    return prefix[..., : maximum + 1].bool() & suffix[..., : maximum + 1]


def corrupt(
    batch: PolicyBatch | Supervision,
    cfg: FlowConfig,
    *,
    generator: torch.Generator | None = None,
    fixed_prefix: int | None = None,
) -> FlowSample:
    """Plan the small query tensors before normalizing an accumulated optimizer update.

    Randomness lives on the supplied generator's device (CPU in Trainer), keeping
    large frozen-feature batches off GPU until their individual forward passes.
    """
    device = generator.device if generator is not None else batch.targets.device
    valid = batch.valid.to(device)
    target = clean(batch.targets.to(device).float(), valid)
    b, a, horizon = target.shape[:3]
    maximum = cfg.max_prefix if fixed_prefix is None else fixed_prefix
    if not 0 <= maximum < horizon:
        raise ValueError("prefix must leave at least one horizon slot")
    feasible = feasible_prefixes(valid, maximum)
    active = valid.any(dim=(-1, -2))
    if fixed_prefix is None:
        lengths = torch.arange(maximum + 1, device=device)
        weights = torch.exp(-lengths.float() / cfg.prefix_decay) * feasible
        weights[..., 0] = torch.where(active, weights[..., 0], 1.0)
        if not (weights.sum(-1) > 0).all():
            raise ValueError("prediction point has no feasible RTC prefix/suffix")
        d = torch.multinomial(weights.reshape(b * a, -1), 1, generator=generator).reshape(b, a)
    else:
        if not (feasible[..., fixed_prefix] | ~active).all():
            raise ValueError("fixed validation prefix is not valid for every prediction point")
        d = torch.full((b, a), fixed_prefix, dtype=torch.long, device=device)
        d = torch.where(active, d, 0)
    committed = prefix_mask(d, horizon)
    s = torch.rand(b, a, device=device, generator=generator)
    noise = clean(torch.randn(target.shape, device=device, generator=generator), valid)
    mixed = (1 - s[..., None, None, None]) * noise + s[..., None, None, None] * target
    x = torch.where(committed[..., None], target, mixed)
    token_s = torch.where(committed, 1.0, s[..., None, None])
    return FlowSample(
        Queries(x, token_s, batch.target_time.to(device), batch.cutoff.to(device), valid),
        target - noise,
        valid & ~committed,
        d,
    )


def occurrence_seed(occurrence: int, *, seed: int) -> int:
    """Stable training-corruption seed, independent of batching and DDP topology."""
    if type(occurrence) is not int or occurrence < 0 or type(seed) is not int or seed < 0:
        raise ValueError("occurrence and seed must be nonnegative integers")
    key = f"training-corruption-v1:{seed}:{occurrence}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % (2**63)


def corrupt_occurrences(
    batch: PolicyBatch | Supervision,
    cfg: FlowConfig,
    occurrences: list[int] | tuple[int, ...],
    *,
    seed: int,
) -> FlowSample:
    """Corrupt each row from its global sampling occurrence.

    Rebatching or repartitioning the same occurrence sequence therefore preserves
    prefix, flow-time and noise draws exactly.
    """
    if len(occurrences) != len(batch.targets) or not occurrences:
        raise ValueError("occurrences must identify every batch row")

    def row(index: int):
        count = int(batch.valid[index].any(dim=(-1, -2)).sum())
        return replace(
            batch,
            **{
                name: getattr(batch, name)[index : index + 1, :count]
                for name in ("targets", "target_time", "cutoff", "valid")
            },
        )

    plans = [
        corrupt(
            row(index),
            cfg,
            generator=torch.Generator().manual_seed(occurrence_seed(occurrence, seed=seed)),
        )
        for index, occurrence in enumerate(occurrences)
    ]

    def padded(value):
        missing = batch.targets.shape[1] - value.shape[1]
        return torch.cat((value, value.new_zeros((1, missing, *value.shape[2:]))), dim=1)

    queries = Queries(
        **{
            name: torch.cat([padded(getattr(plan.queries, name)) for plan in plans])
            for name in ("actions", "flow_time", "time", "cutoff", "valid")
        }
    )
    return FlowSample(
        queries,
        torch.cat([padded(plan.velocity) for plan in plans]),
        torch.cat([padded(plan.loss_mask) for plan in plans]),
        torch.cat([padded(plan.prefix_length) for plan in plans]),
    )


def corrupt_points(
    batch: PolicyBatch | Supervision,
    cfg: FlowConfig,
    seeds: Tensor,
    *,
    fixed_prefix: int | None = None,
) -> FlowSample:
    """Point-addressed draws: identical under crops, packing, padding and rebatching."""
    supervision = batch.supervision if isinstance(batch, PolicyBatch) else batch
    if seeds.shape != batch.cutoff.shape or seeds.dtype != torch.long or (seeds < 0).any():
        raise ValueError("corruption seeds must be nonnegative [B, A] int64")
    active = batch.valid.any(dim=(-1, -2)).cpu()
    b, a = active.shape
    actions = torch.zeros_like(batch.targets, device="cpu", dtype=torch.float32)
    flow_time = torch.zeros_like(batch.valid, device="cpu", dtype=torch.float32)
    velocity, loss_mask = torch.zeros_like(actions), torch.zeros_like(batch.valid, device="cpu")
    prefix = torch.zeros((b, a), dtype=torch.long)
    for row, point in active.nonzero().tolist():
        single = Supervision(
            **{
                name: getattr(supervision, name)[row : row + 1, point : point + 1].cpu()
                for name in ("targets", "target_time", "cutoff", "valid")
            }
        )
        plan = corrupt(
            single,
            cfg,
            generator=torch.Generator().manual_seed(int(seeds[row, point])),
            fixed_prefix=fixed_prefix,
        )
        actions[row, point] = plan.queries.actions[0, 0]
        flow_time[row, point] = plan.queries.flow_time[0, 0]
        velocity[row, point] = plan.velocity[0, 0]
        loss_mask[row, point] = plan.loss_mask[0, 0]
        prefix[row, point] = plan.prefix_length[0, 0]
    return FlowSample(
        Queries(actions, flow_time, batch.target_time.cpu(), batch.cutoff.cpu(), batch.valid.cpu()),
        velocity,
        loss_mask,
        prefix,
    )


@dataclass(frozen=True)
class LossStats:
    sums: Tensor  # [2 hands, 3 groups], differentiable sums
    counts: Tensor  # [2 hands], number of valid uncommitted tokens

    def mean(self, counts: Tensor | None = None) -> Tensor:
        """Equal group and active-hand weighting; optional full-update denominators."""
        counts = self.counts if counts is None else counts
        active = counts > 0
        return (self.sums.mean(-1) / counts.clamp_min(1) * active).sum() / active.sum().clamp_min(1)

    def metrics(self) -> dict[str, float]:
        means = self.sums / self.counts.clamp_min(1)[:, None]
        active = (self.counts > 0).float()
        groups = (means * active[:, None]).sum(0) / active.sum().clamp_min(1)
        values = torch.cat((self.mean()[None], groups, self.counts.sum()[None])).tolist()
        return dict(
            zip(
                ("loss", "translation", "rotation", "gripper", "suffix_tokens"), values, strict=True
            )
        )


def flow_loss(prediction: Tensor, sample: FlowSample) -> LossStats:
    if prediction.shape != sample.velocity.shape:
        raise ValueError("flow output and target shapes differ")
    error = (prediction.float() - sample.velocity).square()
    groups = torch.stack((error[..., :3].mean(-1), error[..., 3:9].mean(-1), error[..., 9]), -1)
    groups = clean(groups, sample.loss_mask)
    return LossStats(groups.sum((0, 1, 2)), sample.loss_mask.sum((0, 1, 2)))


@torch.no_grad()
def sample_actions(
    model,
    cache,
    template: Queries,
    committed: Tensor,
    *,
    steps: int = 5,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Reference Euler sampler in normalized action space; no geometry/IK conversion."""
    if steps < 1 or committed.shape != template.valid.shape or committed.dtype != torch.bool:
        raise ValueError("invalid sampler steps or commitment mask")
    if (committed & ~template.valid).any():
        raise ValueError("committed inputs must be valid")
    fixed = clean(template.actions.float(), template.valid)

    def clamp(x):
        return clean(torch.where(committed[..., None], fixed, x), template.valid)

    x = clamp(torch.randn(fixed.shape, device=fixed.device, generator=generator))
    for step in range(steps):
        token_s = torch.where(committed, 1.0, step / steps)
        queries = replace(template, actions=x, flow_time=token_s)
        velocity = model.predict_cached(cache, queries).float()
        x = clamp(x + velocity / steps)
    return clamp(x)
