"""Identity-stable RTC validation and mergeable loss sufficient statistics."""

from collections import defaultdict
from dataclasses import dataclass, fields, replace

import torch
import torch.distributed as dist

from .batch import PolicyBatch, Queries, Supervision, TensorRecord
from .config import FlowConfig
from .data.identity import WindowKey, point_seeds
from .flow import LOSS_VERSION, FlowSample, LossStats, corrupt, corrupt_points, flow_loss
from .runtime import module_execution


def _slice(record, index):
    return type(record)(
        **{
            f.name: _slice(getattr(record, f.name), index)
            if isinstance(getattr(record, f.name), TensorRecord)
            else getattr(record, f.name)[index : index + 1]
            for f in fields(record)
        }
    )


def fixed_corruption(
    batch: PolicyBatch | Supervision,
    keys: list[WindowKey] | tuple[WindowKey, ...],
    config: FlowConfig,
    *,
    seed: int = 0,
    replicate: int = 0,
    prefix: int | None = None,
) -> FlowSample:
    if len(keys) != len(batch.targets) or not keys:
        raise ValueError("validation requires one identity per window")
    if all(key.labels is not None for key in keys):
        seeds = point_seeds(
            batch.cutoff, keys, f"{LOSS_VERSION}/prefix={prefix}", seed=seed, replicate=replicate
        )
        return corrupt_points(batch, config, seeds, fixed_prefix=prefix)
    plans = []
    supervision = batch.supervision if isinstance(batch, PolicyBatch) else batch
    for index, key in enumerate(keys):
        generator = torch.Generator().manual_seed(
            key.seed(f"{LOSS_VERSION}/prefix={prefix}", seed=seed, replicate=replicate)
        )
        plans.append(
            corrupt(_slice(supervision, index), config, generator=generator, fixed_prefix=prefix)
        )
    queries = Queries(
        **{f.name: torch.cat([getattr(p.queries, f.name) for p in plans]) for f in fields(Queries)}
    )
    return FlowSample(
        queries,
        torch.cat([p.velocity for p in plans]),
        torch.cat([p.loss_mask for p in plans]),
        torch.cat([p.prefix_length for p in plans]),
    )


@dataclass(frozen=True)
class ValidationBatch:
    batch: PolicyBatch
    keys: tuple[WindowKey, ...]


def _statistics(prediction, plan):
    stats = flow_loss(prediction, plan)
    if not torch.isfinite(stats.sums).all():
        raise FloatingPointError("nonfinite validation loss")
    return {"sums": stats.sums.double().cpu().tolist(), "counts": stats.counts.cpu().tolist()}


def loss_breakdown(prediction, plan: FlowSample) -> dict:
    """Disjoint diagnostic bins; the primary objective and corruption are unchanged."""
    horizon = plan.loss_mask.shape[2]
    slots = torch.arange(horizon, device=prediction.device)[None, None, :, None]
    partitions = {
        "flow_quartile": ((plan.queries.flow_time * 4).long().clamp(max=3), range(4)),
        "horizon_quartile": (slots * 4 // horizon, range(4)),
        "prefix_length": (plan.prefix_length[..., None, None], range(horizon)),
    }
    result = {}
    for name, (indices, bins) in partitions.items():
        result[name] = {}
        for index in bins:
            mask = plan.loss_mask & (indices == index)
            if mask.any():
                result[name][str(index)] = _statistics(prediction, replace(plan, loss_mask=mask))
    return result


def window_statistics(prediction, plan: FlowSample, keys, *, diagnostics=False) -> list[dict]:
    if len(keys) != len(prediction):
        raise ValueError("prediction and identity counts differ")
    rows = []
    for index, key in enumerate(keys):
        single, values = _slice(plan, index), prediction[index : index + 1]
        stats = _statistics(values, single)
        if not sum(stats["counts"]):
            raise FloatingPointError("invalid validation loss/counts")
        rows.append(
            {
                "window": key.uid,
                "group": key.group,
                **stats,
                **({"bins": loss_breakdown(values, single)} if diagnostics else {}),
            }
        )
    return rows


def aggregate(rows) -> dict:
    """Merge sufficient statistics, not means. Suitable for rank/group/bootstrap reductions."""
    rows = list(rows)
    if not rows:
        raise ValueError("cannot aggregate an empty validation result")
    sums = torch.tensor([r["sums"] for r in rows], dtype=torch.float64).sum(0)
    counts = torch.tensor([r["counts"] for r in rows], dtype=torch.int64).sum(0)
    if not torch.isfinite(sums).all() or (sums < 0).any() or (counts < 0).any() or not counts.sum():
        raise ValueError("invalid sufficient statistics")
    return {
        "sums": sums.tolist(),
        "counts": counts.tolist(),
        "hands": [(sums[h] / counts[h]).tolist() if counts[h] else None for h in range(2)],
        **LossStats(sums, counts).metrics(),
    }


def summarize(rows, *, seed=0, replicate=0, prefix=None) -> dict:
    """Merge complete rank shards, preserving the per-window sufficient statistics."""
    rows = sorted(rows, key=lambda r: r["window"])
    if len({r["window"] for r in rows}) != len(rows):
        raise ValueError("duplicate window across validation shards")
    groups, bins = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["group"]].append(row)
        for partition, values in row.get("bins", {}).items():
            for index, stats in values.items():
                bins[partition][index].append(stats)
    return {
        "loss_version": LOSS_VERSION,
        "seed": seed,
        "replicate": replicate,
        "prefix": prefix,
        "summary": aggregate(rows),
        "groups": {g: aggregate(values) for g, values in sorted(groups.items())},
        "bins": {p: {i: aggregate(v) for i, v in sorted(b.items())} for p, b in bins.items()},
        "windows": rows,
    }


@torch.no_grad()
def evaluate(
    model,
    batches,
    flow: FlowConfig,
    *,
    precision="bf16",
    seed=0,
    replicate=0,
    prefix=None,
    diagnostics=False,
    distributed=False,
    zero_field=False,
):
    """Evaluate one deterministic panel (or rank shard); return portable per-window rows."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    rows, seen = [], set()
    try:
        for entry in batches:
            entry.batch.validate(model.cfg)
            ids = [key.uid for key in entry.keys]
            if seen.intersection(ids) or len(ids) != len(set(ids)):
                raise ValueError("duplicate window in validation panel")
            seen.update(ids)
            plan = fixed_corruption(
                entry.batch, entry.keys, flow, seed=seed, replicate=replicate, prefix=prefix
            ).to(device)
            with (
                module_execution,
                torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"),
            ):
                prediction = (
                    torch.zeros_like(plan.velocity)
                    if zero_field
                    else model(entry.batch.history.to(device), plan.queries)
                )
            rows.extend(window_statistics(prediction, plan, entry.keys, diagnostics=diagnostics))
    finally:
        model.train(was_training)
    if distributed:
        shards = [None] * dist.get_world_size()
        dist.all_gather_object(shards, rows)
        rows = [row for shard in shards for row in shard]
    result = summarize(rows, seed=seed, replicate=replicate, prefix=prefix)
    return {**result, "predictor": "zero_field" if zero_field else "model"}
