"""An ordinary PyTorch update loop, usable on one device or an existing DDP group."""

import io
import json
import math
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from .batch import BatchGroup, PolicyBatch
from .checkpoint import atomic_save, load_checkpoint, rebatch_checkpoint, restore_rng, rng_state
from .config import Config
from .data.identity import point_seeds
from .distributed import Coordination
from .flow import LOSS_VERSION, LossStats, corrupt, corrupt_occurrences, corrupt_points, flow_loss
from .model import Reflex
from .progress import committed_windows
from .runtime import module_execution


@dataclass
class TrainState:
    step: int = 0
    microbatches: int = 0  # per rank; data source owns any richer cursor
    windows: int = 0  # global count
    consumed: int = 0  # logical supervised blocks per rank, never decoded/encoded lookahead
    examples: int = 0  # global physical episode rows
    prediction_points: int = 0  # global active cutoffs
    best_validation: float = float("inf")
    batch_start_step: int = 0
    batch_start_windows: int = 0


class Trainer:
    def __init__(
        self,
        model: Reflex,
        config: Config,
        *,
        device: str = "cpu",
        provenance: dict | None = None,
        optimizer_factory: Callable[[Reflex], torch.optim.Optimizer] | None = None,
        global_batch: int | None = None,
        profile_packing: bool = False,
    ):
        if model.cfg != config.model:
            raise ValueError("model and trainer configurations differ")
        self.config = config
        if global_batch is not None and (type(global_batch) is not int or global_batch < 1):
            raise ValueError("global batch must be a positive integer")
        self.global_batch = global_batch
        self.coordination = Coordination()
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.module = model.to(self.device)
        cfg = config.training
        if cfg.compile_blocks:
            # Compile repeated blocks in place; state_dict names remain stable.
            for block in self.module.layers:
                block.compile()
        self.model = self.module
        self.parameters = [p for p in self.module.parameters() if p.requires_grad]
        self.optimizer = (
            optimizer_factory(self.module)
            if optimizer_factory
            else torch.optim.AdamW(
                [
                    {
                        "params": [p for p in self.parameters if p.ndim >= 2],
                        "weight_decay": cfg.weight_decay,
                    },
                    {"params": [p for p in self.parameters if p.ndim < 2], "weight_decay": 0.0},
                ],
                lr=cfg.learning_rate,
                betas=cfg.betas,
                fused=cfg.fused_adamw and self.device.type == "cuda",
            )
        )
        names = {id(p): name for name, p in self.module.named_parameters()}
        self.optimizer_recipe = [
            {
                "parameters": [names[id(p)] for p in group["params"]],
                **{
                    name: value
                    for name, value in group.items()
                    if name not in {"params", "fused", "foreach", "capturable", "initial_lr"}
                },
            }
            for group in self.optimizer.param_groups
        ]

        def lr_factor(step):
            if step < cfg.warmup:
                return (step + 1) / cfg.warmup
            if cfg.updates is None:
                return 1.0
            progress = min((step - cfg.warmup) / max(1, cfg.updates - cfg.warmup - 1), 1.0)
            return (
                cfg.final_lr_fraction
                + (1 - cfg.final_lr_fraction) * (1 + math.cos(math.pi * progress)) / 2
            )

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_factor)
        self.generator = torch.Generator(device="cpu").manual_seed(cfg.seed + self.rank)
        self.state = TrainState()
        self.provenance = {} if provenance is None else provenance
        self.timings: dict[str, float] = {}
        self.profile_packing = profile_packing
        self.batch_timings: list[dict] = []
        self.model = self.coordination.wrap(self.module, self.device)

    def _reduce(self, tensor):
        return self.coordination.reduce(tensor)

    def _autocast(self):
        return torch.autocast(
            self.device.type,
            dtype=torch.bfloat16,
            enabled=self.config.training.precision == "bf16",
        )

    def update(self, batches: Sequence[PolicyBatch] | BatchGroup) -> dict[str, float]:
        """One optimizer update over a fixed logical exposure, with arbitrary physical packing.

        Inputs may remain on CPU until needed. Only small corruption plans are
        prepared in advance, to count valid SUFFIX tokens across the full update.
        """
        if (
            self.config.training.updates is not None
            and self.state.step >= self.config.training.updates
        ):
            raise ValueError("empty update or training budget already exhausted")
        group = (
            batches
            if isinstance(batches, BatchGroup)
            else BatchGroup([b.supervision for b in batches], iter(batches))
        )
        count = (
            group.logical_microbatches
            if group.logical_microbatches is not None
            else len(group.supervision)
        )
        if self.global_batch is not None:
            if group.global_start != self.state.windows or group.global_batch != self.global_batch:
                raise ValueError("group does not match the committed global update boundary")
            if group.seeds is None:
                raise ValueError("elastic training requires occurrence-derived point seeds")
        if not group.supervision or (
            self.global_batch is None and count != self.config.training.accumulation
        ):
            raise ValueError("microbatch count must equal configured gradient accumulation")
        for targets in group.supervision:
            targets.validate(self.config.model, allow_empty=group.idle)
        if group.idle and (group.units or any(s.valid.any() for s in group.supervision)):
            raise ValueError("idle ranks must have zero exposure and no active targets")
        if group.seeds is not None:
            if len(group.seeds) != len(group.supervision):
                raise ValueError("point seed groups must match supervision")
            plans = [
                corrupt_points(b, self.config.flow, seeds)
                for b, seeds in zip(group.supervision, group.seeds, strict=True)
            ]
        elif group.occurrences is None:
            plans = [
                corrupt(b, self.config.flow, generator=self.generator) for b in group.supervision
            ]
        else:
            if len(group.occurrences) != len(group.supervision):
                raise ValueError("occurrence groups must match supervision groups")
            plans = [
                corrupt_occurrences(
                    b,
                    self.config.flow,
                    tuple(occurrences),
                    seed=self.config.training.seed,
                )
                for b, occurrences in zip(group.supervision, group.occurrences, strict=True)
            ]
        counts = sum(p.loss_mask.sum((0, 1, 2)) for p in plans).to(self.device)
        counts = self._reduce(counts)
        totals = torch.zeros(2, 3, device=self.device)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        lr = self.optimizer.param_groups[0]["lr"]
        bad = torch.zeros((), dtype=torch.bool, device=self.device)
        waiting, windows, image_slots, image_valid = 0.0, 0, 0, 0
        batch_times = []
        iterator = iter(group.batches)
        for index, (targets, plan) in enumerate(zip(group.supervision, plans, strict=True)):
            started = time.perf_counter()
            try:
                batch = next(iterator)
            except StopIteration as exc:
                raise ValueError("batch stream ended before its supervision") from exc
            waiting += time.perf_counter() - started
            # Supervision was validated on CPU before planning; validate features only once.
            batch.history.validate(self.config.model)
            if batch.history.batch_size != len(targets.targets):
                raise ValueError("streamed history and supervision batch sizes differ")
            for name in ("targets", "target_time", "cutoff", "valid"):
                actual, expected = getattr(batch, name), getattr(targets, name)
                if actual is not expected and not torch.equal(actual, expected):
                    raise ValueError("batch stream does not match its planned supervision")
            windows += 0 if group.idle else batch.history.batch_size
            if not group.idle:
                image_slots += batch.history.image_events.valid.numel()
                image_valid += int(batch.history.image_events.valid.sum())
            history = batch.history.to(self.device, non_blocking=True)
            plan = plan.to(self.device, non_blocking=True)
            started = time.perf_counter()
            events = None
            if self.profile_packing and self.device.type == "cuda":
                events = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                events[0].record()
            sync = (
                self.model.no_sync()
                if isinstance(self.model, DDP) and index < len(plans) - 1
                else nullcontext()
            )
            with sync, module_execution:
                with self._autocast():
                    prediction = self.model(history, plan.queries)
                stats = flow_loss(prediction, plan)
                loss = stats.mean(counts) * self.world_size  # DDP averages gradients.
                bad |= ~torch.isfinite(loss.detach())
                loss.backward()
                totals += stats.sums.detach()
            if self.profile_packing:
                if events is not None:
                    events[1].record()
                row_positions = (
                    1
                    + self.config.model.max_text_tokens
                    + history.images.shape[1] * (self.config.model.patch_grid // 2) ** 2
                    + history.states.shape[1]
                    + batch.cutoff.shape[1] * self.config.model.horizon * 2
                )
                batch_times.append(
                    (
                        events,
                        {
                            "row_positions": row_positions,
                            "rows": history.batch_size,
                            "host_seconds": time.perf_counter() - started,
                            "final_sync": index == len(plans) - 1 and self.world_size > 1,
                            "idle": group.idle,
                        },
                    )
                )
            del batch, history, plan, prediction, stats, loss
        if next(iterator, None) is not None:
            raise ValueError("batch stream contains more batches than its supervision")
        norm = nn.utils.clip_grad_norm_(
            self.parameters,
            self.config.training.grad_clip
            if self.config.training.grad_clip is not None
            else math.inf,
            error_if_nonfinite=False,
        )
        # All ranks finish the same backward collectives before one coordinated finite check.
        # No optimizer/scheduler/cursor advances on a nonfinite loss or gradient anywhere.
        bad |= ~torch.isfinite(norm)
        finite = not self._reduce(bad.to(torch.int32)).item()
        points = sum(int(s.valid.any(dim=(-1, -2)).sum()) for s in group.supervision)
        sizes = self._reduce(
            torch.tensor(
                [group.units, windows, points, image_slots, image_valid], device=self.device
            )
        )
        units, windows, points, image_slots, image_valid = sizes.tolist()
        totals = self._reduce(totals)
        # All critical collectives finish before Adam, LR, or the exposure cursor
        # moves.
        complete = self.global_batch is None or units == self.global_batch
        try:
            self.coordination.commit(finite and complete)
        except Exception:
            self.optimizer.zero_grad(set_to_none=True)
            raise
        self.optimizer.step()
        self.scheduler.step()
        self.state.step += 1
        self.state.microbatches += len(plans)
        self.state.consumed += group.units
        self.state.windows += units
        self.state.examples += windows
        self.state.prediction_points += points
        self.timings = {"data_wait_seconds": waiting}
        metrics = LossStats(totals, counts).metrics()
        self.batch_timings = []
        for events, record in batch_times:
            if events is not None:
                events[1].synchronize()
                record["seconds"] = events[0].elapsed_time(events[1]) / 1000
            else:
                record["seconds"] = record["host_seconds"]
            self.batch_timings.append(record)
        clip = self.config.training.grad_clip
        clip_factor = min(1.0, clip / (float(norm) + 1e-6)) if clip is not None else 1.0
        return {
            **metrics,
            "lr": lr,
            "grad_norm": float(norm),
            "clip_factor": clip_factor,
            "gradient_clipped": clip_factor < 1.0,
            "step": self.state.step,
            "supervised_blocks": units,
            "episode_rows": windows,
            "prediction_points": points,
            "image_padding_fraction": 1 - image_valid / max(image_slots, 1),
        }

    @torch.no_grad()
    def evaluate(
        self,
        batches: Sequence[PolicyBatch],
        *,
        prefix: int = 0,
        seed: int = 0,
        keys: Sequence[Sequence] | None = None,
        expected_counts: tuple[int, int] | None = None,
        statistics: bool = False,
    ) -> dict:
        if not batches:
            raise ValueError("validation requires at least one batch")
        if keys is not None and len(keys) != len(batches):
            raise ValueError("validation identities must match batches")
        was_training = self.model.training
        self.model.eval()
        generator = torch.Generator().manual_seed(seed + self.rank)
        sums = torch.zeros(2, 3, device=self.device)
        counts = torch.zeros(2, dtype=torch.long, device=self.device)
        try:
            # Index the reusable sequence directly: an iterator/enumerate may
            # retain its last yielded batch while loading the next one.
            for index in range(len(batches)):
                batch = batches[index]
                batch.validate(self.config.model, allow_empty=self.global_batch is not None)
                plan = (
                    corrupt_points(
                        batch,
                        self.config.flow,
                        point_seeds(
                            batch.cutoff, keys[index], f"{LOSS_VERSION}/prefix={prefix}", seed=seed
                        ),
                        fixed_prefix=prefix,
                    )
                    if keys is not None
                    else corrupt(batch, self.config.flow, generator=generator, fixed_prefix=prefix)
                )
                plan = plan.to(self.device)
                with module_execution, self._autocast():
                    prediction = self.module(batch.history.to(self.device), plan.queries)
                stats = flow_loss(prediction, plan)
                sums += stats.sums
                counts += stats.counts
                del batch, plan, prediction, stats
            sums, counts = self._reduce(sums), self._reduce(counts)
            actual_counts = tuple(counts.tolist())
            if expected_counts is not None and actual_counts != expected_counts:
                raise RuntimeError(
                    f"validation target counts {actual_counts} differ from "
                    f"the fixed global panel {expected_counts}"
                )
            if not torch.isfinite(sums).all() or (counts < 0).any():
                raise FloatingPointError("nonfinite or invalid validation statistics")
            metrics = LossStats(sums, counts).metrics()
            if prefix == 0:
                self.state.best_validation = min(self.state.best_validation, metrics["loss"])
            return {
                **metrics,
                "prefix": prefix,
                **(
                    {"sums": sums.double().cpu().tolist(), "counts": actual_counts}
                    if statistics
                    else {}
                ),
            }
        finally:
            self.model.train(was_training)

    def save(self, path: str | Path, *, data_state: dict | None = None) -> None:
        """Collective under DDP. Call only between updates; data_state belongs to the caller."""
        local = {
            "rng": rng_state(self.generator, self.device),
            "data": data_state or {},
            "microbatches": self.state.microbatches,
        }
        ranks = [None] * self.world_size
        if self.world_size > 1:
            # Tensor pickling in object collectives uses legacy storage reducers
            # (notably fragile for uint32 NumPy RNG state). Send modern archive bytes.
            buffer = io.BytesIO()
            torch.save(local, buffer)
            dist.all_gather_object(ranks, buffer.getvalue())
        else:
            ranks[0] = local
        error = [None]
        if self.rank == 0:
            try:
                if self.world_size > 1:
                    ranks = [torch.load(io.BytesIO(r), weights_only=True) for r in ranks]
                atomic_save(
                    {
                        "config": self.config.to_dict(),
                        "model": self.module.state_dict(),
                        "optimizer": self.optimizer.state_dict(),
                        "scheduler": self.scheduler.state_dict(),
                        "state": asdict(self.state),
                        "ranks": ranks,
                        "provenance": self.provenance,
                        "torch_version": str(torch.__version__),
                        "device_type": self.device.type,
                    },
                    path,
                )
            except Exception as exc:
                error[0] = f"checkpoint save failed: {exc}"
        if self.world_size > 1:
            dist.broadcast_object_list(error, src=0)
        if error[0] is not None:
            raise OSError(error[0])

    def resume(self, path: str | Path) -> dict:
        """Strict same-config/topology resume. Returns this rank's external data cursor."""
        payload = load_checkpoint(path)
        if Config.from_dict(payload["config"]) != self.config:
            raise ValueError(
                "resume config differs; use explicit weight initialization for a new run"
            )
        if len(payload["ranks"]) != self.world_size or payload["device_type"] != self.device.type:
            raise ValueError("exact resume requires the same world size and device type")
        if payload["provenance"] != self.provenance:
            raise ValueError("feature/data provenance differs from the checkpoint")
        if payload["torch_version"] != str(torch.__version__):
            raise ValueError("strict resume requires the same PyTorch version")
        self.module.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scheduler.load_state_dict(payload["scheduler"])
        self.state = TrainState(**payload["state"])
        local = payload["ranks"][self.rank]
        self.state.microbatches = local.get("microbatches", self.state.microbatches)
        restore_rng(local["rng"], self.generator, self.device)
        return local["data"]

    def fork(self, path: str | Path, *, windows: int, batch: int) -> dict:
        """Initialize a new schedule from model and Adam state at an exposure boundary.

        This is deliberately separate from strict resume: the new run keeps its
        own config, provenance, topology and RNG contract while cloning learned
        model/optimizer state. Its scheduler is aligned by consumed windows.
        """
        payload = load_checkpoint(path)
        source = Config.from_dict(payload["config"])
        if source.model != self.config.model:
            raise ValueError("scientific fork requires an identical model architecture")
        if payload["state"]["windows"] != windows or windows < 0:
            raise ValueError("fork boundary differs from the checkpoint exposure")
        if type(batch) is not int or batch < 1 or windows % batch:
            raise ValueError("fork exposure does not align with the new global batch")
        step = windows // batch

        self.module.load_state_dict(payload["model"])
        desired = [
            {key: value for key, value in group.items() if key != "params"}
            for group in self.optimizer.param_groups
        ]
        if len(payload["optimizer"]["param_groups"]) != len(desired):
            raise ValueError("fork optimizer groups differ from the checkpoint")
        self.optimizer.load_state_dict(payload["optimizer"])
        for group, options in zip(self.optimizer.param_groups, desired, strict=True):
            group.update(options)

        self.state = TrainState(
            step=step,
            microbatches=step * self.config.training.accumulation,
            windows=windows,
            consumed=windows // self.world_size,
            examples=payload["state"].get("examples", windows),
            prediction_points=payload["state"].get("prediction_points", 0),
        )
        self.scheduler.last_epoch = step
        self.scheduler._step_count = step + 1
        rates = [
            base * schedule(step)
            for base, schedule in zip(
                self.scheduler.base_lrs, self.scheduler.lr_lambdas, strict=True
            )
        ]
        for group, rate in zip(self.optimizer.param_groups, rates, strict=True):
            group["lr"] = rate
        self.scheduler._last_lr = rates
        return payload

    def elastic_recipe(self):
        """Immutable objective and input contract, separate from execution knobs."""
        if self.global_batch is None:
            raise ValueError("elastic checkpoints require an explicit global batch")
        config = self.config.to_dict()
        for name in ("attention", "activation_checkpointing"):
            config["model"].pop(name)
        for name in ("accumulation", "compile_blocks", "fused_adamw"):
            config["training"].pop(name)
        provenance = dict(self.provenance)
        if "loader" in provenance:
            loader = dict(provenance["loader"])
            for name in (
                "batch_size",
                "workers",
                "encoder_minibatch",
                "prefetch_batches",
                "prefetch_bytes",
                "packing",
                "storage",
                "validation_batches",
            ):
                loader.pop(name, None)
            provenance["loader"] = loader
        recipe = {
            "version": 1,
            "sampler": "global-episodes-v1",
            "global_batch": self.global_batch,
            "config": config,
            "provenance": provenance,
            "loss": LOSS_VERSION,
            "torch_version": str(torch.__version__),
            "device_type": self.device.type,
            "optimizer": {
                "type": type(self.optimizer).__qualname__,
                "groups": self.optimizer_recipe,
            },
            "residual_scale": [block.residual_scale for block in self.module.layers],
        }

        return json.loads(json.dumps(recipe))

    def elastic_state_dict(self):
        """Complete state at a committed update."""
        return {
            "elastic_recipe": self.elastic_recipe(),
            "model": self.module.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "state": asdict(self.state),
            "config": self.config.to_dict(),
            "provenance": self.provenance,
        }

    def load_elastic_state_dict(self, payload):
        if payload.get("elastic_recipe") != self.elastic_recipe():
            raise ValueError("elastic checkpoint learning recipe or data provenance differs")
        state = TrainState(**payload["state"])
        if state.windows != committed_windows(asdict(state), self.global_batch):
            raise ValueError("elastic checkpoint cursor is not a committed global update")
        self.module.load_state_dict(payload["model"])
        execution = [
            {name: group.get(name) for name in ("fused", "foreach", "capturable")}
            for group in self.optimizer.param_groups
        ]
        self.optimizer.load_state_dict(payload["optimizer"])
        for group, settings in zip(self.optimizer.param_groups, execution, strict=True):
            group.update(settings)
        self.scheduler.load_state_dict(payload["scheduler"])
        self.state = state
        # These are execution diagnostics, not an elastic data cursor. No
        # rank-local stochastic state is used by occurrence-seeded training.
        self.state.microbatches = self.state.consumed = 0

    def save_elastic(self, path):
        """Durable replicated checkpoint at an update boundary, with coordinated errors."""
        error = torch.zeros((), dtype=torch.int32, device=self.device)
        detail = None
        if self.rank == 0:
            try:
                atomic_save(self.elastic_state_dict(), path)
            except Exception as exc:
                detail = exc
                error.fill_(1)
        if self._reduce(error).item():
            raise OSError("elastic checkpoint save failed") from detail

    def resume_elastic(self, path, *, change_batch=False, change_lr=False):
        payload = load_checkpoint(path)
        if (
            change_batch
            and payload.get("elastic_recipe", {}).get("global_batch") != self.global_batch
        ):
            payload = rebatch_checkpoint(payload, self.elastic_recipe(), change_lr=change_lr)
            payload["config"] = self.config.to_dict()
            payload["provenance"] = self.provenance
        self.load_elastic_state_dict(payload)
        return {"global_consumed": self.state.windows}
