"""Policy training from a unified tensor interface, independent of source and training phase."""

import argparse
import json
import math
import os
import random
import signal
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from reflex.config import Config
from reflex.diagnostics import periodic_stack_dumps
from reflex.distributed import initialize_local_process_group
from reflex.flow import feasible_prefixes
from reflex.model import Reflex
from reflex.synthetic import synthetic_batch
from reflex.trainer import Trainer


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    recipe = parser.add_mutually_exclusive_group(required=True)
    recipe.add_argument("--config", type=Path)
    recipe.add_argument(
        "--experiment", type=Path, help="explicit scaling recipe for global training"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true", help="deterministic offline fixture")
    source.add_argument("--data", type=Path, help="prepared dataset manifest")
    parser.add_argument("--data-config", type=Path, help="source-independent loader configuration")
    parser.add_argument(
        "--output", type=Path, required=True, help="new run directory, or resumed run"
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--resume-change-batch",
        action="store_true",
        help="change only batch size while preserving optimizer updates and the data cursor",
    )
    parser.add_argument(
        "--resume-change-lr",
        action="store_true",
        help="also apply the new base rate at the global batch boundary",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--local-backend",
        choices=("gloo", "nccl"),
        help="replica-local reduction backend; default: NCCL on CUDA, Gloo on CPU",
    )
    parser.add_argument(
        "--local-collective-timeout",
        type=float,
        help="replica-local collective timeout in seconds; default: PyTorch's timeout",
    )
    parser.add_argument(
        "--stop-after", type=int, help="stop at this update without changing the schedule"
    )
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--save-every", type=int, help="checkpoint interval in updates")
    checkpoint.add_argument("--save-seconds", type=float, default=300, help="default: five minutes")
    parser.add_argument("--validate-every", type=int, default=100)
    parser.add_argument(
        "--traceback-interval",
        type=float,
        help="periodically dump all Python thread stacks to stderr while training",
    )
    parser.add_argument(
        "--global-batch", type=int, help="explicit topology-independent block batch"
    )
    parser.add_argument(
        "--packing-costs", type=Path, help="JSON list of measured rectangular shapes"
    )
    parser.add_argument(
        "--profile-packing", action="store_true", help="record per-pass cost samples"
    )
    parser.add_argument(
        "--profile-packing-steps",
        type=int,
        help="limit profiling to this many committed updates after startup/resume; "
        "requires --profile-packing and --global-batch",
    )
    parser.add_argument(
        "--stop-file", type=Path, help="request a durable stop at an update boundary"
    )
    args = parser.parse_args()
    if bool(args.data) != bool(args.data_config):
        parser.error("--data and --data-config must be supplied together")
    if args.global_batch is not None and (args.global_batch < 1 or not args.data):
        parser.error("--global-batch requires real data and a positive block count")
    if args.resume_change_batch and (args.resume is None or args.global_batch is None):
        parser.error("--resume-change-batch requires --resume and --global-batch")
    if args.experiment is not None and args.global_batch is None:
        parser.error("--experiment requires --global-batch")
    for name in (
        "local_collective_timeout",
        "traceback_interval",
    ):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if (
        (args.save_every is not None and args.save_every < 1)
        or args.validate_every < 1
        or (args.stop_after is not None and args.stop_after < 1)
    ):
        parser.error("update intervals must be positive")
    if not math.isfinite(args.save_seconds) or args.save_seconds <= 0:
        parser.error("checkpoint seconds must be finite and positive")
    if args.profile_packing_steps is not None and (
        args.profile_packing_steps < 1 or not args.profile_packing or args.global_batch is None
    ):
        parser.error(
            "profiling steps require a positive count, --profile-packing and --global-batch"
        )
    return args


def run(args: argparse.Namespace) -> None:
    if getattr(args, "global_batch", None) is not None:
        from reflex.packed import run as run_packed

        return run_packed(args)
    cfg = Config.load(args.config)
    torch.set_num_threads(2)
    random.seed(cfg.training.seed)
    np.random.seed(cfg.training.seed)
    torch.manual_seed(cfg.training.seed)
    device = "cpu"
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        index = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(index)
        device = f"cuda:{index}"
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        initialize_local_process_group(
            device,
            backend=getattr(args, "local_backend", None),
            timeout_seconds=getattr(args, "local_collective_timeout", None),
        )
    data = None
    try:
        if args.data:
            from reflex.data.loader import LoaderConfig, from_manifest

            data = from_manifest(
                args.data,
                cfg.model,
                LoaderConfig.load(args.data_config),
                device=device,
                seed=cfg.training.seed,
            )
        trainer = Trainer(
            Reflex(cfg.model),
            cfg,
            device=device,
            provenance=data.provenance if data else {"source": "synthetic", "fixture_version": 1},
        )

        def data_state():
            if data:
                return {"consumed_windows_per_rank": trainer.state.consumed}
            return {"microbatches": trainer.state.microbatches}

        if args.resume:
            cursor = trainer.resume(args.resume)
            if cursor != data_state():
                raise ValueError("data cursor does not match the training checkpoint")
        data_iterator = (
            data.training_groups(
                cfg.training.accumulation,
                consumed=data_state()["consumed_windows_per_rank"],
                rank=trainer.rank,
                world_size=trainer.world_size,
            )
            if data
            else None
        )
        stop_at = min(
            (n for n in (args.stop_after, cfg.training.updates) if n is not None), default=None
        )
        if stop_at is not None and stop_at <= trainer.state.step:
            raise ValueError("stop boundary must be after the resumed update")
        # Every rank observes the same existing-directory policy before entering collectives.
        error = [None]
        if trainer.rank == 0:
            try:
                config_path = args.output / "config.json"
                if args.resume and args.output.exists():
                    with config_path.open() as handle:
                        if Config.from_dict(json.load(handle)) != cfg:
                            raise ValueError(
                                "output directory belongs to a different configuration"
                            )
                else:
                    args.output.mkdir(parents=True, exist_ok=False)
                    with config_path.open("w") as handle:
                        json.dump(cfg.to_dict(), handle, indent=2)
                    with (args.output / "provenance.json").open("w") as handle:
                        json.dump(trainer.provenance, handle, indent=2)
            except (OSError, ValueError) as exc:
                error[0] = str(exc)
        if distributed:
            dist.broadcast_object_list(error, src=0)
        if error[0]:
            raise OSError(error[0])

        stopping = False

        def request_stop(signum, frame):
            nonlocal stopping
            stopping = True  # Never serialize an in-flight optimizer update in a signal handler.

        previous = {
            sig: signal.signal(sig, request_stop)
            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1)
        }

        def status(stage, **fields):
            # Small, atomic, read-only-monitor-friendly state; never a recovery checkpoint.
            if trainer.rank == 0:
                temporary = args.output / ".status.json.tmp"
                temporary.write_text(
                    json.dumps(
                        {"stage": stage, "step": trainer.state.step, "time": time.time(), **fields},
                        allow_nan=False,
                    )
                )
                temporary.replace(args.output / "status.json")

        def log(kind, metrics):
            if trainer.rank == 0:
                # Before the first evaluation, best_validation is internally +inf.
                metrics = {
                    k: None if isinstance(v, float) and not math.isfinite(v) else v
                    for k, v in metrics.items()
                }
                line = json.dumps(
                    {"kind": kind, "step": trainer.state.step, "time": time.time(), **metrics},
                    allow_nan=False,
                )
                print(line, flush=True)
                with (args.output / "metrics.jsonl").open("a") as handle:
                    handle.write(line + "\n")
                status(kind)

        last_save = time.monotonic()

        def save():
            nonlocal last_save
            status("checkpoint")
            trainer.save(args.output / "latest.pt", data_state=data_state())
            last_save = time.monotonic()

        try:
            while stop_at is None or trainer.state.step < stop_at:
                started = time.perf_counter()
                if args.device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                status("features")
                batches = (
                    next(data_iterator)
                    if data
                    else [
                        synthetic_batch(
                            cfg.model,
                            seed=cfg.training.seed
                            + (
                                (trainer.state.microbatches + offset) * trainer.world_size
                                + trainer.rank
                            ),
                        )
                        for offset in range(cfg.training.accumulation)
                    ]
                )
                loaded = time.perf_counter()
                status("update")
                metrics = trainer.update(batches)
                waited = trainer.timings["data_wait_seconds"]
                metrics.update(
                    data_seconds=loaded - started + waited,
                    update_seconds=time.perf_counter() - loaded - waited,
                )
                if args.device == "cuda":
                    metrics["peak_cuda_gib"] = torch.cuda.max_memory_allocated() / 2**30
                log("train", metrics)
                due = (
                    trainer.state.step % args.save_every == 0
                    if args.save_every is not None
                    else time.monotonic() - last_save >= args.save_seconds
                )
                control = torch.tensor([int(stopping), int(due)], device=device)
                if distributed:
                    dist.all_reduce(control, op=dist.ReduceOp.MAX)
                stop, due = control.tolist()
                if stop:
                    save()
                    log("interrupted", asdict(trainer.state))
                    # Skip validation to checkpoint promptly within the shutdown grace period.
                    return
                final = trainer.state.step == stop_at
                if due:
                    save()
                if trainer.state.step % args.validate_every == 0 or final:
                    status("validation_features")
                    validation = (
                        data.validation_batches(rank=trainer.rank, world_size=trainer.world_size)
                        if data
                        else [synthetic_batch(cfg.model, seed=1_000_000 + trainer.rank)]
                    )
                    old_best = trainer.state.best_validation
                    validation_keys = validation.keys if data else None
                    status("validation", prefix=0)
                    metrics = trainer.evaluate(validation, prefix=0, keys=validation_keys)
                    log("validation", metrics)
                    if metrics["loss"] < old_best:
                        status("checkpoint_best")
                        trainer.save(
                            args.output / "best.pt",
                            data_state=data_state(),
                        )
                    if cfg.flow.max_prefix:
                        supervision = (
                            validation.supervision if data else [b.supervision for b in validation]
                        )
                        feasible = all(
                            (
                                feasible_prefixes(b.valid, cfg.flow.max_prefix)[
                                    ..., cfg.flow.max_prefix
                                ]
                                | ~b.valid.any(dim=(-1, -2))
                            ).all()
                            for b in supervision
                        )
                        infeasible = torch.tensor(int(not feasible), device=device)
                        if distributed:
                            dist.all_reduce(infeasible, op=dist.ReduceOp.MAX)
                        if infeasible.item():
                            log(
                                "validation_skipped",
                                {
                                    "prefix": cfg.flow.max_prefix,
                                    "reason": "invalid committed prefix in fixed validation set",
                                },
                            )
                        else:
                            status("validation", prefix=cfg.flow.max_prefix)
                            log(
                                "validation",
                                trainer.evaluate(
                                    validation, prefix=cfg.flow.max_prefix, keys=validation_keys
                                ),
                            )
                    del validation
                if final:
                    save()
                    break
            log("complete", asdict(trainer.state))
        finally:
            if data_iterator is not None:
                data_iterator.close()
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    finally:
        if data is not None:
            data.close()
        if distributed:
            dist.destroy_process_group()


def main() -> None:
    args = arguments()
    with periodic_stack_dumps(args.traceback_interval):
        run(args)


if __name__ == "__main__":
    main()
