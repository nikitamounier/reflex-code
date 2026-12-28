"""Packed training with a fixed global batch and resumable data cursor."""

import json
import math
import os
import random
import signal
import tempfile
import time
from dataclasses import asdict
from functools import partial

import numpy as np
import torch
import torch.distributed as dist

from .config import Config
from .data.loader import LoaderConfig, from_manifest
from .data.packing import PackingMeasurement
from .distributed import initialize_local_process_group
from .flow import feasible_prefixes
from .model import Reflex
from .trainer import Trainer


def initialize_output(path, recipe, *, reuse):
    """Atomically publish the recipe and verify it on resume."""
    path.mkdir(parents=True, exist_ok=reuse)
    target = path / "recipe.json"
    if not target.exists():
        if any(not p.name.startswith(".recipe.") for p in path.iterdir()) and not target.exists():
            raise ValueError("existing output directory has no learning recipe")
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path, prefix=".recipe.", delete=False) as handle:
                temporary = handle.name
                handle.write(json.dumps(recipe, indent=2).encode())
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(temporary, target)
            except FileExistsError:
                pass  # another node published its complete recipe first
            descriptor = os.open(path, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        finally:
            if temporary is not None:
                os.unlink(temporary)
    if json.loads(target.read_text()) != recipe:
        raise ValueError("output directory belongs to a different learning recipe")


def run(args):
    experiment = None
    if getattr(args, "experiment", None) is not None:
        from .optim import Experiment

        experiment = Experiment.load(args.experiment)
        cfg = experiment.config
        if args.global_batch != experiment.recipe.batch:
            raise ValueError("global batch differs from the declared scaling recipe")
    else:
        cfg = Config.load(args.config)
    torch.set_num_threads(2)
    random.seed(cfg.training.seed)
    np.random.seed(cfg.training.seed)
    torch.manual_seed(cfg.training.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        device = torch.device("cuda", torch.cuda.current_device())
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        initialize_local_process_group(
            device,
            backend=getattr(args, "local_backend", None),
            timeout_seconds=getattr(args, "local_collective_timeout", None),
        )
    data, trainer, stream = None, None, None
    previous = {}
    try:
        data = from_manifest(
            args.data,
            cfg.model,
            LoaderConfig.load(args.data_config),
            device=str(device),
            seed=cfg.training.seed,
        )
        if data.config.packing is None:
            raise ValueError("global training requires a packing configuration")
        provenance = dict(data.provenance)
        if data.config.storage is not None:
            provenance["global_order"] = {
                "version": 1,
                "kind": "file-block-episodes",
                "block_bytes": int(data.config.storage.block_gb * 1e9),
                "shuffle_groups": data.config.storage.shuffle_groups,
            }
        optimizer_factory = None
        if experiment is not None:
            from .optim import adamw, initialize_model

            model, provenance["parameterization"] = initialize_model(experiment)
            optimizer_factory = partial(adamw, training=cfg.training, recipe=experiment.recipe)
        else:
            model = Reflex(cfg.model)
        trainer = Trainer(
            model,
            cfg,
            device=str(device),
            provenance=provenance,
            optimizer_factory=optimizer_factory,
            global_batch=args.global_batch,
            profile_packing=args.profile_packing,
        )
        resume = args.resume
        if args.resume_change_lr and not (resume and args.resume_change_batch):
            raise ValueError("--resume-change-lr requires --resume and --resume-change-batch")
        if resume:
            trainer.resume_elastic(
                resume, change_batch=args.resume_change_batch, change_lr=args.resume_change_lr
            )
        error = torch.zeros((), dtype=torch.int32, device=device)
        detail = None
        if trainer.rank == 0:
            try:
                initialize_output(args.output, trainer.elastic_recipe(), reuse=bool(resume))
            except Exception as exc:
                error.fill_(1)
                detail = exc
        error = trainer._reduce(error)
        if error.item():
            raise OSError("cannot initialize the elastic output directory") from detail
        stopping = False

        def request_stop(*_):
            nonlocal stopping
            stopping = True

        previous = {
            sig: signal.signal(sig, request_stop)
            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1)
        }
        if trainer.coordination.should_stop(
            torch.tensor(
                int(stopping or (args.stop_file is not None and args.stop_file.exists())),
                device=device,
            )
        ):
            return
        if trainer.rank == 0:
            (args.output / "execution.json").write_text(
                json.dumps(
                    {
                        "config": cfg.to_dict(),
                        "loader": asdict(data.config),
                        "world_size": trainer.world_size,
                    },
                    indent=2,
                )
            )
        measurements = (
            tuple(PackingMeasurement(**p) for p in json.loads(args.packing_costs.read_text()))
            if args.packing_costs
            else ()
        )

        def log(kind, **values):
            if trainer.rank != 0:
                return
            record = {
                "kind": kind,
                "stage": kind,
                "step": trainer.state.step,
                "global_consumed": trainer.state.windows,
                "time": time.time(),
                "world_size": trainer.world_size,
                **values,
            }
            record = {
                k: None if isinstance(v, float) and not math.isfinite(v) else v
                for k, v in record.items()
            }
            line = json.dumps(record, allow_nan=False)
            print(line, flush=True)
            with (args.output / "metrics.jsonl").open("a") as handle:
                handle.write(line + "\n")
            temporary = args.output / ".status.json.tmp"
            temporary.write_text(line)
            temporary.replace(args.output / "status.json")

        last_save = time.monotonic()

        def validate():
            nonlocal stream, last_save
            # Validation shares the frozen frontend. Stop the producer and drain
            # its CUDA stream before switching phases or entering collectives.
            # Reopening from the committed cursor preserves every occurrence.
            if stream is not None:
                stream.close()
                stream = None
            panel = data.global_validation_batches(rank=trainer.rank, world_size=trainer.world_size)
            old_best = trainer.state.best_validation
            metrics = trainer.evaluate(
                panel, keys=panel.keys, expected_counts=panel.global_suffix_counts[0]
            )
            log("validation", **metrics)
            if metrics["loss"] < old_best:
                trainer.save_elastic(args.output / "best.pt")
            if cfg.flow.max_prefix:
                feasible = all(
                    (
                        feasible_prefixes(s.valid, cfg.flow.max_prefix)[..., cfg.flow.max_prefix]
                        | ~s.valid.any(dim=(-1, -2))
                    ).all()
                    for s in panel.supervision
                )
                if not trainer._reduce(torch.tensor(int(not feasible), device=device)).item():
                    log(
                        "validation",
                        **trainer.evaluate(
                            panel,
                            keys=panel.keys,
                            prefix=cfg.flow.max_prefix,
                            expected_counts=panel.global_suffix_counts[cfg.flow.max_prefix],
                        ),
                    )
            trainer.save_elastic(args.output / "latest.pt")
            last_save = time.monotonic()

        stop_at = min(
            (n for n in (args.stop_after, cfg.training.updates) if n is not None), default=None
        )
        if stop_at is not None and stop_at < trainer.state.step:
            raise ValueError("stop boundary precedes the resumed update")
        if stop_at == trainer.state.step:
            # An interruption can occur after the final durable update but before
            # validation. Finish that boundary without another optimizer step.
            validate()
            log("complete")
            return
        profile_remaining = getattr(args, "profile_packing_steps", None)
        while stop_at is None or trainer.state.step < stop_at:
            trainer.profile_packing = args.profile_packing and (
                profile_remaining is None or profile_remaining > 0
            )
            started = time.perf_counter()
            if stream is None:
                stream = data.global_training_groups(
                    args.global_batch,
                    consumed=trainer.state.windows,
                    rank=trainer.rank,
                    world_size=trainer.world_size,
                    measurements=measurements,
                )
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            stream_ready = time.perf_counter()
            group = next(stream)
            loaded = time.perf_counter()
            metrics = trainer.update(group)
            waited = trainer.timings["data_wait_seconds"]
            metrics.update(
                stream_seconds=stream_ready - started,
                input_seconds=loaded - stream_ready + waited,
                data_seconds=loaded - started + waited,
                update_seconds=time.perf_counter() - loaded - waited,
                blocks_per_second=args.global_batch / (time.perf_counter() - started),
            )
            if device.type == "cuda":
                metrics.update(
                    peak_cuda_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                    reserved_cuda_gib=torch.cuda.max_memory_reserved(device) / 2**30,
                )
            log("train", **metrics)
            if trainer.profile_packing:
                with (args.output / f"packing-cost-rank{trainer.rank}.jsonl").open("a") as handle:
                    for record in trainer.batch_timings:
                        handle.write(
                            json.dumps(
                                {
                                    "step": trainer.state.step,
                                    "global_consumed": trainer.state.windows,
                                    "world_size": trainer.world_size,
                                    **record,
                                }
                            )
                            + "\n"
                        )
                if profile_remaining is not None:
                    profile_remaining -= 1
            due = (
                trainer.state.step % args.save_every == 0
                if args.save_every is not None
                else time.monotonic() - last_save >= args.save_seconds
            )
            stopping |= args.stop_file is not None and args.stop_file.exists()
            stop = trainer.coordination.should_stop(torch.tensor(int(stopping), device=device))
            due = trainer.coordination.reduce(
                torch.tensor(int(due or stop), device=device), op=dist.ReduceOp.MAX
            ).item()
            final = trainer.state.step == stop_at
            validation_due = trainer.state.step % args.validate_every == 0
            if due or stop or final or validation_due:
                # Validation can fail independently of the committed update.
                # Preserve that update before entering its collective phase.
                trainer.save_elastic(args.output / "latest.pt")
                last_save = time.monotonic()
            if stop:
                log("interrupted")
                return
            if validation_due or final:
                validate()
            if final:
                log("complete")
    finally:
        if stream is not None:
            stream.close()
        if data is not None:
            data.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if distributed:
            dist.destroy_process_group()
