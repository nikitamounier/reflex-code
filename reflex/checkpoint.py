"""Atomic, versioned optimizer-boundary checkpoints. Load only trusted local files."""

import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

from .progress import committed_windows

FORMAT_VERSION = 1


def rng_state(generator: torch.Generator, device: torch.device) -> dict:
    numpy = np.random.get_state()
    return {
        "torch": torch.get_rng_state(),
        "python": random.getstate(),
        "numpy": (numpy[0], torch.from_numpy(numpy[1].copy()), *numpy[2:]),
        "flow": generator.get_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state: dict, generator: torch.Generator, device: torch.device) -> None:
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    numpy = state["numpy"]
    np.random.set_state((numpy[0], numpy[1].numpy(), *numpy[2:]))
    generator.set_state(state["flow"])
    if device.type == "cuda":
        if state["cuda"] is None:
            raise ValueError(
                "checkpoint has no CUDA RNG state; use weight initialization, not resume"
            )
        torch.cuda.set_rng_state(state["cuda"], device)


def atomic_save(payload: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as f:
            temporary = Path(f.name)
            torch.save({**payload, "format_version": FORMAT_VERSION}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_checkpoint(path: str | Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format_version") != FORMAT_VERSION:
        raise ValueError("unsupported checkpoint format")
    return payload


def rebatch_checkpoint(payload: dict, recipe: dict, *, change_lr=False) -> dict:
    """Change global batch and optionally the base rate while keeping Adam state."""
    old = payload.get("elastic_recipe")
    if not old or type(old.get("global_batch")) is not int:
        raise ValueError("batch change requires an elastic checkpoint learning recipe")
    normalized = json.loads(json.dumps(old))
    normalized["global_batch"] = recipe["global_batch"]
    parameterization = normalized.get("provenance", {}).get("parameterization", {})
    if "recipe" in parameterization:
        parameterization["recipe"]["batch"] = recipe["global_batch"]
    if change_lr:
        old_training = normalized["config"]["training"]
        new_rate = recipe["config"]["training"]["learning_rate"]
        factor = new_rate / old_training["learning_rate"]
        old_training["learning_rate"] = new_rate
        for group in normalized["optimizer"]["groups"]:
            group["lr"] *= factor
        optimizer = dict(payload["optimizer"])
        optimizer["param_groups"] = [
            {**group, "lr": group["lr"] * factor, "initial_lr": group["initial_lr"] * factor}
            for group in optimizer["param_groups"]
        ]
        scheduler = dict(payload["scheduler"])
        for name in ("base_lrs", "_last_lr"):
            scheduler[name] = [lr * factor for lr in scheduler[name]]
        payload = {**payload, "optimizer": optimizer, "scheduler": scheduler}
    if normalized != recipe:
        raise ValueError("batch change must preserve the remaining learning recipe and optimizer")
    state = dict(payload["state"])
    if state["windows"] != committed_windows(state, old["global_batch"]):
        raise ValueError("batch change requires a committed source checkpoint")
    state.update(batch_start_step=state["step"], batch_start_windows=state["windows"])
    committed_windows(state, recipe["global_batch"])
    provenance = json.loads(json.dumps(payload.get("provenance", {})))
    parameterization = provenance.get("parameterization", {})
    if "recipe" in parameterization:
        parameterization["recipe"]["batch"] = recipe["global_batch"]
    return {**payload, "elastic_recipe": recipe, "state": state, "provenance": provenance}
