"""Portable model weights. Optimizer state stays in training checkpoints."""

import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .config import Config
from .model import Reflex


def load(source, *, device="cpu", backend="sdpa", revision=None):
    path = Path(source)
    if not path.exists():
        if path.is_absolute() or path.suffix or len(path.parts) != 2:
            raise FileNotFoundError(path)
        from huggingface_hub import snapshot_download

        path = Path(
            snapshot_download(
                str(source), revision=revision, allow_patterns=["config.json", "model.safetensors"]
            )
        )
    if path.is_dir():
        info = json.loads((path / "config.json").read_text())
        weights = load_file(path / "model.safetensors")
    else:
        ck = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        weights = ck["model"]
        if "config" in ck:
            spec = ck["config"]
            meta = ck.get("provenance", {})
        else:
            exp = json.loads((path.parents[1] / "experiment.json").read_text())
            if exp["sha256"] != ck["experiment"]:
                raise ValueError("weights and experiment differ")
            spec = exp["experiment"]["config"]
            meta = exp["provenance"]
        info = {
            "model": spec["model"],
            "normalizer": meta.get("normalizer"),
            "residual_scale": meta.get("parameterization", {}).get("residual_scale", 1.0),
        }
    config = Config.from_dict({"model": info["model"], "flow": {"max_prefix": 0}}).model
    config = replace(
        config,
        attention=replace(config.attention, backend=backend),
        activation_checkpointing="none",
    )
    with torch.device("meta"):
        model = Reflex(config)
    model.load_state_dict(weights, strict=True, assign=True)
    scale = float(info["residual_scale"])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid residual scale")
    for layer in model.layers:
        layer.residual_scale = scale
    model.normalizer_stats = info.get("normalizer")
    return model.to(device).eval()


def export(model, directory):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=False)
    info = {
        "model": asdict(model.cfg),
        "residual_scale": model.layers[0].residual_scale,
        "normalizer": getattr(model, "normalizer_stats", None),
    }
    (path / "config.json").write_text(json.dumps(info, indent=2) + "\n")
    save_file(model.state_dict(), path / "model.safetensors")
