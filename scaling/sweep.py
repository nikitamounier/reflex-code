"""Write CompleteP training recipes for the measured grid."""

import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def recipe(model, batch, windows, lr):
    cfg = yaml.safe_load((ROOT / "configs/pretrain.yaml").read_text())
    cfg["config"]["model"].update(model)
    updates, rem = divmod(windows, batch)
    if rem:
        raise ValueError("windows must be divisible by batch")
    cfg["config"]["training"].update(
        learning_rate=lr, updates=updates, warmup=math.ceil(updates * 0.05), final_lr_fraction=0.0
    )
    cfg["recipe"].update(batch=batch, windows=windows)
    return cfg


def generate(folder):
    folder.mkdir(parents=True, exist_ok=True)
    models = yaml.safe_load((ROOT / "configs/models.yaml").read_text())
    for row in yaml.safe_load((ROOT / "scaling/grid.yaml").read_text()):
        model = row.pop("model")
        path = folder / f"{row.pop('budget')}c-{model}.yaml"
        path.write_text(yaml.safe_dump(recipe(models[model], **row), sort_keys=False))


if __name__ == "__main__":
    generate(Path("runs/grid"))
