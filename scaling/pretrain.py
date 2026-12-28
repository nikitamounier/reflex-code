"""Generate the initial large-batch segment from the shared model definition."""

from pathlib import Path

import yaml

from scaling.sweep import ROOT


def generate(path):
    cfg = yaml.safe_load((ROOT / "configs/pretrain.yaml").read_text())
    cfg["config"]["training"]["learning_rate"] = 0.0012
    cfg["recipe"]["batch"] = 1024
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))


if __name__ == "__main__":
    generate(Path("runs/start.yaml"))
