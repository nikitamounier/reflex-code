"""Generate half, reference and double learning-rate probes."""

from pathlib import Path

import yaml

from scaling.fit import load
from scaling.sweep import recipe


def generate(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for w, d, f, lr, _ in load("transfer").tolist():
        model = dict(
            width=w, layers=d, query_heads=w // 64, kv_heads=w // 256, ffn_width=w * 11 // 4
        )
        cfg = recipe(model, 8, 2048, lr)
        (folder / f"w{w}-d{d}-lr{f:g}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


if __name__ == "__main__":
    generate(Path("runs/transfer"))
