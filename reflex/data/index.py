"""Persist the compact, configuration-specific valid-window index before GPU training."""

import argparse
import hashlib
import json
import os
from itertools import islice
from pathlib import Path

from filelock import FileLock


def cached_index(dataset, root: Path):
    identity = {
        "version": 5,
        "source": dataset.source.provenance,
        **dataset.index_identity,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{key}.json"
    with FileLock(str(root / f"{key}.lock")):
        if path.exists():
            values = json.loads(path.read_text())
            if values["identity"] != identity:
                raise ValueError("window index provenance mismatch")
            index = values["index"]
            contents = {"index": index, "groups": values["groups"]}
            if values["sha256"] != _digest(contents):
                raise ValueError("window index checksum mismatch")
            if not index or any(not 0 <= i < len(dataset.source) or t < 0 for i, t in index):
                raise ValueError("invalid cached window index")
            return [tuple(row) for row in index], set(values["groups"])
        index, groups = dataset.build_index()
        contents = {"index": index, "groups": sorted(groups)}
        temporary = path.with_suffix(".tmp")
        with temporary.open("w") as handle:
            json.dump({"identity": identity, **contents, "sha256": _digest(contents)}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        return index, groups


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def main():
    from ..config import Config
    from .cache import FileCache
    from .hifi import HiFiSource
    from .loader import LoaderConfig
    from .staging import BlockSchedule
    from .windows import WindowDataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-config", type=Path, required=True)
    parser.add_argument("--prefill-blocks", type=int, default=0)
    args = parser.parse_args()
    config, loader = Config.load(args.config), LoaderConfig.load(args.data_config)
    model = config.model
    if args.prefill_blocks < 0 or (args.prefill_blocks and loader.storage is None):
        parser.error("prefill requires a streaming configuration and a nonnegative block count")
    root = args.manifest.parent
    cache = (
        FileCache(root / "video-cache", int(loader.storage.cache_gb * 1e9))
        if loader.storage
        else None
    )
    counts = {}
    for split in ("train", "validation"):
        source = HiFiSource(args.manifest, split, cache=cache)
        dataset = WindowDataset(
            source, model, loader.window, source.normalizer, index_root=root / "window-index"
        )
        counts[split] = len(dataset)
        if split == "train" and args.prefill_blocks:
            schedule = BlockSchedule(
                [source.dependencies(i) for i, _ in dataset.index],
                loader.storage,
                config.training.seed,
            )
            blocks = list(islice(schedule.cycle(0), args.prefill_blocks))
            files = {f.key: f for b in blocks for f in b.files}
            if sum(f.size for f in files.values()) > cache.max_bytes:
                raise ValueError("requested prefill blocks exceed the cache budget")
            cache.warm(list(files.values()), loader.storage.download_workers)
            if not all(cache.path(f).exists() for f in files.values()):
                raise ValueError("prefill blocked by other active cache readers")
            print(
                json.dumps(
                    {
                        "prefilled_windows": sum(len(b.indices) for b in blocks),
                        "video_cache_bytes": cache.reserved_bytes,
                    }
                )
            )
    print(json.dumps({"windows": counts, "index": str(root / "window-index")}))


if __name__ == "__main__":
    main()
