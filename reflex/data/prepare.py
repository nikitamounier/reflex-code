"""Prepare a pinned HiFi subset or a bounded full-corpus streaming catalog."""

import argparse
import hashlib
import io
import json
import os
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq
from filelock import FileLock
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url

from .cache import RemoteFile, download
from .geometry import Normalizer
from .hifi import REPO_ID, REVISION, HiFiSource, local_path, validate_modality
from .identity import digest


@dataclass(frozen=True)
class PrepareConfig:
    revision: str = REVISION
    train_hours: float = 18.0
    validation_hours: float = 2.0
    seed: int = 0
    wrist_view: str = "up"
    minimum_seconds: float = 0.0
    trim_invalid_tail: bool = True
    trim_invalid_black_head: bool = True
    min_valid_fraction: float = 1.0
    max_download_gb: float = 100.0
    position_scale: float = 0.25
    streaming: bool = False
    full_corpus: bool = False
    group_splits: dict[str, str] | None = None

    def __post_init__(self):
        import re

        if not re.fullmatch(r"[a-f0-9]{40}", self.revision):
            raise ValueError("dataset revision must be an immutable commit SHA")
        if (
            self.wrist_view not in {"up", "down"}
            or self.seed < 0
            or not 0 < self.min_valid_fraction <= 1
        ):
            raise ValueError("invalid view, seed, or validity threshold")
        if (
            not np.isfinite(self.minimum_seconds)
            or self.minimum_seconds < 0
            or type(self.trim_invalid_tail) is not bool
            or type(self.trim_invalid_black_head) is not bool
        ):
            raise ValueError("invalid minimum duration or trailing-frame policy")
        positive = (
            self.train_hours,
            self.validation_hours,
            self.max_download_gb,
            self.position_scale,
        )
        if not np.isfinite(positive).all() or min(positive) <= 0:
            raise ValueError("durations, download budget, and scales must be positive and finite")
        if self.group_splits is not None:
            if not self.streaming or not self.full_corpus:
                raise ValueError("explicit group splits require a full streaming catalog")
            if (
                not self.group_splits
                or not {"train", "validation"} <= set(self.group_splits.values())
                or any(not isinstance(k, str) or not k for k in self.group_splits)
                or any(not isinstance(v, str) or not v for v in self.group_splits.values())
            ):
                raise ValueError("explicit splits need named groups, train, and validation")


def atomic_json(path: Path, values: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(values, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def read_metadata(url: str, size: int, blob_id: str, *, attempts: int = 5) -> bytes:
    """Bounded retries for transient metadata transport errors; verify the git blob."""
    if attempts < 1:
        raise ValueError("metadata attempts must be positive")
    for attempt in range(attempts):
        try:
            with urlopen(url, timeout=30) as response:
                content = response.read(size + 1)
            break
        except (HTTPError, URLError, TimeoutError, ConnectionError) as error:
            if isinstance(error, HTTPError) and error.code not in {408, 429, 500, 502, 503, 504}:
                raise
            if attempt + 1 == attempts:
                raise
            time.sleep(2**attempt)
    header = f"blob {len(content)}\0".encode()
    if len(content) != size or hashlib.sha1(header + content).hexdigest() != blob_id:
        raise ValueError("publisher git-blob checksum/size mismatch")
    return content


def episode_record(group: str, row: dict, tasks: dict[str, int], view: str) -> dict:
    if len(row["tasks"]) != 1:
        raise ValueError("only constant single-instruction episodes are supported")
    instruction = row["tasks"][0]
    cameras = []
    for hand, side in enumerate(("left", "right")):
        key = f"observation.images.{side}_hand_{view}"
        prefix = f"videos/{key}"
        chunk, file = row[f"{prefix}/chunk_index"], row[f"{prefix}/file_index"]
        cameras.append(
            {
                "hand": hand,
                "key": key,
                "path": f"{group}/{prefix}/chunk-{chunk:03d}/file-{file:03d}.mp4",
                "offset": row[f"{prefix}/from_timestamp"],
            }
        )
        duration = row[f"{prefix}/to_timestamp"] - cameras[-1]["offset"]
        if abs(duration - row["length"] / 25) > 1e-3:
            raise ValueError("episode video duration disagrees with its frame count")
    return {
        "group": group,
        "episode_index": row["episode_index"],
        "data_path": (
            f"{group}/data/chunk-{row['data/chunk_index']:03d}/"
            f"file-{row['data/file_index']:03d}.parquet"
        ),
        "from_index": row["dataset_from_index"],
        "to_index": row["dataset_to_index"],
        "length": row["length"],
        "fps": 25,
        "instruction": instruction,
        "task_index": tasks[instruction],
        "cameras": cameras,
    }


def audit_episode(
    source: HiFiSource,
    index: int,
    *,
    trim_invalid_tail: bool = True,
    trim_invalid_black_head: bool = True,
    ensure_video: Callable[[str], object] | None = None,
) -> tuple[dict, np.ndarray]:
    record = source.records[index]
    episode = source[index]
    episode.validate()
    rows = source.rows(record)
    state = np.asarray(rows["observation.state"].to_pylist(), dtype=np.float32)
    action = np.asarray(rows["action"].to_pylist(), dtype=np.float32)
    # Audit the publisher's next-state convention; targets still come from the state stream.
    paired = episode.states.valid[:-1].all(-1) & episode.states.valid[1:].all(-1)
    if paired.any() and not np.allclose(action[:-1][paired], state[1:][paired], atol=2e-5):
        raise ValueError("publisher action != next measured state on valid paired frames")
    source_terminal = record.get("source_frame_offset", 0) + record["length"] == record.get(
        "source_length", record["length"]
    )
    if (
        source_terminal
        and episode.states.valid[-1].all()
        and not np.allclose(action[-1], state[-1], atol=2e-5)
    ):
        raise ValueError("publisher terminal action does not repeat the last state")
    # Trim only the suffix after the last fully valid paired-hand frame. Interior
    # failures remain invalid and are rejected by the normal validity threshold.
    valid = episode.states.valid
    good = np.flatnonzero(valid.all(-1))
    stop = int(good[-1] + 1) if len(good) else 0
    if not trim_invalid_tail:
        stop = len(valid)
    start = 0
    # A black image alone never removes a valid frame. Confirm each invalid
    # leading frame in both wrist streams; an entirely black active view is
    # sufficient to make that paired-hand observation unusable. A dark scene or
    # ordinary partial occlusion cannot satisfy this full-image maximum test.
    if trim_invalid_black_head and len(good) and good[0] > 0:
        if ensure_video is not None:
            for camera in record["cameras"]:
                ensure_video(camera["path"])
        for first in range(0, int(good[0]), 16):
            indices = np.arange(first, min(first + 16, int(good[0])), dtype=np.int64)
            black = np.zeros(len(indices), dtype=bool)
            for camera in episode.cameras:
                pixels = camera.read(indices)
                black |= pixels.max(axis=(1, 2, 3)) <= 2
            nonblack = np.flatnonzero(~black)
            start = first + (int(nonblack[0]) if len(nonblack) else len(indices))
            if len(nonblack):
                break
    retained = max(0, stop - start)
    valid = valid[start:stop]
    fingerprint = hashlib.sha256()
    fingerprint.update(episode.instruction.encode())
    fingerprint.update(episode.states.values[start:stop].tobytes())
    fingerprint.update(valid.tobytes())
    return {
        "valid_fraction": float(valid.mean()) if retained else 0.0,
        "fingerprint": fingerprint.hexdigest(),
        "audited_next_state_pairs": int(paired.sum()),
        "source_frames": len(episode.states.time),
        "retained_frames": retained,
        "trimmed_tail_frames": len(episode.states.time) - stop,
        "trimmed_head_frames": start,
        "black_head_max_rgb": 2,
    }, episode.states.values[start:stop, :, 9][valid].astype(np.float64)


def retained_record(record: dict, audit: dict) -> dict:
    """Restrict every stream to one contiguous span, retaining source coordinates."""
    retained = audit["retained_frames"]
    head = audit.get("trimmed_head_frames", 0)
    if retained < 2:
        raise ValueError("a retained episode needs at least two frames")
    return {
        **record,
        "source_length": record.get("source_length", record["length"]),
        "source_from_index": record.get("source_from_index", record["from_index"]),
        "source_to_index": record.get("source_to_index", record["to_index"]),
        "source_frame_offset": record.get("source_frame_offset", 0) + head,
        "from_index": record["from_index"] + head,
        "length": retained,
        "to_index": record["from_index"] + head + retained,
        "cameras": [{**c, "offset": c["offset"] + head / record["fps"]} for c in record["cameras"]],
        "audit": audit,
    }


def storage_bytes(root: Path) -> int:
    return sum(
        p.stat().st_size
        for area in ("raw", "tables")
        for p in (root / area).rglob("*")
        if p.is_file()
    )


class LimitedWriter(io.FileIO):
    """Reject a derivative write before it can exceed the preparation storage cap."""

    def __init__(self, path: Path, limit: int):
        super().__init__(path, "wb")
        self.limit = limit

    def write(self, data):
        if self.tell() + len(data) > self.limit:
            raise ValueError("catalog derivative exceeds the preparation storage budget")
        return super().write(data)


def repack_tables(
    root: Path, records: list[dict], revision: str, *, budget_bytes: int | None = None
) -> list[dict]:
    """Lossless Arrow repack: one episode per row group, one output file per source file.

    The originals have huge row groups. This small, checksummed derivative avoids
    whole-shard decompression on random access without a file per episode.
    """
    groups = defaultdict(list)
    for record in records:
        if "row_group" in record:
            raise ValueError("repacking expects original source records")
        groups[record["data_path"]].append(record)
    artifacts = []
    for name, group in sorted(groups.items()):
        source = HiFiSource.from_records(root / "raw", [dict(r) for r in group], revision=revision)
        path = local_path(root / "tables", name)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".parquet.tmp")
        remaining = budget_bytes - storage_bytes(root) if budget_bytes is not None else 2**63
        try:
            with LimitedWriter(temporary, remaining) as output:
                with pq.ParquetWriter(
                    output, source.rows(group[0]).schema, compression="zstd"
                ) as writer:
                    for row_group, record in enumerate(group):
                        rows = source.rows(source.records[row_group])
                        writer.write_table(rows, row_group_size=len(rows))
                        record["row_group"] = row_group
                output.flush()
                os.fsync(output.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        os.replace(temporary, path)
        with path.open("rb") as handle:
            checksum = hashlib.file_digest(handle, "sha256").hexdigest()
        artifacts.append(
            {"area": "tables", "path": name, "bytes": path.stat().st_size, "sha256": checksum}
        )
    return artifacts


def prepare(root: Path, config: PrepareConfig) -> dict:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".prepare.lock"), timeout=0):
        manifest_path = root / "manifest.json"
        if manifest_path.exists():
            existing = json.loads(manifest_path.read_text())
            if existing["preparation"] != asdict(config):
                raise ValueError("output already contains a different subset; use a new directory")
            for artifact in existing["artifacts"]:
                path = local_path(root / artifact.get("area", "raw"), artifact["path"])
                if not path.is_file() or path.stat().st_size != artifact["bytes"]:
                    raise ValueError(f"prepared artifact is missing or truncated: {path}")
            return existing
        info = HfApi().dataset_info(REPO_ID, revision=config.revision, files_metadata=True)
        files = {f.rfilename: f for f in info.siblings}
        fetched = set()
        resident = set()
        artifacts = []
        if config.streaming:
            marker = root / "preparation.json"
            if marker.exists():
                if json.loads(marker.read_text()) != asdict(config):
                    raise ValueError("output already contains a different subset")
            elif any(p.name != ".prepare.lock" for p in root.iterdir()):
                raise ValueError("streaming preparation requires an empty output directory")
            else:
                atomic_json(marker, asdict(config))

        def remote(name: str) -> RemoteFile:
            file = files[name]
            if not file.lfs or not file.lfs.sha256:
                raise ValueError(f"streaming requires a publisher SHA-256: {name}")
            return RemoteFile(
                hf_hub_url(REPO_ID, name, repo_type="dataset", revision=config.revision),
                file.size,
                file.lfs.sha256,
            )

        def fetch(name: str) -> Path:
            if name in fetched:
                return local_path(root / "raw", name)
            proposed = (resident if config.streaming else fetched) | {name}
            total = sum(files[p].size for p in proposed)
            if config.streaming:
                path = local_path(root / "raw", name)
                total = storage_bytes(root) + files[name].size
                if path.exists():
                    total -= path.stat().st_size
            if total > config.max_download_gb * 1e9:
                raise ValueError(f"download plan exceeds {config.max_download_gb:g} GB budget")
            fetched.add(name)
            resident.add(name)
            if config.streaming:
                path = local_path(root / "raw", name)
                path.parent.mkdir(parents=True, exist_ok=True)
                if files[name].lfs:
                    spec = remote(name)
                    if path.exists() and path.stat().st_size == spec.size:
                        with path.open("rb") as handle:
                            if hashlib.file_digest(handle, "sha256").hexdigest() == spec.sha256:
                                return path
                    # A replacement must fit alongside its existing final file until rename.
                    if storage_bytes(root) + spec.size > config.max_download_gb * 1e9:
                        raise ValueError("replacement download exceeds preparation budget")
                    partial = path.with_suffix(path.suffix + ".part")
                    try:
                        download(spec, partial)
                        os.replace(partial, path)
                    finally:
                        partial.unlink(missing_ok=True)
                    return path
                # Small git-backed metadata is fetched without a hidden Hub/Xet cache.
                url = hf_hub_url(REPO_ID, name, repo_type="dataset", revision=config.revision)
                content = read_metadata(url, files[name].size, files[name].blob_id)
                path.write_bytes(content)
                return path
            return Path(
                hf_hub_download(
                    REPO_ID,
                    name,
                    repo_type="dataset",
                    revision=config.revision,
                    local_dir=root / "raw",
                )
            )

        groups = sorted(
            name.removesuffix("/meta/info.json")
            for name in files
            if name.endswith("/meta/info.json")
        )
        groups = sorted(
            groups, key=lambda g: hashlib.sha256(f"{config.seed}/{g}".encode()).digest()
        )
        if len(groups) < 2:
            raise ValueError("at least two source shards are needed for a grouped holdout")
        validation_groups = set(groups[::10])  # split before episode filtering or windowing
        splits = config.group_splits or {
            g: "validation" if g in validation_groups else "train" for g in groups
        }
        if set(splits) != set(groups):
            raise ValueError("explicit group splits must cover exactly the pinned source inventory")
        hours = dict.fromkeys(sorted(set(splits.values())), 0.0)
        goals = {"train": config.train_hours, "validation": config.validation_hours}
        records, fingerprints, rejected = [], set(), Counter()
        grip_sum, grip_square_sum, grip_count = 0.0, 0.0, 0

        def release_originals():
            for name in resident:
                local_path(root / "raw", name).unlink()
            resident.clear()

        for group in groups:
            split = splits[group]
            if not config.full_corpus and hours[split] >= goals[split]:
                continue
            journal = root / "groups" / f"{digest(group)}.json"
            if config.streaming and journal.exists():
                saved = json.loads(journal.read_text())
                checksum = saved.pop("sha256")
                if checksum != digest(saved) or saved["group"] != group:
                    raise ValueError("preparation group journal checksum/identity mismatch")
                for artifact in saved["artifacts"]:
                    path = local_path(root / artifact["area"], artifact["path"])
                    with path.open("rb") as handle:
                        valid = hashlib.file_digest(handle, "sha256").hexdigest()
                    if valid != artifact["sha256"] or path.stat().st_size != artifact["bytes"]:
                        raise ValueError("resumed preparation artifact checksum/size mismatch")
                records.extend(saved["records"])
                artifacts.extend(saved["artifacts"])
                fingerprints.update(r["audit"]["fingerprint"] for r in saved["records"])
                rejected.update(saved["rejected"])
                hours = saved["hours"]
                grip_sum = saved["grip_sum"]
                grip_square_sum = saved["grip_square_sum"]
                grip_count = saved["grip_count"]
                fetched.update(saved["fetched"])
                for name in saved["fetched"]:
                    local_path(root / "raw", name).unlink(missing_ok=True)
                print(json.dumps({"stage": "restored_group", "group": group}), flush=True)
                continue
            rejected_before = rejected.copy()
            # Only this preparer owns the marked output directory. Discard uncommitted
            # derivatives from an interrupted group; verified raw downloads are reusable.
            if config.streaming:
                for path in local_path(root / "tables", group).rglob("*"):
                    if path.is_file():
                        path.unlink()
            shard_info = json.loads(fetch(f"{group}/meta/info.json").read_text())
            if shard_info["fps"] != 25:
                raise ValueError("unsupported source frame rate")
            modality = json.loads(fetch(f"{group}/meta/modality.json").read_text())
            validate_modality(modality)
            task_rows = pq.read_table(fetch(f"{group}/meta/tasks.parquet")).to_pylist()
            tasks = {row["task"]: row["task_index"] for row in task_rows}
            if len(tasks) != len(task_rows):
                raise ValueError("ambiguous shard-local task mapping")
            metadata = sorted(
                name
                for name in files
                if name.startswith(f"{group}/meta/episodes/") and name.endswith(".parquet")
            )
            candidates = []
            for name in metadata:
                for row in pq.read_table(fetch(name)).to_pylist():
                    if row["length"] < 2 or len(row["tasks"]) != 1:
                        rejected["short_or_variable_instruction"] += 1
                        continue
                    candidates.append(
                        {**episode_record(group, row, tasks, config.wrist_view), "split": split}
                    )
            selected_start = len(records)
            source = (
                HiFiSource.from_records(root / "raw", candidates, revision=config.revision)
                if candidates
                else None
            )
            for index, record in enumerate(candidates):
                if not config.full_corpus and hours[split] >= goals[split]:
                    break
                fetch(record["data_path"])
                audit, gripper = audit_episode(
                    source,
                    index,
                    trim_invalid_tail=config.trim_invalid_tail,
                    trim_invalid_black_head=config.trim_invalid_black_head,
                    ensure_video=fetch,
                )
                if (
                    audit["retained_frames"] < 2
                    or audit["retained_frames"] / 25 < config.minimum_seconds
                ):
                    rejected["too_short_after_trimming"] += 1
                    continue
                if audit["valid_fraction"] < config.min_valid_fraction:
                    rejected["validity"] += 1
                    continue
                if audit["fingerprint"] in fingerprints:
                    rejected["exact_duplicate_trajectory"] += 1
                    continue
                fingerprints.add(audit["fingerprint"])
                records.append(retained_record(record, audit))
                hours[split] += audit["retained_frames"] / 25 / 3600
                if split == "train":
                    grip_sum += gripper.sum()
                    grip_square_sum += (gripper**2).sum()
                    grip_count += len(gripper)
            if config.streaming:
                selected = records[selected_start:]
                # Repack before removing only the publisher files owned by this staging run.
                derived = repack_tables(
                    root, selected, config.revision, budget_bytes=int(config.max_download_gb * 1e9)
                )
                artifacts.extend(derived)
                journal.parent.mkdir(exist_ok=True)
                progress = {
                    "group": group,
                    "records": selected,
                    "artifacts": derived,
                    "hours": dict(hours),
                    "grip_sum": float(grip_sum),
                    "grip_square_sum": float(grip_square_sum),
                    "grip_count": grip_count,
                    "rejected": dict(rejected - rejected_before),
                    "fetched": sorted(resident),
                }
                atomic_json(journal, {**progress, "sha256": digest(progress)})
                release_originals()
            print(
                json.dumps(
                    {"stage": "selection", "group": group, "hours": hours, "episodes": len(records)}
                ),
                flush=True,
            )
            if not config.full_corpus and all(hours[s] >= goals[s] for s in goals):
                break
        if not config.full_corpus and not all(hours[s] >= goals[s] for s in goals):
            raise ValueError(f"insufficient eligible data for requested hours: {hours}")
        video_paths = sorted({c["path"] for r in records for c in r["cameras"]})
        planned = fetched | set(video_paths)
        total = sum(files[p].size for p in planned)
        if not config.streaming and total > config.max_download_gb * 1e9:
            raise ValueError(
                f"selected containers need {total / 1e9:.2f} GB, above download budget"
            )
        print(
            json.dumps({"stage": "download", "files": len(video_paths), "total_gb": total / 1e9}),
            flush=True,
        )
        for name in [] if config.streaming else video_paths:
            fetch(name)
            print(json.dumps({"downloaded": name}), flush=True)
        if not config.streaming:
            artifacts = repack_tables(root, records, config.revision)
        for name in sorted([] if config.streaming else fetched):
            path = local_path(root / "raw", name)
            with path.open("rb") as handle:
                checksum = hashlib.file_digest(handle, "sha256").hexdigest()
            lfs = files[name].lfs
            if path.stat().st_size != files[name].size or (lfs and checksum != lfs.sha256):
                raise ValueError(f"publisher checksum/size mismatch: {name}")
            artifacts.append({"path": name, "bytes": path.stat().st_size, "sha256": checksum})
        if not grip_count or not all(hours.values()):
            raise ValueError("selection requires eligible train and validation observations")
        mean = float(grip_sum / grip_count)
        std = float(np.sqrt(max(0, grip_square_sum / grip_count - mean**2)))
        normalizer = Normalizer(config.position_scale, mean, max(std, 1e-3))
        manifest = {
            "version": 1,
            "source": {"repo_id": REPO_ID, "revision": config.revision},
            "preparation": asdict(config),
            "episodes": records,
            "artifacts": artifacts,
            "normalizer": asdict(normalizer),
            "normalization_fit": {"split": "train", "valid_hand_samples": grip_count},
            "summary": {
                "selected_hours": hours,
                "selected_episodes": len(records),
                "download_bytes": total,
                "rejected": dict(rejected),
                "trimmed_episodes": sum(
                    r["audit"]["trimmed_tail_frames"] + r["audit"]["trimmed_head_frames"] > 0
                    for r in records
                ),
                "trimmed_frames": sum(
                    r["audit"]["trimmed_tail_frames"] + r["audit"]["trimmed_head_frames"]
                    for r in records
                ),
                "trimmed_head_frames": sum(r["audit"]["trimmed_head_frames"] for r in records),
                "split_unit": "source_shard_not_verified_scene_or_session",
            },
        }
        if config.streaming:
            manifest["remote_videos"] = {name: asdict(remote(name)) for name in video_paths}
            manifest["summary"]["resident_table_bytes"] = sum(a["bytes"] for a in artifacts)
            manifest["summary"]["remote_video_bytes"] = sum(files[p].size for p in video_paths)
        atomic_json(manifest_path, manifest)
        return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-hours", type=float, default=18)
    parser.add_argument("--validation-hours", type=float, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--minimum-seconds", type=float, default=0)
    parser.add_argument(
        "--no-trim-invalid-tail",
        dest="trim_invalid_tail",
        action="store_false",
        help="retain invalid terminal frames instead of removing the trailing invalid suffix",
    )
    parser.add_argument("--group-splits", type=Path, help="fixed group-to-split JSON mapping")
    parser.add_argument(
        "--no-trim-invalid-black-head",
        dest="trim_invalid_black_head",
        action="store_false",
        help="retain invalid leading frames even when a wrist image is entirely black",
    )
    parser.add_argument("--wrist-view", choices=("up", "down"), default="up")
    parser.add_argument("--max-download-gb", type=float, default=100)
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="retain audited state tables; stage videos on demand at training time",
    )
    parser.add_argument(
        "--full-corpus",
        action="store_true",
        help="select all eligible episodes, ignoring split-hour targets",
    )
    args = parser.parse_args()
    values = {k: v for k, v in vars(args).items() if k != "output"}
    if args.group_splits is not None:
        values["group_splits"] = json.loads(args.group_splits.read_text())
    config = PrepareConfig(**values)
    result = prepare(args.output, config)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
