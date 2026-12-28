"""HiFi-UMI/LeRobot-v3 adapter. All publisher-specific conventions live here."""

import hashlib
import json
import re
from collections import OrderedDict
from pathlib import Path, PurePosixPath

import numpy as np
import pyarrow.parquet as pq

from .cache import FileCache, RemoteFile
from .episode import Camera, Episode, StateStream, TargetStream
from .geometry import Normalizer, rotation_from_rows
from .video import CachedVideoReader, VideoReader

REPO_ID = "simple-world-lab/HiFi-UMI-2K"
REVISION = "a53b7b5784afdd50b2fda9195c9f724ef75ffdaf"
CONVERSION_VERSION = 2


def validate_modality(modality: dict) -> None:
    for side, offset in (("right", 0), ("left", 10)):
        pose = modality["state"][f"{side}_eef_pose"]
        gripper = modality["state"][f"{side}_eef_gripper"]
        expected_pose = {
            "start": offset,
            "end": offset + 9,
            "absolute": True,
            "rotation_type": "rotation_6d",
            "rotation_6d_layout": "first_two_rows",
            "original_key": "observation.state",
        }
        expected_gripper = {
            "start": offset + 9,
            "end": offset + 10,
            "absolute": True,
            "unit": "rad",
            "original_key": "observation.state",
        }
        if any(pose.get(k) != v for k, v in expected_pose.items()) or any(
            gripper.get(k) != v for k, v in expected_gripper.items()
        ):
            raise ValueError("unrecognized publisher pose/gripper layout or units")


def local_path(root: Path, relative: str) -> Path:
    name = PurePosixPath(relative)
    if name.is_absolute() or not name.parts or ".." in name.parts:
        raise ValueError(f"expected a relative artifact path: {relative}")
    path = root.joinpath(*name.parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("artifact escapes the dataset directory")
    return path


def digest(value: dict) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


class HiFiSource:
    """Local-only, lazy episode access. No downloads, sampling, or training-phase branches.

    Metadata chooses the subset; concatenated video offsets are explicit in each record.
    The bounded Arrow cache is private to each data-loader worker.
    """

    def __init__(self, manifest: str | Path, split: str, *, cache: FileCache | None = None):
        path = Path(manifest)
        values = json.loads(path.read_text())
        self._initialize(path.parent / "raw", values, split)
        self.cache = cache
        if self.remote_files and cache is None:
            raise ValueError("a streaming manifest requires a compressed-file cache")

    @classmethod
    def from_records(cls, root: Path, records: list[dict], *, revision: str = REVISION):
        """Preparation/testing boundary before a finalized manifest exists."""
        instance = cls.__new__(cls)
        instance._initialize(
            root,
            {
                "version": 1,
                "source": {"repo_id": REPO_ID, "revision": revision},
                "episodes": records,
            },
            None,
        )
        return instance

    def _initialize(self, root: Path, manifest: dict, split: str | None):
        source = manifest["source"]
        if (
            manifest["version"] != 1
            or source["repo_id"] != REPO_ID
            or not re.fullmatch(r"[a-f0-9]{40}", source["revision"])
        ):
            raise ValueError("unsupported or unpinned HiFi manifest")
        records = manifest["episodes"]
        identifiers = [(r["group"], r["episode_index"]) for r in records]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("duplicate source episodes")
        groups = {}
        for record in records:
            group, partition = record["group"], record["split"]
            if group in groups and groups[group] != partition:
                raise ValueError("a source shard crosses the train/validation split")
            groups[group] = partition
            if record["fps"] != 25 or record["length"] < 2:
                raise ValueError("unsupported HiFi frame rate/episode length")
            frame_offset = record.get("source_frame_offset", 0)
            if (
                type(frame_offset) is not int
                or frame_offset < 0
                or frame_offset + record["length"] > record.get("source_length", record["length"])
                or record["to_index"] - record["from_index"] != record["length"]
                or record["from_index"] - record.get("source_from_index", record["from_index"])
                != frame_offset
            ):
                raise ValueError("invalid retained source-frame bounds")
        self.root, self.manifest = Path(root), manifest
        self.records = [r for r in records if split is None or r["split"] == split]
        if not self.records:
            raise ValueError(f"manifest has no episodes for split {split}")
        self.split = split
        self.cache = None
        self.remote_files = {
            name: RemoteFile(**spec) for name, spec in manifest.get("remote_videos", {}).items()
        }
        self._cache = OrderedDict()
        self._files = OrderedDict()

    def __getstate__(self):
        return {**self.__dict__, "_cache": OrderedDict(), "_files": OrderedDict()}

    def _table(self, path: str, row_group: int | None = None):
        key = (path, row_group)
        if key not in self._cache:
            if row_group is None:
                table = pq.read_table(local_path(self.root, path))
            else:
                if path not in self._files:
                    self._files[path] = pq.ParquetFile(
                        local_path(self.root.parent / "tables", path)
                    )
                    if len(self._files) > 2:
                        self._files.popitem(last=False)[1].close()
                self._files.move_to_end(path)
                table = self._files[path].read_row_group(row_group)
            self._cache[key] = table
            if len(self._cache) > 2:
                self._cache.popitem(last=False)
        self._cache.move_to_end(key)
        return self._cache[key]

    def rows(self, record: dict):
        table = self._table(record["data_path"], record.get("row_group"))
        offset = record["from_index"] - table["index"][0].as_py()
        if offset < 0 or offset + record["length"] > len(table):
            raise ValueError("episode crosses a data-file boundary or has incorrect metadata")
        rows = table.slice(offset, record["length"])
        if (
            not np.array_equal(
                rows["index"].to_numpy(), np.arange(record["from_index"], record["to_index"])
            )
            or not (rows["episode_index"].to_numpy() == record["episode_index"]).all()
            or not np.array_equal(
                rows["frame_index"].to_numpy(),
                record.get("source_frame_offset", 0) + np.arange(len(rows)),
            )
        ):
            raise ValueError("episode/data index alignment mismatch")
        return rows

    def __len__(self):
        return len(self.records)

    def dependencies(self, index: int) -> tuple[RemoteFile, ...]:
        return tuple(self.remote_files[c["path"]] for c in self.records[index]["cameras"])

    def _reader(self, camera: dict, frames: int, fps: float):
        if self.cache is not None and camera["path"] in self.remote_files:
            return CachedVideoReader(
                self.cache, self.remote_files[camera["path"]], camera["offset"], frames, fps
            )
        return VideoReader(local_path(self.root, camera["path"]), camera["offset"], frames, fps)

    def __getitem__(self, index: int) -> Episode:
        record = self.records[index]
        rows = self.rows(record)
        n, fps = len(rows), record["fps"]
        time = np.arange(n, dtype=np.float64) / fps
        # Recover the CFR export clock after checking the rounded stored timestamps.
        source_time = time + record.get("source_frame_offset", 0) / fps
        if not np.allclose(rows["timestamp"].to_numpy(), source_time, atol=1e-5, rtol=1e-6):
            raise ValueError("stored timestamps do not match the declared CFR frame clock")
        if not (rows["task_index"].to_numpy() == record["task_index"]).all():
            raise ValueError("episode instruction is not constant or task mapping is misaligned")
        values = np.asarray(rows["observation.state"].to_pylist(), dtype=np.float32)
        present = np.asarray(rows["observation.state_valid"].to_pylist(), dtype=bool)
        frame_valid = rows["valid.frame"].to_numpy().astype(bool)
        if values.shape != (n, 20) or present.shape != (n, 20):
            raise ValueError("expected HiFi right-then-left 20D Cartesian states")
        values = values.reshape(n, 2, 10)[:, ::-1].copy()  # canonical left, right
        valid = present.reshape(n, 2, 10)[:, ::-1].all(-1)
        valid &= frame_valid[:, None] & np.isfinite(values).all(-1)
        rotation, rotation_valid = rotation_from_rows(values[..., 3:9])
        valid &= rotation_valid
        values[..., 3:9] = rotation[..., :2, :].reshape(n, 2, 6)
        values = np.where(valid[..., None], values, 0).astype(np.float32)
        states = np.pad(values, ((0, 0), (0, 0), (0, 5)))  # no fabricated UMI joints
        packet = np.arange(n, dtype=np.int64)
        cameras = tuple(
            Camera(
                c["hand"],
                time,
                time,
                packet,
                frame_valid,
                self._reader(c, n, fps),
            )
            for c in record["cameras"]
        )
        return Episode(
            f"{self.manifest['source']['revision']}/{record['group']}/{record['episode_index']}",
            record["group"],
            record["instruction"],
            StateStream(time, time, packet, states, valid),
            TargetStream(time, values, valid),
            cameras,
        )

    @property
    def normalizer(self) -> Normalizer:
        return Normalizer(**self.manifest["normalizer"])

    @property
    def provenance(self) -> dict:
        return {
            "adapter": "hifi",
            "conversion_version": CONVERSION_VERSION,
            "manifest_sha256": digest(self.manifest),
            "split": self.split,
            "source": self.manifest["source"],
            "targets": "future_measured_state",
            "rotation": "first_two_rows",
            "gripper": "opening_angle_radians",
            "frame": "recording_world",
        }
