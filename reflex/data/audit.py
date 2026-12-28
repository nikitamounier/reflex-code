"""Post-preparation integrity, label-blind duplication and normalization checks for HiFi."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .hifi import HiFiSource, local_path
from .identity import digest


def trajectory_digest(episode):
    """Exact canonical states/validity, deliberately excluding the instruction."""
    fingerprint = hashlib.sha256(b"canonical-physical-trajectory-v1\0")
    fingerprint.update(episode.states.values.tobytes())
    fingerprint.update(episode.states.valid.tobytes())
    return fingerprint.hexdigest()


def audit_catalog(path, splits, *, progress=None):
    """Read tables only. Report leakage rather than silently changing a frozen split.

    `progress(group, rows)` receives a compact result after each completed group.
    Table checksums are checked before physical reconstruction. This audit does
    not establish scene independence or detect near-duplicate trajectories.
    """
    path = Path(path)
    manifest = json.loads(path.read_text())
    if manifest["preparation"]["group_splits"] != splits:
        raise ValueError("catalog differs from the pre-filter source-group split")
    if manifest["normalization_fit"]["split"] != "train":
        raise ValueError("normalization was not fitted on training data")
    for artifact in manifest["artifacts"]:
        table = local_path(path.parent / artifact.get("area", "raw"), artifact["path"])
        with table.open("rb") as handle:
            checksum = hashlib.file_digest(handle, "sha256").hexdigest()
        if table.stat().st_size != artifact["bytes"] or checksum != artifact["sha256"]:
            raise ValueError(f"catalog table checksum mismatch: {artifact['path']}")
    groups = defaultdict(list)
    for record in manifest["episodes"]:
        if splits.get(record["group"]) != record["split"]:
            raise ValueError("episode crosses its frozen source-group partition")
        groups[record["group"]].append(record)
    fingerprints, collisions = {}, []
    duplicates = 0
    counts, hours, hand_samples = (
        Counter(),
        Counter(),
        defaultdict(lambda: np.zeros(2, dtype=np.int64)),
    )
    grip_count, grip_sum, grip_square = 0, 0.0, 0.0
    for group, records in groups.items():
        source = HiFiSource.from_records(
            path.parent / "raw", records, revision=manifest["source"]["revision"]
        )
        for index, record in enumerate(records):
            episode = source[index]
            episode.validate()
            checksum = trajectory_digest(episode)
            identifier = {"episode": episode.uid, "group": group, "split": record["split"]}
            previous = fingerprints.get(checksum)
            duplicates += previous is not None
            if previous is not None and previous["split"] != record["split"]:
                collisions.append(
                    {"fingerprint": checksum, "first": previous, "second": identifier}
                )
            fingerprints.setdefault(checksum, identifier)
            split = record["split"]
            counts[split] += 1
            hours[split] += record["length"] / record["fps"] / 3600
            hand_samples[split] += episode.states.valid.sum(0)
            if split == "train":
                grip = episode.states.values[..., 9][episode.states.valid].astype(np.float64)
                grip_count += len(grip)
                grip_sum += float(grip.sum())
                grip_square += float(np.square(grip).sum())
        if progress is not None:
            progress(group, dict(counts))
    if not grip_count or set(counts) != set(splits.values()):
        raise ValueError("audited corpus is missing training observations or an entire split")
    center = grip_sum / grip_count
    scale = max(float(np.sqrt(max(0, grip_square / grip_count - center**2))), 1e-3)
    normalizer = manifest["normalizer"]
    if (
        grip_count != manifest["normalization_fit"]["valid_hand_samples"]
        or not np.allclose(
            [center, scale],
            [normalizer["gripper_center"], normalizer["gripper_scale"]],
            atol=1e-10,
            rtol=1e-10,
        )
        or normalizer["position_scale"] != manifest["preparation"]["position_scale"]
    ):
        raise ValueError("train-only normalization does not reproduce the frozen normalizer")
    return {
        "version": 1,
        "manifest_sha256": digest(manifest),
        "splits_sha256": digest(splits),
        "episode_counts": dict(counts),
        "hours": dict(hours),
        "valid_hand_samples": {s: v.tolist() for s, v in hand_samples.items()},
        "groups_with_episodes": dict(Counter(splits[g] for g in groups)),
        "groups_without_episodes": sorted(set(splits) - groups.keys()),
        "label_blind_cross_split_duplicates": collisions,
        "label_blind_duplicate_episodes": duplicates,
        "normalization_verified": True,
        "tables_verified": len(manifest["artifacts"]),
        "passed": not collisions,
    }
