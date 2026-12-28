import hashlib
import json
import shutil
from dataclasses import replace
from types import SimpleNamespace
from urllib.parse import unquote

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from reflex.data.hifi import REVISION, HiFiSource, local_path
from reflex.data.prepare import PrepareConfig, audit_episode, episode_record, prepare
from reflex.data.video import VideoReader


@pytest.fixture
def hifi_files(tmp_path, episode):
    root = tmp_path / "publisher"
    records = []
    for shard in range(2):
        group = f"chunk-{shard:04d}/part-0000"
        base = root / group
        (base / "meta/episodes/chunk-000").mkdir(parents=True)
        (base / "data/chunk-000").mkdir(parents=True)
        (base / "meta/info.json").write_text(json.dumps({"fps": 25}))
        modality = {"state": {}}
        for side, offset in (("right", 0), ("left", 10)):
            modality["state"][f"{side}_eef_pose"] = {
                "start": offset,
                "end": offset + 9,
                "absolute": True,
                "rotation_type": "rotation_6d",
                "rotation_6d_layout": "first_two_rows",
                "original_key": "observation.state",
            }
            modality["state"][f"{side}_eef_gripper"] = {
                "start": offset + 9,
                "end": offset + 10,
                "absolute": True,
                "unit": "rad",
                "original_key": "observation.state",
            }
        (base / "meta/modality.json").write_text(json.dumps(modality))
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {"task": "move the object", "task_index": 0},
                    {"task": "open the container", "task_index": 1},
                ]
            ),
            base / "meta/tasks.parquet",
        )
        metadata, rows = [], []
        for index in range(2):
            n = 100
            task = ["move the object", "open the container"][index]
            source_values = episode.states.values[:n, ::-1, :10].copy()
            source_values[..., 0] += shard * 100 + index * 10
            source_values[..., 9] += shard  # verify fitting doesn't mix validation
            source_values = source_values.reshape(n, 20)
            for frame in range(n):
                rows.append(
                    {
                        "index": index * n + frame,
                        "episode_index": index,
                        "frame_index": frame,
                        "timestamp": np.float32(frame / 25).item(),
                        "task_index": index,
                        "observation.state": source_values[frame].tolist(),
                        "observation.state_valid": [True] * 20,
                        "valid.frame": True,
                        "action": source_values[min(frame + 1, n - 1)].tolist(),
                    }
                )
            meta = {
                "episode_index": index,
                "length": n,
                "tasks": [task],
                "dataset_from_index": index * n,
                "dataset_to_index": (index + 1) * n,
                "data/chunk_index": 0,
                "data/file_index": 0,
            }
            for side in ("left", "right"):
                prefix = f"videos/observation.images.{side}_hand_up"
                meta.update(
                    {
                        f"{prefix}/chunk_index": 0,
                        f"{prefix}/file_index": 0,
                        f"{prefix}/from_timestamp": index * 4.0,
                        f"{prefix}/to_timestamp": (index + 1) * 4.0,
                    }
                )
            metadata.append(meta)
            record = episode_record(
                group, meta, {"move the object": 0, "open the container": 1}, "up"
            )
            records.append({**record, "split": "train" if shard == 0 else "validation"})
        pq.write_table(pa.Table.from_pylist(rows), base / "data/chunk-000/file-000.parquet")
        pq.write_table(
            pa.Table.from_pylist(metadata), base / "meta/episodes/chunk-000/file-000.parquet"
        )
        for hand, side in enumerate(("left", "right")):
            path = base / f"videos/observation.images.{side}_hand_up/chunk-000/file-000.mp4"
            path.parent.mkdir(parents=True)
            with av.open(str(path), "w") as container:
                stream = container.add_stream("libx264", rate=25)
                stream.width, stream.height, stream.pix_fmt = 32, 32, "yuv420p"
                stream.options = {"crf": "0", "preset": "ultrafast"}
                for frame_index in range(200):
                    array = np.full((32, 32, 3), frame_index + hand * 10, np.uint8)
                    frame = av.VideoFrame.from_ndarray(array, format="rgb24")
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
    return root, records


def test_hifi_hand_order_future_state_not_next_state_and_video_offsets(hifi_files):
    root, records = hifi_files
    source = HiFiSource.from_records(root, records)
    first, second = source[0], source[1]
    np.testing.assert_allclose(first.states.values[0, :, 0], [0, 1])
    np.testing.assert_allclose(first.targets.values[0, :, 0], [0, 1])
    assert not first.states.values[..., 10:].any()
    np.testing.assert_array_equal(first.states.time, np.arange(100) / 25)
    assert second.instruction == "open the container"
    indices = np.array([0, 5, 2, 5])
    decoded = second.cameras[1].read(indices).mean((1, 2, 3))
    np.testing.assert_allclose(decoded, [110, 115, 112, 115], atol=1)
    assert audit_episode(source, 0)[0]["audited_next_state_pairs"] == 99
    with pytest.raises(ValueError, match="episode boundary"):
        second.cameras[0].read(np.array([100]))
    path = second.cameras[0].read.path
    with pytest.raises(ValueError, match="alignment error"):
        VideoReader(path, 4.02, 100, 25)(np.array([0]))


def test_hifi_masking_is_whole_hand_and_valid_frame(hifi_files):
    root, records = hifi_files
    path = root / records[0]["data_path"]
    rows = pq.read_table(path).to_pylist()
    rows[1]["observation.state_valid"][0] = False  # source-right -> canonical-right
    rows[2]["valid.frame"] = False
    rows[3]["observation.state"][13:19] = [0] * 6  # degenerate source-left rotation
    pq.write_table(pa.Table.from_pylist(rows), path)
    episode = HiFiSource.from_records(root, records)[0]
    assert episode.states.valid[1:4].tolist() == [[True, False], [False, False], [False, True]]
    assert (episode.states.values[~episode.states.valid] == 0).all()
    assert not episode.cameras[0].valid[2]


def test_hifi_rejects_temporal_and_instruction_misalignment(hifi_files):
    root, records = hifi_files
    record = {**records[0], "task_index": 99}
    with pytest.raises(ValueError, match="instruction"):
        HiFiSource.from_records(root, [record])[0]
    path = root / record["data_path"]
    rows = pq.read_table(path).to_pylist()
    rows[4]["timestamp"] += 0.02
    pq.write_table(pa.Table.from_pylist(rows), path)
    with pytest.raises(ValueError, match="timestamps"):
        HiFiSource.from_records(root, records)[0]
    with pytest.raises(ValueError, match="crosses"):
        HiFiSource.from_records(root, [records[0], {**records[1], "split": "validation"}])


def test_prepare_grouped_pinned_subset_checksums_train_only_stats_and_resume(
    hifi_files, tmp_path, monkeypatch
):
    root, _ = hifi_files
    siblings = [
        SimpleNamespace(
            rfilename=p.relative_to(root).as_posix(),
            size=p.stat().st_size,
            lfs=SimpleNamespace(sha256=hashlib.sha256(p.read_bytes()).hexdigest()),
        )
        for p in root.rglob("*")
        if p.is_file()
    ]

    class Hub:
        def dataset_info(self, repo, *, revision, files_metadata):
            assert revision == REVISION
            return SimpleNamespace(siblings=siblings)

    def download(repo, name, *, revision, repo_type, local_dir):
        destination = local_path(local_dir, name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, destination)
        return str(destination)

    monkeypatch.setattr("reflex.data.prepare.HfApi", Hub)
    monkeypatch.setattr("reflex.data.prepare.hf_hub_download", download)
    config = PrepareConfig(train_hours=0.001, validation_hours=0.001, minimum_seconds=1)
    output = tmp_path / "prepared"
    result = prepare(output, config)
    train = HiFiSource(output / "manifest.json", "train")
    validation = HiFiSource(output / "manifest.json", "validation")
    assert train[0].group != validation[0].group
    gripper = train[0].states.values[..., 9]
    assert train.normalizer.gripper_center == pytest.approx(gripper.mean())
    assert train.normalizer.gripper_scale == pytest.approx(gripper.std())
    assert result == prepare(output, config)
    assert all(
        a["sha256"]
        == hashlib.sha256((output / a.get("area", "raw") / a["path"]).read_bytes()).hexdigest()
        for a in result["artifacts"]
    )
    with pytest.raises(ValueError, match="different subset"):
        prepare(output, replace(config, wrist_view="down"))
    with pytest.raises(ValueError, match="budget"):
        prepare(tmp_path / "budget", replace(config, max_download_gb=1e-9))


def test_manifest_paths_cannot_escape_dataset(tmp_path):
    for value in ("/etc/passwd", "../../elsewhere", ""):
        with pytest.raises(ValueError):
            local_path(tmp_path, value)


@pytest.fixture
def streaming_manifest(hifi_files, tmp_path, monkeypatch):
    root, _ = hifi_files
    siblings = [
        SimpleNamespace(
            rfilename=p.relative_to(root).as_posix(),
            size=p.stat().st_size,
            lfs=SimpleNamespace(sha256=hashlib.sha256(p.read_bytes()).hexdigest()),
        )
        for p in root.rglob("*")
        if p.is_file()
    ]
    monkeypatch.setattr(
        "reflex.data.prepare.HfApi",
        lambda: SimpleNamespace(dataset_info=lambda *a, **kw: SimpleNamespace(siblings=siblings)),
    )
    calls = []

    def fetch(file, destination, **kwargs):
        name = unquote(file.url.split(f"/resolve/{REVISION}/", 1)[1])
        calls.append(name)
        shutil.copyfile(root / name, destination)

    monkeypatch.setattr("reflex.data.prepare.download", fetch)
    monkeypatch.setattr("reflex.data.cache.download", fetch)
    config = PrepareConfig(streaming=True, full_corpus=True, minimum_seconds=1)
    output = tmp_path / "streaming"
    result = prepare(output, config)
    assert result["summary"]["selected_episodes"] == 4
    assert not any(name.endswith(".mp4") for name in calls)
    assert not list((output / "raw").rglob("*.parquet"))
    assert len(result["remote_videos"]) == 4
    assert result == prepare(output, config)
    assert all(
        (output / a["area"] / a["path"]).stat().st_size == a["bytes"] for a in result["artifacts"]
    )
    return output / "manifest.json", result, calls


def test_streaming_catalog_local_index_and_lazily_cached_video(streaming_manifest, tmp_path):
    from reflex.data.cache import FileCache

    path, result, calls = streaming_manifest
    with pytest.raises(ValueError, match="requires"):
        HiFiSource(path, "train")
    source = HiFiSource(path, "train", cache=FileCache(tmp_path / "cache", 1_000_000))
    episode = source[1]
    assert not any(name.endswith(".mp4") for name in calls)
    pixels = episode.cameras[0].read(np.array([0, 5]))
    np.testing.assert_allclose(pixels.mean((1, 2, 3)), [100, 105], atol=1)
    assert len([name for name in calls if name.endswith(".mp4")]) == 1
    assert source.dependencies(1)[0].sha256


def test_preparation_recovery_reuses_verified_group_journals(streaming_manifest):
    path, original, calls = streaming_manifest
    calls.clear()
    path.unlink()  # failure after the final durable group, before manifest publication
    recovered = prepare(path.parent, PrepareConfig(**original["preparation"]))
    assert recovered == original
    assert not calls
    path.unlink()
    journal = next((path.parent / "groups").glob("*.json"))
    values = json.loads(journal.read_text())
    values["grip_count"] += 1
    journal.write_text(json.dumps(values))
    with pytest.raises(ValueError, match="journal checksum"):
        prepare(path.parent, PrepareConfig(**original["preparation"]))


@pytest.mark.parametrize("workers", [0, 1])
def test_streaming_loader_full_batches_cursor_resume_and_validation(
    streaming_manifest, encoder, data_config, window_config, tmp_path, workers
):
    import torch

    from reflex.data.cache import FileCache
    from reflex.data.loader import LoaderConfig, PolicyLoader
    from reflex.data.staging import BlockSchedule, Staging, StorageConfig

    path, _, _ = streaming_manifest
    cache = FileCache(tmp_path / "cache", 1_000_000)
    train, validation = (HiFiSource(path, split, cache=cache) for split in ("train", "validation"))
    storage = StorageConfig(cache_gb=0.001, block_gb=0.0002, shuffle_groups=1)
    config = LoaderConfig(
        window=window_config,
        batch_size=3,
        workers=workers,
        prefetch_batches=0,
        validation_batches=1,
        storage=storage,
    )
    loader = PolicyLoader(
        train,
        validation,
        data_config.model,
        train.normalizer,
        encoder,
        config,
        seed=7,
        index_root=tmp_path / "index",
    )
    loader.staging = Staging(
        cache, BlockSchedule([train.dependencies(i) for i, _ in loader.train.index], storage, 7)
    )
    stream = loader.training_batches(consumed=0)
    try:
        next(stream)
        next(stream)
        expected = [next(stream), next(stream)]
    finally:
        stream.close()
    stream = loader.training_batches(consumed=6)
    try:
        for reference in expected:
            actual = next(stream)
            assert len(actual.targets) == 3
            torch.testing.assert_close(reference.targets, actual.targets, atol=0, rtol=0)
            torch.testing.assert_close(
                reference.history.images, actual.history.images, atol=0, rtol=0
            )
    finally:
        stream.close()
    assert len(loader.validation_batches()[0].targets) == 3


def test_repack_enforces_budget_before_writing(hifi_files, tmp_path):
    from reflex.data.prepare import repack_tables, storage_bytes

    root, records = hifi_files
    destination = tmp_path / "bounded"
    shutil.copytree(root, destination / "raw")
    before = storage_bytes(destination)
    with pytest.raises(ValueError, match="budget"):
        repack_tables(destination, records, REVISION, budget_bytes=before + 10)
    assert storage_bytes(destination) == before


def test_streaming_factory_and_offline_index_cli(
    streaming_manifest, encoder, data_config, window_config, tmp_path, monkeypatch, capsys
):
    from dataclasses import asdict

    from reflex.data.index import main
    from reflex.data.loader import LoaderConfig, from_manifest
    from reflex.data.staging import StorageConfig

    path, _, calls = streaming_manifest
    loader_config = LoaderConfig(
        window=window_config, workers=0, storage=StorageConfig(cache_gb=0.001, block_gb=0.0002)
    )
    model_path, loader_path = tmp_path / "model.json", tmp_path / "loader.json"
    model_path.write_text(json.dumps(data_config.to_dict()))
    loader_path.write_text(json.dumps(asdict(loader_config)))
    monkeypatch.setattr(
        "sys.argv",
        [
            "index",
            "--manifest",
            str(path),
            "--config",
            str(model_path),
            "--data-config",
            str(loader_path),
            "--prefill-blocks",
            "1",
        ],
    )
    main()
    assert '"prefilled_windows"' in capsys.readouterr().out
    assert any(name.endswith(".mp4") for name in calls)
    monkeypatch.setattr(
        "reflex.data.loader.BatchEncoder.from_pretrained", lambda *args, **kwargs: encoder
    )
    loader = from_manifest(path, data_config.model, loader_config, device="cpu", seed=0)
    assert loader.staging is not None
    assert loader.provenance["pipeline_version"] >= 5


def test_post_preparation_audit_checks_normalization_and_label_blind_leakage(
    streaming_manifest, monkeypatch
):
    from reflex.data.audit import audit_catalog, trajectory_digest

    path, manifest, _ = streaming_manifest
    splits = {r["group"]: r["split"] for r in manifest["episodes"]}
    manifest["preparation"]["group_splits"] = splits
    path.write_text(json.dumps(manifest))
    original = audit_catalog(path, splits)
    assert original["passed"] and original["normalization_verified"]
    source = HiFiSource.from_records(path.parent / "raw", manifest["episodes"])
    episode = source[0]
    assert trajectory_digest(episode) == trajectory_digest(
        replace(episode, instruction="changed label")
    )
    get = HiFiSource.__getitem__
    training = next(source[i] for i, r in enumerate(source.records) if r["split"] == "train")

    def repeated(self, index):
        value = get(self, index)
        if self.records[index]["split"] != "train":
            value = replace(value, states=training.states, instruction="changed label")
        return value

    monkeypatch.setattr(HiFiSource, "__getitem__", repeated)
    leaked = audit_catalog(path, splits)
    assert not leaked["passed"] and leaked["label_blind_cross_split_duplicates"]
    manifest["normalizer"]["gripper_center"] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="normalization"):
        audit_catalog(path, splits)


@pytest.mark.parametrize("failure", ["frame", "state", "rotation", "finite"])
def test_terminal_invalid_suffix_is_cropped_without_shifting_video_or_targets(
    hifi_files, tmp_path, failure
):
    from reflex.data.prepare import repack_tables, retained_record

    root, records = hifi_files
    record = records[1]  # nonzero offset in both the publisher table and videos
    path = root / record["data_path"]
    rows = pq.read_table(path).to_pylist()
    for row in rows[-3:]:
        if failure == "frame":
            row["valid.frame"] = False
        elif failure == "state":
            row["observation.state_valid"][0] = False
        elif failure == "rotation":
            row["observation.state"][3:9] = [0] * 6
        else:
            row["observation.state"][0] = float("nan")
    pq.write_table(pa.Table.from_pylist(rows), path)
    source = HiFiSource.from_records(root, records)
    audit, gripper = audit_episode(source, 1)
    assert audit["retained_frames"] == 97 and audit["trimmed_tail_frames"] == 3
    assert audit["valid_fraction"] == 1 and len(gripper) == 194
    assert audit_episode(source, 1, trim_invalid_tail=False)[0]["retained_frames"] == 100
    trimmed = retained_record(record, audit)
    assert trimmed["from_index"] == 100 and trimmed["to_index"] == 197
    assert trimmed["source_length"] == 100 and trimmed["source_to_index"] == 200
    assert trimmed["cameras"] == record["cameras"]
    output = tmp_path / "cropped"
    shutil.copytree(root, output / "raw")
    repack_tables(output, [trimmed], REVISION)
    repaired = HiFiSource.from_records(output / "raw", [trimmed])
    episode = repaired[0]
    assert len(episode.states.time) == len(episode.targets.time) == 97
    assert all(len(c.time) == 97 for c in episode.cameras)
    assert episode.states.valid.all() and episode.targets.valid.all()
    # Re-auditing the derivative must not impose the publisher's terminal-repeat
    # convention on this newly cropped terminal frame (its action points beyond it).
    assert audit_episode(repaired, 0)[0]["trimmed_tail_frames"] == 0
    for camera in episode.cameras:
        pixels = camera.read(np.array([0, 96])).mean((1, 2, 3))
        np.testing.assert_allclose(pixels, [100 + camera.hand * 10, 196 + camera.hand * 10], atol=1)
        with pytest.raises(ValueError, match="episode boundary"):
            camera.read(np.array([97]))


def test_preparation_includes_short_cropped_episodes_and_rejects_internal_invalid_frames(
    hifi_files, tmp_path, monkeypatch
):
    root, records = hifi_files
    # One repairable training episode, one internal failure. Validation remains valid.
    path = root / records[0]["data_path"]
    rows = pq.read_table(path).to_pylist()
    rows[99]["valid.frame"] = False
    rows[150]["valid.frame"] = False
    pq.write_table(pa.Table.from_pylist(rows), path)
    siblings = [
        SimpleNamespace(
            rfilename=p.relative_to(root).as_posix(),
            size=p.stat().st_size,
            lfs=SimpleNamespace(sha256=hashlib.sha256(p.read_bytes()).hexdigest()),
        )
        for p in root.rglob("*")
        if p.is_file()
    ]
    monkeypatch.setattr(
        "reflex.data.prepare.HfApi",
        lambda: SimpleNamespace(dataset_info=lambda *a, **kw: SimpleNamespace(siblings=siblings)),
    )

    def fetch(repo, name, *, revision, repo_type, local_dir):
        destination = local_path(local_dir, name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, destination)
        return str(destination)

    monkeypatch.setattr("reflex.data.prepare.hf_hub_download", fetch)
    config = PrepareConfig(full_corpus=True)
    assert config.minimum_seconds == 0 and config.trim_invalid_tail
    output = tmp_path / "all-lengths"
    manifest = prepare(output, config)
    assert manifest["summary"]["selected_episodes"] == 3
    assert manifest["summary"]["trimmed_episodes"] == manifest["summary"]["trimmed_frames"] == 1
    assert manifest["summary"]["rejected"]["validity"] == 1
    train = HiFiSource(output / "manifest.json", "train")
    assert len(train) == 1 and len(train[0].states.time) == 99 and train[0].states.valid.all()
    assert manifest["normalization_fit"]["valid_hand_samples"] == 198
    assert train.normalizer.gripper_center == pytest.approx(train[0].states.values[..., 9].mean())


@pytest.mark.parametrize("good_frames", [0, 1])
def test_trimming_rejects_a_prefix_too_short_for_a_physical_stream(hifi_files, good_frames):
    from reflex.data.prepare import retained_record

    root, records = hifi_files
    path = root / records[0]["data_path"]
    rows = pq.read_table(path).to_pylist()
    for row in rows[good_frames:100]:
        row["valid.frame"] = False
    pq.write_table(pa.Table.from_pylist(rows), path)
    audit, gripper = audit_episode(HiFiSource.from_records(root, records), 0)
    assert audit["retained_frames"] == good_frames
    with pytest.raises(ValueError, match="at least two frames"):
        retained_record(records[0], audit)
    assert len(gripper) == good_frames * 2


@pytest.mark.parametrize("black_hand", [0, 1])
def test_black_invalid_head_and_tail_keep_source_video_and_target_alignment(
    hifi_files, tmp_path, black_hand
):
    from reflex.data.prepare import repack_tables, retained_record

    root, records = hifi_files
    record = records[1]
    path = root / record["data_path"]
    rows = pq.read_table(path).to_pylist()
    for row in rows[100:103] + rows[198:200]:
        row["valid.frame"] = False
    pq.write_table(pa.Table.from_pylist(rows), path)
    # Only one wrist is missing. The opposite wrist remains a real image.
    video = root / record["cameras"][black_hand]["path"]
    with av.open(str(video), "w") as container:
        stream = container.add_stream("libx264", rate=25)
        stream.width, stream.height, stream.pix_fmt = 32, 32, "yuv420p"
        stream.options = {"crf": "0", "preset": "ultrafast"}
        for index in range(200):
            value = 0 if 100 <= index < 103 else index + black_hand * 10
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), value, np.uint8), "rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    source = HiFiSource.from_records(root, records)
    original = source[1]
    audit, gripper = audit_episode(source, 1)
    assert audit["trimmed_head_frames"] == 3 and audit["trimmed_tail_frames"] == 2
    assert audit["retained_frames"] == 95 and audit["valid_fraction"] == 1
    assert len(gripper) == 190
    trimmed = retained_record(record, audit)
    assert trimmed["from_index"] == 103 and trimmed["to_index"] == 198
    assert trimmed["source_frame_offset"] == 3 and trimmed["source_from_index"] == 100
    assert trimmed["source_to_index"] == 200 and trimmed["source_length"] == 100
    assert [c["offset"] for c in trimmed["cameras"]] == [4.12, 4.12]
    output = tmp_path / "cropped-head-tail"
    shutil.copytree(root, output / "raw")
    repack_tables(output, [trimmed], REVISION)
    repaired = HiFiSource.from_records(output / "raw", [trimmed])
    episode = repaired[0]
    episode.validate()
    np.testing.assert_allclose(episode.states.time, np.arange(95) / 25)
    np.testing.assert_array_equal(episode.states.values, original.states.values[3:98])
    np.testing.assert_array_equal(episode.targets.values, original.targets.values[3:98])
    assert episode.states.valid.all() and episode.targets.valid.all()
    assert audit_episode(repaired, 0)[0]["trimmed_head_frames"] == 0
    assert retained_record(trimmed, audit_episode(repaired, 0)[0])["cameras"] == trimmed["cameras"]
    for camera in episode.cameras:
        np.testing.assert_allclose(
            camera.read(np.array([0, 94])).mean((1, 2, 3)),
            [103 + camera.hand * 10, 197 + camera.hand * 10],
            atol=1,
        )
        with pytest.raises(ValueError, match="episode boundary"):
            camera.read(np.array([95]))


def test_black_head_policy_does_not_remove_valid_black_or_nonblack_invalid_frames(hifi_files):
    root, records = hifi_files
    source = HiFiSource.from_records(root, records)
    # First valid frame is black in the left camera; valid data must remain.
    assert audit_episode(source, 0)[0]["trimmed_head_frames"] == 0
    path = root / records[0]["data_path"]
    rows = pq.read_table(path).to_pylist()
    # Original frames 0..2 are nearly black; frame 3 is not. Stop at frame 3,
    # leaving its invalid flag intact for the strict preparation rejection.
    for row in rows[:5]:
        row["valid.frame"] = False
    pq.write_table(pa.Table.from_pylist(rows), path)
    source = HiFiSource.from_records(root, records)
    audit, _ = audit_episode(source, 0)
    assert audit["trimmed_head_frames"] == 3 and audit["valid_fraction"] < 1
    assert audit_episode(source, 0, trim_invalid_black_head=False)[0]["trimmed_head_frames"] == 0
    # A nonblack invalid head cannot be repaired at all.
    rows[100]["valid.frame"] = False
    pq.write_table(pa.Table.from_pylist(rows), path)
    audit, _ = audit_episode(HiFiSource.from_records(root, records), 1)
    assert audit["trimmed_head_frames"] == 0 and audit["valid_fraction"] < 1
