import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from reflex.data.geometry import Normalizer
from reflex.data.loader import LoaderConfig, PolicyLoader
from reflex.model import Reflex
from reflex.trainer import Trainer
from train import run


def test_common_loader_train_resume_and_worker_prefetch(
    sources, encoder, data_config, window_config, tmp_path
):
    loader_config = LoaderConfig(window=window_config, workers=1, validation_batches=1)
    data = PolicyLoader(*sources, data_config.model, Normalizer(), encoder, loader_config, seed=4)
    full = Trainer(Reflex(data_config.model), data_config, provenance=data.provenance)
    stream = data.training_batches(consumed=0)
    try:
        full.update([next(stream), next(stream)])
        path = tmp_path / "resume.pt"
        full.save(path, data_state={"consumed": 2})
        expected = [next(stream), next(stream)]  # workers may already have prefetched further
        full.update(expected)
    finally:
        stream.close()
    resumed = Trainer(Reflex(data_config.model), data_config, provenance=data.provenance)
    cursor = resumed.resume(path)
    stream = data.training_batches(consumed=cursor["consumed"])
    try:
        actual = [next(stream), next(stream)]
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a.history.images, b.history.images, atol=0, rtol=0)
            torch.testing.assert_close(a.targets, b.targets, atol=0, rtol=0)
        resumed.update(actual)
    finally:
        stream.close()
    for name, weights in full.module.state_dict().items():
        torch.testing.assert_close(weights, resumed.module.state_dict()[name], atol=0, rtol=0)
    validation = data.validation_batches()
    assert resumed.evaluate(validation)["suffix_tokens"] > 0


def test_group_leakage_rejected(sources, encoder, data_config, window_config):
    source, _ = sources
    with pytest.raises(ValueError, match="groups overlap"):
        PolicyLoader(
            source,
            source,
            data_config.model,
            Normalizer(),
            encoder,
            LoaderConfig(window=window_config, workers=0),
            seed=0,
        )


def test_training_groups_expose_global_occurrence_ids(sources, encoder, data_config, window_config):
    data = PolicyLoader(
        *sources,
        data_config.model,
        Normalizer(),
        encoder,
        LoaderConfig(window=window_config, workers=0, batch_size=1, prefetch_batches=0),
        seed=4,
    )
    stream = data.training_groups(2, consumed=3, rank=1, world_size=4)
    try:
        group = next(stream)
        assert group.occurrences == [(13,), (17,)]
    finally:
        stream.close()


def test_loader_config_unknown_fields_are_errors(tmp_path):
    path = tmp_path / "data.yaml"
    path.write_text("pretraining_only: true\n")
    with pytest.raises(TypeError):
        LoaderConfig.load(path)


def test_resume_rejects_old_window_pipeline(sources, encoder, data_config, window_config, tmp_path):
    data = PolicyLoader(
        *sources,
        data_config.model,
        Normalizer(),
        encoder,
        LoaderConfig(window=window_config, workers=0),
        seed=0,
    )
    old_provenance = {**data.provenance, "pipeline_version": 3}
    old = Trainer(Reflex(data_config.model), data_config, provenance=old_provenance)
    path = tmp_path / "old.pt"
    old.save(path, data_state={"consumed_windows_per_rank": 0})
    trainer = Trainer(Reflex(data_config.model), data_config, provenance=data.provenance)
    with pytest.raises(ValueError, match="provenance"):
        trainer.resume(path)


def test_presets():
    root = Path(__file__).resolve().parents[2] / "configs"
    for loader in ("data", "streaming"):
        LoaderConfig.load(root / f"{loader}.yaml")


def test_feature_shutdown_cancels_blocked_staging(
    sources, encoder, data_config, window_config, monkeypatch
):
    from concurrent.futures import CancelledError, ThreadPoolExecutor
    from threading import Event

    from reflex.data.features import ImageCollator

    entered = Event()
    loader = PolicyLoader(
        *sources,
        data_config.model,
        Normalizer(),
        encoder,
        LoaderConfig(window=window_config, workers=0, prefetch_batches=1),
        seed=0,
    )

    def blocked_source(**kwargs):
        yield ImageCollator(encoder.image_processor, 2)([loader.train[0]])
        entered.set()
        assert kwargs["cancel"].wait(5), "staging was not cancelled before producer join"
        raise CancelledError()

    monkeypatch.setattr(loader, "_prepared_batches", blocked_source)
    stream = loader.training_batches(consumed=0)
    next(stream)
    assert entered.wait(5)
    with ThreadPoolExecutor(1) as pool:
        pool.submit(stream.close).result(timeout=5)


def test_real_data_cli_branch_resume(
    sources, encoder, data_config, window_config, tmp_path, monkeypatch
):
    loader_cfg = LoaderConfig(window=window_config, workers=0, validation_batches=1)

    def fixture_loader(manifest, model, config, *, device, seed):
        return PolicyLoader(*sources, model, Normalizer(), encoder, config, seed=seed)

    monkeypatch.setattr("reflex.data.loader.from_manifest", fixture_loader)
    config_path, data_path = tmp_path / "config.json", tmp_path / "data.json"
    config_path.write_text(json.dumps(data_config.to_dict()))
    data_path.write_text(json.dumps(asdict(loader_cfg)))
    output = tmp_path / "run"
    args = argparse.Namespace(
        config=config_path,
        data=tmp_path / "manifest.json",
        data_config=data_path,
        synthetic=False,
        device="cpu",
        output=output,
        resume=None,
        stop_after=1,
        save_every=1,
        validate_every=1,
    )
    run(args)
    args.resume, args.stop_after = output / "latest.pt", 2
    run(args)
    from reflex.checkpoint import load_checkpoint

    checkpoint = load_checkpoint(output / "latest.pt")
    assert checkpoint["ranks"][0]["data"] == {"consumed_windows_per_rank": 4}
    assert checkpoint["state"]["step"] == 2
    assert checkpoint["provenance"]["train"] == sources[0].provenance
