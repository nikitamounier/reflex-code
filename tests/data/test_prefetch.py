from dataclasses import replace
from threading import Event

import pytest
import torch

from reflex.data.features import ImageCollator
from reflex.data.geometry import Normalizer
from reflex.data.loader import LoaderConfig, PolicyLoader
from reflex.data.prefetch import FeaturePrefetch
from reflex.model import Reflex
from reflex.trainer import Trainer


def test_worker_metadata_is_batched_before_transport(sources, encoder, data_config, window_config):
    data = PolicyLoader(
        *sources,
        data_config.model,
        Normalizer(),
        encoder,
        LoaderConfig(window=window_config, workers=0),
        seed=0,
    )
    window = data.train[0]
    prepared = ImageCollator(encoder.image_processor, 2)([window] * 8)
    assert prepared.instructions == [window.instruction] * 8
    assert prepared.context["states"].shape == (8, *window.states.shape)
    assert prepared.context["image_events"].valid.shape == (8, *window.image_events.valid.shape)
    assert prepared.supervision.targets.shape == (8, *window.targets.shape)
    batch = encoder.encode(prepared)
    batch.validate(data_config.model)
    torch.testing.assert_close(batch.history.states[0], window.states, atol=0, rtol=0)
    assert batch.targets is prepared.supervision.targets


@pytest.mark.parametrize("depth", [0, 1, 2])
def test_stream_resume_discards_lookahead(
    depth, sources, encoder, data_config, window_config, tmp_path
):
    config = LoaderConfig(
        window=window_config, workers=1, batch_size=1, prefetch_batches=depth, validation_batches=1
    )
    data = PolicyLoader(*sources, data_config.model, Normalizer(), encoder, config, seed=4)
    trainer = Trainer(Reflex(data_config.model), data_config)
    stream = data.training_groups(2, consumed=0)
    try:
        trainer.update(next(stream))
        trainer.save(tmp_path / "latest.pt")
        expected = trainer.update(next(stream))
    finally:
        stream.close()
    resumed = Trainer(Reflex(data_config.model), data_config)
    resumed.resume(tmp_path / "latest.pt")
    stream = data.training_groups(2, consumed=2)
    try:
        actual = resumed.update(next(stream))
    finally:
        stream.close()
    assert actual == expected
    for name, weights in trainer.module.state_dict().items():
        torch.testing.assert_close(weights, resumed.module.state_dict()[name], atol=0, rtol=0)


def test_producer_is_bounded_and_can_close_without_consuming(
    sources, encoder, data_config, window_config
):
    data = PolicyLoader(
        *sources,
        data_config.model,
        Normalizer(),
        encoder,
        LoaderConfig(window=window_config, workers=0),
        seed=0,
    )
    prepared = ImageCollator(encoder.image_processor, 2)([data.train[0]])
    reached, overflow = Event(), Event()
    calls = 0

    def encode(value):
        nonlocal calls
        calls += 1
        (overflow if calls > 2 else reached).set()
        return encoder.encode(value)

    with FeaturePrefetch([prepared] * 8, encode, 4, 2, "cpu") as producer:
        assert reached.wait(5)
        assert not overflow.wait(0.2)
    assert not producer.thread.is_alive()


def test_producer_exception_is_rethrown_to_consumer(sources, encoder, data_config, window_config):
    data = PolicyLoader(
        *sources,
        data_config.model,
        Normalizer(),
        encoder,
        LoaderConfig(window=window_config, workers=0),
        seed=0,
    )
    prepared = ImageCollator(encoder.image_processor, 2)([data.train[0]])

    def fail(_):
        raise RuntimeError("encoder failed")

    with FeaturePrefetch([prepared], fail, 1, 2, "cpu") as producer:
        group = next(iter(producer))
        with pytest.raises(RuntimeError, match="encoder failed"):
            next(group.batches)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("compile_blocks", [False, True])
def test_cuda_stream_features_and_resume(
    sources, encoder, data_config, window_config, tmp_path, compile_blocks
):
    torch.cuda.set_device(0)
    encoder.device = "cuda:0"
    encoder.encoders.to("cuda:0")
    config = LoaderConfig(window=window_config, workers=1, batch_size=1, prefetch_batches=2)
    data = PolicyLoader(*sources, data_config.model, Normalizer(), encoder, config, seed=4)
    cfg = replace(
        data_config,
        training=replace(
            data_config.training,
            precision="bf16",
            fused_adamw=True,
            compile_blocks=compile_blocks,
        ),
    )
    trainer = Trainer(Reflex(cfg.model), cfg, device="cuda:0")
    stream = data.training_groups(2, consumed=0)
    try:
        trainer.update(next(stream))
        trainer.save(tmp_path / "latest.pt")
        expected = trainer.update(next(stream))
    finally:
        stream.close()
    resumed = Trainer(Reflex(cfg.model), cfg, device="cuda:0")
    resumed.resume(tmp_path / "latest.pt")
    stream = data.training_groups(2, consumed=2)
    try:
        actual = resumed.update(next(stream))
    finally:
        stream.close()
    assert actual == expected
    for name, weight in trainer.module.state_dict().items():
        torch.testing.assert_close(weight, resumed.module.state_dict()[name], atol=0, rtol=0)


def test_byte_admission_bounds_encoding_and_close_wakes_waiter(
    sources, encoder, data_config, window_config
):
    data = PolicyLoader(
        *sources,
        data_config.model,
        Normalizer(),
        encoder,
        LoaderConfig(window=window_config, workers=0),
        seed=0,
    )
    prepared = ImageCollator(encoder.image_processor, 2)([data.train[0]])
    size = encoder.feature_bytes(prepared)
    encoded = Event()
    calls = []

    def encode(value):
        calls.append(value)
        encoded.set()
        return encoder.encode(value)

    with FeaturePrefetch(
        [prepared] * 5, encode, 1, 5, "cpu", max_bytes=size, estimate_bytes=encoder.feature_bytes
    ) as producer:
        assert encoded.wait(5)
        assert not producer.finished.wait(0.2)
        assert len(calls) == 1 and producer.reserved_bytes == size
        group = next(iter(producer))
        next(group.batches)
    assert not producer.thread.is_alive()
    with FeaturePrefetch(
        [prepared],
        encoder.encode,
        1,
        1,
        "cpu",
        max_bytes=size - 1,
        estimate_bytes=encoder.feature_bytes,
    ) as producer:
        group = next(iter(producer))
        with pytest.raises(ValueError, match="exceeding prefetch_bytes"):
            next(group.batches)
