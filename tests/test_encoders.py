import pytest
import torch

from reflex.encoders import FrozenEncoders


def test_pretrained_frontends_require_immutable_revisions():
    with pytest.raises(ValueError, match="immutable"):
        FrozenEncoders.from_pretrained(t5_revision="main", dino_revision="main")


def test_frozen_forward_cannot_enter_another_threads_fx_tracer():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    from reflex.runtime import module_execution

    tracing, release, encoding = Event(), Event(), Event()

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)

        def forward(self, value):
            # Called while FX has installed its process-wide module wrappers.
            tracing.set()
            assert release.wait(5)
            return self.linear(value)

    class Text(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)

        def forward(self, input_ids, attention_mask):
            return SimpleNamespace(last_hidden_state=self.linear(input_ids.float()))

    # Construct all modules before tracing starts, just like the real feature producer.
    policy, text = Policy(), Text()
    encoders = FrozenEncoders(text, torch.nn.Identity())

    def trace():
        with module_execution:
            return torch.fx.symbolic_trace(policy)

    def encode():
        encoding.set()
        return encoders.encode_text(torch.ones(1, 2), torch.ones(1, 2))

    with ThreadPoolExecutor(2) as pool:
        traced = pool.submit(trace)
        assert tracing.wait(5)
        encoded = pool.submit(encode)
        try:
            assert encoding.wait(5)
            # Without the guard this forward enters Policy's FX tracer and raises NameError.
            with pytest.raises(TimeoutError):
                encoded.result(timeout=0.05)
        finally:
            release.set()
        traced.result(timeout=5)
        assert encoded.result(timeout=5).shape == (1, 2)


@pytest.mark.encoders
def test_frontends_are_frozen_eval_and_keep_spatial_and_text_tokens():
    transformers = pytest.importorskip("transformers")
    # Tiny randomly initialized encoders exercise the real APIs without downloads.
    text = transformers.T5EncoderModel(
        transformers.T5Config(
            vocab_size=32,
            d_model=16,
            d_kv=8,
            d_ff=32,
            num_layers=1,
            num_heads=2,
            dropout_rate=0.5,
        )
    )
    vision = transformers.Dinov2Model(
        transformers.Dinov2Config(
            image_size=224,
            patch_size=14,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            mlp_ratio=2,
        )
    )
    encoders = FrozenEncoders(text, vision)
    encoders.train()
    assert all(not m.training for m in encoders.modules())
    assert all(not p.requires_grad for p in encoders.parameters())
    ids, mask = torch.tensor([[2, 3, 1, 0]]), torch.tensor([[1, 1, 1, 0]])
    features = encoders.encode_text(ids, mask)
    assert features.shape == (1, 4, 16) and not features.requires_grad
    torch.testing.assert_close(encoders.encode_text(ids, mask), features, atol=0, rtol=0)
    spatial = encoders.encode_images(torch.randn(2, 3, 224, 224), minibatch=1)
    assert spatial.shape == (2, 16, 16, 16) and not spatial.requires_grad
    assert encoders.encode_images(torch.empty(0, 3, 224, 224)).shape == (0, 16, 16, 16)


@pytest.mark.encoders
def test_publisher_image_processor_loads_offline_and_crops_to_224(tmp_path):
    import json

    import numpy as np

    transformers = pytest.importorskip("transformers")
    pytest.importorskip("torchvision")
    # Pinned DINOv2-B/14 preprocessing values, exercised through the actual auto factory.
    values = {
        "image_processor_type": "BitImageProcessor",
        "do_resize": True,
        "size": {"shortest_edge": 256},
        "resample": 3,
        "do_center_crop": True,
        "crop_size": {"height": 224, "width": 224},
        "do_convert_rgb": True,
        "do_rescale": True,
        "rescale_factor": 1 / 255,
        "do_normalize": True,
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
    }
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(values))
    processor = transformers.AutoImageProcessor.from_pretrained(
        tmp_path, backend="pil", local_files_only=True
    )
    pixels = processor(images=[np.zeros((512, 640, 3), dtype=np.uint8)], return_tensors="pt")[
        "pixel_values"
    ]
    assert pixels.shape == (1, 3, 224, 224)
    assert torch.isfinite(pixels).all()
