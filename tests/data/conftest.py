from dataclasses import replace

import numpy as np
import pytest
import torch

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("av")

from reflex.data.episode import Camera, Episode, StateStream, TargetStream
from reflex.data.features import BatchEncoder
from reflex.data.windows import WindowConfig


class MemoryImages:
    def __init__(self, hand):
        self.hand = hand

    def __call__(self, indices):
        return (
            np.broadcast_to(
                (indices + self.hand * 30)[:, None, None, None], (len(indices), 16, 20, 3)
            )
            .astype(np.uint8)
            .copy()
        )


class MemorySource:
    def __init__(self, episodes):
        self.episodes = episodes

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, index):
        return self.episodes[index]

    @property
    def provenance(self):
        return {"fixture": [e.uid for e in self.episodes]}


@pytest.fixture
def episode():
    time = np.arange(101) / 25
    values = np.zeros((len(time), 2, 15), np.float32)
    values[..., 3] = values[..., 7] = 1
    values[:, 0, 0], values[:, 1, 0] = time, 1 + 2 * time
    values[:, 0, 9], values[:, 1, 9] = 0.2, 0.8
    valid = np.ones((len(time), 2), bool)
    packet = np.arange(len(time))
    return Episode(
        "fixture/0",
        "train",
        "move the object",
        StateStream(time, time, packet, values, valid),
        TargetStream(time, values[..., :10].copy(), valid.copy()),
        tuple(
            Camera(hand, time, time, packet, np.ones(len(time), bool), MemoryImages(hand))
            for hand in range(2)
        ),
    )


@pytest.fixture
def window_config():
    return WindowConfig(prediction_start_seconds=0.2, prediction_points=2, stride_seconds=0.4)


@pytest.fixture
def data_config(config):
    return replace(
        config, model=replace(config.model, image_dim=768, text_dim=768, patch_grid=16, layers=1)
    )


class FixtureEncoders(torch.nn.Module):
    def encode_text(self, input_ids, attention_mask):
        return input_ids.float()[..., None].expand(-1, -1, 768) / 100

    def encode_images(self, pixels, *, minibatch):
        return pixels.mean((1, 2, 3))[:, None, None, None].expand(-1, 768, 16, 16).clone()

    def provenance(self):
        return {"fixture_encoders": 1}


class FixtureTokenizer:
    name_or_path = "fixture"

    def __call__(self, instruction, **kwargs):
        ids = torch.arange(1, len(instruction.split()) + 2)[None]
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class FixtureProcessor:
    def __call__(self, images, **kwargs):
        means = torch.tensor([image.mean() / 255 for image in images], dtype=torch.float32)
        return {"pixel_values": means[:, None, None, None].expand(-1, 3, 224, 224)}

    def to_dict(self):
        return {"fixture": True}


@pytest.fixture
def encoder(data_config):
    return BatchEncoder(
        FixtureEncoders(),
        FixtureTokenizer(),
        FixtureProcessor(),
        data_config.model,
        minibatch=2,
        text_cache_size=2,
    )


@pytest.fixture
def sources(episode):
    return (
        MemorySource([episode]),
        MemorySource([replace(episode, uid="fixture/1", group="validation")]),
    )
