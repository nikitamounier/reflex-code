from dataclasses import fields, replace

import pytest
import torch

from reflex.batch import Events
from reflex.config import Config, FlowConfig, ModelConfig, TrainConfig
from reflex.synthetic import synthetic_batch


@pytest.fixture(autouse=True)
def reproducible_cpu():
    torch.set_num_threads(1)
    torch.manual_seed(0)


@pytest.fixture
def config():
    return Config(
        ModelConfig(
            width=32,
            layers=2,
            query_heads=4,
            kv_heads=2,
            ffn_width=64,
            image_dim=16,
            text_dim=16,
            patch_grid=4,
            max_text_tokens=8,
            horizon=4,
            flow_features=32,
        ),
        FlowConfig(max_prefix=2),
        TrainConfig(updates=8, warmup=1, accumulation=2, precision="fp32"),
    )


@pytest.fixture
def batch(config):
    return synthetic_batch(config.model, batch_size=2)


@pytest.fixture
def select_history():
    def select(history, predicate):
        updates = {}
        for plural, name in (("images", "image"), ("states", "state")):
            events = getattr(history, f"{name}_events")
            indices = predicate(events.packet[0])
            updates[plural] = getattr(history, plural)[:, indices]
            updates[f"{name}_hand"] = getattr(history, f"{name}_hand")[:, indices]
            updates[f"{name}_events"] = Events(
                **{f.name: getattr(events, f.name)[:, indices] for f in fields(events)}
            )
        return replace(history, **updates)

    return select
