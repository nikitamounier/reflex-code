import json
from dataclasses import replace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from reflex.config import AttentionConfig, Config, FlowConfig, ModelConfig, TrainConfig
from reflex.model import InputEncoder, PatchMerger
from reflex.position import (
    FlowEmbedding,
    PhysicalTimeRoPE,
    patch_coordinates,
    text_position,
)


def test_config_round_trip(config, tmp_path):
    assert Config.from_dict(config.to_dict()) == config
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config.to_dict()))
    assert Config.load(path) == config
    for preset in ("smoke", "small"):
        cfg = Config.load(f"configs/{preset}.yaml")
        assert cfg.model.head_dim % 2 == 0


@pytest.mark.parametrize(
    "values",
    [
        {"typo": {}},
        {"model": {"anchor_proj": True}},
        {"training": None},
        [],
    ],
)
def test_config_rejects_unknown_keys(values):
    with pytest.raises(ValueError):
        Config.from_dict(values)


def test_attention_options_are_immutable_and_round_trip(config):
    options = {"BLOCK_M1": 32, "BLOCK_N1": 64, "WRITE_DQ": True}
    attention = AttentionConfig(backend="flex", extra_kernel_options=options)
    options["BLOCK_M1"] = 128
    attention.kernel_options["BLOCK_M"] = 128
    assert attention.kernel_options["BLOCK_M1"] == 32
    assert attention.kernel_options["BLOCK_M"] == 64
    cfg = replace(config, model=replace(config.model, attention=attention))
    assert Config.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    with pytest.raises(ValueError, match="divide their mask blocks"):
        AttentionConfig(extra_kernel_options={"BLOCK_N1": 256})
    with pytest.raises(ValueError, match="forward kernel tiles"):
        AttentionConfig(extra_kernel_options={"BLOCK_M": 32})


@pytest.mark.parametrize(
    "kind,values",
    [
        (ModelConfig, {"width": 33}),
        (ModelConfig, {"kv_heads": 5}),
        (ModelConfig, {"layers": 0}),
        (ModelConfig, {"patch_grid": 15}),
        (ModelConfig, {"rope_min_period": 32}),
        (FlowConfig, {"max_prefix": -1}),
        (TrainConfig, {"warmup": 10000}),
        (TrainConfig, {"precision": "fp16"}),
        (ModelConfig, {"norm_eps": float("nan")}),
        (ModelConfig, {"activation_checkpointing": "false"}),
        (FlowConfig, {"prefix_decay": float("inf")}),
        (TrainConfig, {"learning_rate": float("nan")}),
        (TrainConfig, {"accumulation": 1.5}),
    ],
)
def test_config_rejects_invalid_values(kind, values):
    with pytest.raises(ValueError):
        kind(**values)


def test_learned_merge_initially_matches_pool_projection_and_input_gradient():
    linear = nn.Linear(8, 12)
    merger = PatchMerger(8, 12)
    merger.initialize_from_linear(linear)
    x = torch.randn(2, 8, 6, 6, requires_grad=True)
    expected = linear(F.avg_pool2d(x, 2).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    actual = merger(x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.square().sum(), x)[0],
        torch.autograd.grad(expected.square().sum(), x)[0],
    )
    merger(x).sum().backward()
    assert not torch.equal(merger.weight.grad[:, :, 0, 0], merger.weight.grad[:, :, 0, 1])
    assert set(dict(merger.named_parameters())) == {"weight", "bias"}
    torch.testing.assert_close(merger.bias, linear.bias)


def test_physical_rope_uses_seconds_and_preserves_relative_dynamic_attention():
    rope = PhysicalTimeRoPE(8, 0.1, 32)
    x, y = torch.randn(2, 4, 3, 8), torch.randn(2, 4, 3, 8)
    tx = torch.tensor([[0.0, 0.1, 0.3]]).expand(2, -1)
    ty = tx + 0.04
    torch.testing.assert_close(rope(x, torch.zeros_like(tx)), x, atol=0, rtol=0)
    score = rope(x, tx) @ rope(y, ty).transpose(-1, -2)
    shifted = rope(x, tx + 2) @ rope(y, ty + 2).transpose(-1, -2)
    torch.testing.assert_close(score, shifted, atol=8e-5, rtol=1e-4)
    assert not torch.allclose(rope(x, tx), rope(x, tx * 2))
    assert rope(x.bfloat16(), tx).dtype == torch.bfloat16
    # Static tokens remain at literal zero: changing the dynamic origin is NOT invariant.
    static = rope(y, torch.zeros_like(ty))
    assert not torch.allclose(
        rope(x, tx) @ static.transpose(-1, -2), rope(x, tx + 2) @ static.transpose(-1, -2)
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rope_rotation_and_gradient_match_fp32_reference(dtype):
    rope = PhysicalTimeRoPE(8, 0.1, 32)
    x = torch.randn(2, 4, 3, 8, dtype=dtype, requires_grad=True)
    time = torch.rand(2, 3) * 8
    phase = time[:, None, :, None] * rope.omega
    even, odd = x.float()[..., ::2], x.float()[..., 1::2]
    expected = (
        torch.stack(
            (even * phase.cos() - odd * phase.sin(), even * phase.sin() + odd * phase.cos()), -1
        )
        .flatten(-2)
        .to(dtype)
    )
    actual = rope(x, time)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    gradient = torch.randn_like(x)
    torch.testing.assert_close(
        torch.autograd.grad(actual, x, gradient)[0],
        torch.autograd.grad(expected, x, gradient)[0],
        atol=0,
        rtol=0,
    )


def test_positions_and_flow_are_separate(config, batch):
    assert patch_coordinates(8).shape == (64, 10)
    assert text_position(torch.arange(5), 32).shape == (5, 32)
    embedding = FlowEmbedding(256, 32, 0.25, 64)
    output = embedding(torch.tensor([0.0, 0.5, 1.0]))
    assert output.shape == (3, 32)
    assert not torch.equal(output[0], output[2])
    encoder = InputEncoder(config.model)
    _, meta = encoder.history(batch.history)
    assert (meta.time[meta.group == -2] == 0).all()
    assert encoder.role.num_embeddings == 3  # image, measured state, query; no command
    assert encoder.physical.in_features == 15
    assert not any("anchor" in name or "commit" in name for name, _ in encoder.named_parameters())


def test_batch_validation_rejects_future_or_inconsistent_metadata(config, batch):
    batch.validate(config.model)
    events = batch.history.image_events
    bad = replace(events, available=events.time - 1)
    with pytest.raises(ValueError, match="before capture"):
        replace(batch.history, image_events=bad).validate(config.model)
    bad = replace(events, available=events.available + 0.01)
    with pytest.raises(ValueError, match="identical availability"):
        replace(batch.history, image_events=bad).validate(config.model)
    with pytest.raises(ValueError, match="strictly after"):
        replace(batch, target_time=torch.zeros_like(batch.target_time)).validate(config.model)
    with pytest.raises(ValueError, match="at least one valid target"):
        replace(batch, valid=torch.zeros_like(batch.valid)).validate(config.model)
