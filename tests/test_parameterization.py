from dataclasses import replace

import pytest
import torch

from reflex.model import Reflex
from reflex.optim import Recipe, adamw, initialize, role_map


def recipe(config, **kwargs):
    return Recipe(
        reference_width=config.model.width,
        reference_depth=config.model.layers,
        batch=4,
        windows=config.training.updates * 4,
        reference_batch=4,
        reference_windows=config.training.updates * 4,
        **kwargs,
    )


def test_reference_matches_control_and_roles_are_exhaustive(config):
    models = []
    for name in ("standard", "completedp"):
        torch.manual_seed(17)
        model = Reflex(config.model)
        initialize(model, recipe(config, name=name))
        models.append(model)
    for first, second in zip(
        models[0].state_dict().values(), models[1].state_dict().values(), strict=True
    ):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    mapped = role_map(models[1])
    assert len(mapped) == len(list(models[1].parameters()))
    assert mapped["inputs.physical.weight"] == "input_matrix"
    assert mapped["inputs.flow.mlp.2.weight"] == "conditioning_hidden"
    assert mapped["final_norm.weight"] == "output_scalar"
    groups = [
        adamw(m, config.training, recipe(config, name=n)).param_groups
        for m, n in zip(models, ("standard", "completedp"), strict=True)
    ]
    for first, second in zip(*groups, strict=True):
        for name in ("lr", "eps", "weight_decay", "betas"):
            assert first[name] == second[name]
    models[1].unexpected = torch.nn.Parameter(torch.ones(1))
    with pytest.raises(ValueError, match="unclassified"):
        role_map(models[1])


def test_width_depth_duration_optimizer_rules_and_merger(config):
    cfg = replace(config.model, width=64, layers=4, query_heads=8, kv_heads=4, ffn_width=128)
    model = Reflex(cfg)
    rc = replace(recipe(config), windows=64)
    initialize(model, rc)
    training = replace(config.training, updates=16)
    optimizer = adamw(model, training, rc)
    groups = {g["role"]: g for g in optimizer.param_groups}
    root = 0.5**0.5
    assert groups["block_matrix"]["lr"] == pytest.approx(training.learning_rate * root / 2)
    assert groups["block_matrix"]["eps"] == pytest.approx(rc.epsilon / 4 / root)
    assert groups["conditioning_hidden"]["eps"] == pytest.approx(rc.epsilon / 2 / root)
    assert groups["readout"]["eps"] == pytest.approx(rc.epsilon / root)
    assert groups["block_matrix"]["weight_decay"] == pytest.approx(training.weight_decay * 2 * root)
    assert groups["block_norm"]["weight_decay"] == 0
    assert groups["readout"]["betas"] == pytest.approx((0.95, 0.975))
    assert all(b.residual_scale == 0.5 for b in model.layers)
    weight = model.inputs.patch_merge.weight
    assert torch.equal(weight[:, :, 0, 0], weight[:, :, 1, 1])
    images = torch.randn(2, cfg.image_dim, 4, 4)
    actual = model.inputs.patch_merge(images)
    expected = torch.nn.functional.conv2d(
        torch.nn.functional.avg_pool2d(images, 2), 4 * weight[:, :, :1, :1]
    )
    torch.testing.assert_close(actual, expected)
    assert torch.count_nonzero(model.action_head.weight)
    assert all(not p.any() for n, p in model.named_parameters() if n.endswith("bias"))


def test_no_duration_variant_retains_batch_transfer(config):
    model = Reflex(config.model)
    candidate = replace(
        recipe(config, name="completedp_no_duration"),
        batch=16,
        windows=128,
    )
    assert candidate.ratio == 4
    initialize(model, candidate)
    training = replace(config.training, accumulation=4, updates=8)
    optimizer = adamw(model, training, candidate)
    groups = {group["role"]: group for group in optimizer.param_groups}
    assert groups["block_matrix"]["lr"] == pytest.approx(training.learning_rate * 2)
    assert groups["block_matrix"]["eps"] == pytest.approx(candidate.epsilon / 2)
    assert groups["block_matrix"]["weight_decay"] == pytest.approx(training.weight_decay * 2)
    assert groups["block_matrix"]["betas"] == pytest.approx((0.6, 0.8))

    duration_only = replace(candidate, windows=512)
    assert duration_only.ratio == candidate.ratio


def test_invalid_duration_transform_is_rejected(config):
    model = Reflex(config.model)
    rc = replace(recipe(config), reference_windows=100000)
    initialize(model, rc)
    with pytest.raises(ValueError, match="betas"):
        adamw(model, config.training, rc)


def test_explicit_optimizer_overrides_bypass_only_batch_duration_defaults(config):
    model = Reflex(config.model)
    rc = replace(
        recipe(config, name="completedp"),
        batch=16,
        windows=128,
        optimizer_betas=(0.9, 0.8),
        optimizer_epsilon=2e-8,
        optimizer_weight_decay=0.025,
    )
    initialize(model, rc)
    training = replace(config.training, accumulation=4, updates=8)
    groups = {group["role"]: group for group in adamw(model, training, rc).param_groups}
    assert rc.ratio == 1
    assert groups["block_matrix"]["betas"] == pytest.approx((0.9, 0.8))
    assert groups["block_matrix"]["eps"] == pytest.approx(2e-8)
    assert groups["block_matrix"]["weight_decay"] == pytest.approx(0.025)
    assert groups["block_norm"]["weight_decay"] == 0


@pytest.mark.parametrize(
    "values, message",
    [
        ({"optimizer_betas": (0.9, 1.0)}, "beta overrides"),
        ({"optimizer_epsilon": 0.0}, "epsilon override"),
        ({"optimizer_weight_decay": -0.1}, "weight-decay override"),
    ],
)
def test_invalid_optimizer_overrides_are_rejected(config, values, message):
    with pytest.raises(ValueError, match=message):
        replace(recipe(config), **values)


def test_scaled_residual_forward_cache_and_checkpoint_paths_agree(config, batch):
    from reflex.flow import corrupt

    cfg = replace(config.model, activation_checkpointing=True)
    model = Reflex(cfg)
    rc = replace(recipe(config), reference_depth=1)
    initialize(model, rc)
    plan = corrupt(batch, config.flow, generator=torch.Generator().manual_seed(4))
    model.train()
    train = model(batch.history, plan.queries)
    train.square().mean().backward()
    assert all(p.grad is not None for p in model.parameters())
    model.eval()
    with torch.no_grad():
        full = model(batch.history, plan.queries)
        cached = model.predict_cached(model.prefill(batch.history), plan.queries)
    torch.testing.assert_close(train.detach(), full)
    torch.testing.assert_close(cached, full, rtol=2e-5, atol=2e-6)
