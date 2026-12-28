from dataclasses import replace

import pytest
import torch

from reflex.flow import (
    corrupt,
    corrupt_occurrences,
    feasible_prefixes,
    flow_loss,
    prefix_mask,
    sample_actions,
)


def test_occurrence_corruption_is_invariant_to_rebatching(config, batch):
    occurrences = tuple(range(100, 100 + len(batch.targets)))
    together = corrupt_occurrences(batch, config.flow, occurrences, seed=7)
    separate = [
        corrupt_occurrences(
            replace(
                batch,
                targets=batch.targets[index : index + 1],
                target_time=batch.target_time[index : index + 1],
                cutoff=batch.cutoff[index : index + 1],
                valid=batch.valid[index : index + 1],
            ),
            config.flow,
            (occurrence,),
            seed=7,
        )
        for index, occurrence in enumerate(occurrences)
    ]
    for name in ("velocity", "loss_mask", "prefix_length"):
        torch.testing.assert_close(
            getattr(together, name),
            torch.cat([getattr(plan, name) for plan in separate]),
            rtol=0,
            atol=0,
        )
    for name in ("actions", "flow_time"):
        torch.testing.assert_close(
            getattr(together.queries, name),
            torch.cat([getattr(plan.queries, name) for plan in separate]),
            rtol=0,
            atol=0,
        )


def test_clean_prefix_flow_convention_and_mask(config, batch):
    plan = corrupt(batch, config.flow, generator=torch.Generator().manual_seed(1), fixed_prefix=2)
    committed = prefix_mask(plan.prefix_length, config.model.horizon)
    torch.testing.assert_close(
        plan.queries.actions[committed], batch.targets[committed], rtol=0, atol=0
    )
    assert (plan.queries.flow_time[committed] == 1).all()
    assert (plan.queries.flow_time[~committed] < 1).all()
    assert torch.equal(plan.loss_mask, batch.valid & ~committed)
    noise = batch.targets - plan.velocity
    s = plan.queries.flow_time[..., None]
    mixed = (1 - s) * noise + s * batch.targets
    torch.testing.assert_close(plan.queries.actions, mixed)
    # Base s is shared by all noncommitted hand tokens within a solve.
    assert torch.equal(plan.queries.flow_time[:, :, 2, 0], plan.queries.flow_time[:, :, 3, 1])


def test_prefixes_are_contiguous_valid_and_leave_supervision(config, batch):
    valid = batch.valid.clone()
    valid[:, :, 1, 1] = False
    feasible = feasible_prefixes(valid, 2)
    assert feasible[..., :2].all() and not feasible[..., 2].any()
    modified = replace(batch, valid=valid)
    with pytest.raises(ValueError, match="not valid"):
        corrupt(modified, config.flow, fixed_prefix=2)
    for seed in range(10):
        plan = corrupt(modified, config.flow, generator=torch.Generator().manual_seed(seed))
        assert (plan.prefix_length <= 1).all()
        assert plan.loss_mask.any(dim=(-1, -2)).all()


def test_sampling_includes_zero_prefix(config, batch):
    seen = set()
    generator = torch.Generator().manual_seed(42)
    for _ in range(20):
        seen.update(
            corrupt(batch, config.flow, generator=generator).prefix_length.flatten().tolist()
        )
    assert seen == {0, 1, 2}


def test_group_balanced_suffix_loss_and_no_direct_prefix_gradient(config, batch):
    plan = corrupt(batch, config.flow, fixed_prefix=2)
    offsets = torch.tensor([1.0] * 3 + [2.0] * 6 + [3.0])
    prediction = (plan.velocity + offsets).detach().requires_grad_()
    stats = flow_loss(prediction, plan)
    assert stats.mean().item() == pytest.approx((1 + 4 + 9) / 3)
    stats.mean().backward()
    assert (prediction.grad[~plan.loss_mask] == 0).all()
    assert (prediction.grad[plan.loss_mask] != 0).all()


def test_invalid_targets_are_sanitized_before_corruption(config, batch):
    valid = batch.valid.clone()
    valid[:, :, -1] = False
    targets = batch.targets.clone()
    targets[~valid] = float("nan")
    batch = replace(batch, targets=targets, valid=valid)
    batch.validate(config.model)
    plan = corrupt(batch, config.flow)
    assert torch.isfinite(plan.queries.actions).all() and torch.isfinite(plan.velocity).all()
    assert (plan.queries.actions[~valid] == 0).all()


def test_euler_clamps_at_initial_each_step_and_final(config, batch):
    plan = corrupt(batch, config.flow, fixed_prefix=2)
    committed = prefix_mask(plan.prefix_length, config.model.horizon)
    seen = []

    class FakeModel:
        def predict_cached(self, cache, queries):
            seen.append(queries)
            assert (queries.flow_time[committed] == 1).all()
            torch.testing.assert_close(queries.actions[committed], batch.targets[committed])
            return torch.full_like(queries.actions, 100)

    output = sample_actions(FakeModel(), None, plan.queries, committed, steps=5)
    assert len(seen) == 5
    torch.testing.assert_close(output[committed], batch.targets[committed], atol=0, rtol=0)
    torch.testing.assert_close(output[~committed], seen[0].actions[~committed] + 100)
