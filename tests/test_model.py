from dataclasses import replace

import pytest
import torch

from reflex.flow import corrupt, flow_loss, prefix_mask
from reflex.model import Reflex


def test_forward_and_gradient_reachability(config, batch):
    model = Reflex(config.model)
    plan = corrupt(batch, config.flow, fixed_prefix=1)
    plan.queries.actions.requires_grad_()
    batch.history.images.requires_grad_()
    batch.history.text.requires_grad_()
    batch.history.states.requires_grad_()
    output = model(batch.history, plan.queries)
    assert output.shape == batch.targets.shape and torch.isfinite(output).all()
    flow_loss(output, plan).mean().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        assert param.grad.abs().sum() > 0, name
    for feature in (batch.history.images, batch.history.text, batch.history.states):
        assert feature.grad is not None and feature.grad.abs().sum() > 0
    committed = prefix_mask(plan.prefix_length, config.model.horizon)
    assert (
        plan.queries.actions.grad[committed].abs().sum() > 0
    )  # prefix influences suffix prediction


def test_no_future_observation_or_cross_query_leakage(config, batch):
    model = Reflex(config.model).eval()
    plan = corrupt(batch, config.flow, fixed_prefix=2)
    baseline = model(batch.history, plan.queries)
    history = batch.history
    images, states = history.images.clone(), history.states.clone()
    images[history.image_events.available > 0.1] += 100
    states[history.state_events.available > 0.1] += 100
    changed = model(replace(history, images=images, states=states), plan.queries)
    torch.testing.assert_close(changed[:, 0], baseline[:, 0], atol=0, rtol=0)
    assert not torch.allclose(changed[:, 1], baseline[:, 1])
    actions = plan.queries.actions.clone()
    actions[:, 1] += 100
    changed = model(history, replace(plan.queries, actions=actions))
    torch.testing.assert_close(changed[:, 0], baseline[:, 0], atol=0, rtol=0)


def test_cached_predictions_match_packed_and_do_not_mutate_history(config, batch, select_history):
    model = Reflex(config.model).eval()
    plan = corrupt(batch, config.flow)
    full = model(batch.history, plan.queries)
    cache = model.prefill(batch.history)
    torch.testing.assert_close(model.predict_cached(cache, plan.queries), full)
    saved = [(k.clone(), v.clone()) for k, v in cache.layers]
    other = corrupt(batch, config.flow)
    model.predict_cached(cache, other.queries)
    for (k, v), (old_k, old_v) in zip(cache.layers, saved, strict=True):
        torch.testing.assert_close(k, old_k, atol=0, rtol=0)
        torch.testing.assert_close(v, old_v, atol=0, rtol=0)
        assert not k.requires_grad and not v.requires_grad
    start = select_history(batch.history, lambda packet: packet <= 2)
    more = select_history(batch.history, lambda packet: packet > 2)
    appended = model.append(model.prefill(start), more)
    torch.testing.assert_close(model.predict_cached(appended, plan.queries), full)
    with pytest.raises(ValueError, match="new complete packets"):
        model.append(appended, start)


def test_cache_requires_eval(config, batch):
    with pytest.raises(RuntimeError, match="model.eval"):
        Reflex(config.model).prefill(batch.history)


def test_empty_optional_modalities_and_nan_padding(config, batch, select_history):
    model = Reflex(config.model)
    history = select_history(batch.history, lambda packet: packet < 0)
    history = replace(history, text=history.text[:, :0], text_valid=history.text_valid[:, :0])
    plan = corrupt(batch, config.flow)
    assert torch.isfinite(model(history, plan.queries)).all()
    history = batch.history
    image_valid = history.image_events.valid.clone()
    image_valid[:, -2:] = False
    images = history.images.clone()
    images[~image_valid] = float("nan")
    history = replace(
        history, images=images, image_events=replace(history.image_events, valid=image_valid)
    )
    history.validate(config.model)
    loss = model(history, plan.queries).square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("strategy", ["mlp", "full"])
def test_activation_checkpointing_preserves_outputs_and_gradients(config, batch, strategy):
    model = Reflex(config.model)
    checkpointed = Reflex(replace(config.model, activation_checkpointing=strategy))
    checkpointed.load_state_dict(model.state_dict())
    plan = corrupt(batch, config.flow)
    reference, actual = (
        model(batch.history, plan.queries),
        checkpointed(batch.history, plan.queries),
    )
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    reference.square().mean().backward()
    actual.square().mean().backward()
    for p, q in zip(model.parameters(), checkpointed.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, atol=0, rtol=0)
