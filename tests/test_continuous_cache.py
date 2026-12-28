from dataclasses import fields, replace

import pytest
import torch

from reflex.batch import Events
from reflex.flow import corrupt
from reflex.model import Reflex


def state_history(batch, seconds):
    history = batch.history
    b = history.batch_size
    time = torch.arange(seconds + 1).float()[None].expand(b, -1)
    return replace(
        history,
        images=history.images[:, :0],
        image_hand=history.image_hand[:, :0],
        image_events=Events(
            **{f.name: getattr(history.image_events, f.name)[:, :0] for f in fields(Events)}
        ),
        states=torch.randn(b, seconds + 1, 15),
        state_hand=torch.zeros_like(time, dtype=torch.long),
        state_events=Events(
            time, time.clone(), time.long(), torch.ones_like(time, dtype=torch.bool)
        ),
    )


def take(history, lo, hi):
    selected = (history.state_events.time[0] >= lo) & (history.state_events.time[0] <= hi)
    return replace(
        history,
        states=history.states[:, selected],
        state_hand=history.state_hand[:, selected],
        state_events=Events(
            **{f.name: getattr(history.state_events, f.name)[:, selected] for f in fields(Events)}
        ),
    )


def query_at(plan, time):
    return replace(
        plan.queries,
        cutoff=plan.queries.cutoff * 0 + time,
        time=plan.queries.time - plan.queries.cutoff[..., None, None] + time,
    )


def test_clock_runs_to_100_seconds_and_pruned_kv_preserves_ancestry(config, batch):
    cfg = replace(config.model, layers=3, history_seconds=2)
    model = Reflex(cfg).eval()
    history = state_history(batch, 100)
    plan = corrupt(batch, config.flow, generator=torch.Generator().manual_seed(4))
    cache = model.prefill(take(history, 0, 0))
    protected = cache
    for time in range(1, 101):
        # Protect the earliest new observation, then evict only after its KV is computed.
        cache = model.append(model.prune(cache, time), take(history, time, time))
        cache = model.prune(cache, torch.full((2, 2), float(time)))
        query = query_at(plan, time)
        with torch.no_grad():
            torch.testing.assert_close(
                model.predict_cached(cache, query), model(history, query), atol=2e-6, rtol=2e-5
            )
        assert cache.meta.valid.shape[1] <= 1 + history.text.shape[1] + 3
    # An old immutable snapshot is still usable while the newest cache has advanced.
    model.predict_cached(protected, query_at(plan, 0))
    with pytest.raises(ValueError, match="retained cache"):
        model.predict_cached(cache, query_at(plan, 80))
    with pytest.raises(ValueError, match="new complete packets"):
        model.append(cache, take(history, 100, 100))
    with pytest.raises(ValueError, match="retained cache"):
        model.append(cache, take(history, 80, 80))
    # Raw direct-window reconstruction drops inherited context at deeper layers.
    latest = query_at(plan, 100)
    assert not torch.allclose(
        model(take(history, 98, 100), latest),
        model.predict_cached(cache, latest),
        atol=1e-7,
        rtol=1e-6,
    )


def test_ragged_pruning_protects_per_row_cutoffs(config, batch):
    cfg = replace(config.model, history_seconds=2)
    model = Reflex(cfg).eval()
    history = state_history(batch, 12)
    cache = model.prefill(history)
    pruned = model.prune(cache, torch.tensor([[8.0, 10.0], [12.0, 12.0]]))
    assert pruned.retained_from.tolist() == [6, 10]
    assert pruned.meta.valid.sum(1).tolist() == [12, 8]
    plan = corrupt(batch, config.flow)
    query = query_at(plan, 8)
    query = replace(
        query,
        cutoff=torch.tensor([[8.0, 10.0], [12.0, 12.0]]),
        time=query.time
        - query.cutoff[..., None, None]
        + torch.tensor([[8.0, 10.0], [12.0, 12.0]])[..., None, None],
    )
    torch.testing.assert_close(
        model.predict_cached(pruned, query), model.predict_cached(cache, query)
    )
    for k, v in pruned.layers:
        assert not k[1, :, ~pruned.meta.valid[1]].any()
        assert not v[1, :, ~pruned.meta.valid[1]].any()


def test_cache_rejects_changed_weights_owner_or_instruction(config, batch):
    model = Reflex(config.model).eval()
    cache = model.prefill(batch.history)
    plan = corrupt(batch, config.flow)
    with pytest.raises(ValueError, match="different or changed model"):
        Reflex(config.model).eval().predict_cached(cache, plan.queries)
    with pytest.raises(ValueError, match="instruction"):
        model.append(cache, replace(batch.history, text=batch.history.text + 1))
    with torch.no_grad():
        model.action_head.weight.add_(0.1)
    with pytest.raises(ValueError, match="different or changed model"):
        model.predict_cached(cache, plan.queries)


def test_cache_rejects_changed_autocast_precision(config, batch):
    model = Reflex(config.model).eval()
    cache = model.prefill(batch.history)
    queries = corrupt(batch, config.flow).queries
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(ValueError, match="same inference precision"):
            model.predict_cached(cache, queries)
