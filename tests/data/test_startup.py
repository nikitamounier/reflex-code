"""Exercise startup and continuation together through the ordinary training/runtime APIs."""

from dataclasses import fields, replace

import torch

from reflex.batch import Events
from reflex.data.geometry import Normalizer
from reflex.data.windows import WindowDataset
from reflex.flow import corrupt, sample_actions
from reflex.model import Reflex


def available_history(history, cutoff, *, after=None):
    """Keep complete sensor packets; remove later observations rather than encoding them."""
    changes = {}
    for plural, name in (("images", "image"), ("states", "state")):
        events = getattr(history, f"{name}_events")
        keep = events.valid[0] & (events.available[0] <= cutoff)
        if after is not None:
            keep &= events.available[0] > after
        changes[plural] = getattr(history, plural)[:, keep]
        changes[f"{name}_hand"] = getattr(history, f"{name}_hand")[:, keep]
        changes[f"{name}_events"] = Events(
            **{f.name: getattr(events, f.name)[:, keep] for f in fields(Events)}
        )
    return replace(history, **changes)


def test_packed_startup_matches_growing_cache_and_masks_future_frames(
    sources, encoder, data_config, window_config
):
    data_config = replace(data_config, model=replace(data_config.model, layers=2))
    dataset = WindowDataset(sources[0], data_config.model, window_config, Normalizer())
    startup = encoder([dataset[0]])
    startup.validate(data_config.model)
    model = Reflex(data_config.model).eval()
    plan = corrupt(startup, data_config.flow, fixed_prefix=0)
    with torch.no_grad():
        expected = model(startup.history, plan.queries)
        images, states = startup.history.images.clone(), startup.history.states.clone()
        images[startup.history.image_events.available > 0] += 100
        states[startup.history.state_events.available > 0] += 100
        changed = model(replace(startup.history, images=images, states=states), plan.queries)
        torch.testing.assert_close(changed[:, 0], expected[:, 0], atol=0, rtol=0)
        assert not torch.allclose(changed[:, 1], expected[:, 1])
        cache = None
        previous = None
        for point, cutoff in enumerate(startup.cutoff[0]):
            packet = available_history(startup.history, cutoff, after=previous)
            cache = model.prefill(packet) if cache is None else model.append(cache, packet)
            query = replace(
                plan.queries,
                **{
                    f.name: getattr(plan.queries, f.name)[:, point : point + 1]
                    for f in fields(plan.queries)
                },
            )
            actual = model.predict_cached(cache, query)
            torch.testing.assert_close(actual, expected[:, point : point + 1])
            commands = sample_actions(
                model,
                cache,
                query,
                torch.zeros_like(query.valid),
                steps=2,
                generator=torch.Generator().manual_seed(7),
            )
            assert commands.shape == query.actions.shape and torch.isfinite(commands).all()
            previous = cutoff
