"""Action-conditioned simulation with a three-target real-time prefix."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from reflex.policy import ActionChunk, LivePolicy, Observation


class WorldModel(Protocol):
    def reset(self, history: Sequence[Observation]) -> None: ...
    def step(self, actions: ActionChunk) -> Sequence[Observation]: ...


def rollout(
    policy: LivePolicy,
    world: WorldModel,
    history: Sequence[Observation],
    instruction: str,
    steps: int,
):
    """Yield the executed targets and observations. Each step advances the world 200 ms."""
    if steps < 1 or not history:
        raise ValueError("provide initial observations and at least one step")
    policy.reset(instruction)
    world.reset(history)
    for obs in history:
        policy.observe(obs)
    t = history[-1].time
    plan = policy.predict(t)

    def advance(chunk):
        nonlocal t
        packets = tuple(world.step(chunk))
        end = float(chunk.time[-1])
        for packet in packets:
            if not t < packet.time <= end + 1e-8:
                raise ValueError("world returned observations outside the executed interval")
            policy.observe(packet)
        t = end
        return packets

    for i in range(steps):
        executed = ActionChunk(plan.time[:4], plan.values[:4])
        first = advance(ActionChunk(executed.time[:1], executed.values[:1]))
        remaining = ActionChunk(executed.time[1:], executed.values[1:])
        if i + 1 < steps:
            replacement = policy.predict(t, committed=remaining)
            if not np.allclose(replacement.values[:3], remaining.values):
                raise ValueError("policy changed committed targets")
            plan = ActionChunk(replacement.time[3:], replacement.values[3:])
        rest = advance(remaining)
        yield executed, first + rest
