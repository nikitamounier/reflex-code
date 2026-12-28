"""Figure 29. Cross actions and observations, holding the latest turn fixed."""

from itertools import product

import numpy as np


def cross(net, context, initial, actions, observations, fixed, latest, current):
    """Replay two matched histories. Each fixed command is relative to its own observation."""
    for action, sensors in product(range(2), repeat=2):
        s, _ = net.teacher(context.fork(), initial, actions[action], evict=True)
        for obs, ids in zip(observations[sensors], fixed, strict=True):
            s, _ = net.teacher(s, obs, ids, evict=True)
        s, _ = net.teacher(s, *latest, evict=True)
        yield (action, sensors), net.action(s, current)[1]


def shares(values):
    """Input [pair, action, sensory history, ...]. Split interaction energy equally."""
    x = np.asarray(values, dtype=float)
    a = np.square(x[:, 1] - x[:, 0]).sum()
    b = np.square(x[:, :, 1] - x[:, :, 0]).sum()
    return np.array([a, b]) / (a + b)
