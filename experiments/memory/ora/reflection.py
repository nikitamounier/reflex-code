"""Note 37. Reflect the overhead camera while preserving the wrist views."""

import numpy as np

from experiments.common.codec import prepare


def reflect(net, images, state, keep=2):
    mirrored = [np.flip(images[0], axis=1).copy(), *images[1:]]
    a, b = prepare(images, state, None), prepare(mirrored, state, None)
    original, flipped = net.vision(a), net.vision(b)
    if keep:
        flipped[0, -keep:] = original[0, -keep:]
    return net.obs(a, flipped)
