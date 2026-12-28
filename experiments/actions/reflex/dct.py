"""Figure 13. Energy captured by increasing temporal bandwidth."""

import numpy as np
from scipy.fft import dct


def retained(samples):
    x = np.asarray(samples, float).reshape(-1, 20, 6)
    coeff = dct(x - x.mean(0), axis=1, norm="ortho")
    energy = np.square(coeff).sum((0, 2))
    return np.cumsum(energy) / energy.sum()
