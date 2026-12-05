"""Opt-in support-relative forward tracking after an adaptive first landing.

Only the second single-support COM position feedback reference is shifted.
The unchanged velocity/acceleration task is interpreted relative to the
stationary support. No world pose, planned foot path or contact guard changes.
"""
import numpy as np


def forward_support_reference(reference, measured, nominal_support):
    if reference[0] != 3:
        return reference, 0.
    support = np.asarray(measured['feet'], dtype=float)[1]
    nominal = np.asarray(nominal_support, dtype=float)
    delta = float(support[0]-nominal[0])
    if not np.isfinite(delta) or abs(delta) > .12:
        raise ValueError('Observed support displacement exceeds existing adaptive landing range')
    if delta == 0.:
        return reference, delta
    result = list(reference)
    result[1] = np.array(reference[1], copy=True)
    result[1][0] += delta
    return tuple(result), delta
