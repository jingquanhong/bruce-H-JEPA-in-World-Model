"""Decision-centred histories with genuinely observed, variable future lengths."""
import numpy as np


def decision_windows(length, decision_clock):
    if length < 13:
        raise ValueError('Need9history frames plus at least one80ms target')
    # Includes the operational decision exactly; no outcome label is used.
    offsets = np.arange(-3, 17) * .08
    desired = np.rint((decision_clock+offsets)/.02).astype(int)
    return np.clip(desired, 8, length-5)


def indices(now, length, level, steps):
    stride = 2**(level-1)
    history = now - np.arange(2, -1, -1)*stride
    target = now + np.arange(1, steps+1)*stride
    mask = target < length
    if history[0]<0 or not mask.any():
        raise ValueError('History or available future is missing')
    return history, target, mask


def masked_average(value, mask):
    weights=mask.to(value.dtype)/mask.sum(1,keepdim=True).clamp_min(1)
    return (value*weights).sum(1).mean()
