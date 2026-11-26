"""Offline geometric consistency checks for idealized simultaneous contacts.

This module performs no hardware I/O. It only checks whether named contact
points could lie on *one* horizontal plane at a sampled model configuration.
Passing this screen does not validate real foot contact, friction or safety.
"""
import math

# Existing first-cluster criterion in landing_contact_cluster_research.py.
SIMULTANEOUS_CONTACT_TOLERANCE_M = 1e-4


def contact_plane_screen(heights_m, selected_indices, *, tolerance_m=SIMULTANEOUS_CONTACT_TOLERANCE_M):
    """Screen selected contacts against the lowest model point in the sample.

    The lowest point is used as the hypothetical first-touch plane, *not* as a
    calibrated world floor. A negative absolute foot height is not corrected.
    """
    values = tuple(float(x) for x in heights_m)
    selected = tuple(int(i) for i in selected_indices)
    if len(values) != 4 or not all(math.isfinite(x) for x in values):
        raise ValueError('four finite foot heights required')
    if not selected or len(set(selected)) != len(selected) or any(i not in range(4) for i in selected):
        raise ValueError('selected indices must be unique and in 0..3')
    if not (math.isfinite(tolerance_m) and tolerance_m >= 0):
        raise ValueError('finite nonnegative tolerance required')
    first_height = min(values)
    offsets = tuple(values[i] - first_height for i in selected)
    return {
        'first_touch_height_m': first_height,
        'selected_offsets_above_first_touch_m': list(offsets),
        'selected_height_spread_m': max(values[i] for i in selected) - min(values[i] for i in selected),
        'simultaneous_height_tolerance_m': tolerance_m,
        'compatible_with_first_touch_plane': all(0 <= x <= tolerance_m for x in offsets),
    }
