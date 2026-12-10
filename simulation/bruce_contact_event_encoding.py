"""Share frozen observation encoding within one decision, never across time.

Only exactly identical arrays on the same frozen parent can hit the cache.
The scope is synchronous and restored on exceptions; no prediction horizon,
candidate, physical controller or confidence threshold changes.
"""
from contextlib import contextmanager
import numpy as np
import bruce_step_worldmodel as worldmodel


@contextmanager
def shared_encoding_scope():
    original = worldmodel.encode
    cached = {}
    counts = dict(requests=0, executions=0, hits=0)

    def encode(parent, artifact, device, pixels, proprio, architecture):
        counts['requests'] += 1
        key = (id(parent), id(artifact), str(device), id(pixels), id(proprio), architecture)
        # Hold references as well as copies so object ids cannot be recycled.
        entry = cached.get(key)
        frozen = not parent.training and all(not p.requires_grad for p in parent.parameters())
        if frozen and entry is not None and np.array_equal(pixels, entry[2]) and np.array_equal(proprio, entry[3]):
            counts['hits'] += 1
            return entry[4]
        result = original(parent, artifact, device, pixels, proprio, architecture)
        counts['executions'] += 1
        if frozen:
            cached[key] = (pixels, proprio, np.asarray(pixels).copy(), np.asarray(proprio).copy(), result)
        return result

    worldmodel.encode = encode
    try:
        yield counts
    finally:
        worldmodel.encode = original

