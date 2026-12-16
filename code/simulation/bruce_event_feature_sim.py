"""Opt-in event feature ablations; fixed-time forecast and guards stay intact."""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

import bruce_contact_event_shared_sim as shared
import bruce_contact_event_sim as sim
import bruce_step_worldmodel as w

ORIGINAL_ENCODE = w.encode
ORIGINAL_EVENT_RUNTIME = sim.EventRuntime
LAST_INPUT = None
MODE = 'hierarchy'


def record_encode(parent, artifact, device, pixels, proprio, architecture):
    global LAST_INPUT
    LAST_INPUT = (parent, artifact, device, pixels, proprio, architecture)
    return ORIGINAL_ENCODE(parent, artifact, device, pixels, proprio, architecture)


class FeatureRuntime(ORIGINAL_EVENT_RUNTIME):
    def forecast(self, context, latent, actions):
        if MODE == 'l1':
            parent, artifact, device, pixels, proprio, architecture = LAST_INPUT
            if architecture != 'hierarchy':
                raise ValueError('Same-parent L1 is only an H ablation')
            low = ORIGINAL_ENCODE(parent, artifact, device, pixels, proprio, 'flat')[2].cpu().numpy()
            latent = {2: low, 3: low}
        elif MODE == 'physical':
            latent = {k: np.zeros_like(v) for k, v in latent.items()}
        return super().forecast(context, latent, actions)


def main():
    global MODE
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--event-feature-mode', choices=['hierarchy', 'l1', 'physical'], default='hierarchy')
    options, remainder = parser.parse_known_args()
    MODE = options.event_feature_mode
    sys.argv = [sys.argv[0], *remainder]
    out = Path(remainder[remainder.index('--out')+1])
    w.encode = record_encode
    sim.EventRuntime = FeatureRuntime
    try:
        shared.main()
    finally:
        w.encode = ORIGINAL_ENCODE
        path = out / 'result.json'
        if path.exists():
            row = relocate_recorded_paths(json.loads(path.read_text()))
            row['strategy'].update(event_feature_mode=MODE, fixed_time_encoder_unmodified=True,
                original_event_weights_and_guards=True)
            source = Path(__file__)
            row['source_sha256'][str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
            (out / 'source_snapshot' / source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(row, indent=2)+'\n')


if __name__ == '__main__':
    main()
