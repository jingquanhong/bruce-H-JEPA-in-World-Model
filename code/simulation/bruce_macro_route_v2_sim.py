"""Macro JEPA forecasts plus learned sensor-prefix risk;unchanged micro control."""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
import hashlib
import json
from pathlib import Path
import sys
import bruce_macro_route_sim as prior
import bruce_route_envelope_v2 as envelope


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--route-envelope',type=Path,required=True)
    args, rest = parser.parse_known_args()
    original_runtime = prior.macro.Runtime
    original_score = prior.macro.route_score
    class Runtime(envelope.EnvelopeRuntime):
        def __init__(self,folder,architecture):
            super().__init__(folder,architecture,args.route_envelope)
    # Save the original score explicitly to avoid recursive global patching.
    def risk_score(predictions,actions):
        import numpy as np
        base, uncertainty = original_score(predictions,actions)
        p = predictions['prefix_envelope']
        upper = p.mean(0)+p.std(0)+predictions['prefix_calibration']
        speed = np.maximum(upper[:,0]-8.,0.)/.5
        tilt = np.maximum(upper[:,1]-10.,0.)/5.
        return base+speed**2+2*tilt**2,uncertainty
    prior.macro.Runtime = Runtime; prior.macro.route_score = risk_score
    sys.argv = [sys.argv[0],*rest]
    out = Path(sys.argv[sys.argv.index('--out')+1])
    try:
        prior.main()
    finally:
        prior.macro.Runtime = original_runtime;prior.macro.route_score = original_score
        path = out/'result.json'
        if path.exists():
            r = relocate_recorded_paths(json.loads(path.read_text()))
            r['strategy'].update(macro_prefix_risk_readout=str(args.route_envelope),
                route_v2='Future-state/latent forecasts plus learned observed-prefix extrema',
                observed_height_rule_used_by_learned_routes=False)
            source = Path(__file__)
            r['source_sha256'][str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
            (out/'source_snapshot'/source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(r,indent=2)+'\n')


if __name__=='__main__':
    main()
