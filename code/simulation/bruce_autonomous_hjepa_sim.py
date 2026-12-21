"""End-to-end autonomous macro route + micro step H-JEPA execution (Method B).

Combines learned macro route selection (cross vs. bypass via MacroRouteTasks +
EnvelopeRuntime risk scoring, with no hardcoded height threshold for learned
methods) with online micro step/capture parameter selection (hierarchy / flat /
rule) via bruce_common_capture_model_sim.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

import bruce_common_capture_model_sim as common
import bruce_macro_route_sim as route_sim
import bruce_route_envelope_v2 as envelope


def _install_envelope(envelope_folder, bypass_time_cost=3.5):
    original_runtime = route_sim.macro.Runtime
    original_score = route_sim.macro.route_score

    class Runtime(envelope.EnvelopeRuntime):
        def __init__(self, folder, architecture):
            super().__init__(folder, architecture, envelope_folder)

    def risk_score(predictions, actions):
        ablation = os.environ.get('BRUCE_HJEPA_ABLATION', 'none')
        base, uncertainty = original_score(predictions, actions)
        bypass_mask = (np.asarray(actions)[:, 14] > 0.5).astype(np.float64)
        if ablation == 'no_prefix_envelope':
            return base + bypass_time_cost * bypass_mask, uncertainty
        p = predictions['prefix_envelope']
        if ablation == 'no_uncertainty':
            upper = p.mean(0) + predictions['prefix_calibration']
        else:
            upper = p.mean(0) + p.std(0) + predictions['prefix_calibration']
        speed = np.maximum(upper[:, 0] - 8., 0.) / .5
        tilt = np.maximum(upper[:, 1] - 10., 0.) / 5.
        return base + speed ** 2 + 2. * tilt ** 2 + bypass_time_cost * bypass_mask, uncertainty

    route_sim.macro.Runtime = Runtime
    route_sim.macro.route_score = risk_score
    return original_runtime, original_score


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--method', choices=('rule', 'flat', 'hierarchy', 'ppo'), default='hierarchy')
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--route-models', type=Path, required=True)
    parser.add_argument('--route-envelope', type=Path, required=True)
    parser.add_argument('--bypass-time-cost', type=float, default=3.5)
    parser.add_argument('--minimum-duration', type=float, default=0.)
    parser.add_argument('--ppo-policy', type=Path, default=None)
    args, rest = parser.parse_known_args()

    if args.method == 'ppo':
        from bruce_ppo_highlevel import DEFAULT_PPO_MODEL, run_ppo_sim_episode
        arg_path = Path(rest[rest.index('--arguments') + 1])
        out_path = Path(rest[rest.index('--out') + 1])
        policy_path = args.ppo_policy or DEFAULT_PPO_MODEL
        run_ppo_sim_episode(arg_path, out_path, policy_path, stochastic=False)
        return

    original_runtime, original_score = _install_envelope(args.route_envelope, args.bypass_time_cost)
    original_bypass_cls = common.executor.LateralCaptureBypass
    route_sim.METHOD = args.method
    route_sim.MODELS = args.route_models
    route_sim.install_minimum_duration(args.minimum_duration)
    common.executor.LateralCaptureBypass = route_sim.MacroRouteTasks

    sys.argv = [
        sys.argv[0],
        *rest,
        '--method', args.method,
        '--models', str(args.models),
    ]
    out = Path(sys.argv[sys.argv.index('--out') + 1])
    try:
        common.main()
    finally:
        route_sim.macro.Runtime = original_runtime
        route_sim.macro.route_score = original_score
        common.executor.LateralCaptureBypass = original_bypass_cls
        path = out / 'result.json'
        if path.exists():
            r = relocate_recorded_paths(json.loads(path.read_text()))
            learned = args.method in ('hierarchy', 'flat')
            r.setdefault('strategy', {}).update(
                end_to_end_autonomous_hjepa=True,
                macro_route_method=args.method,
                micro_step_method=args.method,
                learned_route_selection=learned,
                observed_height_rule_used_by_learned_routes=False,
                bypass_time_cost=args.bypass_time_cost,
                macro_prefix_risk_readout=str(args.route_envelope),
                route_policy=(
                    'End-to-end self-supervised world-model macro route + micro step selection'
                    if learned else 'Observed-height rule route + fixed nominal micro parameters'
                ),
            )
            source = Path(__file__)
            r.setdefault('source_sha256', {})[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
            snap_dir = out / 'source_snapshot'
            snap_dir.mkdir(parents=True, exist_ok=True)
            (snap_dir / source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(r, indent=2) + '\n')


if __name__ == '__main__':
    main()
