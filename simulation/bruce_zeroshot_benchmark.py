"""Zero-shot OOD generalization benchmark for frozen H-JEPA vs. Flat-JEPA vs. Rule (Method A).

Evaluates frozen weights (zero retraining) under unseen obstacle shapes
(pyramid_beam, skew), reduced ground friction, and external lateral push
disturbances using end-to-end autonomous route + micro-step selection.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
for sub in ('simulation', 'control', 'tools'):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from obstacle_shapes import shape_spec

REPORT = ROOT.parent / 'results/experiments/bruce_hjepa_finish_20261206/reliability64_report_v1/report.json'
DEFAULT_MODELS = ROOT.parent / 'models/bruce_hjepa_finish_20261206/common_capture_worldmodels_v1'
DEFAULT_ROUTE_MODELS = ROOT.parent / 'models/bruce_hjepa_finish_20261206/macro_route_worldmodels_v1'
DEFAULT_ROUTE_ENVELOPE = ROOT.parent / 'models/bruce_hjepa_finish_20261206/macro_route_envelope_v2'

SCENARIOS = [
    {
        'name': 'ood_shape_pyramid_low',
        'base_route': 'cross',
        'family': 'pyramid_beam',
        'height': 0.041,
        'depth': 0.06,
        'near': 0.075,
        'friction': 0.8,
        'env': {},
        'description': 'Unseen pyramid_beam geometry (low obstacle, height=0.041m, depth=0.06m)',
    },
    {
        'name': 'ood_shape_skew_high',
        'base_route': 'bypass',
        'family': 'skew',
        'height': 0.062,
        'depth': 0.065,
        'near': 0.075,
        'friction': 0.8,
        'env': {},
        'description': 'Unseen diagonal skew geometry (high obstacle, height=0.062m, depth=0.065m)',
    },
    {
        'name': 'ood_low_friction_cross',
        'base_route': 'cross',
        'family': 'box',
        'height': 0.041,
        'depth': 0.05,
        'near': 0.08,
        'friction': 0.50,
        'env': {},
        'description': 'Low ground friction (mu=0.50) during low-obstacle crossing',
    },
    {
        'name': 'ood_push_disturbance_cross',
        'base_route': 'cross',
        'family': 'box',
        'height': 0.041,
        'depth': 0.05,
        'near': 0.08,
        'friction': 0.8,
        'env': {
            'BRUCE_PUSH_TIME_S': '4.5',
            'BRUCE_PUSH_DURATION_S': '0.15',
            'BRUCE_PUSH_FX': '0.0',
            'BRUCE_PUSH_FY': '3.5',
        },
        'description': 'Unseen lateral push impulse (3.5N for 0.15s at t=4.5s)',
    },
]


def _load_base_args(base_route):
    rows = relocate_recorded_paths(json.loads(REPORT.read_text()))['cumulative_results']
    row = next(r for r in rows if r['method'] == 'hierarchy' and r['success'] and r['route'] == base_route)
    return relocate_recorded_paths(json.loads(Path(row['arguments']).read_text()))


def _read_route_decision(run_dir):
    jsonl = run_dir / 'macro_route_decisions.jsonl'
    if jsonl.is_file() and jsonl.read_text().strip():
        return json.loads(jsonl.read_text().splitlines()[0])
    return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', choices=('hierarchy', 'flat', 'rule'),
                        default=['hierarchy', 'flat', 'rule'])
    parser.add_argument('--scenarios', nargs='+', default=[s['name'] for s in SCENARIOS])
    parser.add_argument('--models', type=Path, default=DEFAULT_MODELS)
    parser.add_argument('--route-models', type=Path, default=DEFAULT_ROUTE_MODELS)
    parser.add_argument('--route-envelope', type=Path, default=DEFAULT_ROUTE_ENVELOPE)
    args = parser.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    selected = [s for s in SCENARIOS if s['name'] in args.scenarios]
    if not selected:
        raise ValueError('No matching OOD scenarios selected')

    records = []
    for scenario in selected:
        base_payload = _load_base_args(scenario['base_route'])
        spec = shape_spec(
            scenario['family'],
            height=scenario['height'],
            depth=scenario['depth'],
            near=scenario['near'],
            width=base_payload.get('obstacle_width', 0.5),
        )
        spec_path = out / f"{scenario['name']}_obstacle_spec.json"
        spec_path.write_text(json.dumps(spec, indent=2) + '\n')

        for method in args.methods:
            run_dir = out / f"{scenario['name']}__{method}"
            arg_path = out / f"{scenario['name']}__{method}_arguments.json"
            payload = dict(base_payload)
            payload.update(
                out=str(run_dir),
                height=scenario['height'],
                depth=scenario['depth'],
                near=scenario['near'],
                friction=scenario['friction'],
                obstacle_spec=str(spec_path),
                step_route='auto',
            )
            arg_path.write_text(json.dumps(payload, indent=2) + '\n')

            env = dict(
                os.environ,
                BRUCE_PYTHON=sys.executable,
                PYTHONHASHSEED='0',
                OMP_NUM_THREADS='1',
                OPENBLAS_NUM_THREADS='1',
                **scenario['env'],
            )
            cmd = [
                sys.executable,
                str(ROOT / 'simulation/bruce_gpu_exec.py'),
                sys.executable,
                str(ROOT / 'simulation/bruce_autonomous_hjepa_sim.py'),
                '--arguments', str(arg_path),
                '--out', str(run_dir),
                '--method', method,
                '--models', str(args.models),
                '--route-models', str(args.route_models),
                '--route-envelope', str(args.route_envelope),
            ]
            print(f"[zeroshot] Running {scenario['name']} | {method} -> {run_dir}", flush=True)
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            (out / f"{scenario['name']}__{method}.log").write_text(proc.stdout)

            result_path = run_dir / 'result.json'
            result = json.loads(result_path.read_text()) if result_path.is_file() else {}
            route_info = _read_route_decision(run_dir)
            records.append({
                'scenario': scenario['name'],
                'description': scenario['description'],
                'method': method,
                'returncode': proc.returncode,
                'success': bool(result.get('success', False)),
                'outcome': result.get('outcome', 'error'),
                'route_selected': route_info.get('route'),
                'route_selection_mode': route_info.get('selection'),
                'learned_route_selection': result.get('strategy', {}).get('learned_route_selection'),
                'max_tilt_deg': result.get('max_tilt_deg'),
                'obstacle_contact': result.get('metrics', {}).get('obstacle_contact'),
                'time_s': result.get('time_s'),
                'run_dir': str(run_dir),
            })

    by_method = {}
    for method in args.methods:
        subset = [r for r in records if r['method'] == method]
        ok = sum(1 for r in subset if r['success'])
        by_method[method] = {
            'successes': ok,
            'trials': len(subset),
            'success_rate': ok / len(subset) if subset else 0.0,
        }

    summary = {
        'benchmark': 'zero_shot_ood_generalization_v1',
        'retrained': False,
        'end_to_end_autonomous': True,
        'by_method': by_method,
        'records': records,
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    lines = [
        '# Zero-Shot OOD Generalization Benchmark',
        '',
        'Frozen weights (no retraining); end-to-end autonomous macro route + micro step selection.',
        '',
        '## Summary by Method',
        '',
        '| Method | Successes | Trials | Success Rate |',
        '|---|---|---|---|',
    ]
    for method in args.methods:
        m = by_method[method]
        lines.append(f"| `{method}` | {m['successes']} | {m['trials']} | {m['success_rate']:.1%} |")
    lines.extend([
        '',
        '## Per-Scenario Details',
        '',
        '| Scenario | Method | Success | Outcome | Route Selected | Max Tilt (deg) | Collision |',
        '|---|---|---|---|---|---|---|',
    ])
    for r in records:
        tilt = f"{r['max_tilt_deg']:.2f}" if isinstance(r['max_tilt_deg'], (int, float)) else 'N/A'
        lines.append(
            f"| `{r['scenario']}` | `{r['method']}` | {r['success']} | `{r['outcome']}` | "
            f"`{r['route_selected']}` | {tilt} | {r['obstacle_contact']} |"
        )
    (out / 'report.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(summary['by_method'], indent=2), flush=True)


if __name__ == '__main__':
    main()
