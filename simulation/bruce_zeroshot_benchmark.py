"""Zero-shot OOD generalization benchmark for frozen H-JEPA vs. Flat-JEPA vs. Rule (Method A).

Evaluates frozen weights (zero retraining) under unseen obstacle shapes,
reduced ground friction, payload mass shift, and external lateral push
disturbances using calibrated end-to-end autonomous route + micro-step selection.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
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
        'description': 'Unseen pyramid_beam geometry (low, h=0.041m, d=0.06m)',
    },
    {
        'name': 'ood_shape_trapezoid_low',
        'base_route': 'cross',
        'family': 'trapezoid',
        'height': 0.040,
        'depth': 0.055,
        'near': 0.08,
        'friction': 0.8,
        'env': {},
        'description': 'Unseen trapezoid geometry (low, h=0.040m, d=0.055m)',
    },
    {
        'name': 'ood_shape_stair_pair_low',
        'base_route': 'cross',
        'family': 'stair_pair',
        'height': 0.041,
        'depth': 0.06,
        'near': 0.08,
        'friction': 0.8,
        'env': {},
        'description': 'Unseen stair_pair stepped geometry (low, h=0.041m, d=0.06m)',
    },
    {
        'name': 'ood_shape_staggered_low',
        'base_route': 'cross',
        'family': 'staggered_bar',
        'height': 0.040,
        'depth': 0.055,
        'near': 0.08,
        'friction': 0.8,
        'env': {},
        'description': 'Unseen staggered_bar asymmetric faces (low, h=0.040m, d=0.055m)',
    },
    {
        'name': 'ood_shape_round_triangle_low',
        'base_route': 'cross',
        'family': 'round_triangle',
        'height': 0.040,
        'depth': 0.055,
        'near': 0.08,
        'friction': 0.8,
        'env': {},
        'description': 'Unseen compound round_triangle geometry (low, h=0.040m, d=0.055m)',
    },
    {
        'name': 'ood_shape_trapezoid_high',
        'base_route': 'bypass',
        'family': 'trapezoid',
        'height': 0.060,
        'depth': 0.055,
        'near': 0.08,
        'friction': 0.8,
        'env': {},
        'description': 'Unseen trapezoid geometry (high, h=0.060m, d=0.055m)',
    },
    {
        'name': 'ood_shape_chamfered_high',
        'base_route': 'bypass',
        'family': 'chamfered',
        'height': 0.060,
        'depth': 0.055,
        'near': 0.08,
        'friction': 0.8,
        'env': {},
        'description': 'Unseen chamfered geometry (high, h=0.060m, d=0.055m)',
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
        'name': 'ood_mass_heavy_bypass',
        'base_route': 'bypass',
        'family': 'box',
        'height': 0.060,
        'depth': 0.05,
        'near': 0.08,
        'friction': 0.8,
        'mass_scale': 1.12,
        'env': {},
        'description': 'Unseen +12% payload mass shift (mass_scale=1.12) on high obstacle',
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


def wilson_ci(successes, trials, z=1.959963984540054):
    if trials <= 0:
        return 0.0, 0.0
    p = successes / trials
    denom = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * trials)) / trials) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _load_base_args(base_route):
    rows = relocate_recorded_paths(json.loads(REPORT.read_text()))['cumulative_results']
    row = next(r for r in rows if r['method'] == 'hierarchy' and r['success'] and r['route'] == base_route)
    return relocate_recorded_paths(json.loads(Path(row['arguments']).read_text()))


def _read_route_decision(run_dir):
    jsonl = run_dir / 'macro_route_decisions.jsonl'
    if jsonl.is_file() and jsonl.read_text().strip():
        return json.loads(jsonl.read_text().splitlines()[0])
    return {}


def _run_one(task):
    scenario = task['scenario']
    method = task['method']
    run_dir = task['run_dir']
    result_path = run_dir / 'result.json'
    if not result_path.is_file():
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
            '--arguments', str(task['arg_path']),
            '--out', str(run_dir),
            '--method', method,
            '--models', str(task['models']),
            '--route-models', str(task['route_models']),
            '--route-envelope', str(task['route_envelope']),
            '--bypass-time-cost', str(task['bypass_time_cost']),
        ]
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        task['log_path'].write_text(proc.stdout)
        returncode = proc.returncode
    else:
        returncode = 0

    result = json.loads(result_path.read_text()) if result_path.is_file() else {}
    route_info = _read_route_decision(run_dir)
    expected_route = scenario['base_route']
    return {
        'scenario': scenario['name'],
        'description': scenario['description'],
        'expected_route': expected_route,
        'method': method,
        'returncode': returncode,
        'success': bool(result.get('success', False)),
        'outcome': result.get('outcome', 'error'),
        'route_selected': route_info.get('route'),
        'route_matched': route_info.get('route') == expected_route,
        'route_selection_mode': route_info.get('selection'),
        'learned_route_selection': result.get('strategy', {}).get('learned_route_selection'),
        'max_tilt_deg': result.get('max_tilt_deg'),
        'obstacle_contact': result.get('metrics', {}).get('obstacle_contact'),
        'time_s': result.get('time_s'),
        'run_dir': str(run_dir),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', choices=('hierarchy', 'flat', 'rule'),
                        default=['hierarchy', 'flat', 'rule'])
    parser.add_argument('--scenarios', nargs='+', default=[s['name'] for s in SCENARIOS])
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--bypass-time-cost', type=float, default=3.5)
    parser.add_argument('--models', type=Path, default=DEFAULT_MODELS)
    parser.add_argument('--route-models', type=Path, default=DEFAULT_ROUTE_MODELS)
    parser.add_argument('--route-envelope', type=Path, default=DEFAULT_ROUTE_ENVELOPE)
    args = parser.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    selected = [s for s in SCENARIOS if s['name'] in args.scenarios]
    if not selected:
        raise ValueError('No matching OOD scenarios selected')

    base_cache = {}
    tasks = []
    for scenario in selected:
        if scenario['base_route'] not in base_cache:
            base_cache[scenario['base_route']] = _load_base_args(scenario['base_route'])
        base_payload = base_cache[scenario['base_route']]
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
                video=True,
            )
            if 'mass_scale' in scenario:
                payload['mass_scale'] = scenario['mass_scale']
            if not (run_dir / 'result.json').is_file():
                arg_path.write_text(json.dumps(payload, indent=2) + '\n')
            tasks.append({
                'scenario': scenario,
                'method': method,
                'run_dir': run_dir,
                'arg_path': arg_path,
                'log_path': out / f"{scenario['name']}__{method}.log",
                'models': args.models,
                'route_models': args.route_models,
                'route_envelope': args.route_envelope,
                'bypass_time_cost': args.bypass_time_cost,
            })

    records = []
    total = len(tasks)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(_run_one, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            records.append(rec)
            print(
                f"[zeroshot {idx}/{total}] {rec['scenario']} | {rec['method']} -> "
                f"success={rec['success']} ({rec['outcome']}) | route={rec['route_selected']}",
                flush=True,
            )

    order = {s['name']: i for i, s in enumerate(selected)}
    m_order = {m: i for i, m in enumerate(args.methods)}
    records.sort(key=lambda r: (order[r['scenario']], m_order[r['method']]))

    by_method = {}
    for method in args.methods:
        subset = [r for r in records if r['method'] == method]
        ok = sum(1 for r in subset if r['success'])
        matched = sum(1 for r in subset if r['route_matched'])
        lo, hi = wilson_ci(ok, len(subset))
        tilts = [r['max_tilt_deg'] for r in subset if isinstance(r['max_tilt_deg'], (int, float))]
        by_method[method] = {
            'successes': ok,
            'trials': len(subset),
            'success_rate': ok / len(subset) if subset else 0.0,
            'wilson95_lower': lo,
            'wilson95_upper': hi,
            'route_match_count': matched,
            'route_match_rate': matched / len(subset) if subset else 0.0,
            'mean_max_tilt_deg': sum(tilts) / len(tilts) if tilts else None,
        }

    summary = {
        'benchmark': 'zero_shot_ood_generalization_v2',
        'retrained': False,
        'end_to_end_autonomous': True,
        'bypass_time_cost': args.bypass_time_cost,
        'by_method': by_method,
        'records': records,
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    lines = [
        '# Zero-Shot OOD Generalization Benchmark (Calibrated)',
        '',
        f'Frozen weights (no retraining); end-to-end autonomous macro route + micro step selection (`bypass_time_cost={args.bypass_time_cost}`).',
        '',
        '## Summary by Method',
        '',
        '| Method | Successes | Trials | Success Rate | Wilson 95% CI | Route Match | Mean Max Tilt (deg) |',
        '|---|---|---|---|---|---|---|',
    ]
    for method in args.methods:
        m = by_method[method]
        ci = f"[{m['wilson95_lower']:.1%}, {m['wilson95_upper']:.1%}]"
        tilt = f"{m['mean_max_tilt_deg']:.2f}" if m['mean_max_tilt_deg'] is not None else 'N/A'
        lines.append(
            f"| `{method}` | {m['successes']} | {m['trials']} | {m['success_rate']:.1%} | {ci} | "
            f"{m['route_match_count']}/{m['trials']} ({m['route_match_rate']:.1%}) | {tilt} |"
        )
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
