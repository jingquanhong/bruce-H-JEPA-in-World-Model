"""Zero-shot OOD generalization benchmark for frozen H-JEPA vs. Flat-JEPA vs. Rule (Method A).

Supports both the 10-scenario quick suite (`--suite quick10`) and the full
192-run paired multi-seed OOD suite (`--suite paired192`, 8 OOD scenarios x 8 fresh
seeds = 64 paired conditions x 3 methods = 192 runs, zero retraining).
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
from collections import Counter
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

from bruce_stress_benchmark import paired_tests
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

PAIRED192_SCENARIOS = [
    {
        'name': 'ood_pyramid_low',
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
        'name': 'ood_stair_pair_low',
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
        'name': 'ood_trapezoid_low_friction',
        'base_route': 'cross',
        'family': 'trapezoid',
        'height': 0.041,
        'depth': 0.055,
        'near': 0.08,
        'friction': 0.50,
        'env': {},
        'description': 'Unseen trapezoid + low friction (mu=0.50, h=0.041m)',
    },
    {
        'name': 'ood_round_tri_push_low',
        'base_route': 'cross',
        'family': 'round_triangle',
        'height': 0.040,
        'depth': 0.055,
        'near': 0.08,
        'friction': 0.8,
        'push_fy_alternating': 3.5,
        'env': {
            'BRUCE_PUSH_TIME_S': '4.5',
            'BRUCE_PUSH_DURATION_S': '0.15',
            'BRUCE_PUSH_FX': '0.0',
        },
        'description': 'Unseen round_triangle + alternating ±3.5N push at t=4.5s',
    },
    {
        'name': 'ood_trapezoid_high',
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
        'name': 'ood_chamfered_high',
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
        'name': 'ood_roof_offset_high',
        'base_route': 'bypass',
        'family': 'roof_offset',
        'height': 0.060,
        'depth': 0.055,
        'near': 0.08,
        'friction': 0.8,
        'env': {},
        'description': 'Unseen asymmetric roof_offset geometry (high, h=0.060m)',
    },
    {
        'name': 'ood_double_low_friction_high',
        'base_route': 'bypass',
        'family': 'double',
        'height': 0.060,
        'depth': 0.055,
        'near': 0.08,
        'friction': 0.65,
        'env': {},
        'description': 'Unseen double-bar + reduced friction (mu=0.65, h=0.060m)',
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
            **task['env'],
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
        if task.get('ppo_policy') is not None:
            cmd.extend(['--ppo-policy', str(task['ppo_policy'])])
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        task['log_path'].write_text(proc.stdout)
        returncode = proc.returncode
    else:
        returncode = 0

    result = json.loads(result_path.read_text()) if result_path.is_file() else {}
    route_info = _read_route_decision(run_dir)
    expected_route = scenario['base_route']
    return {
        'condition_id': task['condition_id'],
        'scenario': scenario['name'],
        'seed': task['seed'],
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


def _summarize_subset(subset):
    trials = len(subset)
    ok = sum(1 for r in subset if r['success'])
    matched = sum(1 for r in subset if r['route_matched'])
    lo, hi = wilson_ci(ok, trials)
    tilts = [r['max_tilt_deg'] for r in subset if isinstance(r['max_tilt_deg'], (int, float))]
    failures = dict(Counter(r['outcome'] for r in subset if not r['success']))
    return {
        'successes': ok,
        'trials': trials,
        'success_rate': ok / trials if trials else 0.0,
        'wilson95_lower': lo,
        'wilson95_upper': hi,
        'route_match_count': matched,
        'route_match_rate': matched / trials if trials else 0.0,
        'tilt_over15_count': failures.get('tilt_over15', 0),
        'mean_max_tilt_deg': sum(tilts) / len(tilts) if tilts else None,
        'failure_outcomes': failures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--suite', choices=('quick10', 'paired192'), default='paired192')
    parser.add_argument('--seeds-per-scenario', type=int, default=8)
    parser.add_argument('--methods', nargs='+', choices=('hierarchy', 'flat', 'rule', 'ppo'),
                        default=['hierarchy', 'flat', 'rule'])
    parser.add_argument('--ppo-policy', type=Path, default=None)
    parser.add_argument('--scenarios', nargs='+')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--bypass-time-cost', type=float, default=3.5)
    parser.add_argument('--models', type=Path, default=DEFAULT_MODELS)
    parser.add_argument('--route-models', type=Path, default=DEFAULT_ROUTE_MODELS)
    parser.add_argument('--route-envelope', type=Path, default=DEFAULT_ROUTE_ENVELOPE)
    args = parser.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pool_scenarios = SCENARIOS if args.suite == 'quick10' else PAIRED192_SCENARIOS
    selected = [s for s in pool_scenarios if not args.scenarios or s['name'] in args.scenarios]
    if not selected:
        raise ValueError('No matching OOD scenarios selected')

    n_seeds = 1 if (args.suite == 'quick10' and args.seeds_per_scenario == 8 and '--seeds-per-scenario' not in sys.argv) else args.seeds_per_scenario
    base_cache = {}
    tasks = []
    for s_idx, scenario in enumerate(selected):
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

        for k in range(n_seeds):
            seed = int(base_payload['seed']) if n_seeds == 1 else (96001 + s_idx * 20 + k)
            cond_id = scenario['name'] if n_seeds == 1 else f"{scenario['name']}_s{seed}"
            env = dict(scenario.get('env', {}))
            if 'push_fy_alternating' in scenario:
                amp = float(scenario['push_fy_alternating'])
                env['BRUCE_PUSH_FY'] = str(amp if (k % 2 == 0) else -amp)
            for method in args.methods:
                run_dir = out / f"{cond_id}__{method}"
                arg_path = out / f"{cond_id}__{method}_arguments.json"
                payload = dict(base_payload)
                payload.update(
                    out=str(run_dir),
                    seed=seed,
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
                    'condition_id': cond_id,
                    'seed': seed,
                    'scenario': scenario,
                    'method': method,
                    'run_dir': run_dir,
                    'arg_path': arg_path,
                    'log_path': out / f"{cond_id}__{method}.log",
                    'env': env,
                    'models': args.models,
                    'route_models': args.route_models,
                    'route_envelope': args.route_envelope,
                    'bypass_time_cost': args.bypass_time_cost,
                    'ppo_policy': args.ppo_policy,
                })

    records = []
    total = len(tasks)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(_run_one, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            records.append(rec)
            print(
                f"[zeroshot {idx}/{total}] {rec['condition_id']} | {rec['method']} -> "
                f"success={rec['success']} ({rec['outcome']}) | route={rec['route_selected']}",
                flush=True,
            )

    order = {s['name']: i for i, s in enumerate(selected)}
    m_order = {m: i for i, m in enumerate(args.methods)}
    records.sort(key=lambda r: (order[r['scenario']], r['seed'], m_order[r['method']]))

    by_method = {m: _summarize_subset([r for r in records if r['method'] == m]) for m in args.methods}
    by_method_and_route = {
        m: {
            'low_cross': _summarize_subset([r for r in records if r['method'] == m and r['expected_route'] == 'cross']),
            'high_bypass': _summarize_subset([r for r in records if r['method'] == m and r['expected_route'] == 'bypass']),
        }
        for m in args.methods
    }
    by_scenario = {
        s['name']: {m: _summarize_subset([r for r in records if r['scenario'] == s['name'] and r['method'] == m])
                    for m in args.methods}
        for s in selected
    }
    paired_stats = {}
    if {'hierarchy', 'flat', 'rule'}.issubset(set(args.methods)):
        paired_stats = {
            'overall': paired_tests(records),
            'low_cross': paired_tests([r for r in records if r['expected_route'] == 'cross']),
            'high_bypass': paired_tests([r for r in records if r['expected_route'] == 'bypass']),
        }

    summary = {
        'benchmark': f'zero_shot_ood_{args.suite}_v1',
        'suite': args.suite,
        'seeds_per_scenario': n_seeds,
        'conditions': len(selected) * n_seeds,
        'total_runs': len(records),
        'retrained': False,
        'end_to_end_autonomous': True,
        'bypass_time_cost': args.bypass_time_cost,
        'by_method': by_method,
        'by_method_and_route': by_method_and_route,
        'by_scenario': by_scenario,
        'paired_statistics': paired_stats,
        'records': records,
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    lines = [
        f'# Zero-Shot OOD Generalization Benchmark ({args.suite}, {len(records)} runs)',
        '',
        f'- Paired OOD conditions: {len(selected)} scenarios × {n_seeds} fresh seeds = {len(selected) * n_seeds} conditions × {len(args.methods)} methods = {len(records)} runs',
        f'- Frozen weights (zero retraining); `bypass_time_cost={args.bypass_time_cost}`',
        '',
        '## Overall Summary',
        '',
        '| Method | Successes | Trials | Success Rate | Wilson 95% CI | Route Match | `tilt_over15` | Mean Max Tilt (deg) |',
        '|---|---|---|---|---|---|---|---|',
    ]
    for method in args.methods:
        m = by_method[method]
        ci = f"[{m['wilson95_lower']:.1%}, {m['wilson95_upper']:.1%}]"
        tilt = f"{m['mean_max_tilt_deg']:.2f}" if m['mean_max_tilt_deg'] is not None else 'N/A'
        lines.append(
            f"| `{method}` | {m['successes']} | {m['trials']} | {m['success_rate']:.1%} | {ci} | "
            f"{m['route_match_count']}/{m['trials']} ({m['route_match_rate']:.1%}) | {m['tilt_over15_count']} | {tilt} |"
        )
    m_headers = ' | '.join(f'`{m}`' for m in args.methods)
    m_sep = ' | '.join(['---'] * len(args.methods))
    lines.extend([
        '',
        '## Breakdown by Unseen OOD Scenario',
        '',
        f'| Scenario | Expected Route | {m_headers} |',
        f'|---|---|{m_sep}|',
    ])
    for s in selected:
        row_cells = []
        for m in args.methods:
            g = by_scenario[s['name']][m]
            row_cells.append(f"{g['successes']}/{g['trials']} ({g['success_rate']:.1%})")
        lines.append(f"| `{s['name']}` | `{s['base_route']}` | " + " | ".join(row_cells) + " |")
    if paired_stats:
        lines.extend([
            '',
            '## Paired Statistical Hypothesis Tests',
            '',
            '| Scope | Comparison | Discordant (H+/M- vs H-/M+) | McNemar p (2-sided / 1-sided) | `tilt_over15` Avoidance p (2-sided / 1-sided) | Mean Tilt (deg) | Paired-t p (1-sided) |',
            '|---|---|---|---|---|---|---|',
        ])
        for scope in ('overall', 'low_cross', 'high_bypass'):
            for key, st in paired_stats[scope].items():
                mt_h = f"{st['mean_tilt_hierarchy_deg']:.2f}" if st['mean_tilt_hierarchy_deg'] is not None else 'N/A'
                mt_b = f"{st['mean_tilt_baseline_deg']:.2f}" if st['mean_tilt_baseline_deg'] is not None else 'N/A'
                lines.append(
                    f"| `{scope}` | `{key}` | {st['discordant_h_win']} vs {st['discordant_baseline_win']} | "
                    f"{st['mcnemar_two_sided_p']:.4f} / {st['mcnemar_one_sided_p']:.4f} | "
                    f"{st['tilt_avoidance_mcnemar_two_sided_p']:.4f} / {st['tilt_avoidance_mcnemar_one_sided_p']:.4f} | "
                    f"{mt_h} vs {mt_b} | {st['paired_t_tilt_one_sided_p']:.4f} |"
                )
    (out / 'report.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'by_method': by_method, 'paired_statistics': paired_stats}, indent=2), flush=True)


if __name__ == '__main__':
    main()
