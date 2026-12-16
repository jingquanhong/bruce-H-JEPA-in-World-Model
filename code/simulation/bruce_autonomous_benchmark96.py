"""Paired 96-run end-to-end autonomous macro+micro benchmark (Method B).

Evaluates 32 paired obstacle conditions (16 low + 16 high by default, balanced
across obstacle families) x 3 methods (hierarchy, flat, rule) = 96 runs.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from bruce_stress_benchmark import paired_tests

ROOT = Path(__file__).resolve().parents[1]
for sub in ('simulation', 'control', 'tools'):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

REPORT = ROOT.parent / 'results/experiments/bruce_hjepa_finish_20261206/reliability64_report_v1/report.json'
DEFAULT_MODELS = ROOT.parent / 'models/bruce_hjepa_finish_20261206/common_capture_worldmodels_v1'
DEFAULT_ROUTE_MODELS = ROOT.parent / 'models/bruce_hjepa_finish_20261206/macro_route_worldmodels_v1'
DEFAULT_ROUTE_ENVELOPE = ROOT.parent / 'models/bruce_hjepa_finish_20261206/macro_route_envelope_v2'


def wilson_ci(successes, trials, z=1.959963984540054):
    if trials <= 0:
        return 0.0, 0.0
    p = successes / trials
    denom = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * trials)) / trials) / denom
    return max(0.0, center - half), min(1.0, center + half)


def select_balanced(rows, n):
    by_family = defaultdict(list)
    for row in sorted(rows, key=lambda r: (r['family'], r['seed'])):
        by_family[row['family']].append(row)
    selected = []
    families = sorted(by_family)
    idx = 0
    while len(selected) < n:
        progressed = False
        for fam in families:
            if idx < len(by_family[fam]) and len(selected) < n:
                selected.append(by_family[fam][idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    return selected


def run_one(task):
    cond_id = task['condition_id']
    expected_route = task['expected_route']
    family = task['family']
    method = task['method']
    run_dir = task['run_dir']
    arg_path = task['arg_path']
    result_path = run_dir / 'result.json'
    if not result_path.is_file():
        env = dict(
            os.environ,
            BRUCE_PYTHON=sys.executable,
            PYTHONHASHSEED='0',
            OMP_NUM_THREADS='1',
            OPENBLAS_NUM_THREADS='1',
        )
        cmd = [
            sys.executable,
            str(ROOT / 'simulation/bruce_gpu_exec.py'),
            sys.executable,
            str(ROOT / 'simulation/bruce_autonomous_hjepa_sim.py'),
            '--arguments', str(arg_path),
            '--out', str(run_dir),
            '--method', method,
            '--models', str(task['models']),
            '--route-models', str(task['route_models']),
            '--route-envelope', str(task['route_envelope']),
            '--bypass-time-cost', str(task['bypass_time_cost']),
        ]
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (task['log_path']).write_text(proc.stdout)
        returncode = proc.returncode
    else:
        returncode = 0

    result = json.loads(result_path.read_text()) if result_path.is_file() else {}
    jsonl = run_dir / 'macro_route_decisions.jsonl'
    route_info = json.loads(jsonl.read_text().splitlines()[0]) if jsonl.is_file() and jsonl.read_text().strip() else {}
    return {
        'condition_id': cond_id,
        'seed': task['seed'],
        'family': family,
        'expected_route': expected_route,
        'method': method,
        'returncode': returncode,
        'success': bool(result.get('success', False)),
        'outcome': result.get('outcome', 'error'),
        'route_selected': route_info.get('route'),
        'route_matched': route_info.get('route') == expected_route,
        'macro_scores': route_info.get('scores'),
        'learned_route_selection': result.get('strategy', {}).get('learned_route_selection'),
        'max_tilt_deg': result.get('max_tilt_deg'),
        'obstacle_contact': result.get('metrics', {}).get('obstacle_contact'),
        'time_s': result.get('time_s'),
        'run_dir': str(run_dir),
    }


def summarize_group(rows):
    trials = len(rows)
    ok = sum(1 for r in rows if r['success'])
    matched = sum(1 for r in rows if r['route_matched'])
    lo, hi = wilson_ci(ok, trials)
    tilts = [r['max_tilt_deg'] for r in rows if isinstance(r['max_tilt_deg'], (int, float))]
    times = [r['time_s'] for r in rows if isinstance(r['time_s'], (int, float))]
    failures = dict(Counter(r['outcome'] for r in rows if not r['success']))
    return {
        'successes': ok,
        'trials': trials,
        'success_rate': ok / trials if trials else 0.0,
        'wilson95_lower': lo,
        'wilson95_upper': hi,
        'route_match_count': matched,
        'route_match_rate': matched / trials if trials else 0.0,
        'mean_max_tilt_deg': sum(tilts) / len(tilts) if tilts else None,
        'mean_time_s': sum(times) / len(times) if times else None,
        'failure_outcomes': failures,
    }


def latency_stats(records):
    out = {}
    for method in ('hierarchy', 'flat'):
        cold, steady = [], []
        for r in records:
            if r['method'] != method:
                continue
            jsonl = Path(r['run_dir']) / 'step_decisions.jsonl'
            if not jsonl.is_file():
                continue
            for line in jsonl.read_text().splitlines():
                if not line.strip():
                    continue
                ev = json.loads(line)
                ms = ev.get('inference_wall_s', 0.0) * 1000.0
                if ms <= 0.0:
                    continue
                if ev.get('stage') == 0:
                    cold.append(ms)
                else:
                    steady.append(ms)
        out[method] = {
            'cold_start_count': len(cold),
            'cold_start_mean_ms': float(np.mean(cold)) if cold else None,
            'steady_count': len(steady),
            'steady_mean_ms': float(np.mean(steady)) if steady else None,
            'steady_median_ms': float(np.median(steady)) if steady else None,
            'steady_p95_ms': float(np.percentile(steady, 95)) if steady else None,
            'steady_max_ms': float(np.max(steady)) if steady else None,
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--n-per-route', type=int, default=16)
    parser.add_argument('--n-low', type=int, default=None)
    parser.add_argument('--n-high', type=int, default=None)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--bypass-time-cost', type=float, default=3.5)
    parser.add_argument('--models', type=Path, default=DEFAULT_MODELS)
    parser.add_argument('--route-models', type=Path, default=DEFAULT_ROUTE_MODELS)
    parser.add_argument('--route-envelope', type=Path, default=DEFAULT_ROUTE_ENVELOPE)
    args = parser.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = relocate_recorded_paths(json.loads(REPORT.read_text()))
    h_rows = [r for r in report['cumulative_results'] if r['method'] == 'hierarchy']
    n_low = args.n_per_route if args.n_low is None else args.n_low
    n_high = args.n_per_route if args.n_high is None else args.n_high
    low_conds = select_balanced([r for r in h_rows if r['route'] == 'cross'], n_low)
    high_conds = select_balanced([r for r in h_rows if r['route'] == 'bypass'], n_high)
    conditions = low_conds + high_conds

    tasks = []
    for cond_idx, cond in enumerate(conditions):
        base_payload = relocate_recorded_paths(json.loads(Path(cond['arguments']).read_text()))
        expected_route = cond['route']
        cond_id = f"{expected_route}_{cond['family']}_s{cond['seed']}"
        for method in ('hierarchy', 'flat', 'rule'):
            run_dir = out / f"{cond_id}__{method}"
            arg_path = out / f"{cond_id}__{method}_arguments.json"
            payload = dict(base_payload)
            payload['out'] = str(run_dir)
            payload['step_route'] = 'auto'
            payload['video'] = True
            if not (run_dir / 'result.json').is_file():
                arg_path.write_text(json.dumps(payload, indent=2) + '\n')
            tasks.append({
                'condition_id': cond_id,
                'seed': cond['seed'],
                'family': cond['family'],
                'expected_route': expected_route,
                'method': method,
                'run_dir': run_dir,
                'arg_path': arg_path,
                'log_path': out / f"{cond_id}__{method}.log",
                'models': args.models,
                'route_models': args.route_models,
                'route_envelope': args.route_envelope,
                'bypass_time_cost': args.bypass_time_cost,
            })

    records = []
    total = len(tasks)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(run_one, t) for t in tasks]
        for done_idx, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            records.append(rec)
            print(
                f"[done {done_idx}/{total}] {rec['condition_id']} | {rec['method']} | "
                f"success={rec['success']} ({rec['outcome']}) | route={rec['route_selected']} "
                f"(expected={rec['expected_route']})",
                flush=True,
            )

    records.sort(key=lambda r: (r['expected_route'], r['family'], r['seed'], r['method']))
    by_method = {}
    by_method_route = {}
    for method in ('hierarchy', 'flat', 'rule'):
        m_rows = [r for r in records if r['method'] == method]
        by_method[method] = summarize_group(m_rows)
        by_method_route[method] = {
            'low_cross': summarize_group([r for r in m_rows if r['expected_route'] == 'cross']),
            'high_bypass': summarize_group([r for r in m_rows if r['expected_route'] == 'bypass']),
        }

    paired_stats = {
        'overall': paired_tests(records),
        'high_bypass': paired_tests([r for r in records if r['expected_route'] == 'bypass']),
    }
    latency = latency_stats(records)

    summary = {
        'benchmark': 'end_to_end_autonomous_paired_v2',
        'conditions': len(conditions),
        'n_low': len(low_conds),
        'n_high': len(high_conds),
        'total_runs': len(records),
        'bypass_time_cost': args.bypass_time_cost,
        'by_method': by_method,
        'by_method_and_route': by_method_route,
        'paired_statistics': paired_stats,
        'inference_latency_ms': latency,
        'records': records,
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    lines = [
        '# End-to-End Autonomous Route + Micro-Step Paired Benchmark',
        '',
        f'- Paired conditions: {len(conditions)} ({len(low_conds)} low + {len(high_conds)} high)',
        f'- Total runs: {len(records)} | `bypass_time_cost`: {args.bypass_time_cost}',
        '',
        '## Overall Summary',
        '',
        '| Method | Successes | Trials | Success Rate | Wilson 95% CI | Route Match | Mean Tilt (deg) |',
        '|---|---|---|---|---|---|---|',
    ]
    for method in ('hierarchy', 'flat', 'rule'):
        g = by_method[method]
        ci = f"[{g['wilson95_lower']:.1%}, {g['wilson95_upper']:.1%}]"
        tilt = f"{g['mean_max_tilt_deg']:.2f}" if g['mean_max_tilt_deg'] is not None else 'N/A'
        lines.append(
            f"| `{method}` | {g['successes']} | {g['trials']} | {g['success_rate']:.1%} | {ci} | "
            f"{g['route_match_count']}/{g['trials']} ({g['route_match_rate']:.1%}) | {tilt} |"
        )
    lines.extend([
        '',
        '## Breakdown by Expected Route',
        '',
        '| Method | Group | Successes | Route Match | Mean Time (s) | Failures |',
        '|---|---|---|---|---|---|',
    ])
    for method in ('hierarchy', 'flat', 'rule'):
        for key, label in (('low_cross', 'Low (expected cross)'), ('high_bypass', 'High (expected bypass)')):
            g = by_method_route[method][key]
            t_str = f"{g['mean_time_s']:.2f}" if g['mean_time_s'] is not None else 'N/A'
            lines.append(
                f"| `{method}` | {label} | {g['successes']}/{g['trials']} ({g['success_rate']:.1%}) | "
                f"{g['route_match_count']}/{g['trials']} ({g['route_match_rate']:.1%}) | {t_str} | {g['failure_outcomes']} |"
            )
    lines.extend([
        '',
        '## Paired Statistical Hypothesis Tests',
        '',
        '| Scope | Comparison | Discordant (H+/M- vs H-/M+) | McNemar p (2-sided / 1-sided) | `tilt_over15` Avoidance p (2-sided / 1-sided) | Mean Tilt (deg) | Paired-t p (1-sided) |',
        '|---|---|---|---|---|---|---|',
    ])
    for scope in ('overall', 'high_bypass'):
        for key, st in paired_stats[scope].items():
            mt_h = f"{st['mean_tilt_hierarchy_deg']:.2f}" if st['mean_tilt_hierarchy_deg'] is not None else 'N/A'
            mt_b = f"{st['mean_tilt_baseline_deg']:.2f}" if st['mean_tilt_baseline_deg'] is not None else 'N/A'
            lines.append(
                f"| `{scope}` | `{key}` | {st['discordant_h_win']} vs {st['discordant_baseline_win']} | "
                f"{st['mcnemar_two_sided_p']:.4f} / {st['mcnemar_one_sided_p']:.4f} | "
                f"{st['tilt_avoidance_mcnemar_two_sided_p']:.4f} / {st['tilt_avoidance_mcnemar_one_sided_p']:.4f} | "
                f"{mt_h} vs {mt_b} | {st['paired_t_tilt_one_sided_p']:.4f} |"
            )
    lines.extend([
        '',
        '## Online Replanning Inference Latency (50 Hz control loop = 20 ms budget)',
        '',
        '| Method | Steady Calls | Mean (ms) | Median (ms) | P95 (ms) | Max (ms) | Cold-Start Mean (ms) |',
        '|---|---|---|---|---|---|---|',
    ])
    for method in ('hierarchy', 'flat'):
        lt = latency[method]
        if lt['steady_count']:
            lines.append(
                f"| `{method}` | {lt['steady_count']} | {lt['steady_mean_ms']:.2f} | "
                f"{lt['steady_median_ms']:.2f} | {lt['steady_p95_ms']:.2f} | {lt['steady_max_ms']:.2f} | "
                f"{lt['cold_start_mean_ms']:.1f} |"
            )
    (out / 'report.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'by_method': by_method, 'paired_statistics': paired_stats, 'inference_latency_ms': latency}, indent=2), flush=True)


if __name__ == '__main__':
    main()
