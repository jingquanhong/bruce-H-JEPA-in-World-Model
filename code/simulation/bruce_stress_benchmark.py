"""Paired multi-step bypass stress-test benchmark with exact paired hypothesis tests.

Evaluates frozen H-JEPA, Flat-JEPA, and Rule under identical elevated
sensor/motor noise + reduced friction (Group A) and mid-detour lateral push
impulses (Group B), then computes exact McNemar's test and paired tilt tests.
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
from scipy import stats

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
            '--method', task['method'],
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
    jsonl = run_dir / 'macro_route_decisions.jsonl'
    route_info = json.loads(jsonl.read_text().splitlines()[0]) if jsonl.is_file() and jsonl.read_text().strip() else {}
    return {
        'condition_id': task['condition_id'],
        'group': task['group'],
        'seed': task['seed'],
        'family': task['family'],
        'method': task['method'],
        'returncode': returncode,
        'success': bool(result.get('success', False)),
        'outcome': result.get('outcome', 'error'),
        'route_selected': route_info.get('route'),
        'max_tilt_deg': result.get('max_tilt_deg'),
        'obstacle_contact': result.get('metrics', {}).get('obstacle_contact'),
        'time_s': result.get('time_s'),
        'run_dir': str(run_dir),
    }


def summarize_group(rows):
    trials = len(rows)
    ok = sum(1 for r in rows if r['success'])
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
        'tilt_over15_count': failures.get('tilt_over15', 0),
        'mean_max_tilt_deg': sum(tilts) / len(tilts) if tilts else None,
        'mean_time_s': sum(times) / len(times) if times else None,
        'failure_outcomes': failures,
    }


def paired_tests(records):
    by_cond = {}
    for r in records:
        by_cond.setdefault(r['condition_id'], {})[r['method']] = r
    cond_ids = sorted(by_cond)
    results = {}
    baselines = [b for b in ('rule', 'flat', 'ppo') if all(b in by_cond[c] for c in cond_ids)]
    for baseline in baselines:
        h_ok = [by_cond[c]['hierarchy']['success'] for c in cond_ids]
        b_ok = [by_cond[c][baseline]['success'] for c in cond_ids]
        disc_h_win = sum(1 for h, b in zip(h_ok, b_ok) if h and not b)
        disc_b_win = sum(1 for h, b in zip(h_ok, b_ok) if not h and b)
        n_disc = disc_h_win + disc_b_win
        mcnemar_two = float(stats.binomtest(disc_h_win, n_disc, 0.5, alternative='two-sided').pvalue) if n_disc else 1.0
        mcnemar_one = float(stats.binomtest(disc_h_win, n_disc, 0.5, alternative='greater').pvalue) if n_disc else 1.0

        h_no_tilt = [by_cond[c]['hierarchy']['outcome'] != 'tilt_over15' for c in cond_ids]
        b_no_tilt = [by_cond[c][baseline]['outcome'] != 'tilt_over15' for c in cond_ids]
        t_h_win = sum(1 for h, b in zip(h_no_tilt, b_no_tilt) if h and not b)
        t_b_win = sum(1 for h, b in zip(h_no_tilt, b_no_tilt) if not h and b)
        n_t_disc = t_h_win + t_b_win
        tilt_mcnemar_two = float(stats.binomtest(t_h_win, n_t_disc, 0.5, alternative='two-sided').pvalue) if n_t_disc else 1.0
        tilt_mcnemar_one = float(stats.binomtest(t_h_win, n_t_disc, 0.5, alternative='greater').pvalue) if n_t_disc else 1.0

        pairs = [
            (by_cond[c]['hierarchy']['max_tilt_deg'], by_cond[c][baseline]['max_tilt_deg'])
            for c in cond_ids
            if isinstance(by_cond[c]['hierarchy']['max_tilt_deg'], (int, float))
            and isinstance(by_cond[c][baseline]['max_tilt_deg'], (int, float))
        ]
        h_tilts = np.array([p[0] for p in pairs], dtype=float)
        b_tilts = np.array([p[1] for p in pairs], dtype=float)
        diffs = b_tilts - h_tilts
        if len(diffs) >= 2 and np.any(diffs != 0):
            t_p = float(stats.ttest_rel(b_tilts, h_tilts, alternative='greater').pvalue)
            try:
                w_p = float(stats.wilcoxon(b_tilts, h_tilts, alternative='greater').pvalue)
            except ValueError:
                w_p = 1.0
        else:
            t_p, w_p = 1.0, 1.0

        results[f'hierarchy_vs_{baseline}'] = {
            'paired_conditions': len(cond_ids),
            'hierarchy_successes': sum(h_ok),
            'baseline_successes': sum(b_ok),
            'discordant_h_win': disc_h_win,
            'discordant_baseline_win': disc_b_win,
            'mcnemar_two_sided_p': mcnemar_two,
            'mcnemar_one_sided_p': mcnemar_one,
            'tilt_avoidance_discordant_h_win': t_h_win,
            'tilt_avoidance_discordant_baseline_win': t_b_win,
            'tilt_avoidance_mcnemar_two_sided_p': tilt_mcnemar_two,
            'tilt_avoidance_mcnemar_one_sided_p': tilt_mcnemar_one,
            'mean_tilt_hierarchy_deg': float(h_tilts.mean()) if len(h_tilts) else None,
            'mean_tilt_baseline_deg': float(b_tilts.mean()) if len(b_tilts) else None,
            'paired_t_tilt_one_sided_p': t_p,
            'wilcoxon_tilt_one_sided_p': w_p,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--n-noise', type=int, default=16)
    parser.add_argument('--n-push', type=int, default=8)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--bypass-time-cost', type=float, default=3.5)
    parser.add_argument('--models', type=Path, default=DEFAULT_MODELS)
    parser.add_argument('--route-models', type=Path, default=DEFAULT_ROUTE_MODELS)
    parser.add_argument('--route-envelope', type=Path, default=DEFAULT_ROUTE_ENVELOPE)
    args = parser.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = relocate_recorded_paths(json.loads(REPORT.read_text()))
    high_rows = [r for r in report['cumulative_results'] if r['method'] == 'hierarchy' and r['route'] == 'bypass']

    noise_conds = select_balanced(high_rows, args.n_noise)
    used_seeds = {r['seed'] for r in noise_conds}
    remaining = [r for r in high_rows if r['seed'] not in used_seeds]
    push_conds = select_balanced(remaining, args.n_push)

    tasks = []
    specs = [('noise_friction', r) for r in noise_conds] + [('mid_detour_push', r) for r in push_conds]
    for idx, (group, cond) in enumerate(specs):
        base_payload = relocate_recorded_paths(json.loads(Path(cond['arguments']).read_text()))
        cond_id = f"{group}_{cond['family']}_s{cond['seed']}"
        env = {}
        if group == 'mid_detour_push':
            fy = 2.5 if (idx % 2 == 0) else -2.5
            env = {
                'BRUCE_PUSH_TIME_S': '10.0',
                'BRUCE_PUSH_DURATION_S': '0.15',
                'BRUCE_PUSH_FX': '0.0',
                'BRUCE_PUSH_FY': str(fy),
            }
        for method in ('hierarchy', 'flat', 'rule'):
            run_dir = out / f"{cond_id}__{method}"
            arg_path = out / f"{cond_id}__{method}_arguments.json"
            payload = dict(base_payload)
            payload['out'] = str(run_dir)
            payload['step_route'] = 'auto'
            payload['video'] = True
            if group == 'noise_friction':
                payload['sensor_noise'] = 0.50
                payload['motor_noise'] = 0.50
                payload['friction'] = 0.65
            if not (run_dir / 'result.json').is_file():
                arg_path.write_text(json.dumps(payload, indent=2) + '\n')
            tasks.append({
                'condition_id': cond_id,
                'group': group,
                'seed': cond['seed'],
                'family': cond['family'],
                'method': method,
                'run_dir': run_dir,
                'arg_path': arg_path,
                'log_path': out / f"{cond_id}__{method}.log",
                'env': env,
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
                f"[stress {done_idx}/{total}] {rec['condition_id']} | {rec['method']} -> "
                f"success={rec['success']} ({rec['outcome']}) | tilt={rec['max_tilt_deg']}",
                flush=True,
            )

    records.sort(key=lambda r: (r['group'], r['family'], r['seed'], r['method']))
    by_method = {}
    by_method_group = {}
    for method in ('hierarchy', 'flat', 'rule'):
        m_rows = [r for r in records if r['method'] == method]
        by_method[method] = summarize_group(m_rows)
        by_method_group[method] = {
            grp: summarize_group([r for r in m_rows if r['group'] == grp])
            for grp in ('noise_friction', 'mid_detour_push')
            if any(r['group'] == grp for r in m_rows)
        }
    stats_out = paired_tests(records)

    summary = {
        'benchmark': 'multistep_bypass_stress_v1',
        'conditions': len(specs),
        'n_noise': len(noise_conds),
        'n_push': len(push_conds),
        'total_runs': len(records),
        'bypass_time_cost': args.bypass_time_cost,
        'by_method': by_method,
        'by_method_and_group': by_method_group,
        'paired_statistics': stats_out,
        'records': records,
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    lines = [
        '# Multi-Step Bypass Stress-Test Paired Benchmark',
        '',
        f'- Conditions: {len(specs)} ({len(noise_conds)} elevated noise/low friction + {len(push_conds)} mid-detour push) × 3 methods = {len(records)} runs',
        f'- `bypass_time_cost`: {args.bypass_time_cost} | Group A: `sensor_noise=0.50, motor_noise=0.50, friction=0.65` | Group B: `±2.5N` lateral push (`0.15s` at `t=10.0s`)',
        '',
        '## Overall Summary',
        '',
        '| Method | Successes | Trials | Success Rate | Wilson 95% CI | `tilt_over15` | Mean Max Tilt (deg) | Failures |',
        '|---|---|---|---|---|---|---|---|',
    ]
    for method in ('hierarchy', 'flat', 'rule'):
        g = by_method[method]
        ci = f"[{g['wilson95_lower']:.1%}, {g['wilson95_upper']:.1%}]"
        tilt = f"{g['mean_max_tilt_deg']:.2f}" if g['mean_max_tilt_deg'] is not None else 'N/A'
        lines.append(
            f"| `{method}` | {g['successes']} | {g['trials']} | {g['success_rate']:.1%} | {ci} | "
            f"{g['tilt_over15_count']} | {tilt} | {g['failure_outcomes']} |"
        )

    lines.extend([
        '',
        '## Breakdown by Stress Group',
        '',
        '| Method | Group | Successes | `tilt_over15` | Mean Max Tilt (deg) | Failures |',
        '|---|---|---|---|---|---|',
    ])
    for method in ('hierarchy', 'flat', 'rule'):
        for grp, g in by_method_group[method].items():
            tilt = f"{g['mean_max_tilt_deg']:.2f}" if g['mean_max_tilt_deg'] is not None else 'N/A'
            lines.append(
                f"| `{method}` | `{grp}` | {g['successes']}/{g['trials']} ({g['success_rate']:.1%}) | "
                f"{g['tilt_over15_count']} | {tilt} | {g['failure_outcomes']} |"
            )

    lines.extend([
        '',
        '## Paired Statistical Hypothesis Tests',
        '',
        '| Comparison | Discordant (H+/M- vs H-/M+) | McNemar p (2-sided / 1-sided) | `tilt_over15` Avoidance McNemar p (2-sided / 1-sided) | Mean Tilt (deg) | Paired-t p / Wilcoxon p (1-sided) |',
        '|---|---|---|---|---|---|',
    ])
    for key, st in stats_out.items():
        mt_h = f"{st['mean_tilt_hierarchy_deg']:.2f}" if st['mean_tilt_hierarchy_deg'] is not None else 'N/A'
        mt_b = f"{st['mean_tilt_baseline_deg']:.2f}" if st['mean_tilt_baseline_deg'] is not None else 'N/A'
        lines.append(
            f"| `{key}` | {st['discordant_h_win']} vs {st['discordant_baseline_win']} | "
            f"{st['mcnemar_two_sided_p']:.4f} / {st['mcnemar_one_sided_p']:.4f} | "
            f"{st['tilt_avoidance_mcnemar_two_sided_p']:.4f} / {st['tilt_avoidance_mcnemar_one_sided_p']:.4f} | "
            f"{mt_h} vs {mt_b} | {st['paired_t_tilt_one_sided_p']:.4f} / {st['wilcoxon_tilt_one_sided_p']:.4f} |"
        )
    (out / 'report.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'by_method': by_method, 'paired_statistics': stats_out}, indent=2), flush=True)


if __name__ == '__main__':
    main()
