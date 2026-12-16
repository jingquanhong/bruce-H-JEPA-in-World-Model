"""Host-side H-JEPA real-robot pre-flight parameter search & 3-seed verification.

Runs completely isolated under /home/user/桌面/H-JEPA/real_deploy/ without modifying code/.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path('/home/user/桌面/H-JEPA')
CODE = ROOT / 'code'
DEPLOY_DIR = ROOT / 'real_deploy'
RUNS_DIR = DEPLOY_DIR / 'preflight_runs'
PLAN_OUT = DEPLOY_DIR / 'hjepa_verified_plan_4x7x50.json'

sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / 'tools'))

from tools.project_paths import relocate
from tools.simulation_project import REPORT, MODELS, MACRO_MODELS, MACRO_ENVELOPE


def build_base_payload():
    rows = relocate(json.loads(REPORT.read_text()))['cumulative_results']
    row = next(r for r in rows if r['method'] == 'hierarchy' and r['success'] and r['route'] == 'cross')
    original = Path(relocate(row['arguments']))
    payload = relocate(json.loads(original.read_text()))
    payload.update({
        'height': 0.04,
        'depth': 0.07,
        'near': 0.08,
        'obstacle_width': 0.50,
        'obstacle_y_min': -0.25,
        'obstacle_y_max': 0.25,
        'obstacle_spec': None,
        'step_route': 'auto',
        'video': True,
    })
    return payload


def run_candidate(tag, overrides, seed=91401, bypass_time_cost=3.5):
    run_parent = RUNS_DIR / f'{tag}_s{seed}'
    if run_parent.exists():
        shutil.rmtree(run_parent)
    run_parent.mkdir(parents=True, exist_ok=True)
    run_dir = run_parent / 'run'
    arg_path = run_parent / 'arguments.json'

    payload = build_base_payload()
    payload.update(overrides)
    payload['seed'] = int(seed)
    payload['out'] = str(run_dir)
    arg_path.write_text(json.dumps(payload, indent=2) + '\n')

    env = dict(os.environ)
    env['PYTHONPATH'] = ':'.join([
        str(CODE), str(CODE / 'simulation'), str(CODE / 'control'), str(CODE / 'tools')
    ])
    env['OMP_NUM_THREADS'] = '1'
    env['OPENBLAS_NUM_THREADS'] = '1'

    cmd = [
        sys.executable,
        str(CODE / 'simulation/bruce_gpu_exec.py'),
        sys.executable,
        str(CODE / 'simulation/bruce_autonomous_hjepa_sim.py'),
        '--arguments', str(arg_path),
        '--out', str(run_dir),
        '--method', 'hierarchy',
        '--models', str(MODELS),
        '--route-models', str(MACRO_MODELS),
        '--route-envelope', str(MACRO_ENVELOPE),
        '--bypass-time-cost', str(bypass_time_cost),
    ]
    proc = subprocess.run(cmd, cwd=str(CODE), env=env, capture_output=True, text=True)
    result_path = run_dir / 'result.json'
    if not result_path.exists():
        return {
            'tag': tag,
            'seed': seed,
            'overrides': overrides,
            'bypass_time_cost': bypass_time_cost,
            'success': False,
            'outcome': f'no_result_rc_{proc.returncode}',
            'stderr_tail': proc.stderr[-800:],
        }
    r = relocate(json.loads(result_path.read_text()))
    metrics = r.get('metrics', {})
    strategy = r.get('strategy', {})
    summary = {
        'tag': tag,
        'seed': seed,
        'overrides': overrides,
        'bypass_time_cost': bypass_time_cost,
        'success': bool(r.get('success', False)),
        'outcome': r.get('outcome'),
        'route': r.get('mode') or strategy.get('type'),
        'time_s': r.get('time_s'),
        'max_tilt_deg': r.get('max_tilt_deg'),
        'obstacle_contact': bool(metrics.get('obstacle_contact', False)),
        'max_motor_speed_rad_s': metrics.get('max_motor_speed_rad_s'),
        'max_motor_current_A': metrics.get('max_motor_current_A'),
        'final_foot_rear_x_m': metrics.get('final_foot_rear_x_m'),
        'required_foot_rear_x_m': metrics.get('required_foot_rear_x_m'),
        'planner': r.get('planner'),
        'events': strategy.get('events', []),
        'result_path': str(result_path),
    }
    return summary


def stress_score(res):
    spd = float(res.get('max_motor_speed_rad_s') or 999.0)
    cur = float(res.get('max_motor_current_A') or 999.0)
    return spd / 10.0 + cur / 20.0


def main():
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    primary_candidates = [
        ('cand0_slower_second', {'swing': 0.55, 'second_swing': 0.55, 'transfer': 1.0, 'clearance': 0.02, 'margin': 0.06}),
        ('cand1_gentler_both', {'swing': 0.60, 'second_swing': 0.60, 'transfer': 1.1, 'clearance': 0.02, 'margin': 0.055}),
        ('cand2_extra_gentle', {'swing': 0.65, 'second_swing': 0.65, 'transfer': 1.1, 'clearance': 0.016, 'margin': 0.055}),
        ('cand3_wide_transfer', {'swing': 0.70, 'second_swing': 0.70, 'transfer': 1.2, 'clearance': 0.018, 'margin': 0.05}),
    ]

    candidate_results = []
    for tag, overrides in primary_candidates:
        print(f'=== Running {tag}: {overrides} ===', flush=True)
        res = run_candidate(tag, overrides, seed=91401, bypass_time_cost=3.5)
        print(json.dumps({k: v for k, v in res.items() if k not in ('events', 'planner')}, ensure_ascii=False), flush=True)
        candidate_results.append(res)

    passing = [r for r in candidate_results if r['success'] and not r['obstacle_contact']]
    if not passing:
        fallback_candidates = [
            ('cand4_near7_gentle', {'near': 0.07, 'swing': 0.65, 'second_swing': 0.65, 'transfer': 1.1, 'clearance': 0.016, 'margin': 0.05}, 3.5),
            ('cand5_bypass_eval', {'swing': 0.60, 'second_swing': 0.60, 'transfer': 1.1, 'clearance': 0.02, 'margin': 0.055}, 0.0),
        ]
        for tag, overrides, btc in fallback_candidates:
            print(f'=== Running fallback {tag} (bypass_time_cost={btc}): {overrides} ===', flush=True)
            res = run_candidate(tag, overrides, seed=91401, bypass_time_cost=btc)
            print(json.dumps({k: v for k, v in res.items() if k not in ('events', 'planner')}, ensure_ascii=False), flush=True)
            candidate_results.append(res)
        passing = [r for r in candidate_results if r['success'] and not r['obstacle_contact']]

    if not passing:
        summary = {
            'status': 'no_passing_candidate',
            'candidate_results': candidate_results,
        }
        PLAN_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
        print('NO PASSING CANDIDATE FOUND', flush=True)
        sys.exit(2)

    winner = min(passing, key=stress_score)
    print(f'=== Winner on seed 91401: {winner["tag"]} (stress={stress_score(winner):.4f}) ===', flush=True)

    verify_seeds = [91401, 91402, 91403]
    seed_verifications = []
    for seed in verify_seeds:
        if seed == 91401:
            seed_verifications.append(winner)
            continue
        print(f'=== Verifying {winner["tag"]} on seed {seed} ===', flush=True)
        res = run_candidate(f'{winner["tag"]}_verify', winner['overrides'], seed=seed, bypass_time_cost=winner['bypass_time_cost'])
        print(json.dumps({k: v for k, v in res.items() if k not in ('events', 'planner')}, ensure_ascii=False), flush=True)
        seed_verifications.append(res)

    all_passed = all(r['success'] and not r['obstacle_contact'] for r in seed_verifications)
    final_plan = {
        'status': 'verified_3_of_3' if all_passed else 'partial_seed_failure',
        'obstacle_m': {
            'height': 0.04,
            'depth': 0.07,
            'near': winner['overrides'].get('near', 0.08),
            'width': 0.50,
            'y_min': -0.25,
            'y_max': 0.25,
        },
        'winning_tag': winner['tag'],
        'gait_overrides': winner['overrides'],
        'bypass_time_cost': winner['bypass_time_cost'],
        'route': winner['route'],
        'seed_verifications': seed_verifications,
        'all_candidates': candidate_results,
    }
    PLAN_OUT.write_text(json.dumps(final_plan, indent=2, ensure_ascii=False) + '\n')
    print(f'Saved verified plan to {PLAN_OUT}; all_passed={all_passed}', flush=True)
    if not all_passed:
        sys.exit(3)


if __name__ == '__main__':
    main()
