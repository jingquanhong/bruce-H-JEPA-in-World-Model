"""Thesis Assignment Reinforcement Suite (Tasks 3.2, 3.4, and 3.6).

Runs and archives:
  - Part A: Planning optimization before vs. after latency & exact equivalence
            (unoptimized serial encode+rollout vs. context reuse vs. full batched)
  - Part B: Real-vs-sim basic motion calibration & error scope summary
            (10 archived BRUCE sessions + current-loop ID + mixed/sim_only RMSE)
  - Part C1: Closed-loop component ablation on 8 paired OOD conditions
             (reuses Full v2 / v1 / Flat v2 / Rule; runs no_uncertainty & no_prefix_envelope)
  - Part C2: Obstacle-width x corridor-width closed-loop study (4 cells x 3 methods = 12 runs)
  - Part D: 300-DPI scholarly color 2-panel summary figure (`fig5_reinforcement_summary.png`)

All new outputs are stored under:
  - Summaries & report: code/results_summary/thesis_reinforcement_v1/
  - Raw MuJoCo episodes: results/runs/thesis_reinforcement_v1/
  - Figure: code/results_summary/paper_figures/fig5_reinforcement_summary.png
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
for p in (str(ROOT), str(ROOT / 'simulation'), str(ROOT / 'control'), str(ROOT / 'tools')):
    if p not in sys.path:
        sys.path.insert(0, p)

from tools.project_paths import relocate as relocate_recorded_paths
from obstacle_shapes import shape_spec
import bruce_step_worldmodel as w
import bruce_macro_route_model as macro
import bruce_route_envelope_v2 as envelope
import bruce_robust_event_capture_sim as robust

SUMMARY_DIR = ROOT / 'results_summary/thesis_reinforcement_v1'
RAW_DIR = REPO_ROOT / 'results/runs/thesis_reinforcement_v1'
FIG_PATH = ROOT / 'results_summary/paper_figures/fig5_reinforcement_summary.png'

STEP_MODELS = REPO_ROOT / 'models/bruce_hjepa_finish_20261206/common_capture_worldmodels_v1'
ROUTE_MODELS = REPO_ROOT / 'models/bruce_hjepa_finish_20261206/macro_route_worldmodels_v1'
ROUTE_ENVELOPE = REPO_ROOT / 'models/bruce_hjepa_finish_20261206/macro_route_envelope_v2'
OOD_REPORT = REPO_ROOT / 'results/experiments/bruce_hjepa_finish_20261206/reliability64_report_v1/report.json'

ABLATION_CONDS = [
    ('ood_pyramid_low_s96001', 'cross', {}),
    ('ood_stair_pair_low_s96021', 'cross', {}),
    ('ood_trapezoid_low_friction_s96041', 'cross', {}),
    ('ood_round_tri_push_low_s96061', 'cross', {
        'BRUCE_PUSH_TIME_S': '4.5',
        'BRUCE_PUSH_DURATION_S': '0.15',
        'BRUCE_PUSH_FX': '0.0',
        'BRUCE_PUSH_FY': '3.5',
    }),
    ('ood_trapezoid_high_s96085', 'bypass', {}),
    ('ood_chamfered_high_s96101', 'bypass', {}),
    ('ood_roof_offset_high_s96123', 'bypass', {}),
    ('ood_roof_offset_high_s96125', 'bypass', {}),
]

CORRIDOR_CELLS = [
    {
        'name': 'narrow_obs_wide_corridor',
        'base_route': 'bypass',
        'height': 0.06,
        'depth': 0.055,
        'near': 0.08,
        'width': 0.30,
        'lateral_workspace': 0.65,
        'side_clearance_m': 0.50,
    },
    {
        'name': 'wide_obs_wide_corridor',
        'base_route': 'bypass',
        'height': 0.06,
        'depth': 0.055,
        'near': 0.08,
        'width': 0.60,
        'lateral_workspace': 0.75,
        'side_clearance_m': 0.45,
    },
    {
        'name': 'tight_corridor_low_obs',
        'base_route': 'cross',
        'height': 0.04,
        'depth': 0.055,
        'near': 0.08,
        'width': 0.50,
        'lateral_workspace': 0.42,
        'side_clearance_m': 0.17,
    },
    {
        'name': 'tight_corridor_high_obs',
        'base_route': 'bypass',
        'height': 0.06,
        'depth': 0.055,
        'near': 0.08,
        'width': 0.50,
        'lateral_workspace': 0.42,
        'side_clearance_m': 0.17,
    },
]


def _sync_device(device):
    if hasattr(device, 'type') and device.type == 'cuda':
        torch.cuda.synchronize(device)


def _tile_actions(actions: np.ndarray, k: int) -> np.ndarray:
    idx = np.arange(k) % len(actions)
    return actions[idx].astype(np.float32, copy=True)


def _bench_fn(fn, device, warmup=5, repeats=50):
    last = None
    for _ in range(warmup):
        last = fn()
    _sync_device(device)
    times_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        last = fn()
        _sync_device(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        'mean_ms': float(arr.mean()),
        'median_ms': float(np.median(arr)),
        'p95_ms': float(np.percentile(arr, 95)),
        'min_ms': float(arr.min()),
        'max_ms': float(arr.max()),
        'budget_pct_mean': float(arr.mean() / 20.0 * 100.0),
        'budget_pct_p95': float(np.percentile(arr, 95) / 20.0 * 100.0),
    }, last


def _micro_score_np(preds, actions):
    # Mirror robust.PhaseAwareRuntime.score without requiring env mutation
    return robust.PhaseAwareRuntime.score(preds, actions)[0]


def _macro_score_np(preds, actions, bypass_time_cost=3.5):
    base, _ = macro.route_score(preds, actions)
    p = preds['prefix_envelope']
    upper = p.mean(0) + p.std(0) + preds['prefix_calibration']
    speed = np.maximum(upper[:, 0] - 8., 0.) / .5
    tilt = np.maximum(upper[:, 1] - 10., 0.) / 5.
    bypass_mask = (np.asarray(actions)[:, 14] > 0.5).astype(np.float64)
    return base + speed ** 2 + 2. * tilt ** 2 + bypass_time_cost * bypass_mask


def run_part_a_planning_optimization(warmup=5, repeats=50):
    print('[Part A] Running planning optimization latency & equivalence benchmark...', flush=True)
    ab_runs = REPO_ROOT / 'results/runs/autonomous_bench96_v1'
    step_npz_path = sorted(ab_runs.glob('*__hierarchy/step_decision_000.npz'))[0]
    macro_npz_path = sorted(ab_runs.glob('*__hierarchy/macro_route_000.npz'))[0]
    sz = np.load(step_npz_path)
    mz = np.load(macro_npz_path)

    s_ctx, s_prop, s_pix, s_act_base = sz['context'], sz['proprio'], sz['pixels'], sz['actions']
    m_ctx, m_prop, m_pix, m_act_base = mz['context'], mz['proprio'], mz['pixels'], mz['actions']

    results = {
        'meta': {
            'warmup': warmup,
            'repeats': repeats,
            'control_budget_ms': 20.0,
            'control_freq_hz': 50.0,
            'step_sample': str(step_npz_path),
            'macro_sample': str(macro_npz_path),
        },
        'micro': {},
        'macro': {},
    }

    for arch in ('hierarchy', 'flat'):
        # --- Micro (StepRuntime matching common_start_capture_feedback24_v12) ---
        orig_schema = w.SCHEMA
        w.SCHEMA = 'common_start_capture_feedback24_v12'
        try:
            rt = robust.PhaseAwareRuntime(STEP_MODELS, arch)
        finally:
            w.SCHEMA = orig_schema
        dev = rt.device
        results['micro'][arch] = []
        for k in (2, 3, 6, 12):
            acts = _tile_actions(s_act_base, k)

            @torch.no_grad()
            def run_unopt():
                per_level = {lv: [] for lv in rt.times}
                for j in range(k):
                    lat = w.encode(rt.parent, rt.artifact, dev, s_pix, s_prop, arch)
                    aj = acts[j:j + 1]
                    for lv, times in rt.times.items():
                        d = dict(
                            context=torch.as_tensor(s_ctx, device=dev)[None],
                            latent=lat[lv][None],
                            action=torch.as_tensor(aj, device=dev),
                        )
                        t_ten = torch.as_tensor(times, device=dev)
                        vals = [(m(d, lv, t_ten)[..., -40:] * m.std + m.mean).cpu().numpy() for m in rt.models]
                        per_level[lv].append(np.stack(vals))
                preds = {lv: np.concatenate(vs, axis=1) for lv, vs in per_level.items()}
                return _micro_score_np(preds, acts)

            @torch.no_grad()
            def run_ctx_reuse():
                lat = w.encode(rt.parent, rt.artifact, dev, s_pix, s_prop, arch)
                per_level = {lv: [] for lv in rt.times}
                for j in range(k):
                    aj = acts[j:j + 1]
                    for lv, times in rt.times.items():
                        d = dict(
                            context=torch.as_tensor(s_ctx, device=dev)[None],
                            latent=lat[lv][None],
                            action=torch.as_tensor(aj, device=dev),
                        )
                        t_ten = torch.as_tensor(times, device=dev)
                        vals = [(m(d, lv, t_ten)[..., -40:] * m.std + m.mean).cpu().numpy() for m in rt.models]
                        per_level[lv].append(np.stack(vals))
                preds = {lv: np.concatenate(vs, axis=1) for lv, vs in per_level.items()}
                return _micro_score_np(preds, acts)

            @torch.no_grad()
            def run_full_opt():
                preds = rt.forecast(s_ctx, s_prop, s_pix, acts)
                return _micro_score_np(preds, acts)

            st_u, sc_u = _bench_fn(run_unopt, dev, warmup=warmup, repeats=repeats)
            st_c, sc_c = _bench_fn(run_ctx_reuse, dev, warmup=warmup, repeats=repeats)
            st_o, sc_o = _bench_fn(run_full_opt, dev, warmup=warmup, repeats=repeats)
            diff_u = float(np.max(np.abs(sc_u - sc_o)))
            diff_c = float(np.max(np.abs(sc_c - sc_o)))
            results['micro'][arch].append({
                'K': k,
                'device': str(dev),
                'unoptimized': st_u,
                'context_reuse_only': st_c,
                'full_optimized': st_o,
                'speedup_full_vs_unopt': st_u['mean_ms'] / st_o['mean_ms'],
                'speedup_ctx_vs_unopt': st_u['mean_ms'] / st_c['mean_ms'],
                'max_abs_score_diff_unopt': diff_u,
                'max_abs_score_diff_ctx': diff_c,
                'argmin_match': bool(int(np.argmin(sc_u)) == int(np.argmin(sc_o)) and int(np.argmin(sc_c)) == int(np.argmin(sc_o))),
            })
            print(f"  micro/{arch:9s} K={k:2d}: unopt={st_u['mean_ms']:.2f}ms ctx={st_c['mean_ms']:.2f}ms full={st_o['mean_ms']:.2f}ms ({st_u['mean_ms']/st_o['mean_ms']:.2f}x) diff={diff_u:.2e}", flush=True)

        # --- Macro (EnvelopeRuntime) ---
        mrt = envelope.EnvelopeRuntime(ROUTE_MODELS, arch, ROUTE_ENVELOPE)
        mmod = mrt.model
        mdev = mmod.device
        head = mrt.head
        results['macro'][arch] = []
        for k in (2, 4, 8):
            acts = _tile_actions(m_act_base, k)

            @torch.no_grad()
            def run_m_unopt():
                per_level = {lv: [] for lv in mmod.times}
                env_list = []
                for j in range(k):
                    lat = w.encode(mmod.parent, mmod.artifact, mdev, m_pix, m_prop, arch)
                    aj = acts[j:j + 1]
                    for lv, times in mmod.times.items():
                        d = dict(
                            context=torch.as_tensor(m_ctx, device=mdev)[None],
                            latent=lat[lv][None],
                            action=torch.as_tensor(aj, device=mdev),
                        )
                        t_ten = torch.as_tensor(times, device=mdev)
                        vals = [(m(d, lv, t_ten)[..., -40:] * m.std + m.mean).cpu().numpy() for m in mmod.models]
                        per_level[lv].append(np.stack(vals))
                    # EnvelopeRuntime also calls encode once in production for prefix head
                    lat_e = w.encode(mmod.parent, mmod.artifact, mdev, m_pix, m_prop, arch)
                    zcat = np.concatenate([lat_e[lv].mean(0).cpu().numpy() for lv in (2, 3)])
                    x = envelope.features(zcat, aj)
                    x = np.c_[(x - head['mean']) / head['std'] * head['weights'], np.ones(len(x))]
                    env_list.append(np.einsum('nf,sfk->snk', x, head['coefficients']))
                preds = {lv: np.concatenate(vs, axis=1) for lv, vs in per_level.items()}
                preds['prefix_envelope'] = np.concatenate(env_list, axis=1)
                preds['prefix_calibration'] = head['calibration']
                return _macro_score_np(preds, acts)

            @torch.no_grad()
            def run_m_ctx_reuse():
                lat = w.encode(mmod.parent, mmod.artifact, mdev, m_pix, m_prop, arch)
                per_level = {lv: [] for lv in mmod.times}
                for j in range(k):
                    aj = acts[j:j + 1]
                    for lv, times in mmod.times.items():
                        d = dict(
                            context=torch.as_tensor(m_ctx, device=mdev)[None],
                            latent=lat[lv][None],
                            action=torch.as_tensor(aj, device=mdev),
                        )
                        t_ten = torch.as_tensor(times, device=mdev)
                        vals = [(m(d, lv, t_ten)[..., -40:] * m.std + m.mean).cpu().numpy() for m in mmod.models]
                        per_level[lv].append(np.stack(vals))
                zcat = np.concatenate([lat[lv].mean(0).cpu().numpy() for lv in (2, 3)])
                x = envelope.features(zcat, acts)
                x = np.c_[(x - head['mean']) / head['std'] * head['weights'], np.ones(len(x))]
                preds = {lv: np.concatenate(vs, axis=1) for lv, vs in per_level.items()}
                preds['prefix_envelope'] = np.einsum('nf,sfk->snk', x, head['coefficients'])
                preds['prefix_calibration'] = head['calibration']
                return _macro_score_np(preds, acts)

            @torch.no_grad()
            def run_m_full_opt():
                preds = mrt.forecast(m_ctx, m_prop, m_pix, acts)
                return _macro_score_np(preds, acts)

            st_u, sc_u = _bench_fn(run_m_unopt, mdev, warmup=warmup, repeats=repeats)
            st_c, sc_c = _bench_fn(run_m_ctx_reuse, mdev, warmup=warmup, repeats=repeats)
            st_o, sc_o = _bench_fn(run_m_full_opt, mdev, warmup=warmup, repeats=repeats)
            diff_u = float(np.max(np.abs(sc_u - sc_o)))
            results['macro'][arch].append({
                'K': k,
                'device': str(mdev),
                'unoptimized': st_u,
                'context_reuse_only': st_c,
                'full_optimized': st_o,
                'speedup_full_vs_unopt': st_u['mean_ms'] / st_o['mean_ms'],
                'speedup_ctx_vs_unopt': st_u['mean_ms'] / st_c['mean_ms'],
                'max_abs_score_diff_unopt': diff_u,
                'argmin_match': bool(int(np.argmin(sc_u)) == int(np.argmin(sc_o)) and int(np.argmin(sc_c)) == int(np.argmin(sc_o))),
            })
            print(f"  macro/{arch:9s} K={k:2d}: unopt={st_u['mean_ms']:.2f}ms ctx={st_c['mean_ms']:.2f}ms full={st_o['mean_ms']:.2f}ms ({st_u['mean_ms']/st_o['mean_ms']:.2f}x) diff={diff_u:.2e}", flush=True)

    out_path = SUMMARY_DIR / 'planning_optimization.json'
    out_path.write_text(json.dumps(results, indent=2) + '\n')
    return results


def run_part_b_real_vs_sim():
    print('[Part B] Aggregating real-vs-sim basic motion calibration...', flush=True)
    hw_path = ROOT / 'models/bruce_hjepa_thesis_20261204/hardware_calibration.json'
    cl_path = REPO_ROOT / 'results/experiments/bruce_response_identification_20261129/current_loop/current_response_identification.json'
    wm_path = REPO_ROOT / 'results/experiments/bruce_hjepa_completion_20261206/step_worldmodels_v2/summary.json'

    hw = json.loads(hw_path.read_text())
    cl = json.loads(cl_path.read_text())
    wm = json.loads(wm_path.read_text())

    sessions = hw['sessions']
    total_state = sum(s['state_records'] for s in sessions)
    total_usable = sum(s['usable_sensor_records'] for s in sessions)
    total_quiet = sum(s['quiet_sensor_records'] for s in sessions)
    total_motor = sum(s['motor_telemetry']['records'] for s in sessions)
    total_valid_motor = sum(s['motor_telemetry']['all_ten_valid_records'] for s in sessions)
    invalid_motor = sum(s['motor_telemetry']['invalid_motor_samples'] for s in sessions)

    req_meds = [s['motor_telemetry']['request_period_s']['median'] * 1000.0 for s in sessions]
    exch_meds = [s['motor_telemetry']['host_exchange_duration_s']['median'] * 1000.0 for s in sessions]
    volt_min = min(s['motor_telemetry']['valid_voltage_V']['min'] for s in sessions)
    volt_med = float(np.median([s['motor_telemetry']['valid_voltage_V']['median'] for s in sessions]))
    volt_max = max(s['motor_telemetry']['valid_voltage_V']['max'] for s in sessions)
    curr_med = float(np.median([s['motor_telemetry']['valid_abs_current_A']['median'] for s in sessions]))
    curr_p95 = float(np.median([s['motor_telemetry']['valid_abs_current_A']['p95'] for s in sessions]))
    curr_max = max(s['motor_telemetry']['valid_abs_current_A']['max'] for s in sessions)
    acc_rms = np.mean([s['effective_first_difference_rms']['acceleration_m_s2'] for s in sessions], axis=0).tolist()
    gyro_rms = np.mean([s['effective_first_difference_rms']['gyro_rad_s'] for s in sessions], axis=0).tolist()
    state_dt_med_ms = float(np.median([s['state_record_dt_s']['median'] * 1000.0 for s in sessions]))

    aux_summary = {}
    for arch in ('hierarchy', 'flat'):
        for mode in ('mixed', 'sim_only'):
            rs = [r for r in wm['results'] if r['architecture'] == arch and r['mode'] == mode]
            aux_summary[f'{arch}_{mode}'] = {
                'sim_joint_rmse_rad_mean': float(np.mean([r['auxiliary_joint_RMSE_rad']['sim'] for r in rs])),
                'real_joint_rmse_rad_mean': float(np.mean([r['auxiliary_joint_RMSE_rad']['real'] for r in rs])),
                'l2_max_foot_rmse_mm_mean': float(np.mean([r['validation']['2']['max_foot_RMSE_m'] * 1000.0 for r in rs])),
                'l3_max_foot_rmse_mm_mean': float(np.mean([r['validation']['3']['max_foot_RMSE_m'] * 1000.0 for r in rs])),
            }

    out = {
        'hardware_deployment_qualified': bool(hw.get('hardware_deployment_qualified', False)),
        'sessions_count': len(sessions),
        'total_state_records': total_state,
        'total_usable_sensor_records': total_usable,
        'total_quiet_sensor_records': total_quiet,
        'total_motor_records': total_motor,
        'total_all_ten_valid_motor_records': total_valid_motor,
        'total_invalid_motor_samples': invalid_motor,
        'request_period_median_ms': float(np.median(req_meds)),
        'host_exchange_median_ms': float(np.median(exch_meds)),
        'state_record_dt_median_ms': state_dt_med_ms,
        'voltage_V': {'min': volt_min, 'median': volt_med, 'max': volt_max},
        'current_A': {'median_of_medians': curr_med, 'median_of_p95': curr_p95, 'max': curr_max},
        'quiet_imu_first_diff_rms_mean': {
            'accel_m_s2': acc_rms,
            'gyro_rad_s': gyro_rms,
        },
        'current_loop_identification': {
            'episode': cl['episode'],
            'standing_samples': cl['standing_samples'],
            'held_out_transfer_samples': cl['held_out_transfer_samples'],
            'selected_model': cl['selected_by_standing_only'],
            'uncalibrated_10ms_model': cl['best_10ms_model_selected_by_standing_only'],
            'held_out_error_ratio_10ms_to_selected': cl['held_out_error_ratio_10ms_to_selected'],
            'per_motor_fit': cl['per_motor_unconstrained_factory_gain_fit'],
            'exchange_duration_p95_ms': cl['exchange_duration_p95_ms'],
            'limitations': cl['limitations'],
        },
        'world_model_auxiliary_rmse': aux_summary,
        'unresolved': hw.get('unresolved', []),
    }
    (SUMMARY_DIR / 'real_vs_sim_calibration.json').write_text(json.dumps(out, indent=2) + '\n')
    print(f"  sessions={len(sessions)} motor_valid={total_valid_motor} transfer_rmse={cl['selected_by_standing_only']['held_out_transfer_rmse_Nm']:.4f} vs {cl['best_10ms_model_selected_by_standing_only']['held_out_transfer_rmse_Nm']:.4f} Nm ({cl['held_out_error_ratio_10ms_to_selected']:.2f}x)", flush=True)
    return out


def _run_sim_episode(arg_path: Path, run_dir: Path, log_path: Path, method: str, extra_env: dict, bypass_time_cost: float = 3.5):
    result_path = run_dir / 'result.json'
    if not result_path.is_file():
        if run_dir.exists() and not any(run_dir.iterdir()):
            run_dir.rmdir()
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        env = dict(
            os.environ,
            BRUCE_PYTHON=sys.executable,
            PYTHONHASHSEED='0',
            OMP_NUM_THREADS='1',
            OPENBLAS_NUM_THREADS='1',
            **extra_env,
        )
        cmd = [
            sys.executable,
            str(ROOT / 'simulation/bruce_gpu_exec.py'),
            sys.executable,
            str(ROOT / 'simulation/bruce_autonomous_hjepa_sim.py'),
            '--arguments', str(arg_path),
            '--out', str(run_dir),
            '--method', method,
            '--models', str(STEP_MODELS),
            '--route-models', str(ROUTE_MODELS),
            '--route-envelope', str(ROUTE_ENVELOPE),
            '--bypass-time-cost', str(bypass_time_cost),
        ]
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        log_path.write_text(proc.stdout)
        rc = proc.returncode
    else:
        rc = 0
    res = json.loads(result_path.read_text()) if result_path.is_file() else {}
    r_jsonl = run_dir / 'macro_route_decisions.jsonl'
    route_sel = None
    if r_jsonl.is_file() and r_jsonl.read_text().strip():
        route_sel = json.loads(r_jsonl.read_text().splitlines()[0]).get('route')
    return {
        'returncode': rc,
        'success': bool(res.get('success', False)),
        'outcome': res.get('outcome', 'error'),
        'route_selected': route_sel,
        'max_tilt_deg': float(res.get('max_tilt_deg', float('nan'))),
        'max_motor_speed_rad_s': float(res.get('metrics', {}).get('max_motor_speed_rad_s', float('nan'))),
        'max_motor_current_A': float(res.get('metrics', {}).get('max_motor_current_A', float('nan'))),
        'obstacle_contact': bool(res.get('metrics', {}).get('obstacle_contact', False)),
        'time_s': float(res.get('time_s', float('nan'))),
        'run_dir': str(run_dir),
    }


def _summarize_arm(rows, label):
    n = len(rows)
    low = [r for r in rows if r['expected_route'] == 'cross']
    high = [r for r in rows if r['expected_route'] == 'bypass']
    fails = {}
    for r in rows:
        if not r['success']:
            fails[r['outcome']] = fails.get(r['outcome'], 0) + 1
    tilts = [r['max_tilt_deg'] for r in rows if not math.isnan(r['max_tilt_deg'])]
    dqs = [r['max_motor_speed_rad_s'] for r in rows if not math.isnan(r['max_motor_speed_rad_s'])]
    ts = [r['time_s'] for r in rows if not math.isnan(r['time_s'])]
    return {
        'variant': label,
        'overall_ok': sum(r['success'] for r in rows),
        'overall_n': n,
        'low_ok': sum(r['success'] for r in low),
        'low_n': len(low),
        'high_ok': sum(r['success'] for r in high),
        'high_n': len(high),
        'route_match': sum(r['route_selected'] == r['expected_route'] for r in rows),
        'mean_tilt_deg': float(np.mean(tilts)) if tilts else float('nan'),
        'mean_peak_speed_rad_s': float(np.mean(dqs)) if dqs else float('nan'),
        'mean_time_s': float(np.mean(ts)) if ts else float('nan'),
        'failures': fails,
    }


def run_part_c1_ablation(workers=4):
    print('[Part C1] Running closed-loop component ablation (16 fresh MuJoCo episodes)...', flush=True)
    ab_dir = RAW_DIR / 'ablation'
    ab_dir.mkdir(parents=True, exist_ok=True)
    v2_dir = REPO_ROOT / 'results/runs/zeroshot_ood192_v2'
    v1_dir = REPO_ROOT / 'results/runs/zeroshot_ood192_v1'

    cond_set = {c[0] for c in ABLATION_CONDS}
    cond_route = {c[0]: c[1] for c in ABLATION_CONDS}

    def load_saved(root_dir, method):
        rows = []
        for cid, exp_rt, _ in ABLATION_CONDS:
            rd_path = root_dir / f'{cid}__{method}' / 'result.json'
            res = json.loads(rd_path.read_text())
            rj = root_dir / f'{cid}__{method}' / 'macro_route_decisions.jsonl'
            sel = json.loads(rj.read_text().splitlines()[0]).get('route') if rj.is_file() and rj.read_text().strip() else None
            rows.append({
                'condition_id': cid,
                'expected_route': exp_rt,
                'route_selected': sel,
                'success': bool(res['success']),
                'outcome': res['outcome'],
                'max_tilt_deg': float(res['max_tilt_deg']),
                'max_motor_speed_rad_s': float(res.get('metrics', {}).get('max_motor_speed_rad_s', float('nan'))),
                'max_motor_current_A': float(res.get('metrics', {}).get('max_motor_current_A', float('nan'))),
                'obstacle_contact': bool(res.get('metrics', {}).get('obstacle_contact', False)),
                'time_s': float(res['time_s']),
                'source': str(rd_path),
            })
        return rows

    arms = {
        'Full H-JEPA (v2)': load_saved(v2_dir, 'hierarchy'),
        'w/o Micro Swing/Speed Penalty (v1)': load_saved(v1_dir, 'hierarchy'),
        'w/o Hierarchy (Flat-JEPA v2)': load_saved(v2_dir, 'flat'),
        'Rule Baseline': load_saved(v2_dir, 'rule'),
    }

    fresh_specs = [
        ('w/o Ensemble Uncertainty', 'no_uncertainty'),
        ('w/o Prefix Risk Envelope', 'no_prefix_envelope'),
    ]
    tasks = []
    for label, flag in fresh_specs:
        for cid, exp_rt, base_env in ABLATION_CONDS:
            src_arg = v2_dir / f'{cid}__hierarchy_arguments.json'
            payload = relocate_recorded_paths(json.loads(src_arg.read_text()))
            run_dir = ab_dir / f'{cid}__{flag}'
            arg_path = ab_dir / f'{cid}__{flag}_arguments.json'
            log_path = ab_dir / f'{cid}__{flag}.log'
            payload['out'] = str(run_dir)
            payload['video'] = True
            arg_path.write_text(json.dumps(payload, indent=2) + '\n')
            env = dict(base_env, BRUCE_HJEPA_ABLATION=flag)
            tasks.append((label, cid, exp_rt, arg_path, run_dir, log_path, env))

    fresh_results = {lbl: [] for lbl, _ in fresh_specs}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(_run_sim_episode, ap, rd, lp, 'hierarchy', env): (lbl, cid, exp_rt)
            for lbl, cid, exp_rt, ap, rd, lp, env in tasks
        }
        for fut in as_completed(futs):
            lbl, cid, exp_rt = futs[fut]
            rec = fut.result()
            rec['condition_id'] = cid
            rec['expected_route'] = exp_rt
            fresh_results[lbl].append(rec)
            print(f"  [{lbl}] {cid}: ok={rec['success']} ({rec['outcome']}) route={rec['route_selected']} tilt={rec['max_tilt_deg']:.2f} dq={rec['max_motor_speed_rad_s']:.2f}", flush=True)

    for lbl, _ in fresh_specs:
        fresh_results[lbl].sort(key=lambda r: r['condition_id'])
        arms[lbl] = fresh_results[lbl]

    summary = [_summarize_arm(arms[k], k) for k in [
        'Full H-JEPA (v2)',
        'w/o Ensemble Uncertainty',
        'w/o Prefix Risk Envelope',
        'w/o Micro Swing/Speed Penalty (v1)',
        'w/o Hierarchy (Flat-JEPA v2)',
        'Rule Baseline',
    ]]
    out = {'conditions': [c[0] for c in ABLATION_CONDS], 'summary': summary, 'arms': arms}
    (SUMMARY_DIR / 'component_ablation.json').write_text(json.dumps(out, indent=2) + '\n')
    return out


def _load_base_args(base_route):
    rows = relocate_recorded_paths(json.loads(OOD_REPORT.read_text()))['cumulative_results']
    row = next(r for r in rows if r['method'] == 'hierarchy' and r['success'] and r['route'] == base_route)
    return relocate_recorded_paths(json.loads(Path(row['arguments']).read_text()))


def run_part_c2_corridor(workers=4, seed=97001):
    print('[Part C2] Running obstacle-width x corridor-width study (12 MuJoCo episodes)...', flush=True)
    cor_dir = RAW_DIR / 'corridor'
    cor_dir.mkdir(parents=True, exist_ok=True)
    base_cache = {rt: _load_base_args(rt) for rt in ('cross', 'bypass')}

    tasks = []
    for cell in CORRIDOR_CELLS:
        spec = shape_spec('box', height=cell['height'], depth=cell['depth'], near=cell['near'], width=cell['width'])
        spec_path = cor_dir / f"{cell['name']}_obstacle_spec.json"
        spec_path.write_text(json.dumps(spec, indent=2) + '\n')
        for method in ('hierarchy', 'flat', 'rule'):
            payload = dict(base_cache[cell['base_route']])
            run_dir = cor_dir / f"{cell['name']}__{method}"
            arg_path = cor_dir / f"{cell['name']}__{method}_arguments.json"
            log_path = cor_dir / f"{cell['name']}__{method}.log"
            payload.update(
                out=str(run_dir),
                seed=seed,
                height=cell['height'],
                depth=cell['depth'],
                near=cell['near'],
                friction=0.8,
                obstacle_width=cell['width'],
                obstacle_y_min=-cell['width'] / 2.0,
                obstacle_y_max=cell['width'] / 2.0,
                obstacle_spec=str(spec_path),
                lateral_workspace=cell['lateral_workspace'],
                step_route='auto',
                video=True,
            )
            arg_path.write_text(json.dumps(payload, indent=2) + '\n')
            tasks.append((cell, method, arg_path, run_dir, log_path))

    records = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(_run_sim_episode, ap, rd, lp, method, {}): (cell, method)
            for cell, method, ap, rd, lp in tasks
        }
        for fut in as_completed(futs):
            cell, method = futs[fut]
            rec = fut.result()
            rec.update(
                cell=cell['name'],
                method=method,
                height_m=cell['height'],
                obstacle_width_m=cell['width'],
                lateral_workspace_m=cell['lateral_workspace'],
                side_clearance_m=cell['side_clearance_m'],
            )
            records.append(rec)
            print(f"  [corridor] {cell['name']:26s} {method:9s}: ok={rec['success']} ({rec['outcome']}) route={rec['route_selected']} tilt={rec['max_tilt_deg']:.2f} t={rec['time_s']:.2f}s", flush=True)

    order_c = {c['name']: i for i, c in enumerate(CORRIDOR_CELLS)}
    order_m = {'hierarchy': 0, 'flat': 1, 'rule': 2}
    records.sort(key=lambda r: (order_c[r['cell']], order_m[r['method']]))
    out = {'seed': seed, 'cells': CORRIDOR_CELLS, 'records': records}
    (SUMMARY_DIR / 'corridor_width.json').write_text(json.dumps(out, indent=2) + '\n')
    return out


def make_figure(opt_res, cal_res):
    print('[Part D] Generating 300-DPI color figure fig5_reinforcement_summary.png...', flush=True)
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9.5,
        'axes.edgecolor': '#334155',
        'axes.linewidth': 0.9,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')

    # --- Left Panel: Real-vs-Sim Current-Loop Identification RMSE ---
    cl = cal_res['current_loop_identification']
    uncal_s = cl['uncalibrated_10ms_model']['standing_rmse_Nm']
    uncal_t = cl['uncalibrated_10ms_model']['held_out_transfer_rmse_Nm']
    cal_s = cl['selected_model']['standing_rmse_Nm']
    cal_t = cl['selected_model']['held_out_transfer_rmse_Nm']
    ratio = cl['held_out_error_ratio_10ms_to_selected']

    x = np.arange(2)
    w_bar = 0.34
    b1 = ax1.bar(x - w_bar / 2, [uncal_s, uncal_t], width=w_bar, color='#C05640', edgecolor='#7F2B1D', linewidth=0.8, label='Uncalibrated (0 ms lag / 10 ms τ)')
    b2 = ax1.bar(x + w_bar / 2, [cal_s, cal_t], width=w_bar, color='#2B6CB0', edgecolor='#1B3E5E', linewidth=0.8, label='Calibrated (2 ms lag / 0.25 ms τ)')
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.005, f'{h:.3f}', ha='center', va='bottom', fontsize=8.3, color='#1E293B', fontweight='bold')
    ax1.annotate(f'{ratio:.2f}× lower\ntransfer error', xy=(1 + w_bar / 2, cal_t + 0.024), xytext=(1 + w_bar / 2, 0.155),
                 ha='center', fontsize=8.5, fontweight='bold', color='#1B3E5E',
                 bbox=dict(boxstyle='round,pad=0.3', fc='#EBF4FF', ec='#2B6CB0', lw=0.9),
                 arrowprops=dict(arrowstyle='->', color='#2B6CB0', lw=1.1))
    ax1.set_xticks(x)
    ax1.set_xticklabels(['Standing\n(n = 34,628)', 'Held-Out Transfer\n(n = 1,349)'])
    ax1.set_ylabel('Torque RMSE (N·m, factory $K_t$ = 0.35 N·m/A)')
    ax1.set_ylim(0, 0.255)
    ax1.set_title('(a) Real-vs-Sim Current-Loop Calibration', fontsize=10.8, fontweight='bold', color='#1E293B', pad=10)
    ax1.grid(axis='y', linestyle='--', alpha=0.4, color='#94A3B8')
    ax1.set_axisbelow(True)
    ax1.legend(loc='upper left', fontsize=8.0, frameon=True, facecolor='#F8FAFC', edgecolor='#CBD5E1')

    # Inset: Per-motor held-out RMSE (10 leg actuators)
    inset = ax1.inset_axes([0.11, 0.44, 0.44, 0.34])
    m_ids = [m['motor'] for m in cl['per_motor_fit']]
    m_rmse = [m['held_out_rmse_Nm'] for m in cl['per_motor_fit']]
    inset.bar(m_ids, m_rmse, color='#38A169', edgecolor='#1D563E', linewidth=0.5, width=0.68)
    inset.set_title('Per-Motor RMSE (N·m)', fontsize=7.2, fontweight='bold', color='#1D563E', pad=2)
    inset.set_xticks([1, 3, 5, 7, 9])
    inset.tick_params(labelsize=6.5)
    inset.set_ylim(0, max(m_rmse) * 1.25)
    inset.grid(axis='y', linestyle=':', alpha=0.4)
    inset.set_facecolor('#F8FAFC')

    # --- Right Panel: Planning Latency Before vs. After Optimization ---
    h_rows = opt_res['micro']['hierarchy']
    ks = [r['K'] for r in h_rows]
    unopt = [r['unoptimized']['mean_ms'] for r in h_rows]
    ctx = [r['context_reuse_only']['mean_ms'] for r in h_rows]
    full = [r['full_optimized']['mean_ms'] for r in h_rows]
    spds = [r['speedup_full_vs_unopt'] for r in h_rows]

    xk = np.arange(len(ks))
    wb = 0.25
    r1 = ax2.bar(xk - wb, unopt, width=wb, color='#DD6B20', edgecolor='#8C3B0B', linewidth=0.8, label='Unoptimized (serial encode + rollout)')
    r2 = ax2.bar(xk, ctx, width=wb, color='#6B46C1', edgecolor='#3C2F66', linewidth=0.8, label='Context reuse only (serial rollout)')
    r3 = ax2.bar(xk + wb, full, width=wb, color='#2F855A', edgecolor='#1D563E', linewidth=0.8, label='Full optimized (reuse + batched)')
    ax2.axhline(20.0, color='#C53030', linestyle='--', linewidth=1.3, label='50 Hz control budget (20.0 ms)')

    for i, (u, c, f, sp) in enumerate(zip(unopt, ctx, full, spds)):
        ax2.text(i - wb, u + 0.8, f'{u:.1f}', ha='center', va='bottom', fontsize=7.6, color='#8C3B0B', fontweight='bold')
        ax2.text(i + wb, f + 0.8, f'{f:.1f}\n({sp:.1f}×)', ha='center', va='bottom', fontsize=7.3, color='#1D563E', fontweight='bold')

    ax2.set_xticks(xk)
    ax2.set_xticklabels([f'K = {k}' for k in ks])
    ax2.set_ylabel('Mean Planning Latency per Call (ms)')
    ax2.set_ylim(0, max(unopt) * 1.24)
    ax2.set_title('(b) H-JEPA Micro-Planning Latency Optimization', fontsize=10.8, fontweight='bold', color='#1E293B', pad=10)
    ax2.grid(axis='y', linestyle='--', alpha=0.4, color='#94A3B8')
    ax2.set_axisbelow(True)
    ax2.legend(loc='upper left', fontsize=7.8, frameon=True, facecolor='#F8FAFC', edgecolor='#CBD5E1')

    fig.tight_layout(pad=1.6)
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved figure: {FIG_PATH}', flush=True)


def write_report(opt_res, cal_res, abl_res, cor_res):
    lines = [
        '# Thesis Assignment Reinforcement Suite (`thesis_reinforcement_v1`)',
        '',
        'Covers Tasks 3.2 (Real-vs-Sim Calibration), 3.4 (Planning Optimization Before vs. After), and 3.6 (Component Ablation & Corridor-Width Test).',
        '',
        '## Part A — Planning Optimization Latency & Numerical Equivalence',
        '',
        '| Level / Arch | Candidates ($K$) | Unoptimized (ms) | Context Reuse (ms) | Full Optimized (ms) | Speedup | 50 Hz Budget | Max Score Diff | Argmin Match |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for lv in ('micro', 'macro'):
        for arch in ('hierarchy', 'flat'):
            for r in opt_res[lv][arch]:
                lines.append(
                    f"| `{lv}/{arch}` | {r['K']} | {r['unoptimized']['mean_ms']:.2f} | {r['context_reuse_only']['mean_ms']:.2f} | "
                    f"**{r['full_optimized']['mean_ms']:.2f}** (P95 {r['full_optimized']['p95_ms']:.2f}) | **{r['speedup_full_vs_unopt']:.2f}×** | "
                    f"{r['full_optimized']['budget_pct_mean']:.1f}% | `{r['max_abs_score_diff_unopt']:.2e}` | {'Yes' if r['argmin_match'] else 'No'} |"
                )

    lines.extend([
        '',
        '## Part B — Real-vs-Sim Basic Motion Calibration',
        '',
        f"- Archived real BRUCE sessions: **{cal_res['sessions_count']}** | State records: **{cal_res['total_state_records']:,}** | All-10-valid motor records: **{cal_res['total_all_ten_valid_motor_records']:,}** (`invalid={cal_res['total_invalid_motor_samples']}`)",
        f"- Voltage: min `{cal_res['voltage_V']['min']:.2f} V`, median `{cal_res['voltage_V']['median']:.2f} V`, max `{cal_res['voltage_V']['max']:.2f} V`",
        f"- Current-loop ID (`{cal_res['current_loop_identification']['episode']}`): uncalibrated `10 ms` transfer RMSE `{cal_res['current_loop_identification']['uncalibrated_10ms_model']['held_out_transfer_rmse_Nm']:.4f} N·m` → calibrated `2 ms lag / 0.25 ms τ` `{cal_res['current_loop_identification']['selected_model']['held_out_transfer_rmse_Nm']:.4f} N·m` (**{cal_res['current_loop_identification']['held_out_error_ratio_10ms_to_selected']:.2f}×** reduction)",
        f"- `hardware_deployment_qualified = {cal_res['hardware_deployment_qualified']}` (standing + double-support transfer only; single-support inertia and foot-switch compliance uncalibrated).",
        '',
        '## Part C1 — Closed-Loop Component Ablation (8 Paired OOD Conditions)',
        '',
        '| Variant | Overall | Low (`cross`) | High (`bypass`) | Route Match | Mean Tilt (°) | Mean Peak Speed (rad/s) | Failures |',
        '|---|---:|---:|---:|---:|---:|---:|---|',
    ])
    for s in abl_res['summary']:
        lines.append(
            f"| {s['variant']} | **{s['overall_ok']}/{s['overall_n']}** | {s['low_ok']}/{s['low_n']} | {s['high_ok']}/{s['high_n']} | "
            f"{s['route_match']}/{s['overall_n']} | {s['mean_tilt_deg']:.2f} | {s['mean_peak_speed_rad_s']:.2f} | `{s['failures']}` |"
        )

    lines.extend([
        '',
        '## Part C2 — Obstacle-Width × Corridor-Width Study (Seed `97001`)',
        '',
        '| Cell | Height / Width / Half-Corridor (Clearance) | Method | Success | Route | Outcome | Tilt (°) | Speed (rad/s) | Time (s) |',
        '|---|---|---|---:|---|---|---:|---:|---:|',
    ])
    for r in cor_res['records']:
        lines.append(
            f"| `{r['cell']}` | {r['height_m']:.2f} / {r['obstacle_width_m']:.2f} / {r['lateral_workspace_m']:.2f} ({r['side_clearance_m']:.2f} m) | "
            f"`{r['method']}` | {'PASS' if r['success'] else 'FAIL'} | `{r['route_selected']}` | `{r['outcome']}` | "
            f"{r['max_tilt_deg']:.2f} | {r['max_motor_speed_rad_s']:.2f} | {r['time_s']:.2f} |"
        )
    (SUMMARY_DIR / 'report.md').write_text('\n'.join(lines) + '\n')
    print(f'  Wrote report: {SUMMARY_DIR / "report.md"}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--repeats', type=int, default=50)
    args = parser.parse_args()

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    opt_res = run_part_a_planning_optimization(warmup=5, repeats=args.repeats)
    cal_res = run_part_b_real_vs_sim()
    abl_res = run_part_c1_ablation(workers=args.workers)
    cor_res = run_part_c2_corridor(workers=args.workers, seed=97001)
    make_figure(opt_res, cal_res)
    write_report(opt_res, cal_res, abl_res, cor_res)
    print('ALL_REINFORCEMENT_DONE', flush=True)


if __name__ == '__main__':
    main()
