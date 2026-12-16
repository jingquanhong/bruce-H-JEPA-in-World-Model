"""Host-GPU live H-JEPA <-> Khadas BRUCE closed-loop bridge (Phase 1, isolated).

Reads 9 causal sensor frames from Khadas BRUCE shared memory (or an offline
synthetic standing pose for --dry-run testing), runs frozen H-JEPA macro route +
risk envelope inference on the host GPU, and either logs a --dry-run decision or
triggers bounded real-robot execution via ~/BRUCE/hjepa_real_deploy_20261212/hjepa_real_runner.py.
"""

import argparse
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path('/home/user/桌面/H-JEPA')
CODE = ROOT / 'code'
DEPLOY_DIR = ROOT / 'real_deploy'
REAL_RUNS_DIR = DEPLOY_DIR / 'real_runs'

sys.path[:0] = [str(CODE), str(CODE / 'simulation'), str(CODE / 'control'), str(CODE / 'tools')]

from tools.simulation_project import MACRO_MODELS, MACRO_ENVELOPE  # noqa: E402
from bruce_hardware_frames import native_to_urdf, native_jacobian  # noqa: E402
import bruce_macro_route_model as macro  # noqa: E402
import bruce_route_envelope_v2 as envelope  # noqa: E402

SSH_SOCK = '/home/user/.ssh/bruce-20261127.sock'
SSH_HOST = 'khadas@180.85.212.21'
REMOTE_DIR = '/home/khadas/BRUCE/hjepa_real_deploy_20261212'

DEFAULT_NATIVE_Q = [
    -1.5676, 1.5850, 0.4703, -0.8214, 0.3886,
    -1.5694, 1.5503, 0.4703, -0.8125, 0.3106,
]

SIM_STANDING_Q_URDF = np.array(
    [0.0001, 0.2834, 0.0017, -0.6511, 0.3690, 0.0007, 0.2819, -0.0031, -0.6483, 0.3677],
    dtype=np.float64,
)
SIM_STANDING_BASE_POS = np.array([-0.0138, -0.0001, 0.4476], dtype=np.float64)


def synthetic_standing_packet(frames=9):
    row = {
        'joint_positions': list(DEFAULT_NATIVE_Q),
        'joint_velocities': [0.0] * 10,
        'body_gyro': [0.0, 0.0, 0.0],
        'body_ang_rate': [0.0, 0.0, 0.0],
        'foot_contacts': [1.0, 1.0, 1.0, 1.0],
        'com_position': [0.0247, 0.0, 0.3833],
        'com_velocity': [0.0, 0.0, 0.0],
        'body_position': [-0.0138, 0.0, 0.4476],
        'body_velocity': [0.0, 0.0, 0.0],
        'right_ankle_position': [0.0, -0.075, 0.0244],
        'left_ankle_position': [0.0, 0.075, 0.0244],
        'body_rot_matrix': np.eye(3).tolist(),
        'time_stamp': time.time(),
    }
    return {
        'runtime': 'synthetic_standing',
        'phase': 'holding_balance',
        'tilt_deg': 0.0,
        'contacts': [1.0, 1.0, 1.0, 1.0],
        'frames': [dict(row) for _ in range(frames)],
    }


def fetch_khadas_packet(frames=9, dt=0.04, require_live=True):
    flag = '--require-live' if require_live else ''
    remote_cmd = f'python3 {REMOTE_DIR}/read_live_state.py --frames {int(frames)} --dt {float(dt)} {flag}'
    cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', '-S', SSH_SOCK, SSH_HOST, remote_cmd]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def frames_to_hjepa_inputs(packet, pixels_npz=None, calibrate_stance=True):
    frames = packet['frames']
    if len(frames) != 9:
        raise ValueError(f'Expected 9 causal frames, got {len(frames)}')

    final_f = frames[-1]
    origin = 0.5 * (
        np.asarray(final_f['right_ankle_position'], dtype=np.float64)
        + np.asarray(final_f['left_ankle_position'], dtype=np.float64)
    )

    q_urdf_list = [native_to_urdf(np.asarray(f['joint_positions'], dtype=np.float64)) for f in frames]
    base_pos_list = [np.asarray(f.get('body_position', f['com_position']), dtype=np.float64) for f in frames]
    if calibrate_stance:
        q_zero_offset = q_urdf_list[0] - SIM_STANDING_Q_URDF
        pos_zero_offset = base_pos_list[0] - SIM_STANDING_BASE_POS
    else:
        q_zero_offset = np.zeros(10, dtype=np.float64)
        pos_zero_offset = np.zeros(3, dtype=np.float64)

    proprio_rows = []
    context_rows = []
    for f, q_urdf_raw, base_pos_raw in zip(frames, q_urdf_list, base_pos_list):
        dq_native = np.asarray(f['joint_velocities'], dtype=np.float64)
        J = native_jacobian(q_urdf_raw)
        dq_urdf = np.linalg.solve(J, dq_native)
        q_urdf = q_urdf_raw - q_zero_offset

        R = np.asarray(f['body_rot_matrix'], dtype=np.float64)
        xyzw = Rotation.from_matrix(R).as_quat()
        base_quat = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)

        body_gyro = np.asarray(f['body_gyro'], dtype=np.float64)
        base_ang_world = R @ body_gyro

        base_vel = np.asarray(f['com_velocity'], dtype=np.float64)
        fc = np.asarray(f['foot_contacts'], dtype=np.float64).reshape(2, 2)
        contacts2 = fc.any(axis=1).astype(np.float64)
        base_pos = base_pos_raw - pos_zero_offset

        proprio_35 = np.r_[q_urdf, dq_urdf, base_quat, base_ang_world, base_vel, contacts2, base_pos].astype(np.float32)
        proprio_rows.append(proprio_35)

        com = np.asarray(f['com_position'], dtype=np.float64) - origin
        r_ank = np.asarray(f['right_ankle_position'], dtype=np.float64) - origin
        l_ank = np.asarray(f['left_ankle_position'], dtype=np.float64) - origin
        gravity_up = R[2]  # [gravity_projection_x, gravity_projection_y, upright_cosine]
        ctx_40 = np.r_[q_urdf, dq_urdf, body_gyro, contacts2, com, base_vel, r_ank, l_ank, gravity_up].astype(np.float32)
        context_rows.append(ctx_40)

    proprio = np.stack(proprio_rows, axis=0)
    context = np.stack(context_rows, axis=0)

    if pixels_npz is not None:
        pixels = np.load(pixels_npz)['pixels'][-9:].astype(np.uint8)
        visual_mode = f'loaded_npz:{pixels_npz}'
    else:
        pixels = np.full((9, 64, 64, 3), 128, dtype=np.uint8)
        visual_mode = 'phase1_no_camera_nominal_rgb'

    return context, proprio, pixels, origin.astype(np.float32), visual_mode


def build_macro_candidates(height, depth, near, width, origin):
    half_w = float(width) / 2.0
    cfg = SimpleNamespace(
        pre_balance_height_change_m=0.0,
        near=float(near),
        depth=float(depth),
        height=float(height),
        obstacle_y_min=-half_w,
        obstacle_y_max=half_w,
        bypass_side_padding_m=0.035,
    )
    return macro.actions(cfg, origin)


def risk_score(predictions, actions, bypass_time_cost):
    base, uncertainty = macro.route_score(predictions, actions)
    p = predictions['prefix_envelope']
    upper = p.mean(0) + p.std(0) + predictions['prefix_calibration']
    speed = np.maximum(upper[:, 0] - 8.0, 0.0) / 0.5
    tilt = np.maximum(upper[:, 1] - 10.0, 0.0) / 5.0
    bypass_mask = (np.asarray(actions)[:, 14] > 0.5).astype(np.float64)
    total = base + speed ** 2 + 2.0 * tilt ** 2 + float(bypass_time_cost) * bypass_mask
    return total, uncertainty, upper, base


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--height', type=float, required=True, help='Obstacle height in meters (e.g. 0.04)')
    p.add_argument('--depth', type=float, default=0.07, help='Obstacle depth in meters (e.g. 0.07)')
    p.add_argument('--width', type=float, default=0.50, help='Obstacle width in meters (e.g. 0.50)')
    p.add_argument('--near', type=float, default=0.08, help='Front edge distance from hip origin in meters')
    p.add_argument('--bypass-time-cost', type=float, default=3.5)
    p.add_argument('--step-x', type=float, default=None, help='Optional single-cycle forward step override (0.06..0.16 m)')
    p.add_argument('--clearance', type=float, default=0.02, help='Extra swing foot height clearance above obstacle (m)')
    p.add_argument('--transfer', type=float, default=0.9, help='CoM lateral weight shift duration (s)')
    p.add_argument('--swing', type=float, default=0.30, help='Single-foot swing duration (s)')
    p.add_argument('--pixels-npz', type=Path, default=None)
    p.add_argument('--no-calibrate-stance', action='store_true', help='Disable static Sim-to-Real standing-pose zero alignment')
    p.add_argument('--synthetic-standing', action='store_true', help='Use synthetic standing pose offline (no SSH)')
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true', help='Infer route & risk only; send no motion command')
    mode.add_argument('--execute', action='store_true', help='Execute on live Khadas BRUCE in holding_balance')
    args = p.parse_args()

    if args.execute and args.synthetic_standing:
        raise ValueError('--execute requires live Khadas telemetry, cannot combine with --synthetic-standing')

    if args.synthetic_standing:
        packet = synthetic_standing_packet()
    else:
        packet = fetch_khadas_packet(frames=9, dt=0.04, require_live=args.execute)

    if args.execute and packet.get('phase') != 'holding_balance':
        raise RuntimeError(f"Khadas phase must be holding_balance before --execute (got {packet.get('phase')!r})")

    calibrate_stance = not args.no_calibrate_stance
    context, proprio, pixels, origin, visual_mode = frames_to_hjepa_inputs(
        packet, args.pixels_npz, calibrate_stance=calibrate_stance
    )
    candidates = build_macro_candidates(args.height, args.depth, args.near, args.width, origin)

    runtime = envelope.EnvelopeRuntime(MACRO_MODELS, 'hierarchy', MACRO_ENVELOPE)

    # Measure cold-start and steady-state Host GPU latency
    t0 = time.perf_counter()
    preds_cold = runtime.forecast(context, proprio, pixels, candidates)
    cold_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    preds = runtime.forecast(context, proprio, pixels, candidates)
    scores, uncertainty, upper, base = risk_score(preds, candidates, args.bypass_time_cost)
    infer_ms = (time.perf_counter() - t1) * 1000.0

    selected = int(np.argmin(scores))
    route = ['cross', 'bypass'][selected]

    record = {
        'timestamp': datetime.datetime.now().isoformat(timespec='seconds'),
        'mode': 'execute' if args.execute else 'dry_run',
        'visual_mode': visual_mode,
        'stance_zero_calibrated': calibrate_stance,
        'khadas_runtime': packet.get('runtime'),
        'khadas_phase': packet.get('phase'),
        'khadas_tilt_deg': packet.get('tilt_deg'),
        'obstacle_m': {
            'height': args.height,
            'depth': args.depth,
            'width': args.width,
            'near': args.near,
        },
        'bypass_time_cost': args.bypass_time_cost,
        'selected_route': route,
        'selected_index': selected,
        'scores': {'cross': float(scores[0]), 'bypass': float(scores[1])},
        'base_cost': {'cross': float(base[0]), 'bypass': float(base[1])},
        'uncertainty': {'cross': float(uncertainty[0]), 'bypass': float(uncertainty[1])},
        'prefix_envelope_upper': {
            'cross': {'peak_speed_rad_s': float(upper[0, 0]), 'peak_tilt_deg': float(upper[0, 1])},
            'bypass': {'peak_speed_rad_s': float(upper[1, 0]), 'peak_tilt_deg': float(upper[1, 1])},
        },
        'latency_ms': {'cold_start': round(cold_ms, 2), 'steady_state': round(infer_ms, 2)},
        'action_taken': 'dry_run_no_command',
    }

    if args.execute:
        if route == 'cross':
            step_x_arg = f'--step-x {float(args.step_x)}' if args.step_x is not None else ''
            exec_cmd = (
                f'cd {REMOTE_DIR} && python3 hjepa_single_cross_runner.py cross-once '
                f'--height {float(args.height)} --depth {float(args.depth)} '
                f'--clearance {float(args.clearance)} --transfer {float(args.transfer)} '
                f'--swing {float(args.swing)} {step_x_arg}'
            ).strip()
            ssh_cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', '-S', SSH_SOCK, SSH_HOST, exec_cmd]
            exec_proc = subprocess.run(ssh_cmd, capture_output=True, text=True)
            record['action_taken'] = 'executed_single_cycle_cross' if exec_proc.returncode == 0 else 'execute_failed'
            record['remote_returncode'] = exec_proc.returncode
            record['remote_stdout'] = exec_proc.stdout
            record['remote_stderr'] = exec_proc.stderr
        else:
            record['action_taken'] = 'hold_standing_safe_refusal_bypass_recommended'

        out_dir = REAL_RUNS_DIR / datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / 'closedloop_record.json').write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
        record['saved_record'] = str(out_dir / 'closedloop_record.json')

    print(json.dumps(record, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
