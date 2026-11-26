#!/usr/bin/env python3
"""BRUCE 去双臂仿真：站立平衡验证（Genesis + Pinocchio 全身 QP）。

模型：bruce_no_arms.urdf —— 从 bruce_physical.urdf 删除左右臂的
6 个 link + 6 个 revolute joint（shoulder_pitch/roll、elbow_pitch）。
腿部 10 关节、足底 4 接触点与原始模型完全一致。

关键：通过 BRUCE_URDF 环境变量让 bruce_env（Genesis）与 bruce_expert
（Pinocchio WBC）同时加载无臂模型，保证仿真物理与控制器内部模型一致。
无臂后关节数 16 -> 10，所有 dof 数组维度相应从 22 -> 16。

用法：
  python sim_no_arms.py --backend cpu --duration 3 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]  # scripts/data/bruce -> H-JEPA-main
URDF_DIR = REPO / "BRUCE-OP-main" / "Simulation" / "models" / "bruce" / "urdf"
NOARM_URDF = URDF_DIR / "bruce_no_arms.urdf"
if not NOARM_URDF.exists():
    raise SystemExit(f"缺少无臂模型: {NOARM_URDF}")
os.environ["BRUCE_URDF"] = str(NOARM_URDF)  # 必须在 import 前设置

import numpy as np

sys.path.insert(0, str(HERE))
import bruce_env as be
import bruce_expert as bx
from support_wbc import SupportController
from qualification import motor_current_from_joint_torque

NQ = 16          # 无臂：6 浮动基座 + 10 腿关节
NJ = 10
LEG_IDX = np.arange(6, 16)


def json_dump(obj, **kw):
    return json.dumps(obj, ensure_ascii=False,
                      default=lambda o: o.item() if isinstance(o, np.generic) else str(o),
                      **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--duration", type=float, default=3.0)
    ap.add_argument("--stand-height", type=float, default=0.35)
    ap.add_argument("--ankle-x", type=float, default=0.074)
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--out", default=str(REPO / "output" / "sim_no_arms"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    scene = be.BruceScene(urdf=str(NOARM_URDF), backend=args.backend,
                          camera=args.camera, control_mode="joint_only",
                          box_specs=[])
    print("MODEL", scene.urdf)
    print("LINKS", scene.link_names)
    print("DOFS", int(scene.robot.n_dofs), "NQ", int(scene.robot.n_qs))

    # 站姿参考行（22 维，臂关节位被 row_to_pin 忽略，因为模型无臂）
    surface_z = 0.0
    ankle_z = surface_z + bx.SOLE
    row = bx._pose({'r': (args.ankle_x, ankle_z), 'l': (args.ankle_x, ankle_z)},
                   args.ankle_x - bx.HIP_X, surface_z + args.stand_height)
    scene.reset_robot(row[2], row[6:16], row[0], row[1])
    scene.set_friction(1.0)

    # 力矩控制：kp/kv 置零，只保留关节力矩上限（与 run_static 一致，维度改 16）
    scene.robot.set_dofs_kp(np.zeros(NQ))
    scene.robot.set_dofs_kv(np.zeros(NQ))
    bounds = np.r_[np.zeros(6), np.full(NJ, 10.5)]
    scene.robot.set_dofs_force_range(-bounds, bounds)

    ctl = SupportController(row, com_weight=10000., swing_weight=1000.,
                            attitude_weight=50., solver_backend="clarabel")
    com0 = ctl.com0.copy()
    feet0 = np.array([p.translation.copy() for p in ctl.feet0])
    print("JOINT_MAPPING", [(s, iq, iv) for iq, iv, s in ctl.mapping])
    print("COM0", np.round(com0, 4).tolist())

    history = []
    peak_tau = peak_cur = 0.0
    dt = 0.005
    n = int(args.duration / dt)
    for i in range(n):
        t = i * dt
        state = scene.read_state()
        feet = np.array([scene.get_link_pos(nm) for nm in be.ANKLE_LINKS])
        cmd = ctl.command(state, com0, feet0, [0, 1])
        scene.robot.control_dofs_force(cmd[:NJ], dofs_idx_local=LEG_IDX)
        for _ in range(scene.substeps):
            scene.step()
            actual = be.to_np(scene.robot.get_dofs_control_force())
            peak_tau = max(peak_tau, float(np.abs(actual[LEG_IDX]).max()))
            peak_cur = max(peak_cur,
                           float(np.abs(motor_current_from_joint_torque(actual[LEG_IDX])).max()))
        if i % 20 == 0:
            history.append(dict(t=round(t, 3), base=state['base_pos'].round(4).tolist(),
                                feet=feet.round(4).tolist(),
                                foot_force=state['foot_force'].round(2).tolist()))

    state = scene.read_state()
    feet = np.array([scene.get_link_pos(nm) for nm in be.ANKLE_LINKS])
    soles = [float(f[2] - bx.SOLE) for f in feet]
    upright_cos = float(be.quat_to_mat(state['base_quat'])[2, 2])
    checks = {
        'no_arms_in_model': all(('shoulder' not in nm and 'elbow' not in nm)
                                for nm in scene.link_names),
        'only_10_leg_joints': len(ctl.mapping) == NJ,
        'upright': upright_cos > 0.98,
        'feet_on_ground': all(abs(s) < 0.012 for s in soles),
        'base_height_stable': abs(state['base_pos'][2] - row[2]) < 0.03,
        'base_no_drift': abs(state['base_pos'][0] - row[0]) < 0.05,
        'torque_within_limit': peak_tau <= 10.5 + 1e-6,
        'current_within_limit': peak_cur <= 29.99 + 1e-6,
        'qp_no_failure': ctl.failures == 0,
    }
    report = dict(model=str(NOARM_URDF), dofs=NJ, n_links=len(scene.link_names),
                  link_names=scene.link_names, duration=args.duration,
                  reference_row=np.round(row, 4).tolist(),
                  final_base=state['base_pos'].round(4).tolist(),
                  final_feet=feet.round(4).tolist(),
                  final_soles_z=[round(s, 4) for s in soles],
                  upright_cos=round(upright_cos, 5),
                  peak_torque_nm=round(peak_tau, 3),
                  peak_current_a=round(peak_cur, 3),
                  checks=checks, passed=all(checks.values()), history=history)
    (out / "result.json").write_text(json_dump(report, indent=2))
    print(json_dump({k: v for k, v in report.items() if k != 'history'}, indent=2))
    return 0 if report['passed'] else 1


if __name__ == "__main__":
    sys.exit(main())
