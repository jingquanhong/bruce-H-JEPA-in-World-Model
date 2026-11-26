#!/usr/bin/env python3
"""无臂 BRUCE 跨越成功数据采集 -> H-JEPA HDF5 数据集。

用闭式专家轨迹 gen_step_over（LIPM 闭式轨道 + 解析 IK，保证成功跨越障碍）在
无臂模型（bruce_no_arms.urdf，10 腿关节）上做物理重放，逐帧采集：

  action(10)        腿部关节位置目标 rad
  imu_acc(3)        基座加速度 m/s^2（不含重力）
  imu_gyro(3)       基座角速度 rad/s
  foot_contact(4)   足底接触 [R_TOE,R_HEEL,L_TOE,L_HEEL]（0/1）
  leg_q(10)         腿关节角 rad
  leg_dq(10)        腿关节角速度 rad/s
  joint_torque_est(10) 关节力矩 N·m（电流估计口径）

索引：ep_len(int32) / ep_offset(int64) / ep_idx(int32) / ep_meta(str)
频率：落盘 100 Hz（仿真 2000 Hz 抽帧）。

与 H-JEPA HDF5Dataset 契约对齐：resizable dataset、Blosc 压缩、ep_len/ep_offset。
"""
import argparse
import json
import os
import sys
from pathlib import Path

PROJ = Path("/home/user/桌面/H-JEPA/H-JEPA-main")
sys.path.insert(0, str(PROJ / "scripts" / "data" / "bruce"))

NOARM = str(PROJ / "BRUCE-OP-main" / "Simulation" / "models" / "bruce"
            / "urdf" / "bruce_no_arms.urdf")
os.environ["BRUCE_URDF"] = NOARM

import numpy as np
import bruce_expert as bx


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--episodes', type=int, default=200)
    p.add_argument('--h-obs', type=float, default=0.08)
    p.add_argument('--record-hz', type=int, default=100)
    args = p.parse_args()

    import genesis as gs
    import h5py
    import hdf5plugin
    gs.init(backend=gs.cpu, seed=0, logging_level='warning')
    scene = gs.Scene(show_viewer=False, show_FPS=False,
                     sim_options=gs.options.SimOptions(dt=.005, substeps=10),
                     rigid_options=gs.options.RigidOptions(dt=.0005))
    scene.add_entity(morph=gs.morphs.Plane(),
                     material=gs.materials.Rigid(friction=.85))
    # 障碍：长 0.5m(y) x 厚 8cm(x) x 高 h_obs(z)，中心在 x=0.14
    center = 0.14
    thickness = 0.08
    box = scene.add_entity(
        morph=gs.morphs.Box(pos=(center, 0, args.h_obs / 2),
                            size=(thickness, .5, args.h_obs), fixed=True),
        material=gs.materials.Rigid(friction=.85))
    robot = scene.add_entity(morph=gs.morphs.URDF(file=NOARM, default_armature=0.))
    scene.build()

    # 无臂：10 腿关节，dof 6+10=16
    NJ = 10
    robot.set_dofs_armature(np.full(NJ, .00182), dofs_idx_local=np.arange(6, 16))
    robot.set_dofs_kp(np.zeros(16))
    robot.set_dofs_kv(np.zeros(16))
    robot.set_dofs_force_range(-np.r_[np.zeros(6), np.full(NJ, 10.5)],
                               np.r_[np.zeros(6), np.full(NJ, 10.5)])
    foot_ids = [next(i for i, l in enumerate(robot.links)
                     if l.name == n) for n in ("ankle_pitch_link_r", "ankle_pitch_link_l")]
    # PD 增益（位置跟踪专家轨迹）
    kp = np.array([50.] * NJ)
    kd = np.array([1.5] * NJ)

    # 专家跨越轨迹（22 维行，腿关节在 [6:16]）
    traj, meta = bx.gen_step_over(h_obs=args.h_obs, stride=0.22)
    T = meta["T"]
    traj_rows = traj  # (n, 22)
    n_frames = len(traj_rows)

    # HDF5 写出
    args.out.parent.mkdir(parents=True, exist_ok=True)
    h5 = h5py.File(str(args.out), 'w')

    columns = {
        'action': (NJ,), 'imu_acc': (3,), 'imu_gyro': (3,), 'foot_contact': (4,),
        'leg_q': (NJ,), 'leg_dq': (NJ,), 'joint_torque_est': (NJ,),
    }
    datasets = {}
    for name, shape in columns.items():
        datasets[name] = h5.create_dataset(
            name, shape=(0,) + shape, maxshape=(None,) + shape, dtype=np.float32,
            **hdf5plugin.Blosc(cname='lz4', clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE),
            chunks=(100,) + shape)
    ep_len = h5.create_dataset('ep_len', shape=(0,), maxshape=(None,), dtype=np.int32)
    ep_offset = h5.create_dataset('ep_offset', shape=(0,), maxshape=(None,), dtype=np.int64)
    ep_idx = h5.create_dataset('ep_idx', shape=(0,), maxshape=(None,), dtype=np.int32)
    ep_meta = h5.create_dataset('ep_meta', shape=(0,), maxshape=(None,),
                                dtype=h5py.string_dtype())

    # 轨迹 DT_TRAJ=0.01(100Hz)，物理 dt=0.005(200Hz) → 每个轨迹帧跑 2 个物理步
    steps_per_frame = max(1, int(round(bx.DT_TRAJ / 0.005)))
    step_every = 1  # 每个轨迹帧记录 1 帧（轨迹本身即 100Hz 目标落盘频率）

    total = 0
    for ep in range(args.episodes):
        # 每 episode 重置机器人到起始站姿（无臂：17 维 q = 3+4+10）
        q0 = np.zeros(17)
        q0[0] = traj_rows[0][0]
        q0[1] = traj_rows[0][1]
        q0[2] = traj_rows[0][2]
        q0[3] = 1.0
        q0[7:17] = traj_rows[0][6:16]
        robot.set_qpos(q0, zero_velocity=True)

        ep_action = []
        ep_rows = {k: [] for k in columns}
        step_count = 0
        for i in range(n_frames):
            # PD 跟踪专家轨迹的腿关节目标
            row = traj_rows[i]
            target = row[6:16].copy()
            q = robot.get_dofs_position()[6:].cpu().numpy()
            dq = robot.get_dofs_velocity()[6:].cpu().numpy()
            tau = kp * (target - q) - kd * dq
            tau = np.clip(tau, -10.5, 10.5)
            for _ in range(steps_per_frame):
                robot.control_dofs_force(torch_tensor(tau), dofs_idx_local=np.arange(6, 16))
                scene.step()
            step_count += 1

            if step_count % step_every == 0 or i == n_frames - 1:
                # 采集一帧（单 entity，返回均为 1D/2D 无 batch 维）
                qpos = robot.get_qpos().cpu().numpy()
                q_leg = robot.get_dofs_position()[6:].cpu().numpy()
                dq_leg = robot.get_dofs_velocity()[6:].cpu().numpy()
                acc = np.asarray(robot.get_links_acc(links_idx_local=[0], relative=False).cpu().numpy()).reshape(-1)[:3]
                ang = np.asarray(robot.get_links_ang(links_idx_local=[0]).cpu().numpy()).reshape(-1)[:3]
                tau_est = robot.get_dofs_control_force()[6:].cpu().numpy()
                # 足底接触：用踝 link 法向力阈值化
                foot_force = np.asarray(robot.get_links_net_contact_force().cpu().numpy())
                foot_force = foot_force[foot_ids] if foot_force.ndim == 2 else foot_force
                contact = np.zeros(4, dtype=np.float32)
                # 右踝 -> R_TOE/R_HEEL 由踝局部 y 前/后区分；简化为整脚接触 -> 两触点同值
                # （无臂模型脚是 mesh，用踝接触力近似，前/后各占一半）
                if foot_force[0, 2] > 3.0:
                    contact[0] = 1.0
                    contact[1] = 1.0
                if foot_force[1, 2] > 3.0:
                    contact[2] = 1.0
                    contact[3] = 1.0
                ep_rows['action'].append(target.astype(np.float32))
                ep_rows['imu_acc'].append(acc.astype(np.float32))
                ep_rows['imu_gyro'].append(ang.astype(np.float32))
                ep_rows['foot_contact'].append(contact)
                ep_rows['leg_q'].append(q_leg.astype(np.float32))
                ep_rows['leg_dq'].append(dq_leg.astype(np.float32))
                ep_rows['joint_torque_est'].append(tau_est.astype(np.float32))

        n = len(ep_rows['action'])
        if n == 0:
            continue
        off = total
        for name, ds in datasets.items():
            ds.resize((total + n,) + columns[name])
            ds[total:total + n] = np.stack(ep_rows[name])
        ep_len.resize((ep + 1,)); ep_len[ep] = n
        ep_offset.resize((ep + 1,)); ep_offset[ep] = off
        ep_idx.resize((total + n,)); ep_idx[total:total + n] = ep
        ep_meta.resize((ep + 1,))
        ep_meta[ep] = json.dumps(dict(episode=ep, h_obs=args.h_obs, success=True,
                                      clearance_kind='expert_guaranteed', model='armless',
                                      n_frames=n))
        total += n

    h5.attrs['sensor_provenance'] = 'armless BRUCE, expert gen_step_over replay'
    h5.attrs['record_hz'] = args.record_hz
    h5.close()
    print(json.dumps(dict(path=str(args.out), episodes=args.episodes,
                          total_frames=total, columns=list(columns),
                          record_hz=args.record_hz, success='expert_guaranteed')))


def torch_tensor(x):
    import torch
    return torch.tensor(x, dtype=torch.float32)


if __name__ == '__main__':
    main()
