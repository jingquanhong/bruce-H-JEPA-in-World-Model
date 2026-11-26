#!/usr/bin/env python3
"""几百个无臂机器人同屏并行跨越演示（大规模训练画面）。

单场景放置 N 个无臂 BRUCE（默认 120），网格排列，各自用 gen_double_step
（连续跨两个障碍）闭式轨迹跨越、相位错开，一个俯瞰摄像头录制视频，
模拟几百机器人同时训练的同屏画面。

GPU 后端（显存充足时速度远快于 CPU）。
"""
import argparse
import sys
from pathlib import Path

PROJ = Path("/home/user/桌面/H-JEPA/H-JEPA-main")
sys.path.insert(0, str(PROJ / "scripts" / "data" / "bruce"))

import os
NOARM = str(PROJ / "BRUCE-OP-main" / "Simulation" / "models" / "bruce"
            / "urdf" / "bruce_no_arms.urdf")
os.environ["BRUCE_URDF"] = NOARM

import numpy as np
import bruce_expert as bx


def build_row(traj_row, dx=0.0, dy=0.0):
    """22 维 traj 行 -> 无臂机器人 set_qpos 用的 q (17 = 3+4+10)。"""
    q = np.zeros(17)
    q[0] = traj_row[0] + dx
    q[1] = traj_row[1] + dy
    q[2] = traj_row[2]
    q[3] = 1.0
    q[7:17] = traj_row[6:16]
    return q


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=120, help='同屏机器人数量')
    p.add_argument('--cols', type=int, default=12, help='网格列数')
    p.add_argument('--h-obs', type=float, default=0.08)
    p.add_argument('--video', type=Path,
                   default=Path("/home/user/桌面/H-JEPA-main./仿真_无臂/几百机器人并行跨越.mp4"))
    p.add_argument('--seconds', type=float, default=10.0)
    p.add_argument('--fps', type=int, default=25)
    p.add_argument('--backend', default='gpu', choices=['gpu', 'cpu'])
    args = p.parse_args()

    import genesis as gs
    gs.init(backend=gs.gpu if args.backend == 'gpu' else gs.cpu,
            seed=0, logging_level='warning')
    scene = gs.Scene(show_viewer=False, show_FPS=False,
                     sim_options=gs.options.SimOptions(dt=.005),
                     rigid_options=gs.options.RigidOptions(
                         dt=.0005, max_collision_pairs=80000))
    scene.add_entity(morph=gs.morphs.Plane())

    # 连续跨越两个障碍的轨迹（更长任务）
    traj, meta = bx.gen_double_step(h_obs=args.h_obs, dx2=0.22)
    n_traj = len(traj)

    cols = args.cols
    rows = (args.n + cols - 1) // cols
    gap_x = 0.55   # 每列一个机器人，其前方连续两个障碍
    gap_y = 0.34
    robots = []
    for i in range(args.n):
        c = i % cols
        r = i // cols
        cx = c * gap_x
        cy = (r - (rows - 1) / 2) * gap_y
        # 两个连续障碍，分别在机器人前方 0.30 和 0.52 处
        for dxx in (0.30, 0.52):
            scene.add_entity(
                morph=gs.morphs.Box(pos=(cx + dxx, cy, args.h_obs / 2),
                                    size=(0.05, 0.50, args.h_obs), fixed=True))
        rob = scene.add_entity(morph=gs.morphs.URDF(file=NOARM, default_armature=0.))
        robots.append((rob, cx, cy))

    # 俯瞰相机，覆盖整个网格
    cx_center = cols * gap_x / 2 - gap_x / 2
    cam = scene.add_camera(
        res=(1600, 900),
        pos=(cx_center + 0.5, 0.0, 4.5),
        lookat=(cx_center, 0.0, 0.1), fov=60, GUI=False)
    scene.build()

    phase = [(i * n_traj // args.n) % n_traj for i in range(args.n)]

    import imageio.v2 as imageio
    args.video.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(args.video), fps=args.fps, codec='libx264', quality=7)

    total = int(args.seconds * args.fps)
    sim_steps_per_frame = 1  # 每视频帧推进 1 个仿真步(5ms)？轨迹步长是 DT_TRAJ
    dt_traj = bx.DT_TRAJ
    # 每视频帧推进约 dt_traj 的轨迹
    steps_per_frame = max(1, int(round(dt_traj / 0.005)))
    for f in range(total):
        idx = (int(f * steps_per_frame)) % n_traj
        for i, (rob, cx, cy) in enumerate(robots):
            q = build_row(traj[(phase[i] + idx) % n_traj], dx=cx, dy=cy)
            rob.set_qpos(q, zero_velocity=True)
        scene.step()
        rgb = np.asarray(cam.render()[0])
        if rgb.ndim == 3 and rgb.shape[2] == 4:
            rgb = rgb[:, :, :3]
        writer.append_data(rgb)
    writer.close()
    print("SAVED", args.video, "robots=", args.n, "seconds=", args.seconds)


if __name__ == "__main__":
    main()
