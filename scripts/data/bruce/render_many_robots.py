"""Render many armless BRUCE robots crossing obstacles on one screen (Isaac-Gym style grid).

Usage:
    python render_many_robots.py --n 120 --cols 12 --seconds 10 --out /path/out.mp4
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

NOARM = '/home/user/桌面/H-JEPA/H-JEPA-main/BRUCE-OP-main/Simulation/models/bruce/urdf/bruce_no_arms.urdf'
os.environ['BRUCE_URDF'] = NOARM

import numpy as np
import bruce_expert as bx
import genesis as gs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=120)
    ap.add_argument('--cols', type=int, default=12)
    ap.add_argument('--seconds', type=float, default=10)
    ap.add_argument('--height', type=float, default=0.08)
    ap.add_argument('--backend', type=str, default='cpu', choices=['cpu', 'gpu'])
    ap.add_argument('--cp', type=int, default=20000, help='max_collision_pairs')
    ap.add_argument('--mult', type=int, default=24, help='multiplier_collision_broad_phase')
    ap.add_argument('--out', type=str, required=True)
    args = ap.parse_args()

    gs.init(backend=gs.cpu if args.backend == 'cpu' else gs.gpu, seed=0, logging_level='warning')

    n = args.n
    cols = args.cols
    rows = (n + cols - 1) // cols
    gap_x, gap_y = 0.45, 0.32

    # 足够大的 broad phase 缓冲：候选对上限 = max_collision_pairs * multiplier
    scene = gs.Scene(
        show_viewer=False, show_FPS=False,
        sim_options=gs.options.SimOptions(dt=.005),
        rigid_options=gs.options.RigidOptions(
            dt=.0005,
            max_collision_pairs=args.cp,
            multiplier_collision_broad_phase=args.mult,
        ),
    )
    scene.add_entity(morph=gs.morphs.Plane())

    traj, meta = bx.gen_step_over(h_obs=args.height, stride=0.22)
    n_traj = len(traj)

    robots = []
    for i in range(n):
        c = i % cols
        r = i // cols
        cx = c * gap_x
        cy = (r - (rows - 1) / 2) * gap_y
        # 每个机器人前方一个 8cm 高、50cm 长条障碍（纯视觉，不做碰撞）
        scene.add_entity(morph=gs.morphs.Box(pos=(cx + 0.30, cy, args.height / 2),
                                             size=(0.05, 0.50, args.height),
                                             fixed=True, collision=False))
        # 机器人只做运动学摆姿势 + 渲染，关闭碰撞避免 O(n^2) 爆炸
        rob = scene.add_entity(morph=gs.morphs.URDF(file=NOARM, default_armature=0.,
                                                     collision=False))
        robots.append((rob, cx, cy))

    # 相机自动适配网格尺寸
    cx_center = (cols - 1) * gap_x / 2
    grid_w = cols * gap_x
    grid_d = rows * gap_y
    cam_dist = max(grid_w, grid_d) * 1.15
    cam_pos = (cx_center + 0.2, 0.0, cam_dist * 0.85)
    fov = 62
    cam = scene.add_camera(res=(1280, 720), pos=cam_pos, lookat=(cx_center, 0.0, 0.12),
                           fov=fov, GUI=False)

    scene.build()

    # 相位错开：让机器人动作有先后，看起来像大规模并行训练
    phase = [(i * n_traj // n) % n_traj for i in range(n)]

    import imageio.v2 as imageio
    from pathlib import Path
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(args.out, fps=25, codec='libx264', quality=7)

    total = int(args.seconds * 25)
    t0 = time.time()
    for f in range(total):
        idx = int(f * n_traj // total) % n_traj
        for i, (rob, cx, cy) in enumerate(robots):
            row = traj[(phase[i] + idx) % n_traj]
            q = np.zeros(17)
            q[0] = row[0] + cx
            q[1] = cy
            q[2] = row[2]
            q[3] = 1.0
            q[7:17] = row[6:16]
            rob.set_qpos(q, zero_velocity=True)
        rgb = np.asarray(cam.render()[0])
        if rgb.ndim == 3 and rgb.shape[2] == 4:
            rgb = rgb[:, :, :3]
        writer.append_data(rgb)
    writer.close()
    print(f'SAVED {args.out} n={n} sec={args.seconds} '
          f'render_time={round(time.time()-t0,1)}s grid={cols}x{rows}')


if __name__ == '__main__':
    main()
