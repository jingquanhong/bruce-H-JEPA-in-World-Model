#!/usr/bin/env python3
"""回放训练好的跨越策略并渲染视频（50cm长 x 8cm厚 x 8cm高障碍）。"""
import argparse, json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
import torch
from rl_crossing_dr_env import CrossingEnvDR
from train_crossing_dr_ppo import ActorCritic


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', type=Path, required=True)
    p.add_argument('--video', type=Path, required=True)
    p.add_argument('--report', type=Path, default=None)
    p.add_argument('--steps', type=int, default=180)
    p.add_argument('--repeat', type=int, default=8, help='同一帧重复次数(控制视频速度)')
    p.add_argument('--height', type=float, default=0.08)
    p.add_argument('--thickness', type=float, default=0.08)
    p.add_argument('--center', type=float, default=0.14)
    args = p.parse_args()
    torch.set_num_threads(1)

    env = CrossingEnvDR(n_envs=1, height=args.height, thickness=args.thickness,
                        center=args.center, friction=.85, reward_version=2,
                        start_x_jitter=0.0, joint_init_std=0.0, camera=True)
    model = ActorCritic(env.obs_dim).to(env.device)
    data = torch.load(args.ckpt, map_location=env.device, weights_only=False)
    model.load_state_dict(data['model']); model.eval()

    args.video.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(args.video), fps=25, codec='libx264', quality=7)
    obs = env.obs.clone()
    frames = []
    x_traj = []
    with torch.no_grad():
        for t in range(args.steps):
            x_traj.append(float(env.state[0][0, 0]))
            action = model.distribution(obs).sample()
            obs, reward, done, info = env.step(action)
            rgb = np.asarray(env.camera.render()[0])
            if rgb.ndim == 3 and rgb.shape[2] == 4:
                rgb = rgb[:, :, :3]
            for _ in range(args.repeat):
                writer.append_data(rgb)
            if bool(done.item()):
                break
    writer.close()
    x_traj = np.array(x_traj)
    report = dict(checkpoint=str(args.ckpt), steps=len(x_traj),
                  start_x=round(float(x_traj[0]), 4), end_x=round(float(x_traj[-1]), 4),
                  max_x=round(float(x_traj.max()), 4),
                  goal_x=round(args.center + args.thickness/2 + .065, 4),
                  height=args.height, thickness=args.thickness, length=.5)
    print(json.dumps(report, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
