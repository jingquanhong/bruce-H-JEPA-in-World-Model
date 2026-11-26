#!/usr/bin/env python3
"""严格评估域随机化跨越策略：统计越过率、站稳率、落地位置分布。

拦截 env.reset 记录每个 episode 结束瞬间的位置，避免因自动复位丢失信息。
"""
import argparse, json
from pathlib import Path
import torch
from rl_crossing_dr_env import CrossingEnvDR
from train_crossing_dr_ppo import ActorCritic


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', type=Path, required=True)
    p.add_argument('--out', type=Path, default=None)
    p.add_argument('--envs', type=int, default=256)
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--height', type=float, default=0.08)
    p.add_argument('--thickness', type=float, default=0.08)
    p.add_argument('--center', type=float, default=0.14)
    p.add_argument('--dr', action='store_true', help='保留域随机化(起跑/关节噪声)')
    args = p.parse_args()
    torch.set_num_threads(1)

    ec = dict(n_envs=args.envs, height=args.height, thickness=args.thickness,
              center=args.center, friction=.85, reward_version=2,
              start_x_jitter=.05 if args.dr else 0.0,
              joint_init_std=.008 if args.dr else 0.0, armature_std=0.0)
    env = CrossingEnvDR(**ec)
    model = ActorCritic(env.obs_dim).to(env.device)
    data = torch.load(args.ckpt, map_location=env.device, weights_only=False)
    model.load_state_dict(data['model']); model.eval()

    ep_end_x, ep_end_y = [], []
    orig_reset = env.reset
    def spy(ids):
        if len(ids) and env.state is not None:
            for i in ids.cpu().tolist():
                ep_end_x.append(float(env.state[0][i, 0]))
                ep_end_y.append(float(env.state[0][i, 1]))
        orig_reset(ids)
    env.reset = spy

    goal_x = args.center + args.thickness / 2 + .065
    obs = env.obs.clone()
    stats = dict(episodes=0, screen=0, timeout=0)
    with torch.no_grad():
        for t in range(args.steps):
            action = model.distribution(obs).sample()
            obs, reward, done, info = env.step(action)
            stats['episodes'] += info['episodes']
            stats['screen'] += info['screen_successes']
            stats['timeout'] += info.get('timeouts', 0)

    import numpy as np
    x = np.array(ep_end_x)
    crossed = int((x > goal_x).sum()) if len(x) else 0
    near = int((x > goal_x - .03).sum()) if len(x) else 0
    report = dict(ckpt=str(args.ckpt), dr=args.dr, obstacle=dict(
        length=.5, thickness=args.thickness, height=args.height, center=args.center),
        episodes=stats['episodes'], goal_x=round(goal_x, 4),
        crossed_goal=int(crossed), crossed_near=int(near),
        screen_success=stats['screen'], timeout=stats['timeout'],
        final_x_mean=round(float(x.mean()), 4) if len(x) else None,
        final_x_max=round(float(x.max()), 4) if len(x) else None)
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
