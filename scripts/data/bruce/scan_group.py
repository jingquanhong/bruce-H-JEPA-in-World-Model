#!/usr/bin/env python3
"""Scan checkpoints of ONE height group in a single process (one Genesis scene)."""
import argparse, glob, json, torch
from rl_stepup_env import StepUpEnv
from train_stepup_ppo import ActorCritic

ap = argparse.ArgumentParser()
ap.add_argument('--pattern', required=True)
ap.add_argument('--height', type=float, required=True)
ap.add_argument('--depth', type=float, default=0.40)
ap.add_argument('--envs', type=int, default=96)
ap.add_argument('--out', required=True)
a = ap.parse_args()

files = sorted(glob.glob(a.pattern))
if len(files) > 8:
    ckpts = [f for f in files if 'checkpoint_' in f]
    keep = {files[0], ckpts[-1], ckpts[len(ckpts)//2]}
    files = sorted(keep)

# 单个环境，复用；深度固定为该组
env = StepUpEnv(n_envs=a.envs, seed=7, height=a.height, front=0.14,
                depth=a.depth, friction=0.9)
model = ActorCritic(env.obs_dim).to(env.device)
rows = []
for ck in files:
    try:
        d = torch.load(ck, map_location=env.device, weights_only=False)
        model.load_state_dict(d['model']); model.eval()
        # 复位环境到初始分布
        env.reset(__import__('torch').arange(a.envs, device=env.device))
        env.observe()
        obs = env.obs.clone()
        best_both = torch.zeros(a.envs, device=env.device, dtype=torch.int32)
        best_one = torch.zeros(a.envs, device=env.device, dtype=torch.int32)
        max_bz = torch.zeros(a.envs, device=env.device)
        with torch.no_grad():
            for s in range(220):
                action = model.distribution(obs).sample()
                obs, r, done, info = env.step(action)
                f = env.state[6]; p = env.state[0]
                on = ((f[:, :, 0] >= 0.12) & (f[:, :, 0] <= 0.14+a.depth+0.02) &
                      (f[:, :, 2] >= a.height+0.025-0.03) & (f[:, :, 2] <= a.height+0.025+0.04))
                n = on.sum(1)
                best_both = torch.maximum(best_both, (n >= 2).int())
                best_one = torch.maximum(best_one, (n >= 1).int())
                max_bz = torch.maximum(max_bz, p[:, 2])
        rec = dict(ck=ck.split('/')[-2]+'/'+ck.split('/')[-1], h=a.height,
                   depth=a.depth, one=int(best_one.sum().item()),
                   both=int(best_both.sum().item()),
                   max_bz=round(float(max_bz.max().item()), 3))
        rows.append(rec)
        print("G", json.dumps(rec), flush=True)
    except Exception as e:
        print("SKIP", ck, type(e).__name__, str(e)[:80], flush=True)

json.dump(rows, open(a.out, 'w'), indent=2)
print("GROUP_BEST", json.dumps(max(rows, key=lambda r:(r['both'],r['one']), default=None)), flush=True)
