#!/usr/bin/env python3
"""Scan ALL trained checkpoints at their target heights with sampled actions.

Reuses one env per height (architecture identical), loads each checkpoint's
weights in turn. Reports best one-foot / both-feet-on counts over many envs
and multiple stochastic rollouts — finds any checkpoint that truly steps up.
"""
import argparse
import glob
import json
import os
import torch
from rl_stepup_env import StepUpEnv
from train_stepup_ppo import ActorCritic

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True)
ap.add_argument('--envs', type=int, default=128)
a = ap.parse_args()

BASE = a.base
# (glob pattern, height, depth)
GROUPS = [
    (f"{BASE}/c3_5cm_stable/*.pt", 0.05, 0.40),
    (f"{BASE}/c4_10cm/*.pt", 0.10, 0.40),
    (f"{BASE}/c5_10cm_transfer/*.pt", 0.10, 0.40),
    (f"{BASE}/c6_10cm_secondfoot/*.pt", 0.10, 0.40),
    (f"{BASE}/c7_10cm_shallow/*.pt", 0.10, 0.25),
]

def pick(files):
    """best + 最新3个 + 中间抽样，控制在 6 个以内。"""
    if len(files) <= 6:
        return files
    chosen = {files[0]}  # best_reward 通常排前
    ckpts = [f for f in files if 'checkpoint_' in f]
    for f in ckpts[-3:]:
        chosen.add(f)
    if ckpts:
        chosen.add(ckpts[len(ckpts)//2])
    for f in files:
        if 'latest' in f or 'best_screen' in f:
            chosen.add(f)
    return sorted(chosen)[:6]

results = []
for pattern, h, depth in GROUPS:
    files = pick(sorted(glob.glob(pattern)))
    if not files:
        continue
    env = StepUpEnv(n_envs=a.envs, seed=7, height=h, front=0.14,
                    depth=depth, friction=0.9)
    model = ActorCritic(env.obs_dim).to(env.device)
    for ck in files:
        try:
            d = torch.load(ck, map_location=env.device, weights_only=False)
            model.load_state_dict(d['model'])
            model.eval()
        except Exception:
            continue
        obs = env.obs.clone()
        best_both = torch.zeros(a.envs, device=env.device, dtype=torch.int32)
        best_one = torch.zeros(a.envs, device=env.device, dtype=torch.int32)
        max_bz = torch.zeros(a.envs, device=env.device)
        with torch.no_grad():
            for s in range(220):
                action = model.distribution(obs).sample()
                obs, r, done, info = env.step(action)
                f = env.state[6]; p = env.state[0]
                on = ((f[:, :, 0] >= 0.12) & (f[:, :, 0] <= 0.14+depth+0.02) &
                      (f[:, :, 2] >= h+0.025-0.03) & (f[:, :, 2] <= h+0.025+0.04))
                n = on.sum(1)
                best_both = torch.maximum(best_both, (n >= 2).int())
                best_one = torch.maximum(best_one, (n >= 1).int())
                max_bz = torch.maximum(max_bz, p[:, 2])
        nb = int(best_both.sum().item()); no = int(best_one.sum().item())
        tag = ck.replace(BASE + '/', '')
        rec = dict(ck=tag, h=h, depth=depth, one=no, both=nb,
                   max_bz=round(float(max_bz.max().item()), 3))
        results.append(rec)
        print("SCAN", json.dumps(rec), flush=True)

json.dump(results, open(f"{BASE}/scan_all.json", 'w'), indent=2)
best = max(results, key=lambda r: (r['h'], r['both'], r['one'])) if results else None
print("BEST_BY_HEIGHT", json.dumps({
    str(h): max((r for r in results if r['h'] == h),
                key=lambda r: (r['both'], r['one']), default=None)
    for h in sorted(set(r['h'] for r in results))
}), flush=True)
