#!/usr/bin/env python3
"""Batch-evaluate step-up checkpoints: many envs, sampled actions, count both-feet-on."""
import argparse, json, glob
import torch
from rl_stepup_env import StepUpEnv
from train_stepup_ppo import ActorCritic

ap=argparse.ArgumentParser()
ap.add_argument('--checkpoints',nargs='+',required=True)
ap.add_argument('--height',type=float,default=0.10)
ap.add_argument('--front',type=float,default=0.14)
ap.add_argument('--depth',type=float,default=0.40)
ap.add_argument('--envs',type=int,default=64)
a=ap.parse_args()

for ck in a.checkpoints:
    env=StepUpEnv(n_envs=a.envs,seed=3,height=a.height,front=a.front,depth=a.depth,friction=0.9)
    m=ActorCritic(env.obs_dim).to(env.device)
    d=torch.load(ck,map_location=env.device,weights_only=False)
    m.load_state_dict(d['model']);m.eval()
    obs=env.obs.clone()
    best_both=torch.zeros(a.envs,device=env.device,dtype=torch.int32)
    best_one=torch.zeros(a.envs,device=env.device,dtype=torch.int32)
    maxbz=torch.zeros(a.envs,device=env.device)
    with torch.no_grad():
        for s in range(200):
            action=m.distribution(obs).sample()   # 采样动作（训练时也是采样）
            obs,r,done,info=env.step(action)
            f=env.state[6]; p=env.state[0]
            on=((f[:,:,0]>=a.front-.02)&(f[:,:,0]<=a.front+a.depth+.02)&
                (f[:,:,2]>=a.height+0.025-.03)&(f[:,:,2]<=a.height+0.025+.04))
            n=on.sum(1)
            best_both=torch.maximum(best_both,(n>=2).int())
            best_one=torch.maximum(best_one,(n>=1).int())
            maxbz=torch.maximum(maxbz,p[:,2])
    nb=int(best_both.sum().item()); no=int(best_one.sum().item())
    print(f"CK {ck.split('/')[-2]}/{ck.split('/')[-1]}: one={no}/{a.envs} both={nb}/{a.envs} maxbz={float(maxbz.max()):.3f}",flush=True)
