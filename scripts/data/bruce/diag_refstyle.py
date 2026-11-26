#!/usr/bin/env python3
"""量化策略动作形态 vs 参考视频：躯干直立度、摆动脚高度、基座前冲。"""
import argparse, torch, numpy as np
from rl_stepup_env import StepUpEnv
from train_stepup_ppo import ActorCritic
ap=argparse.ArgumentParser()
ap.add_argument('--checkpoint',required=True)
ap.add_argument('--reward-version',type=int,default=4)
ap.add_argument('--start-x',type=float,default=0.06)
a=ap.parse_args()
env=StepUpEnv(n_envs=64,seed=7,height=0.10,front=0.14,depth=0.25,friction=0.9,
              reward_version=a.reward_version,start_x=a.start_x)
m=ActorCritic(env.obs_dim).to(env.device)
d=torch.load(a.checkpoint,map_location=env.device,weights_only=False)
m.load_state_dict(d['model']);m.eval()
torch.manual_seed(33)
obs=env.obs.clone()
init_x=env.state[0][:,0].mean().item()
max_up=torch.zeros(64,device=env.device); min_up=torch.ones(64,device=env.device)
max_footz=torch.zeros(64,device=env.device); max_bx=torch.zeros(64,device=env.device)
both=torch.zeros(64,device=env.device,dtype=torch.int32)
with torch.no_grad():
    for s in range(160):
        act=m.distribution(obs).sample()
        obs,r,done,info=env.step(act)
        p=env.state[0]; q=env.state[1]; f=env.state[6]
        up=1-2*(q[:,1].square()+q[:,2].square())
        max_up=torch.maximum(max_up,up); min_up=torch.minimum(min_up,up)
        max_footz=torch.maximum(max_footz,f[:,:,2].max(1).values)
        max_bx=torch.maximum(max_bx,p[:,0])
        on=((f[:,:,0]>=0.12)&(f[:,:,0]<=0.41)&(f[:,:,2]>=0.095)&(f[:,:,2]<=0.165))
        both=torch.maximum(both,(on.sum(1)>=2).int())
print(f"DIAG init_x={init_x:.3f} mean_final_up={float(up.mean()):.3f} "
      f"mean_min_up={float(min_up.mean()):.3f} max_footz={float(max_footz.mean()):.3f} "
      f"mean_max_bx={float(max_bx.mean()):.3f} both={int(both.sum())}/64")
