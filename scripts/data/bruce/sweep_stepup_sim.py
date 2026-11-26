#!/usr/bin/env python3
"""Multi-height, multi-seed batch evaluation of step-up success rate in Genesis.
Mirrors the real-robot concern: can one foot land on the platform (and stay clean)?"""
import argparse, json
import numpy as np
import torch
from rl_stepup_env import StepUpEnv
from train_stepup_ppo import ActorCritic

ap=argparse.ArgumentParser()
ap.add_argument('--checkpoint',required=True)
ap.add_argument('--heights',nargs='+',type=float,default=[0.02,0.05,0.08,0.10])
ap.add_argument('--depths',nargs='+',type=float,default=None)
ap.add_argument('--front',type=float,default=0.14)
ap.add_argument('--envs',type=int,default=128)
ap.add_argument('--seeds',type=int,default=3)
ap.add_argument('--steps',type=int,default=200)
ap.add_argument('--out',default=None)
a=ap.parse_args()

depths = a.depths if a.depths else [0.40]*len(a.heights)
results={}
for H,D in zip(a.heights,depths):
    one_runs=[]; both_runs=[]; upright_runs=[]
    for seed in range(a.seeds):
        env=StepUpEnv(n_envs=a.envs,seed=100+seed,height=H,front=a.front,depth=D,friction=0.9)
        m=ActorCritic(env.obs_dim).to(env.device)
        d=torch.load(a.checkpoint,map_location=env.device,weights_only=False)
        m.load_state_dict(d['model']);m.eval()
        obs=env.obs.clone()
        best_both=torch.zeros(a.envs,device=env.device,dtype=torch.int32)
        best_one=torch.zeros(a.envs,device=env.device,dtype=torch.int32)
        land_upright=torch.zeros(a.envs,device=env.device)  # upright at first foot-on moment
        seen_land=torch.zeros(a.envs,device=env.device,dtype=torch.bool)
        with torch.no_grad():
            for s in range(a.steps):
                action=m.distribution(obs).sample()
                obs,r,done,info=env.step(action)
                f=env.state[6]; p=env.state[0]; q=env.state[1]
                on=((f[:,:,0]>=a.front-.02)&(f[:,:,0]<=a.front+D+.02)&
                    (f[:,:,2]>=H+0.025-.03)&(f[:,:,2]<=H+0.025+.04))
                n=on.sum(1)
                up=1-2*(q[:,1].square()+q[:,2].square())
                # record upright when a foot first lands on platform
                first=(n>=1)&(~seen_land)
                land_upright=torch.where(first,up,land_upright)
                seen_land=seen_land|first
                best_both=torch.maximum(best_both,(n>=2).int())
                best_one=torch.maximum(best_one,(n>=1).int())
        one_runs.append(int(best_one.sum().item()))
        both_runs.append(int(best_both.sum().item()))
        upright_runs.append(float(land_upright[seen_land].mean().item()) if seen_land.any() else 0.)
    res=dict(height=H,depth=D,envs=a.envs,
             one_foot_rates=[round(x/a.envs,3) for x in one_runs],
             both_feet_rates=[round(x/a.envs,3) for x in both_runs],
             one_mean=round(float(np.mean(one_runs))/a.envs,3),
             both_mean=round(float(np.mean(both_runs))/a.envs,3),
             upright_at_land=round(float(np.mean(upright_runs)),3))
    results[f"H{int(H*100)}cm"]=res
    print(f"SIM H={H*100:.0f}cm D={D:.2f}: one={res['one_mean']:.3f} both={res['both_mean']:.3f} "
          f"upright_at_land={res['upright_at_land']:.3f} (runs={one_runs}/{both_runs})",flush=True)

if a.out:
    json.dump(results,open(a.out,'w'),indent=2)
    print("SAVED",a.out,flush=True)
