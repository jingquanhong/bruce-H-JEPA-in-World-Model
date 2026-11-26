#!/usr/bin/env python3
"""量化：基座位移、支撑腿竖直度、摆动腿高抬、双脚成功、直立度。"""
import argparse, torch
from rl_stepup_env import StepUpEnv
from train_stepup_ppo import ActorCritic
ap=argparse.ArgumentParser()
ap.add_argument('--checkpoint',required=True)
ap.add_argument('--reward-version',type=int,default=6)
ap.add_argument('--start-x',type=float,default=0.06)
a=ap.parse_args()
env=StepUpEnv(n_envs=64,seed=7,height=0.10,front=0.14,depth=0.25,friction=0.9,
              reward_version=a.reward_version,start_x=a.start_x)
m=ActorCritic(env.obs_dim).to(env.device)
d=torch.load(a.checkpoint,map_location=env.device,weights_only=False)
m.load_state_dict(d['model']);m.eval()
torch.manual_seed(33)
obs=env.obs.clone(); init_x=env.state[0][:,0].mean().item()
max_bx=torch.zeros(64,device=env.device); max_disp=torch.zeros(64,device=env.device)
min_up=torch.ones(64,device=env.device); best_support_v=torch.zeros(64,device=env.device)
max_swing_z=torch.zeros(64,device=env.device); both=torch.zeros(64,device=env.device,dtype=torch.int32)
with torch.no_grad():
    for s in range(180):
        act=m.distribution(obs).sample(); obs,r,done,info=env.step(act)
        p=env.state[0]; q=env.state[1]; f=env.state[6]
        up=1-2*(q[:,1].square()+q[:,2].square())
        min_up=torch.minimum(min_up,up)
        max_bx=torch.maximum(max_bx,p[:,0]); max_disp=torch.maximum(max_disp,(p[:,0]-init_x).abs())
        max_swing_z=torch.maximum(max_swing_z,f[:,:,2].max(1).values)
        # 支撑脚（较低的脚）相对髋 x 的偏移：越小越竖直
        low=f[:,:,2].argmin(1)
        support_x=torch.where(low==0, f[:,0,0], f[:,1,0])
        sup_off=(support_x-p[:,0]).abs()
        best_support_v=torch.maximum(best_support_v,(-sup_off).exp())
        on=((f[:,:,0]>=0.12)&(f[:,:,0]<=0.41)&(f[:,:,2]>=0.095)&(f[:,:,2]<=0.165))
        both=torch.maximum(both,(on.sum(1)>=2).int())
print(f"V6DIAG init_x={init_x:.3f} max_disp={float(max_disp.mean()):.3f} "
      f"min_up={float(min_up.mean()):.3f} support_vert={float(best_support_v.mean()):.3f} "
      f"swing_z={float(max_swing_z.mean()):.3f} both={int(both.sum())}/64")
