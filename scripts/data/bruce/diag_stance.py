#!/usr/bin/env python3
"""分解单足平衡成功条件的满足率。"""
import argparse, torch
from rl_single_stance_env import SingleStanceEnv
from train_single_stance_ppo import ActorCritic
ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint',required=True)
a=ap.parse_args()
env=SingleStanceEnv(n_envs=64,seed=3)
m=ActorCritic(env.obs_dim).to(env.device)
d=torch.load(a.checkpoint,map_location=env.device,weights_only=False)
m.load_state_dict(d['model']); m.eval()
torch.manual_seed(7)
obs=env.obs.clone()
cnt=dict(swing_up=0, support_contact=0, upright=0, height_ok=0, xy_ok=0, all=0, both_contact=0)
N=0; maxhold=0; hold=torch.zeros(64,device=env.device,dtype=torch.int32)
with torch.no_grad():
  for s in range(160):
    act=m.distribution(obs).sample(); obs,r,done,info=env.step(act)
    pos,quat,vel,ang,q,dq,foot,fv,contact=env.state
    up=1-2*(quat[:,1].square()+quat[:,2].square())
    lift=foot[:,1,2]-env.sole
    sw_up=lift>0.02
    st_c=contact[:,0]
    upright=up>0.93
    hok=pos[:,2]>env.base_h-.05
    xyok=(pos[:,0].abs()<.12)&(pos[:,1].abs()<.10)
    allc=sw_up&st_c&upright&hok&xyok&(~contact[:,1])
    for k,v in [('swing_up',sw_up),('support_contact',st_c),('upright',upright),
                ('height_ok',hok),('xy_ok',xyok),('all',allc),('both_contact',contact[:,0]&contact[:,1])]:
        cnt[k]+=int(v.sum().item())
    hold=torch.where(allc,hold+1,torch.zeros_like(hold)); maxhold=max(maxhold,int(hold.max().item()))
    N+=64
print("DIAG rates:",{k:round(v/N,3) for k,v in cnt.items()},"maxhold",maxhold)
