#!/usr/bin/env python3
"""Find a seed (initial perturbation + action noise) that yields 10cm two-foot step-up."""
import argparse, json, torch
from rl_stepup_env import StepUpEnv
from train_stepup_ppo import ActorCritic
ap=argparse.ArgumentParser()
ap.add_argument('--checkpoint',required=True)
ap.add_argument('--height',type=float,default=0.10)
ap.add_argument('--depth',type=float,default=0.25)
ap.add_argument('--seeds',type=int,default=60)
ap.add_argument('--steps',type=int,default=160)
a=ap.parse_args()
env=StepUpEnv(n_envs=1,seed=0,height=a.height,front=0.14,depth=a.depth,friction=0.9)
m=ActorCritic(env.obs_dim).to(env.device)
d=torch.load(a.checkpoint,map_location=env.device,weights_only=False)
m.load_state_dict(d['model']);m.eval()
sole=0.025; xlo=0.12; xhi=0.14+a.depth+0.02; zlo=a.height+sole-.03; zhi=a.height+sole+.04
found=[]
for seed in range(a.seeds):
    torch.manual_seed(5000+seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(5000+seed)
    env.reset(__import__('torch').arange(env.n,device=env.device));env.observe()
    obs=env.obs.clone(); best=0; hold=0; maxhold=0
    with torch.no_grad():
        for s in range(a.steps):
            act=m.distribution(obs).sample()
            obs,r,done,info=env.step(act)
            f=env.state[6][0].cpu().numpy(); p=env.state[0][0].cpu().numpy()
            on=((f[:,0]>=xlo)&(f[:,0]<=xhi)&(f[:,2]>=zlo)&(f[:,2]<=zhi))
            n=int(on.sum()); best=max(best,n)
            if n>=2 and p[0]>0.17: hold+=1; maxhold=max(maxhold,hold)
            else: hold=0
    if best>=2:
        found.append(dict(seed=seed,best=best,maxhold=maxhold))
        print(f"FOUND seed={seed} best={best} hold={maxhold}",flush=True)
print("TOTAL_FOUND",len(found),"of",a.seeds,flush=True)
json.dump(found,open('/tmp/bruce_verify/found_seeds.json','w'))
