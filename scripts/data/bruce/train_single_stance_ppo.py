#!/usr/bin/env python3
"""Train a single-foot balance policy (left foot up, right foot support)."""
import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from rl_single_stance_env import SingleStanceEnv


class ActorCritic(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        def mlp(out):
            return nn.Sequential(nn.Linear(obs_dim,256), nn.ELU(),
                                 nn.Linear(256,128), nn.ELU(), nn.Linear(128,out))
        self.actor=mlp(10); self.critic=mlp(1)
        self.log_std=nn.Parameter(torch.full((10,),-.7))
        for m in self.modules():
            if isinstance(m,nn.Linear):
                nn.init.orthogonal_(m.weight,np.sqrt(2)); nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor[-1].weight,.01)
        nn.init.orthogonal_(self.critic[-1].weight,1.)

    def distribution(self,obs):
        return Normal(self.actor(obs),self.log_std.clamp(-2.5,.5).exp())
    def value(self,obs):
        return self.critic(obs).squeeze(-1)


def train(args):
    torch.set_num_threads(1); torch.manual_seed(args.seed)
    np.random.seed(args.seed); random.seed(args.seed)
    out=args.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    if (out/'progress.jsonl').exists(): raise FileExistsError('Use a new output directory')
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    env=SingleStanceEnv(args.envs,args.seed,swing_z=args.swing_z,
                        hold_seconds=args.hold_seconds,friction=args.friction)
    model=ActorCritic(env.obs_dim).to(env.device)
    opt=torch.optim.Adam(model.parameters(),lr=args.lr,eps=1e-5)
    if args.resume:
        d=torch.load(args.resume,map_location=env.device,weights_only=False)
        model.load_state_dict(d['model'])
    if args.initial_std is not None:
        with torch.no_grad(): model.log_std.fill_(np.log(args.initial_std))
    T,N=args.rollout,args.envs; obs=env.obs.clone()
    ob=torch.zeros((T,N,env.obs_dim),device=env.device); ac=torch.zeros((T,N,10),device=env.device)
    lp=torch.zeros((T,N),device=env.device); val=torch.zeros_like(lp)
    rew=torch.zeros_like(lp); done=torch.zeros_like(lp)
    started=time.perf_counter(); total_steps=0; best_reward=-float('inf'); best_success=-1
    def save(name,it):
        target=out/name; tmp=target.with_suffix('.tmp')
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),iteration=it,
            environment_steps=total_steps,config=cfg,obs_dim=env.obs_dim,
            screened_successes=env.total_success,qualified_successes=0),tmp)
        tmp.replace(target)
    try:
      for iteration in range(args.iterations):
        keys=('episodes','successes','one_foot','reward_sum','duration_sum','timeouts')
        stats=dict((k,0) for k in keys); stats['max_lift']=-1.
        with torch.no_grad():
            for t in range(T):
                ob[t]=obs; dist=model.distribution(obs); action=dist.sample()
                ac[t]=action; lp[t]=dist.log_prob(action).sum(-1); val[t]=model.value(obs)
                obs,reward,terminal,info=env.step(action)
                rew[t]=reward; done[t]=terminal.float()
                for k in keys: stats[k]+=info[k]
                stats['max_lift']=max(stats['max_lift'],info['max_lift'])
            next_value=model.value(obs); gae=torch.zeros(N,device=env.device)
            advantages=torch.zeros_like(rew)
            for t in reversed(range(T)):
                nv=next_value if t==T-1 else val[t+1]
                mask=1.-done[t]; delta=rew[t]+args.gamma*mask*nv-val[t]
                gae=delta+args.gamma*.95*mask*gae; advantages[t]=gae
            returns=advantages+val
        bobs=ob.flatten(0,1); baction=ac.flatten(0,1); blogp=lp.flatten()
        badv=advantages.flatten(); bret=returns.flatten(); total_steps+=T*N
        if stats['successes']>0: save(f'candidate_{iteration+1:05d}.pt',iteration+1)
        badv=(badv-badv.mean())/(badv.std()+1e-8)
        kl=lv=ent=0.; ups=0
        for epoch in range(args.epochs):
            perm=torch.randperm(T*N,device=env.device)
            for idx in perm.chunk(args.minibatches):
                dist=model.distribution(bobs[idx]); nlp=dist.log_prob(baction[idx]).sum(-1)
                ratio=(nlp-blogp[idx]).exp()
                pl=-torch.minimum(ratio*badv[idx],ratio.clamp(.8,1.2)*badv[idx]).mean()
                vl=(model.value(bobs[idx])-bret[idx]).square().mean()
                e=dist.entropy().sum(-1).mean()
                loss=pl+.5*vl-args.entropy*e
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
                with torch.no_grad():
                    kl+=float((blogp[idx]-nlp).mean()); lv+=float(vl); ent+=float(e)
                ups+=1
            if kl/max(ups,1)>.04: break
        n=max(1,stats['episodes']); mean_reward=stats['reward_sum']/n
        rec=dict(iteration=iteration+1,environment_steps=total_steps,
                 seconds=time.perf_counter()-started,rollout_reward=float(rew.mean()),
                 episode_reward=mean_reward,episode_seconds=stats['duration_sum']/n,
                 **stats,successes_total=env.total_success,qualified_successes=0,
                 entropy=ent/max(ups,1),value_loss=lv/max(ups,1),kl=kl/max(ups,1))
        with (out/'progress.jsonl').open('a') as f: f.write(json.dumps(rec)+'\n')
        if iteration%5==0: print(json.dumps(rec),flush=True)
        if stats['episodes'] and mean_reward>best_reward:
            best_reward=mean_reward; save('best_reward.pt',iteration+1)
        if stats['successes']>best_success:
            best_success=stats['successes']; save('best_screen.pt',iteration+1)
        if (iteration+1)%20==0 or stats['successes']>0: save(f'checkpoint_{iteration+1:05d}.pt',iteration+1)
        if (iteration+1)%5==0: save('latest.pt',iteration+1)
    finally:
        save('latest.pt',iteration+1)
        (out/'summary.json').write_text(json.dumps(dict(iterations=iteration+1,
            environment_steps=total_steps,episodes=env.total_episodes,
            screened_successes=env.total_success,qualified_successes=0,
            elapsed_seconds=time.perf_counter()-started,config=cfg),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--envs',type=int,default=256); p.add_argument('--iterations',type=int,default=400)
    p.add_argument('--rollout',type=int,default=32); p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--minibatches',type=int,default=4); p.add_argument('--seed',type=int,default=0)
    p.add_argument('--lr',type=float,default=3e-4); p.add_argument('--gamma',type=float,default=.99)
    p.add_argument('--entropy',type=float,default=.003); p.add_argument('--resume',type=Path)
    p.add_argument('--initial-std',type=float); p.add_argument('--swing-z',type=float,default=.04)
    p.add_argument('--hold-seconds',type=float,default=2.0); p.add_argument('--friction',type=float,default=.9)
    train(p.parse_args())
