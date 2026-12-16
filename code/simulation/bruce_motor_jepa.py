"""Offline sensor/motor JEPA calibration branch with matched controls.

This is an auxiliary proprioceptive model, not a replacement for the visual
macro-action planner and not evidence of autonomous hardware obstacle crossing.
The repository's ProjectedEncoder and SIGReg are reused, with new motor request
conditioning, explicitly labelled support and multiscale physical readouts.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse, copy, json, random, sys, time
from pathlib import Path
import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from h_jepa.models.jepa import ProjectedEncoder
from h_jepa.loss import SIGReg
from bruce_offline_motor_dataset import sha
STEPS=(1,4,16)


def load_data(folder,device):
    card=relocate_recorded_paths(json.loads((folder/'dataset_card.json').read_text()))
    if sha(folder/'motor_sensor.h5')!=card['data_sha256']:
        raise ValueError('Dataset checksum changed')
    parts={}; audits=[]
    with h5py.File(folder/'motor_sensor.h5') as f:
        for domain in ('sim','real'):
            for split in ('train','val'):
                histories=[]; actions=[]; targets=[];supports=[];identities=[]
                for record in card['episodes']:
                    if record['domain']!=domain or record['split']!=split:continue
                    g=f[f'episodes/{record["index"]:04d}']; x=g['state'][:];u=g['request'][:]
                    now=np.arange(32,len(x)-16,2,dtype=int)
                    for t in now:
                        histories.append(np.stack([x[t-np.array([2,1,0])*s] for s in STEPS]))
                        actions.append(u[t:t+16]);targets.append(x[t+np.array(STEPS)])
                        supports.append(g['support_code'][t]);identities.append((record['session'],int(t)))
                if not histories:raise ValueError(f'No eligible windows in {domain}/{split}')
                parts[domain,split]={k:torch.as_tensor(np.array(v),device=device,dtype=torch.float32)
                    for k,v in dict(history=histories,actions=actions,target=targets,support=supports).items()}
                audits.append(dict(domain=domain,split=split,windows=len(histories),
                    sessions=len({s for s,t in identities}),history_s=.64,future_s=.32,
                    window_stride_s=.04,overlapping_windows_are_not_independent=True))
    return parts,audits,card


def mlp(a,b,width=128):
    return nn.Sequential(nn.Linear(a,width),nn.SiLU(),nn.Linear(width,b))


class MotorJEPA(nn.Module):
    def __init__(self,hierarchy=True):
        super().__init__();self.hierarchy=hierarchy
        self.project=mlp(33,64)
        self.encoders=nn.ModuleList([ProjectedEncoder(mlp(64,64)) for _ in STEPS])
        self.action=mlp(30,64);self.action_rnn=nn.GRU(64,64,batch_first=True)
        self.predictors=nn.ModuleList([mlp(3*64+64,64) for _ in STEPS])
        self.readouts=nn.ModuleList([mlp(64,30) for _ in STEPS])

    def encode(self,x,support,level):
        label=F.one_hot(support.long(),3).float()
        while label.ndim<x.ndim:label=label.unsqueeze(1)
        z=self.project(torch.cat([x,label.expand(*x.shape[:-1],3)],-1))
        for i in (range(level+1) if self.hierarchy else (level,)):
            shape=z.shape;z=self.encoders[i](z.reshape(-1,64)).reshape(*shape)
        return z

    def forward(self,history,actions,support):
        a,_=self.action_rnn(self.action(actions))
        predictions=[]; latents=[]
        for level,step in enumerate(STEPS):
            context=self.encode(history[:,level],support,level)
            z=context[:,-1]+self.predictors[level](torch.cat([context.flatten(1),a[:,step-1]],-1))
            predictions.append(history[:,level,-1]+self.readouts[level](z))
            latents.append(z)
        return torch.stack(predictions,1),latents


@torch.no_grad()
def evaluate(model,data,mean,std,amean,astd):
    outputs=[]; truth=[];persistence=[];latent_std=[]
    for start in range(0,len(data['history']),256):
        h=(data['history'][start:start+256]-mean)/std
        a=(data['actions'][start:start+256]-amean)/astd
        s=data['support'][start:start+256]
        p,z=model(h,a,s);outputs.append(p*std+mean)
        truth.append(data['target'][start:start+256]);persistence.append(data['history'][start:start+256,:,-1])
        latent_std.append(torch.stack([v.std(0).mean() for v in z]))
    p,y,persist=map(torch.cat,(outputs,truth,persistence));rows=[]
    for l,step in enumerate(STEPS):
        d=p[:,l]-y[:,l];base=persist[:,l]-y[:,l]
        rows.append(dict(horizon_s=.02*step,joint_RMSE_rad=float(d[:,:10].square().mean().sqrt()),
            velocity_RMSE_rad_s=float(d[:,10:20].square().mean().sqrt()),
            gyro_RMSE_rad_s=float(d[:,20:23].square().mean().sqrt()),
            acceleration_RMSE_m_s2=float(d[:,23:26].square().mean().sqrt()),
            contact_accuracy=float(((p[:,l,26:]>.5)==(y[:,l,26:]>.5)).float().mean()),
            persistence_joint_RMSE_rad=float(base[:,:10].square().mean().sqrt()),
            persistence_velocity_RMSE_rad_s=float(base[:,10:20].square().mean().sqrt())))
    return dict(windows=len(y),metrics=rows,latent_standard_deviation=torch.stack(latent_std).mean(0).tolist())


def train_one(folder,dataset,domain_mode,architecture,seed,updates=1200):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    device=torch.device('cuda');torch.set_num_threads(2)
    data,audits,card=load_data(dataset,device)
    out=folder/f'{domain_mode}_{architecture}_s{seed}';out.mkdir(exist_ok=False)
    # Fit normalization on the arm's training domains only, never validation.
    statistic_domains=('sim','real') if domain_mode=='mixed' else ('sim',)
    x=torch.cat([data[d,'train']['history'][:,0,-1] for d in statistic_domains])
    u=torch.cat([data[d,'train']['actions'].flatten(0,1) for d in statistic_domains])
    floor=torch.tensor([.03]*10+[.1]*10+[.1]*3+[.5]*3+[.1]*4,device=device)
    mean=x.mean(0);std=torch.maximum(x.std(0),floor);amean=u.mean(0);astd=u.std(0).clamp_min(.05)
    model=MotorJEPA(architecture=='hierarchy').to(device)
    target=copy.deepcopy(model).requires_grad_(False);optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.001)
    regularizer=SIGReg(knots=9,num_proj=32).to(device)
    domains=['sim','real'] if domain_mode=='mixed' else ['sim']
    used={'sim':set(),'real':set()};begin=time.monotonic();first_grad={}
    with (out/'metrics.jsonl').open('x',buffering=1) as log:
        for update in range(updates):
            chunks=[]
            # 3:1 simulation:hardware weighting; fixed before validation.
            for domain,count in [('sim',48),('real',16)] if domain_mode=='mixed' else [('sim',64)]:
                d=data[domain,'train'];ids=torch.randint(len(d['history']),(count,),device=device)
                used[domain].update(ids.cpu().tolist());chunks.append({k:v[ids] for k,v in d.items()})
            batch={k:torch.cat([d[k] for d in chunks]) for k in chunks[0]}
            h=(batch['history']-mean)/std;a=(batch['actions']-amean)/astd;y=(batch['target']-mean)/std
            optimizer.zero_grad(set_to_none=True);p,z=model(h,a,batch['support']);losses=[]
            for level in range(3):
                with torch.no_grad():zt=target.encode(y[:,level],batch['support'],level)
                local=F.smooth_l1_loss(p[:,level,:26],y[:,level,:26])
                contacts=F.binary_cross_entropy_with_logits((p[:,level,26:]*std[26:]+mean[26:]-.5)*4,batch['target'][:,level,26:].clamp(0,1))
                # Future observations supply self-supervised targets only.
                latent=F.mse_loss(z[level],zt)
                current=model.encode(h[:,level,-1],batch['support'],level)
                reg=regularizer(current[None])
                losses.append(3*local+.2*contacts+latent+.01*reg)
            loss=torch.stack(losses).mean()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite mixed JEPA loss')
            loss.backward()
            if update==0:
                first_grad={name:float(torch.sqrt(sum(p.grad.square().sum() for p in module.parameters() if p.grad is not None)))
                    for name,module in [('shared_encoder',model.project),('motor_action_encoder',model.action_rnn)]}
            nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            with torch.no_grad():
                for tp,mp in zip(target.parameters(),model.parameters()):tp.lerp_(mp,.01)
            if (update+1)%200==0:
                row=dict(update=update+1,loss=float(loss),elapsed_s=time.monotonic()-begin)
                log.write(json.dumps(row)+'\n');print(out.name,json.dumps(row),flush=True)
    model.eval()
    metrics={f'{d}_{split}':evaluate(model,data[d,split],mean,std,amean,astd)
        for d in ('sim','real') for split in ('val',)}
    # Same held-out inputs with action sequence permuted: diagnostic, no fitting.
    for d in ('sim','real'):
        altered=dict(data[d,'val']);altered['actions']=torch.roll(altered['actions'],1,0)
        metrics[f'{d}_val_shuffled_actions']=evaluate(model,altered,mean,std,amean,astd)
    torch.save(dict(state_dict=model.cpu().state_dict(),architecture=architecture,
        statistics={k:v.cpu() for k,v in dict(mean=mean,std=std,action_mean=amean,action_std=astd).items()},
        domain_mode=domain_mode,seed=seed,updates=updates,dataset_sha256=card['data_sha256'],
        role='auxiliary_sensor_motor_JEPA_calibration_not_visual_macro_planner'),out/'last.pt')
    result=dict(metrics=metrics,seed=seed,architecture=architecture,domain_mode=domain_mode,
        updates=updates,batch_size=64,parameter_count=sum(p.numel() for p in model.parameters()),
        sampling_weights={'sim':.75,'real':.25} if domain_mode=='mixed' else {'sim':1.,'real':0.},
        actually_sampled_unique_training_windows={k:len(v) for k,v in used.items()},sampling_audit=audits,
        first_gradient_norms=first_grad,source_code_sha256=sha(Path(__file__)),
        simulation_only_statistics_also_include_real_training_stats=False,
        limitation='Auxiliary local sensor dynamics do not establish autonomous balance or long-horizon macro planning.',
        real_data_support_is_conditioned=True,real_world_position_or_balance_targets_invented=False,
        outcome_labels_used=False,PPO=False,hardware_connection=False,whole_project_complete=False)
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--updates',type=int,default=1200);p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]);a=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('Use project private CUDA launcher')
    a.out.mkdir(exist_ok=False)
    protocol=dict(seeds=a.seeds,updates=a.updates,architectures=['hierarchy','flat'],domains=['mixed','sim_only'],
        horizons_s=[.02,.08,.32],dataset_sha256=sha(a.data/'motor_sensor.h5'),
        code_sha256={str(Path(__file__)):sha(Path(__file__)),str(ROOT/'simulation/bruce_offline_motor_dataset.py'):sha(ROOT/'simulation/bruce_offline_motor_dataset.py'),
                     str(ROOT/'h_jepa/models/jepa.py'):sha(ROOT/'h_jepa/models/jepa.py'),str(ROOT/'h_jepa/loss.py'):sha(ROOT/'h_jepa/loss.py')},
        fixed_last_checkpoint=True,validation_not_used_for_selection=True,unseen_shapes_not_used=True,
        auxiliary_branch_not_planner_deployment=True,no_success_label_loss=True)
    (a.out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for seed in a.seeds:
        for architecture in ('hierarchy','flat'):
            # Next actual training is mixed, including actual real samples.
            for domain in ('mixed','sim_only'):
                train_one(a.out,a.data,domain,architecture,seed,a.updates)
    results=[relocate_recorded_paths(json.loads(x.read_text())) for x in sorted(a.out.glob('*/result.json'))]
    (a.out/'summary.json').write_text(json.dumps(dict(results=results,all_arms_complete=len(results)==4*len(a.seeds),whole_project_complete=False),indent=2)+'\n')


if __name__=='__main__':main()
