"""Action-aligned JEPA step predictors, real/sim shared encoder, causal runtime.

Original frozen visual JEPA encoders are reused; these are new readouts for the
prepared rolling-contact controller, not PPO or a new end-to-end H-JEPA paper
reproduction. Sensor futures provide self-supervision; success labels are unused.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
T=ROOT.parent/'results/experiments/bruce_hjepa_thesis_20261204'
sys.path[:0]=[str(ROOT/'simulation'),str(ROOT/'control')]
import bruce_hjepa as b
from bruce_offline_motor_dataset import sha
from bruce_shared_macro_jepa import auxiliary_data, mlp
from h_jepa.loss import SIGReg

SCHEMA='prepared_rolling_step_v1'
ACTION_FIELDS=[f'{side}_target_{axis}_m' for side in ('right','left') for axis in 'xyz']+[
    'COM_height_m','transfer_s','first_swing_s','middle_s','second_swing_s','clearance_m',
    'lateral_capture_margin_m','forward_capture_margin_m','forward_flag','cross_flag',
    'observed_near_x_m','observed_far_x_m','observed_y_min_m','observed_y_max_m',
    'observed_height_m','touchdown_press_m','rolling_contact_WBC_flag','recovery_IMU_flag']
STATE_FIELDS=[f'q{i}_rad' for i in range(10)]+[f'dq{i}_rad_s' for i in range(10)]+[
    'body_gyro_x','body_gyro_y','body_gyro_z','right_contact','left_contact',
    'COM_x','COM_y','COM_z','velocity_x','velocity_y','velocity_z',
    'right_ankle_x','right_ankle_y','right_ankle_z','left_ankle_x','left_ankle_y','left_ankle_z',
    'gravity_projection_x','gravity_projection_y','upright_cosine']
TIMES={2:np.arange(1,25,dtype=np.float32)*.04,
       3:np.arange(1,21,dtype=np.float32)*.16}


def load_parent(architecture):
    level=3 if architecture=='hierarchy' else 1
    path=T/f'physical_hierarchy_worldmodels_v2/{architecture}/l{level}_seed42/last.pt'
    model,cfg,artifact,device,_=b.load_checkpoint(path)
    model.eval().requires_grad_(False)
    return model,artifact,device,dict(path=str(path),sha256=sha(path))


def same_parent_artifact(saved, current):
    """Compare frozen bytes/contract; absolute storage path is provenance only."""
    if not isinstance(saved, dict) or not isinstance(current, dict):
        return False
    digest = saved.get('sha256')
    if not isinstance(digest, str) or len(digest) != 64:
        return False
    return ({k: v for k, v in saved.items() if k != 'path'} ==
            {k: v for k, v in current.items() if k != 'path'})


@torch.no_grad()
def encode(parent,artifact,device,pixels,proprio,architecture):
    x=b.normalize(dict(pixels_level1=torch.as_tensor(pixels.copy()).permute(0,3,1,2)[None],
        proprio_level1=torch.as_tensor(proprio.copy())[None],
        action_level1=torch.zeros(1,len(proprio),15)),artifact,device)
    z=parent.get_level(1).encode(dict(pixels=x['pixels_level1'],proprio=x['proprio_level1']))['embed_0']
    first=z
    result={}
    for level in (2,3):
        if architecture=='hierarchy':
            z=parent.get_level(level).encode(dict(pixels=z[...,:64],proprio_input=z[...,-35:]))['embed_0']
        else:z=first
        result[level]=z[0,:,:64]
    return result


def localize(state,origin):
    result=np.asarray(state,dtype=np.float32).copy()
    for start in (25,31,34):result[...,start:start+3]-=origin
    return result


def target_indices(clocks,decision_clock,next_action_clock,times):
    """Future targets stop before an unknown subsequent closed-loop decision."""
    desired=decision_clock+times
    ids=np.searchsorted(clocks,desired,side='right')-1
    mask=(desired<next_action_clock-1e-8)&(desired<=clocks[-1]+1e-8)&(ids>=0)
    return np.clip(ids,0,len(clocks)-1),mask


def prepare(out,collections):
    cases=[]
    for collection in collections:
        protocol=relocate_recorded_paths(json.loads((collection/'protocol.json').read_text()))
        summary=relocate_recorded_paths(json.loads((collection/'summary.json').read_text()))
        if summary['software_errors'] or not summary['source_integrity']:
            raise ValueError('Collection must be complete and source-consistent')
        cases.extend(protocol['cases'])
    train_seeds={c['seed'] for c in cases if c['split']=='train'}
    val_seeds={c['seed'] for c in cases if c['split']=='val'}
    if train_seeds & val_seeds:raise ValueError('Seed group leaked between train and validation')
    metadata={};audit=[]
    for architecture in ('hierarchy','flat'):
        parent,artifact,device,metadata[architecture]=load_parent(architecture)
        records={split:{level:[] for level in TIMES} for split in ('train','val')}
        for case in cases:
            run=Path(case['run']);split=case['split'];data=np.load(run/'step_observations.npz')
            # Frozen encoding is a target/context transform. No temporal
            # attention sees observations outside each individual frame here.
            latent={level:[] for level in TIMES}
            for start in range(0,len(data['clock']),128):
                values=encode(parent,artifact,device,data['pixels'][start:start+128],
                              data['proprio'][start:start+128],architecture)
                for level in TIMES:latent[level].append(values[level].cpu())
            latent={level:torch.cat(chunks) for level,chunks in latent.items()}
            events=[json.loads(line) for line in (run/'step_decisions.jsonl').read_text().splitlines()]
            audit.append(dict(seed=case['seed'],split=split,run=str(run),steps=len(events),
                success=bool(relocate_recorded_paths(json.loads((run/'result.json').read_text()))['success']),
                outcome_labels_not_training_inputs=True,
                file_sha256={name:sha(run/name) for name in ('step_observations.npz','step_decisions.jsonl','result.json')}))
            for index,event in enumerate(events):
                d=np.load(run/f'step_decision_{index:03d}.npz')
                context_z=encode(parent,artifact,device,d['pixels'],d['proprio'],architecture)
                end=events[index+1]['clock'] if index+1<len(events) else float(data['clock'][-1])+.001
                for level,times in TIMES.items():
                    ids,mask=target_indices(data['clock'],event['clock'],end,times)
                    if not mask.any():continue
                    physical=localize(data['state'][ids],d['origin'])
                    target=np.c_[latent[level][ids].numpy(),physical]
                    target[~mask]=0.
                    records[split][level].append(dict(context=torch.from_numpy(d['context']),
                        latent=context_z[level].cpu(),action=torch.from_numpy(d['actions'][event['selected']]),
                        target=torch.from_numpy(target),mask=torch.from_numpy(mask),
                        seed=torch.tensor(case['seed']),step=torch.tensor(index)))
        folder=out/architecture;folder.mkdir()
        for split,levels in records.items():
            if any(not rows for rows in levels.values()):
                raise ValueError(f'No eligible step windows in {split}; collect at least3 independently seeded episodes')
            result={level:{k:torch.stack([r[k] for r in rows]) for k in rows[0]}
                    for level,rows in levels.items()}
            torch.save(result,folder/f'{split}.pt')
        del parent;torch.cuda.empty_cache()
    aux,aux_audit=auxiliary_data(torch.device('cpu'))
    torch.save(aux,out/'auxiliary.pt')
    (out/'data_audit.json').write_text(json.dumps(dict(episodes=audit[:len(cases)],
        parent=metadata,auxiliary=aux_audit,real_sessions_split_as_archived=True,
        observed_physical_targets_only=True,next_unknown_action_censors_targets=True,
        no_terminal_padding=True,success_or_failure_labels_used_for_loss=False),indent=2)+'\n')
    first=torch.load(out/'hierarchy/train.pt',map_location='cpu',weights_only=False)
    coverage={}
    for level,d in first.items():
        for kind,selection in [('cross',d['action'][:,15]>.5),
                               ('forward',d['action'][:,14]>.5),
                               ('lateral',(d['action'][:,14]<.5)&(d['action'][:,15]<.5))]:
            m=d['mask'][selection]
            coverage[f'{kind}_level{level}']=dict(windows=len(m),complete_horizon_windows=int(m.all(-1).sum()))
    (out/'action_schema.json').write_text(json.dumps(dict(schema=SCHEMA,action_fields=ACTION_FIELDS,
        physical_state_fields=STATE_FIELDS,coordinates='Measured ankle-mean local origin,world axes',
        train_target_coverage=coverage,known_configuration_not_hidden_plant=True),indent=2)+'\n')
    return metadata


class StepModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared=mlp(25,64,128)
        # Matched heads/capacity/history span, H uses frozen higher-level JEPA
        # embeddings; flat uses frozen level1 embeddings at both time scales.
        self.heads=nn.ModuleDict({str(l):nn.Sequential(nn.Linear(3*(64+40+64)+24+9,192),
            nn.SiLU(),nn.Linear(192,192),nn.SiLU(),nn.Linear(192,104)) for l in TIMES})
        self.aux_action=nn.GRU(30,64,batch_first=True)
        self.aux=mlp(192+64+3,64);self.aux_readout=mlp(64,25,128)
        self.register_buffer('mean',torch.zeros(40));self.register_buffer('std',torch.ones(40))
        self.register_buffer('amean',torch.zeros(24));self.register_buffer('astd',torch.ones(24))
        self.register_buffer('cmean',torch.zeros(25));self.register_buffer('cstd',torch.ones(25))
        self.register_buffer('umean',torch.zeros(30));self.register_buffer('ustd',torch.ones(30))

    def common(self,x):return self.shared((x-self.cmean)/self.cstd)

    def forward(self,d,level,times):
        x=d['context'][:,[0,4,8]]
        z=d['latent'][:,[0,4,8]]
        features=torch.cat([z,(x-self.mean)/self.std,self.common(x[...,:25])],-1).flatten(1)
        n=len(x); t=times[None,:,None].expand(n,-1,-1)
        phase=torch.cat([t]+[fn(t*k) for k in (1.,2.,4.,8.) for fn in (torch.sin,torch.cos)],-1)
        inp=torch.cat([features[:,None].expand(-1,len(times),-1),
            ((d['action']-self.amean)/self.astd)[:,None].expand(-1,len(times),-1),phase],-1)
        baseline=torch.cat([z[:,-1],(x[:,-1]-self.mean)/self.std],-1)[:,None]
        return baseline+self.heads[str(level)](inp)

    def auxiliary(self,d):
        z=self.common(d['context']);a,_=self.aux_action((d['action']-self.umean)/self.ustd)
        pred=z[:,-1]+self.aux(torch.cat([z.flatten(1),a[:,-1],F.one_hot(d['support'].long(),3).float()],-1))
        y=(d['context'][:,-1]-self.cmean)/self.cstd+self.aux_readout(pred)
        return y,pred


def masked(value,mask):return (value*mask).sum()/mask.sum().clamp_min(1)


@torch.no_grad()
def evaluate(model,data,device):
    rows={}
    for level,d0 in data.items():
        predictions=[]
        for start in range(0,len(d0['context']),64):
            d={k:v[start:start+64].to(device) for k,v in d0.items()}
            p=model(d,level,torch.as_tensor(TIMES[level],device=device))
            predictions.append((p[...,-40:]*model.std+model.mean).cpu())
        p=torch.cat(predictions);truth=d0['target'][...,-40:].cpu();mask=d0['mask'].cpu()
        foot_error=(p[...,31:37]-truth[...,31:37]).reshape(*mask.shape,2,3).square().sum(-1)
        feet=((foot_error*mask[...,None]).sum((0,1))/mask.sum()).sqrt()
        persistence=d0['context'][:,-1:,31:37].cpu().expand_as(truth[...,31:37])
        pers=(persistence-truth[...,31:37]).reshape(*mask.shape,2,3).square().sum(-1)
        rows[level]=dict(horizon_s=float(TIMES[level][-1]),windows=len(mask),valid_target_frames=int(mask.sum()),
            foot_RMSE_m=feet.tolist(),max_foot_RMSE_m=float(feet.max()),
            persistence_foot_RMSE_m=((pers*mask[...,None]).sum((0,1))/mask.sum()).sqrt().tolist(),
            contact_accuracy=float(((((p[...,23:25]>.5)==(truth[...,23:25]>.5)).float()*mask[...,None]).sum()/(2*mask.sum()))),
            complete_windows=int(mask.all(-1).sum()))
    return rows


def train(out,architecture,mode,seed,updates):
    b.seed_all(seed);device=torch.device('cuda');folder=out/f'{mode}_{architecture}_s{seed}';folder.mkdir()
    data={split:torch.load(out/architecture/f'{split}.pt',weights_only=False,map_location=device) for split in ('train','val')}
    aux=torch.load(out/'auxiliary.pt',weights_only=False,map_location=device)
    model=StepModel().to(device);domains=('sim','real') if mode=='mixed' else ('sim',)
    d=data['train'][2];x=d['context'].flatten(0,1)
    floor=x.new_tensor([.03]*10+[.1]*10+[.1]*3+[.1]*2+[.02]*3+[.03]*3+[.02]*6+[.03]*3)
    model.mean.copy_(x.mean(0));model.std.copy_(torch.maximum(x.std(0),floor))
    model.amean.copy_(d['action'].mean(0));model.astd.copy_(d['action'].std(0).clamp_min(.01))
    common=torch.cat([aux[domain,'train']['context'].flatten(0,1) for domain in domains])
    u=torch.cat([aux[domain,'train']['action'].flatten(0,1) for domain in domains])
    model.cmean.copy_(common.mean(0));model.cstd.copy_(common.std(0).clamp_min(.05))
    model.umean.copy_(u.mean(0));model.ustd.copy_(u.std(0).clamp_min(.05))
    optim=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.001)
    reg=SIGReg(knots=9,num_proj=32).to(device);used=set();begin=time.monotonic()
    with (folder/'metrics.jsonl').open('x',buffering=1) as log:
        for update in range(updates):
            optim.zero_grad(set_to_none=True);losses=[]
            for level in TIMES:
                source=data['train'][level];ids=torch.randint(len(source['context']),(32,),device=device)
                d={k:v[ids] for k,v in source.items()};p=model(d,level,torch.as_tensor(TIMES[level],device=device))
                physical=p[...,-40:]*model.std+model.mean;truth=d['target'][...,-40:]
                pn=(truth-model.mean)/model.std
                state_loss=F.smooth_l1_loss(p[...,-40:],pn,reduction='none').mean(-1)
                feet=F.smooth_l1_loss(physical[...,31:37]/.02,truth[...,31:37]/.02,reduction='none').mean(-1)
                com=F.smooth_l1_loss(physical[...,25:28]/.02,truth[...,25:28]/.02,reduction='none').mean(-1)
                contact=F.binary_cross_entropy_with_logits(4*(physical[...,23:25]-.5),truth[...,23:25].clamp(0,1),reduction='none').mean(-1)
                latent=F.mse_loss(p[...,:64],d['target'][...,:64],reduction='none').mean(-1)
                losses.append(masked(state_loss+2*feet+com+contact+.1*latent,d['mask']))
            domain='real' if mode=='mixed' else 'sim';source=aux[domain,'train']
            ids=torch.randint(len(source['context']),(16,),device=device);used.update(ids.cpu().tolist())
            ad={k:v[ids] for k,v in source.items()};y,z=model.auxiliary(ad)
            with torch.no_grad():zt=model.common(ad['target'])
            auxiliary=F.smooth_l1_loss(y,(ad['target']-model.cmean)/model.cstd)+.1*F.mse_loss(z,zt)+.01*reg(model.common(ad['context'][:,-1])[None])
            loss=torch.stack(losses).mean()+.25*auxiliary
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optim.step()
            if (update+1)%100==0:
                row=dict(update=update+1,loss=float(loss.detach()),auxiliary=float(auxiliary.detach()),wall_s=time.monotonic()-begin)
                log.write(json.dumps(row)+'\n');print(folder.name,json.dumps(row),flush=True)
    model.eval();metrics=evaluate(model,data['val'],device)
    auxiliary_metrics={}
    with torch.no_grad():
        for domain in ('sim','real'):
            ds=aux[domain,'val'];errors=[]
            for start in range(0,len(ds['context']),256):
                d={k:v[start:start+256] for k,v in ds.items()};y,_=model.auxiliary(d)
                errors.append(y*model.cstd+model.cmean-d['target'])
            auxiliary_metrics[domain]=float(torch.cat(errors)[:,:10].square().mean().sqrt())
    torch.save(dict(state_dict=model.cpu().state_dict(),architecture=architecture,mode=mode,seed=seed,
        updates=updates,schema=SCHEMA,parent=relocate_recorded_paths(json.loads((out/'data_audit.json').read_text()))['parent'][architecture]),folder/'last.pt')
    result=dict(architecture=architecture,mode=mode,seed=seed,updates=updates,
        parameters=sum(p.numel() for p in model.parameters()),validation=metrics,
        auxiliary_joint_RMSE_rad=auxiliary_metrics,unique_aux_windows=len(used),
        actual_auxiliary_domain='real' if mode=='mixed' else 'sim',
        real_shared_encoder_gradient_used=mode=='mixed',no_success_label_loss=True,
        gate_2cm_90pct_at096=metrics[2]['max_foot_RMSE_m']<=.02 and metrics[2]['contact_accuracy']>=.9,
        hardware_qualification=False,PPO=False)
    (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


class StepRuntime:
    def __init__(self,folder,architecture,seeds=(42,43,44),mode='mixed'):
        self.folder=Path(folder);self.architecture=architecture
        self.times={level:np.array(times,copy=True) for level,times in TIMES.items()}
        self.parent,self.artifact,self.device,metadata=load_parent(architecture)
        self.parent_metadata=metadata
        self.models=[]
        for seed in seeds:
            p=self.folder/f'{mode}_{architecture}_s{seed}/last.pt'
            checkpoint=torch.load(p,map_location=self.device,weights_only=False)
            if checkpoint['schema']!=SCHEMA or checkpoint['architecture']!=architecture or not same_parent_artifact(checkpoint['parent'],metadata):
                raise ValueError('Step schema/architecture/frozen parent mismatch')
            model=StepModel().to(self.device);model.load_state_dict(checkpoint['state_dict']);model.eval()
            self.models.append(model)
        torch.set_num_threads(1)

    @torch.no_grad()
    def forecast(self,context,proprio,pixels,actions):
        latent=encode(self.parent,self.artifact,self.device,pixels,proprio,self.architecture)
        n=len(actions);result={}
        for level,times in self.times.items():
            d=dict(context=torch.as_tensor(context,device=self.device)[None].expand(n,-1,-1),
                latent=latent[level][None].expand(n,-1,-1),action=torch.as_tensor(actions,device=self.device))
            values=[]
            for model in self.models:
                p=model(d,level,torch.as_tensor(times,device=self.device))
                values.append((p[...,-40:]*model.std+model.mean).cpu().numpy())
            result[level]=np.stack(values)
        return result

    @staticmethod
    def score(predictions,actions):
        fine,coarse=predictions[2],predictions[3]
        # Targets are fixed for one complete two-foot cycle. At3.2s a cycle
        # should be near settled; forecasts beyond the next unknown action
        # were censored during fitting. Uncertainty is ensemble dispersion,
        # not a calibrated probability or a certified safety margin.
        end=coarse[:,:,-1]
        feet=((end[...,31:37]-actions[None,:,:6])/.02)**2
        speed=np.sum((end[...,28:31]/.08)**2,-1)
        tilt=((1-end[...,39])/.01)**2
        support=np.maximum(.7-end[...,23:25],0).sum(-1)
        final=feet.mean(-1)+.25*speed+.1*tilt+support
        swing_tilt=np.maximum(.98-fine[...,39],0).mean(-1)/.02
        per_seed=final+.2*swing_tilt
        w_peak=float(os.environ.get('BRUCE_MICRO_PEAK_TILT_WEIGHT','0'))
        w_speed=float(os.environ.get('BRUCE_MICRO_SPEED_WEIGHT','0'))
        if w_peak>0.:
            peak_tilt=np.maximum(.985-fine[...,39],0.).max(-1)/.015
            per_seed=per_seed+w_peak*peak_tilt
        if w_speed>0.:
            peak_speed=np.maximum(np.abs(fine[...,10:20]).max((-1,-2))-8.,0.)/2.
            per_seed=per_seed+w_speed*peak_speed
        mean=per_seed.mean(0);uncertainty=per_seed.std(0)
        return mean+uncertainty,uncertainty


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--collection',type=Path,nargs='+',required=True);p.add_argument('--updates',type=int,default=600)
    p.add_argument('--wait-for-collection',action='store_true')
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]);a=p.parse_args()
    out=a.out.resolve();collections=[c.resolve() for c in a.collection]
    if not out.is_relative_to((ROOT).parent) or not torch.cuda.is_available():raise RuntimeError('Project outputs and private CUDA required')
    if len(set(a.seeds))!=len(a.seeds):raise ValueError('Distinct readout seeds required')
    if a.wait_for_collection:
        while any(not (c/'summary.json').exists() for c in collections):time.sleep(5)
    torch.set_num_threads(2);out.mkdir(parents=True,exist_ok=False)
    paths=[Path(__file__),ROOT/'simulation/bruce_shared_macro_jepa.py',ROOT/'simulation/bruce_motor_jepa.py',
        T/'offline_motor_sensor_v1/motor_sensor.h5']
    paths += [c/name for c in collections for name in ('protocol.json','summary.json')]
    hashes={str(path):sha(path) for path in paths}
    protocol=dict(schema=SCHEMA,collections=[str(c) for c in collections],updates=a.updates,seeds=a.seeds,
        frozen_sha256=hashes,main_batch=32,aux_batch=16,aux_weight=.25,
        matched_architecture_capacity=True,frozen_visual_parent_seed42=True,
        readout_seeds_not_independent_backbone_seeds=True,
        observation_history_s=.16,fine_horizon_s=.96,coarse_horizon_s=3.2,
        no_PPO=True,no_hardware=True,no_success_label_loss=True,
        future_motor_requests_not_planner_inputs=True,new_frozen_evaluation_not_training=True,
        fixed_last_weights=True,whole_project_complete=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    metadata=prepare(out,collections);results=[]
    for seed in a.seeds:
        for architecture in ('hierarchy','flat'):
            for mode in ('mixed','sim_only'):
                results.append(train(out,architecture,mode,seed,a.updates))
    changed=[str(path) for path,h in hashes.items() if sha(Path(path))!=h]
    (out/'summary.json').write_text(json.dumps(dict(results=results,all_arms_complete=len(results)==4*len(a.seeds),
        frozen_input_integrity=not changed,changed=changed),indent=2)+'\n')
    if changed:raise ValueError('Frozen inputs changed')


if __name__=='__main__':main()
