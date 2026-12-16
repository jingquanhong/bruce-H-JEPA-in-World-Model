"""Contact-conditioned JEPA adaptation with grounded coarse-to-fine forecasts.

Uses the repository's actual HJEPA encoders and fine-tunes them on development
observations. Original checkpoints remain immutable. This is a new event-model
adapter, not an unmodified reproduction of the paper's complete latent planner.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import bruce_step_worldmodel as w
from bruce_shared_macro_jepa import mlp
from bruce_contact_event_verification import write, sha
from bruce_event_repair_observations import windows
from h_jepa.loss import SIGReg

ROOT=Path(__file__).resolve().parents[1]
P=ROOT.parent/'results/experiments/bruce_hjepa_finish_20261206'
SCHEMA='contact_grounded_topdown_jepa_adapter_v1'


def prepare(collection,out):
    out.mkdir(exist_ok=False)
    old=P/'contact_event_study_v1/event_models'
    rows=torch.load(old/'hierarchy_events.pt',weights_only=False)
    previous=[]
    for row in rows:
        d=dict(np.load(Path(row['run'])/f"step_decision_{row['decision']:03d}.npz"))
        previous.append(dict(row,data=d,action=row['x'][0,-24:],target=row['y']))
    summary=relocate_recorded_paths(json.loads((collection/'summary.json').read_text())) if collection else None
    if summary and (summary['software_errors'] or not summary['source_integrity']):
        raise ValueError('New development collection is incomplete or invalid')
    cases=relocate_recorded_paths(json.loads((collection/'protocol.json').read_text()))['cases'] if collection else []
    split_by_run={c['run']:c['split'] for c in cases}
    new,zero_event_sources=windows([dict(c,variant='rule') for c in cases])
    for row in new:row['split']=split_by_run[row['run']]
    rows=previous+new
    train_seeds={r['seed'] for r in rows if r['split']=='train'}
    val_seeds={r['seed'] for r in rows if r['split']=='val'}
    if train_seeds&val_seeds:raise ValueError('Development seed leakage')
    records=[];cached_run=None;raw=None
    paths=[old/'hierarchy_events.pt',Path(__file__)]
    if collection:paths += [collection/'protocol.json',collection/'summary.json']
    frozen={str(p):sha(p) for p in paths}
    for row in rows:
        run=Path(row['run']);d=row['data']
        if str(run)!=cached_run:
            raw=dict(np.load(run/'step_observations.npz'));cached_run=str(run)
        clock=relocate_recorded_paths(json.loads((run/'step_decisions.jsonl').read_text().splitlines()[row['decision']]))['clock']
        future_pixels=np.zeros((4,64,64,3),dtype='uint8')
        future_proprio=np.zeros((4,35),dtype='f4')
        for j in np.flatnonzero(row['mask']):
            target_clock=clock+float(row['target'][j,0])
            index=int(np.argmin(abs(raw['clock']-target_clock)))
            if abs(raw['clock'][index]-target_clock)>.002:raise ValueError('Unaligned event image')
            future_pixels[j]=raw['pixels'][index];future_proprio[j]=raw['proprio'][index]
        records.append(dict(context=d['context'],pixels=d['pixels'],proprio=d['proprio'],action=row['action'],
            target=row['target'],mask=row['mask'],future_pixels=future_pixels,future_proprio=future_proprio,
            seed=row['seed'],split=row['split'],run=str(run),decision=row['decision']))
        for name in ['step_observations.npz','step_decisions.jsonl']:
            path=run/name
            if str(path) not in frozen:frozen[str(path)]=sha(path)
        path=run/f"step_decision_{row['decision']:03d}.npz";frozen[str(path)]=sha(path)
    for split in ['train','val']:
        rr=[r for r in records if r['split']==split]
        keys=['context','pixels','proprio','action','target','mask','future_pixels','future_proprio','seed']
        data={k:torch.from_numpy(np.stack([r[k] for r in rr])) for k in keys}
        torch.save(data,out/f'{split}.pt')
    aux=P/'common_capture_worldmodels_v1/auxiliary.pt'
    frozen[str(aux)]=sha(aux)
    write(out/'protocol.json',dict(schema=SCHEMA,source_runs=len({r['run'] for r in records}),windows=len(records),
        train_windows=sum(r['split']=='train' for r in records),val_windows=sum(r['split']=='val' for r in records),
        sources=[{k:r[k] for k in ['run','decision','seed','split']} for r in records],frozen_sha256=frozen,
        auxiliary=str(aux),prior_frozen_test_used=False,source_future_frames_only_targets=True,
        zero_event_supervision_sources=zero_event_sources,
        future_action_boundary_censoring=True,all_failures_retained=True,success_labels_used_for_loss=False,
        new_real_collection=False,real_auxiliary='Existing archived joint/gyro/contact/motor histories only',PPO=False,hardware=False))


class RepairModel(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        architecture='flat' if mode=='flat' else 'hierarchy'
        self.parent,self.artifact,self.device,self.parent_metadata=w.load_parent(architecture)
        self.parent.requires_grad_(False)
        for jepa in self.parent.jepas:jepa.encoder.requires_grad_(True)
        self.shared=mlp(25,64,128)
        self.adapters=nn.ModuleDict({str(k):mlp(64+40+64,64,128) for k in [2,3]})
        self.temporal=nn.ModuleDict({str(k):nn.GRU(64,96,batch_first=True) for k in [2,3]})
        self.coarse=mlp(96+24,2*(41+64),192)
        self.fine=mlp(96+24+128,2*(41+64),192)
        self.observation=mlp(64,40,128)
        self.aux_action=nn.GRU(30,64,batch_first=True)
        self.aux=mlp(192+64+3,64)
        self.aux_readout=mlp(64,25,128)
        for name,size in [('mean',40),('std',40),('amean',24),('astd',24),
                          ('ymean',41),('ystd',41),('umean',30),('ustd',30)]:
            self.register_buffer(name,torch.ones(size) if 'std' in name else torch.zeros(size))

    def vision(self,pixels,proprio):
        x=pixels.permute(0,1,4,2,3).float()/255.
        mean=x.new_tensor([.485,.456,.406])[None,None,:,None,None]
        std=x.new_tensor([.229,.224,.225])[None,None,:,None,None]
        stats=self.artifact['stats']['proprio']
        pm=proprio.new_tensor(stats['mean']);ps=proprio.new_tensor(stats['std']).clamp_min(1e-6)
        z=self.parent.get_level(1).encode(dict(pixels=(x-mean)/std,proprio=(proprio-pm)/ps))['embed_0']
        result={}
        for level in [2,3]:
            if self.mode!='flat':
                z=self.parent.get_level(level).encode(dict(pixels=z[...,:64],proprio_input=z[...,-35:]))['embed_0']
            result[level]=z[...,:64]
        return result

    def encode_common(self,context):
        return self.shared((context[...,:25]-self.mean[:25])/self.std[:25])

    def observe(self,pixels,proprio,context):
        visual=self.vision(pixels,proprio)
        state=(context-self.mean)/self.std
        common=self.encode_common(context)
        latent={k:self.adapters[str(k)](torch.cat([torch.tanh(visual[k]),state,common],-1)) for k in [2,3]}
        return latent,visual

    def forward(self,d):
        latent,visual=self.observe(d['pixels'],d['proprio'],d['context'])
        _,low=self.temporal['2'](latent[2])
        _,high=self.temporal['3'](latent[3][:,[0,4,8]])
        action=(d['action']-self.amean)/self.astd
        coarse=self.coarse(torch.cat([high[-1],action],-1)).reshape(-1,2,105)
        # Do not condition a short-prefix forecast on unsupported later events.
        short=torch.all(d['action'][:,7:10]==0,dim=-1)
        guidance=coarse[...,41:].flatten(1)
        guidance=torch.where(short[:,None],torch.zeros_like(guidance),guidance)
        if self.mode=='no_topdown':guidance=guidance*0
        fine=self.fine(torch.cat([low[-1],action,guidance],-1)).reshape(-1,2,105)
        prediction=torch.cat([fine,coarse],1)
        baseline=torch.cat([torch.zeros_like(d['context'][:,-1,:1]),d['context'][:,-1]],-1)
        baseline=(baseline-self.ymean)/self.ystd
        values=prediction[...,:41]+baseline[:,None]
        return values,prediction[...,41:],latent,visual

    def auxiliary(self,d):
        z=self.shared((d['context']-self.mean[:25])/self.std[:25])
        a,_=self.aux_action((d['action']-self.umean)/self.ustd)
        pred=z[:,-1]+self.aux(torch.cat([z.flatten(1),a[:,-1],F.one_hot(d['support'].long(),3).float()],-1))
        y=(d['context'][:,-1]-self.mean[:25])/self.std[:25]+self.aux_readout(pred)
        return y


def masked(value,mask):return (value*mask).sum()/mask.sum().clamp_min(1)


@torch.no_grad()
def validation(model,data):
    model.eval();values=[]
    device=next(model.parameters()).device
    for start in range(0,len(data['context']),16):
        d={k:v[start:start+16].to(device) for k,v in data.items()}
        prediction=model(d)[0]*model.ystd+model.ymean
        values.append(prediction.cpu().numpy())
    p=np.concatenate(values);truth=data['target'].numpy();mask=data['mask'].numpy();metrics=[];calibration=[]
    for j in range(4):
        valid=mask[:,j]
        if valid.sum()<3:raise ValueError('Insufficient development validation event coverage')
        error=np.abs(p[valid,j]-truth[valid,j])
        metrics.append(dict(event=j+1,windows=int(valid.sum()),time_MAE_s=float(error[:,0].mean()),
            foot_RMSE_m=float(np.sqrt(np.mean((p[valid,j,32:38]-truth[valid,j,32:38])**2)*3)),
            contact_accuracy=float(np.mean((p[valid,j,24:26]>.5)==(truth[valid,j,24:26]>.5)))))
        calibration.append(np.quantile(error,.9,axis=0).tolist())
    return metrics,calibration


def train(data_folder,out,mode,seed,updates):
    torch.set_num_threads(2);w.b.seed_all(seed);device=torch.device('cuda')
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for scheduled adaptation')
    out.mkdir(exist_ok=False)
    data={s:torch.load(data_folder/f'{s}.pt',weights_only=False) for s in ['train','val']}
    card=relocate_recorded_paths(json.loads((data_folder/'protocol.json').read_text()))
    aux=torch.load(card['auxiliary'],weights_only=False,map_location=device)
    ad=aux['real','train'];model=RepairModel(mode).to(device)
    x=data['train']['context'].flatten(0,1).to(device)
    floor=x.new_tensor([.03]*10+[.1]*10+[.1]*3+[.1]*2+[.02]*3+[.03]*3+[.02]*6+[.03]*3)
    model.mean.copy_(x.mean(0));model.std.copy_(torch.maximum(x.std(0),floor))
    action=data['train']['action'].to(device)
    model.amean.copy_(action.mean(0));model.astd.copy_(action.std(0).clamp_min(.01))
    target=data['train']['target'][data['train']['mask']].to(device)
    model.ymean.copy_(target.mean(0));model.ystd.copy_(target.std(0).clamp_min(.01))
    model.umean.copy_(ad['action'].flatten(0,1).mean(0));model.ustd.copy_(ad['action'].flatten(0,1).std(0).clamp_min(.05))
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    encoder_ids={id(p) for p in model.parent.parameters() if p.requires_grad}
    encoder=[p for p in model.parameters() if p.requires_grad and id(p) in encoder_ids]
    rest=[p for p in model.parameters() if p.requires_grad and id(p) not in encoder_ids]
    optim=torch.optim.AdamW([dict(params=encoder,lr=1e-4),dict(params=rest,lr=3e-4)],weight_decay=.001)
    reg=SIGReg(knots=9,num_proj=32).to(device);begin=time.monotonic();used=set();n=len(data['train']['context'])
    with (out/'metrics.jsonl').open('x',buffering=1) as log:
        for step in range(updates):
            model.train();ids=torch.randint(n,(16,));d={k:v[ids].to(device) for k,v in data['train'].items()}
            optim.zero_grad(set_to_none=True)
            normalized,predicted_latent,latent,visual=model(d)
            physical=normalized*model.ystd+model.ymean;truth=d['target'];mask=d['mask']
            state=F.smooth_l1_loss(normalized,(truth-model.ymean)/model.ystd,reduction='none').mean(-1)
            timing=F.smooth_l1_loss(normalized[...,0],((truth-model.ymean)/model.ystd)[...,0],reduction='none')
            feet=F.smooth_l1_loss(physical[...,32:38]/.02,truth[...,32:38]/.02,reduction='none').mean(-1)
            contact=F.binary_cross_entropy_with_logits(8*(physical[...,24:26]-.5),truth[...,24:26].clamp(0,1),reduction='none').mean(-1)
            with torch.no_grad():
                future,_=ema.observe(d['future_pixels'],d['future_proprio'],truth[...,1:])
                target_latent=torch.cat([future[2][:,:2],future[3][:,2:]],1)
            jepa=F.mse_loss(predicted_latent,target_latent,reduction='none').mean(-1)
            grounded=F.smooth_l1_loss(model.observation(latent[2]),(d['context']-model.mean)/model.std)
            regularization=torch.stack([reg(latent[k].flatten(0,1)[None]) for k in [2,3]]).mean()
            # Explicit raw-visual variance constraint repairs the diagnosed
            # low-information branch, rather than only rescaling tiny signals.
            visual_variance=torch.stack([F.relu(.1-visual[k].flatten(0,1).std(0,unbiased=False)).mean() for k in [2,3]]).mean()
            ai=torch.randint(len(ad['context']),(16,),device=device);used.update(ai.cpu().tolist())
            batch={k:v[ai] for k,v in ad.items()}
            auxiliary=F.smooth_l1_loss(model.auxiliary(batch),(batch['target']-model.mean[:25])/model.std[:25])
            order_mask=mask[:,1:]&mask[:,:-1]
            order=masked(F.relu(.04-(physical[:,1:,0]-physical[:,:-1,0]))/.1,order_mask)
            loss=masked(state+timing+2*feet+.25*contact+.1*jepa,mask)+.1*order+.2*grounded+.02*regularization+.5*visual_variance+.25*auxiliary
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite adaptation loss')
            loss.backward();gradient=float(nn.utils.clip_grad_norm_(model.parameters(),1.));optim.step()
            with torch.no_grad():
                for target_p,source_p in zip(ema.parameters(),model.parameters()):target_p.lerp_(source_p,.01)
            if (step+1)%50==0 or step==0:
                row=dict(update=step+1,loss=float(loss.detach()),real_auxiliary=float(auxiliary.detach()),
                    visual_variance_penalty=float(visual_variance.detach()),gradient_norm=gradient,
                    wall_s=time.monotonic()-begin)
                log.write(json.dumps(row)+'\n');print(mode,seed,json.dumps(row),flush=True)
    metrics,calibration=validation(model,data['val'])
    torch.save(dict(schema=SCHEMA,mode=mode,seed=seed,updates=updates,state_dict=model.cpu().state_dict(),
        parent_metadata=model.parent_metadata,calibration=calibration,metrics=metrics,
        parent_encoder_finetuned=True,original_checkpoint_unchanged=True),out/'last.pt')
    result=dict(mode=mode,seed=seed,updates=updates,metrics=metrics,calibration=calibration,
        parameters=sum(p.numel() for p in model.parameters()),real_auxiliary_windows_used=len(used),
        real_joint_gyro_contact_shared_encoder_gradients_used=True,real_camera_not_fabricated=True,
        target_ema=.99,old_JEPA_predictors_not_used=True,coarse_future_latents_condition_fine=mode!='no_topdown',
        same_parent_initialization_for_adaptation_seeds=True,independent_from_scratch_backbone_seeds=False,
        no_success_label_loss=True,PPO=False,hardware=False)
    write(out/'result.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['prepare','train'],required=True)
    parser.add_argument('--collection',type=Path)
    parser.add_argument('--data',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--mode',choices=['hierarchy','flat','no_topdown'])
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--updates',type=int,default=800)
    a=parser.parse_args()
    if not a.out.resolve().is_relative_to((ROOT).parent):raise ValueError('Workspace output required')
    if a.stage=='prepare':prepare(a.collection.resolve() if a.collection else None,a.out.resolve())
    else:train(a.data.resolve(),a.out.resolve(),a.mode,a.seed,a.updates)


if __name__=='__main__':main()
