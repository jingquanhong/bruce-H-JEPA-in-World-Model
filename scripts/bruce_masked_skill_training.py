"""Correct decision-time/censoring bias in frozen-encoder JEPA block training."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'output/bruce_hjepa_thesis_20261204'
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
import bruce_hjepa as b
from skill_block_predictor import SkillBlockPredictor
from skill_macro_actions import encode
from masked_decision_windows import decision_windows,indices,masked_average
from observed_geometry_grounding import foot_centers


def cache(root,name,model,cfg,artifact,device):
    sources=json.loads((root/'macro_sources.json').read_text())
    audits=[]
    for split in ('train','val'):
        rows=[r for r in sources if r['split']==split]
        levels=[2,3] if name=='hierarchy' else [1]
        output={level:[] for level in levels}
        starts=[];partial={level:0 for level in levels}
        with h5py.File(root/f'data/bruce_{split}.h5') as data:
            for source in rows:
                ep=source['episode'];offset=int(data['ep_offset'][ep]);length=int(data['ep_len'][ep])
                latents={level:[] for level in range(1,model.num_levels+1)}
                for first in range(0,length,128):
                    end=min(length,first+128)
                    batch=dict(pixels_level1=torch.from_numpy(data['pixels'][offset+first:offset+end]).permute(0,3,1,2)[None],
                        proprio_level1=torch.from_numpy(data['proprio'][offset+first:offset+end])[None],
                        action_level1=torch.from_numpy(data['action'][offset+first:offset+end])[None])
                    normalized=b.normalize(batch,artifact,device)
                    with torch.no_grad():
                        z=model.get_level(1).encode(dict(pixels=normalized['pixels_level1'],proprio=normalized['proprio_level1']))['embed_0']
                        latents[1].append(z[0].cpu())
                        for level in range(2,model.num_levels+1):
                            if int(cfg[f'level{level}'].window_size)!=1:
                                raise ValueError('Per-frame target cache requires window1 encoders')
                            z=model.get_level(level).encode(dict(pixels=z[...,:64],proprio_input=z[...,-35:]))['embed_0']
                            latents[level].append(z[0].cpu())
                latents={level:torch.cat(v) for level,v in latents.items()}
                currents=decision_windows(length,source['decision_clock'])
                for now in currents:
                    starts.append((ep,int(now)))
                    times=np.arange(now-8,now+100)*.02
                    macros=encode(source['config'],source['strategy'],times,source['decision_clock'])
                    dummy=dict(pixels_level1=torch.zeros(1,1,3,64,64),proprio_level1=torch.zeros(1,1,35),action_level1=torch.from_numpy(macros)[None])
                    normalized=b.normalize(dummy,artifact,device)
                    with torch.no_grad():
                        action=model.get_level(1).action_embed(normalized['action_level1'])
                        for level in range(1,model.num_levels+1):
                            if level>1:
                                jepa=model.get_level(level)
                                action=jepa.action_embed(jepa.action_encoder(action.reshape(1,action.shape[1]//2,2,99)))
                            if level not in levels:continue
                            stride=2**(level-1);steps=int(cfg[f'level{level}'].wm.rollout_n);known=8//stride+1
                            history,target,mask=indices(now,length,level,steps)
                            future=torch.zeros(steps,99)
                            future[torch.from_numpy(mask)]=latents[level][target[mask]]
                            partial[level]+=int(not mask.all())
                            output[level].append(dict(context=latents[level][history],actions=action[0,known-1:known-1+steps].cpu(),
                                macros=torch.from_numpy(macros[8:8+steps*stride].reshape(steps,stride,15).mean(1)),
                                target=future,mask=torch.from_numpy(mask)))
        cache_values={level:{key:torch.stack([r[key] for r in parts]) for key in parts[0]} for level,parts in output.items()}
        torch.save(cache_values,root/name/f'{split}_latent_cache.pt')
        audits.append(dict(split=split,episodes=len(rows),windows=len(starts),windows_per_episode=20,
            current_index_sha256=__import__('hashlib').sha256(np.asarray(starts,dtype='i8').tobytes()).hexdigest(),
            exact_decision_present_in_each_episode=True,partial_future_windows=partial,
            future_targets='Only existing observed frames; absent future slots are masked placeholders,never encoded or scored',
            recorded_episodes_padded=False,repeated_contexts=len(starts)-len(set(starts))))
    (root/name/'sampling_audit.json').write_text(json.dumps(audits,indent=2)+'\n')


def train(root,name):
    torch.set_num_threads(2);b.seed_all(42)
    nlevels=3 if name=='hierarchy' else 1
    parent=T/f'physical_hierarchy_worldmodels_v2/{name}/l{nlevels}_seed42/last.pt'
    model,cfg,artifact,device,_=b.load_checkpoint(parent)
    model.eval()
    for p in model.parameters():p.requires_grad_(False)
    cache(root,name,model,cfg,artifact,device)
    train_data=torch.load(root/name/'train_latent_cache.pt',map_location=device,weights_only=False)
    val_data=torch.load(root/name/'val_latent_cache.pt',map_location=device,weights_only=False)
    heads={level:SkillBlockPredictor().to(device) for level in train_data}
    parameters=[p for head in heads.values() for p in head.parameters()]
    optimizer=torch.optim.AdamW(parameters,lr=.0003,weight_decay=.001)
    times={level:torch.arange(1,d['target'].shape[1]+1,device=device,dtype=torch.float32)*.02*2**(level-1) for level,d in train_data.items()}
    for level,head in heads.items():
        d=train_data[level];x=head.features(d['context'],d['actions'],d['macros'],times[level])
        head.input_mean.copy_(x.mean((0,1)));head.input_std.copy_(x.std((0,1)).clamp_min(.05))
    mean=torch.as_tensor(artifact['stats']['proprio']['mean'],device=device)
    std=torch.as_tensor(artifact['stats']['proprio']['std'],device=device).clamp_min(1e-6)
    n=len(next(iter(train_data.values()))['context']);gradients={}
    with (root/name/'metrics.jsonl').open('x',buffering=1) as log:
        for epoch in range(40):
            order=torch.randperm(n,device=device);total=0.
            for start in range(0,n,64):
                ids=order[start:start+64];optimizer.zero_grad(set_to_none=True);losses=[]
                for level,head in heads.items():
                    d={k:v[ids] for k,v in train_data[level].items()}
                    prediction=head(d['context'],d['actions'],d['macros'],times[level]);target=d['target'];mask=d['mask']
                    state,truth=prediction[...,-35:]*std+mean,target[...,-35:]*std+mean
                    visual=F.mse_loss(prediction[...,:64],target[...,:64],reduction='none').mean(-1)
                    physical=F.smooth_l1_loss(prediction[...,-35:],target[...,-35:],reduction='none').mean(-1)
                    feet=F.smooth_l1_loss(foot_centers(state)/.02,foot_centers(truth)/.02,reduction='none').mean((-1,-2))
                    contact=F.binary_cross_entropy_with_logits(4*(state[...,30:32]-.5),truth[...,30:32].clamp(0,1),reduction='none').mean(-1)
                    losses.append(masked_average(visual+3*physical+2*feet+contact,mask))
                loss=torch.stack(losses).mean()
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite masked block loss')
                loss.backward()
                if epoch==0 and start==0:gradients={level:float(torch.sqrt(sum(p.grad.square().sum() for p in head.parameters() if p.grad is not None))) for level,head in heads.items()}
                torch.nn.utils.clip_grad_norm_(parameters,1.);optimizer.step();total+=float(loss)*len(ids)
            validation={}
            with torch.no_grad():
                for level,head in heads.items():
                    d=val_data[level];p=head(d['context'],d['actions'],d['macros'],times[level])
                    error=foot_centers(p[...,-35:]*std+mean)-foot_centers(d['target'][...,-35:]*std+mean)
                    mse=(error.square().sum(-1)*d['mask'][...,None]).sum((0,1))/d['mask'].sum()
                    validation[level]=float(mse.sqrt().max())
            row=dict(epoch=epoch+1,loss=total/n,masked_validation_foot_RMSE_by_level=validation)
            log.write(json.dumps(row)+'\n')
            if (epoch+1)%10==0:print(json.dumps(row),flush=True)
    torch.save(dict(heads={level:h.cpu().state_dict() for level,h in heads.items()},parent_checkpoint=str(parent),
        parent_checkpoint_sha256=b.digest(parent),epochs=40,trained_on_test=False,seed=42),root/name/'block_predictors.pt')
    (root/name/'training_summary.json').write_text(json.dumps(dict(device=str(device),epochs=40,model_frozen=True,
        parameters=sum(p.numel() for p in parameters),first_gradient_norms=gradients,train_windows=n,
        validation_windows=len(next(iter(val_data.values()))['context']),recorded_episode_padding=False,
        absent_target_loss_weight=0.,outcome_labels_used=False,parent_sha256=b.digest(parent)),indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--stage',choices=['pipeline','hierarchy','flat'],default='pipeline');a=parser.parse_args();root=a.out.resolve()
    if not root.is_relative_to(ROOT) or not torch.cuda.is_available():raise RuntimeError('Workspace and private CUDA required')
    if a.stage!='pipeline':train(root,a.stage);return
    root.mkdir(exist_ok=False);parent=T/'physical_hierarchy_worldmodels_v2'
    (root/'data').symlink_to((parent/'data').resolve(),target_is_directory=True)
    for name in ('data_audit.json','macro_sources.json'):shutil.copyfile(parent/name,root/name)
    paths=[Path(__file__),ROOT/'scripts/data/bruce/masked_decision_windows.py',ROOT/'scripts/data/bruce/skill_block_predictor.py',ROOT/'scripts/data/bruce/skill_macro_actions.py']
    for name,level in [('hierarchy',3),('flat',1)]:
        (root/name).mkdir();p=parent/name/f'l{level}_seed42';(root/name/p.name).symlink_to(p.resolve(),target_is_directory=True);paths.append(p/'last.pt')
    protocol=dict(frozen_sha256={str(p):b.digest(p) for p in paths},epochs=40,seed=42,batch_size=64,
        sampling='20decision-centered histories per original episode; no use of outcomes; exact operationaldecision included',
        censoring='No raw/prepared sequence padding; absent future target slots have explicit zero loss,never encoder inputs',
        loss_weighting='Each history equal,available future normalized per history',
        parent_encoders_frozen=True,block_heads_reinitialized=True,JEPA_latent_future_targets=True,
        known_future_macro_only=True,train156_val58_unchanged=True,validation_gate=dict(max_foot_RMSE_first096_m=.02,min_contact_accuracy=.9),
        no_physical_trials_unless_gate_passes=True,default_promoted=False,hardware=False,PPO=False,whole_project_complete=False)
    (root/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for p in paths:
        if p.suffix=='.py':
            dest=root/'source_snapshot'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    for name in ('hierarchy','flat'):
        (root/'status.json').write_text(json.dumps(dict(stage='training_'+name,whole_project_complete=False))+'\n')
        with (root/(name+'_train.log')).open('x') as log:subprocess.run([sys.executable,str(Path(__file__)),'--out',str(root),'--stage',name],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    if any(b.digest(Path(p))!=value for p,value in protocol['frozen_sha256'].items()):raise ValueError('Masked training source changed')
    (root/'status.json').write_text(json.dumps(dict(stage='training_complete',whole_project_complete=False))+'\n')


if __name__=='__main__':main()
