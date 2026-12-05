"""Factorized physical-risk predictor; same data and fixed40epoch recipe."""
import argparse,json,shutil,subprocess,sys
from pathlib import Path
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
import bruce_hjepa as b
from controller_profile_blocks import ControllerProfileBlock as ProprioSkillBlock,profile,PROFILE_NAMES
from masked_decision_windows import masked_average
from observed_geometry_grounding import foot_centers


def train(root,name):
    torch.set_num_threads(2);b.seed_all(42)
    parent=root;level_count=3 if name=='hierarchy' else 1
    checkpoint=parent/name/f'l{level_count}_seed42/last.pt'
    model,cfg,artifact,device,_=b.load_checkpoint(checkpoint)
    from bruce_masked_skill_training import cache
    cache(root,name,model,cfg,artifact,device)
    del model
    train_data=torch.load(parent/name/'train_latent_cache.pt',map_location=device,weights_only=False)
    val_data=torch.load(parent/name/'val_latent_cache.pt',map_location=device,weights_only=False)
    sources=json.loads((parent/'macro_sources.json').read_text())
    for split,cache in [('train',train_data),('val',val_data)]:
        known=torch.as_tensor(__import__('numpy').stack([profile(r['config']) for r in sources if r['split']==split]),device=device).repeat_interleave(20,0)
        for d in cache.values():
            if len(d['context'])!=len(known):raise ValueError('Profile/cache alignment failed')
            d['profile']=known

    heads={level:ProprioSkillBlock().to(device) for level in train_data}
    parameters=[p for h in heads.values() for p in h.parameters()]
    optimizer=torch.optim.AdamW(parameters,lr=.0003,weight_decay=.001)
    times={level:torch.arange(1,d['target'].shape[1]+1,device=device,dtype=torch.float32)*.02*2**(level-1) for level,d in train_data.items()}
    for level,head in heads.items():
        d=train_data[level];head.profile=d['profile'];x=head.features(d['context'],d['actions'],d['macros'],times[level])
        head.input_mean.copy_(x.mean((0,1)));head.input_std.copy_(x.std((0,1)).clamp_min(.05))
    mean=torch.as_tensor(artifact['stats']['proprio']['mean'],device=device)
    std=torch.as_tensor(artifact['stats']['proprio']['std'],device=device).clamp_min(1e-6)
    count=len(next(iter(train_data.values()))['context']);gradients={}
    with (root/name/'metrics.jsonl').open('x',buffering=1) as log:
        for epoch in range(40):
            budget=3120;order=torch.cat([torch.randperm(count,device=device) for _ in range((budget+count-1)//count)])[:budget];total=0.
            for start in range(0,budget,64):
                ids=order[start:start+64];optimizer.zero_grad(set_to_none=True);losses=[]
                for level,head in heads.items():
                    d={k:v[ids] for k,v in train_data[level].items()}
                    head.profile=d['profile'];p=head(d['context'],d['actions'],d['macros'],times[level]);target=d['target'];mask=d['mask']
                    state,truth=p[...,-35:]*std+mean,target[...,-35:]*std+mean
                    physical=F.smooth_l1_loss(p[...,-35:],target[...,-35:],reduction='none').mean(-1)
                    feet=F.smooth_l1_loss(foot_centers(state)/.02,foot_centers(truth)/.02,reduction='none').mean((-1,-2))
                    contact=F.binary_cross_entropy_with_logits(4*(state[...,30:32]-.5),truth[...,30:32].clamp(0,1),reduction='none').mean(-1)
                    losses.append(masked_average(3*physical+2*feet+contact,mask))
                loss=torch.stack(losses).mean()
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                loss.backward()
                if epoch==0 and start==0:gradients={level:float(torch.sqrt(sum(p.grad.square().sum() for p in h.parameters() if p.grad is not None))) for level,h in heads.items()}
                torch.nn.utils.clip_grad_norm_(parameters,1.);optimizer.step();total+=float(loss)*len(ids)
            metrics={}
            with torch.no_grad():
                for level,head in heads.items():
                    d=val_data[level];head.profile=d['profile'];p=head(d['context'],d['actions'],d['macros'],times[level])
                    delta=foot_centers(p[...,-35:]*std+mean)-foot_centers(d['target'][...,-35:]*std+mean)
                    mse=(delta.square().sum(-1)*d['mask'][...,None]).sum((0,1))/d['mask'].sum()
                    metrics[level]=float(mse.sqrt().max())
            row=dict(epoch=epoch+1,loss=total/budget,masked_validation_foot_RMSE_by_level=metrics)
            log.write(json.dumps(row)+'\n')
            if (epoch+1)%10==0:print(json.dumps(row),flush=True)
    torch.save(dict(heads={level:h.cpu().state_dict() for level,h in heads.items()},
        parent_checkpoint_sha256=b.digest(checkpoint),epochs=40,seed=42,
        predictor_type='known_controller_profile_readout',trained_on_test=False),root/name/'block_predictors.pt')
    (root/name/'training_summary.json').write_text(json.dumps(dict(device=str(device),epochs=40,train_windows=count,
        validation_windows=len(next(iter(val_data.values()))['context']),first_gradient_norms=gradients,
        visual_context_used=False,visual_target_loss_used=False,known_action_embeddings_used=True,
        new_observation_data_used=True,outcome_labels_used=False),indent=2)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',choices=['pipeline','hierarchy','flat'],default='pipeline');a=p.parse_args();root=a.out.resolve()
    if not root.is_relative_to(ROOT) or not torch.cuda.is_available():raise RuntimeError('Workspace/privateCUDA required')
    if a.stage!='pipeline':train(root,a.stage);return
    root.mkdir(exist_ok=False)
    from bruce_coverage_skill_prepare import prepare
    source=prepare(root)
    parent=T/'physical_hierarchy_worldmodels_v2';paths=[Path(__file__),ROOT/'scripts/bruce_coverage_skill_prepare.py',ROOT/'scripts/bruce_masked_skill_training.py',ROOT/'scripts/data/bruce/controller_profile_blocks.py',ROOT/'scripts/data/bruce/proprio_skill_blocks.py',ROOT/'scripts/data/bruce/skill_block_predictor.py',source]
    for name,level in [('hierarchy',3),('flat',1)]:
        (root/name).mkdir();checkpoint=parent/name/f'l{level}_seed42'
        (root/name/checkpoint.name).symlink_to(checkpoint.resolve(),target_is_directory=True);paths.append(checkpoint/'last.pt')
    protocol=dict(frozen_sha256={str(p):b.digest(p) for p in paths},resampling_stages=40,optimizer_steps=1960,seed=42,
        train45_val15_box_only=True,new_training_episodes27=True,new_validation_episodes9=True,
        previous_test_or_novel_shape_data_used=False,controller_profile_names=PROFILE_NAMES,
        known_controller_fields_only=True,parent_encoders_frozen=True,parent_epoch_provenance114=True,
        no_success_outcome_loss=True,history20_per_episode=True,terminal_padding=False,
        fitting_current_controller_only=True,head_reinitialized=True,
        validation_gate=dict(max_foot_RMSE_first096_m=.02,min_contact_accuracy=.9),
        physical_evaluation_requires_predeclared_separate_protocol=True,default_promoted=False,PPO=False,hardware=False,whole_project_complete=False)
    (root/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for p in paths:
        if p.suffix=='.py':
            dest=root/'source_snapshot'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    for name in ('hierarchy','flat'):
        (root/'status.json').write_text(json.dumps(dict(stage='training_'+name,whole_project_complete=False))+'\n')
        with (root/(name+'_train.log')).open('x') as log:subprocess.run([sys.executable,__file__,'--out',str(root),'--stage',name],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    if any(b.digest(Path(p))!=h for p,h in protocol['frozen_sha256'].items()):raise ValueError('Inputs changed')
    (root/'status.json').write_text(json.dumps(dict(stage='training_complete',whole_project_complete=False))+'\n')


if __name__=='__main__':main()
