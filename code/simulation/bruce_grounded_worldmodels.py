"""Matched observation/foot-grounded self-supervision, no PPO/outcome fitting."""
import argparse,copy,hashlib,json,shutil,subprocess,sys
from pathlib import Path
import h5py,numpy as np,torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];T=ROOT.parent/'results/experiments/bruce_hjepa_thesis_20261204'
sys.path.insert(0,str(ROOT/'control'))
import bruce_hjepa as b
from bruce_landing_worldmodel_pipeline import event_dataset
from observed_geometry_grounding import foot_centers,aligned_targets


def auxiliary_forward(base,artifact,decoder_artifact):
    def forward(module,batch,stage,cfg,normalize_batch):
        result=base(module,batch,stage,cfg,normalize_batch=normalize_batch)
        model=module.model;lengths=[model.get_level(k).target_length for k in range(1,model.num_levels+1)]
        try:
            for k in range(1,model.num_levels+1):model.get_level(k).target_length=None
            encoded=model.encode_hierarchical(batch,sparse_level1_encode=False)
        finally:
            for k,length in enumerate(lengths,1):model.get_level(k).target_length=length
        stats=artifact['stats']['proprio'];mean=batch['proprio_level1'].new_tensor(stats['mean']);std=batch['proprio_level1'].new_tensor(stats['std']).clamp_min(1e-6)
        raw=batch['proprio_level1']*std+mean;state_losses=[];foot_losses=[]
        for level in range(1,model.num_levels+1):
            spec=cfg[f'level{level}'];h=int(spec.wm.history_size);r=int(spec.wm.rollout_n)
            jepa=model.get_level(level);z=encoded[f'embed_{level}'];actions=encoded[f'action_{level}'];roll=z[:,:h]
            for step in range(r):
                predicted=jepa.predict(roll[:,-h:],actions[:,step:step+h])[:,-1:];roll=torch.cat([roll,predicted],1)
            future=roll[:,h:]
            if level==1:state=future[...,-35:]*std+mean
            else:
                dec=decoder_artifact['state_decoders'][level]
                norm=(future-future.new_tensor(dec['xmean']))/future.new_tensor(dec['xstd'])
                design=torch.cat([norm,torch.ones_like(norm[...,:1])],-1)
                state=(design@future.new_tensor(dec['weights']))*future.new_tensor(dec['ystd'])+future.new_tensor(dec['ymean'])
            target=aligned_targets(raw,level,h,r).detach()
            state_scale=std.clamp_min(.01)
            state_losses.append(F.smooth_l1_loss((state-mean)/state_scale,(target-mean)/state_scale))
            foot_losses.append(F.smooth_l1_loss(foot_centers(state)/.02,foot_centers(target)/.02))
        state_loss=torch.stack(state_losses).mean();foot_loss=torch.stack(foot_losses).mean()
        result['observation_ground_loss']=state_loss;result['foot_ground_loss']=foot_loss
        result['loss']=result['loss']+state_loss+foot_loss
        return result
    return forward


def refresh_goals(model,cfg,artifact,device,data_path,goal_index):
    with h5py.File(data_path) as f:
        batch=dict(pixels_level1=torch.from_numpy(f['pixels'][goal_index:goal_index+1]).permute(0,3,1,2)[:,None],
            proprio_level1=torch.from_numpy(f['proprio'][goal_index:goal_index+1])[:,None],
            action_level1=torch.from_numpy(f['action'][goal_index:goal_index+1])[:,None])
    batch=b.normalize(batch,artifact,device);goals={}
    with torch.no_grad():
        z=model.get_level(1).encode(dict(pixels=batch['pixels_level1'],proprio=batch['proprio_level1']))['embed_0'];goals[1]=z[0,0].cpu().numpy()
        for level in range(2,model.num_levels+1):
            z=model.get_level(level).encode(dict(pixels=z))['embed_0'];goals[level]=z[0,0].cpu().numpy()
    return goals


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',choices=['pipeline','hierarchy','flat'],default='pipeline');a=p.parse_args();out=a.out.resolve()
    parent=T/'landing_worldmodels_v1'
    if not out.is_relative_to((ROOT).parent):raise ValueError('Workspace artifacts required')
    if not torch.cuda.is_available():raise RuntimeError('Task-local CUDA required')
    if a.stage=='pipeline':
        out.mkdir(exist_ok=False);paths=[Path(__file__),ROOT/'control/observed_geometry_grounding.py',ROOT/'simulation/bruce_hjepa.py']
        for name,level in [('hierarchy',3),('flat',1)]:
            exp=out/name;exp.mkdir();(exp/'data').symlink_to((parent/'data').resolve(),target_is_directory=True)
            shutil.copyfile(parent/'data_audit.json',exp/'data_audit.json')
            directory=parent/name/f'l{level}_seed42';paths.extend(directory/n for n in ('last.pt','landing_auxiliary.pt'))
        protocol=dict(frozen_sha256={str(p):b.digest(p) for p in paths},epochs=3,start_epoch=91,end_epoch=94,
            training_data='Same156train58val partitions and event windows as landing_worldmodels_v1',
            auxiliary_loss='Mean acrosslevels normalized observed-state SmoothL1 +foot center SmoothL1 with2cm scale',
            observed_state_weight=1.,observed_foot_weight=1.,observed_state_scale_floor=.01,decoder='Frozen train-only91 observation decoders; no test refit',
            validation_gate=dict(min_relative_foot_RMSE_drop=.20,max_foot_RMSE_m=.02,min_contact_accuracy=.90),
            conditional_forecast_audit_only=True,recorded_future_commands_allowed_in_audit_only=True,
            no_new_physical_tests_unless_gate_passes=True,default_promoted=False,PPO=False,hardware=False,whole_project_complete=False)
        (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
        snap=out/'source_snapshot'
        for path in paths:
            if path.suffix=='.py':
                dest=snap/path.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
        for name in ('hierarchy','flat'):
            (out/'status.json').write_text(json.dumps(dict(stage='training_'+name,whole_project_complete=False),indent=2)+'\n')
            with (out/(name+'_train.log')).open('x') as log:
                subprocess.run([sys.executable,str(Path(__file__).resolve()),'--out',str(out),'--stage',name],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        if any(b.digest(Path(path))!=sha for path,sha in protocol['frozen_sha256'].items()):raise ValueError('Frozen input changed')
        (out/'status.json').write_text(json.dumps(dict(stage='grounded_training_complete',source_integrity=True,whole_project_complete=False),indent=2)+'\n');return
    name=a.stage;level=3 if name=='hierarchy' else 1;previous=parent/name/f'l{level}_seed42/last.pt'
    checkpoint=torch.load(previous,map_location='cpu',weights_only=False);artifact=checkpoint['normalizer']
    decoder=torch.load(previous.parent/'landing_auxiliary.pt',map_location='cpu',weights_only=False)
    original_dataset=b.dataset;sampling=[]
    b.dataset=lambda directory,split,cfg:event_dataset(original_dataset,directory,split,cfg,sampling)
    b.hjepa_forward=auxiliary_forward(b.hjepa_forward,artifact,decoder)
    run=b.train(out/name,epochs=3,levels=level,seed=42,batch_size=32,pretrained=previous)
    (out/name/'sampling_audit.json').write_text(json.dumps(sampling,indent=2)+'\n')
    model,cfg,art,device,_=b.load_checkpoint(run/'last.pt');new=copy.deepcopy(decoder)
    new['checkpoint_sha256']=b.digest(run/'last.pt');new['decoder_frozen_from_checkpoint_sha256']=b.digest(previous)
    new['goal_embeddings']=refresh_goals(model,cfg,art,device,out/name/'data/bruce_train.h5',new['goal_training_frame'])
    new['grounded_observation_loss_used']=True;torch.save(new,run/'landing_auxiliary.pt')


if __name__=='__main__':main()
