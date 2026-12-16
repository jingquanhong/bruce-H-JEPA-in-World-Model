"""Closed-loop skill-conditioned JEPA: known macros replace future130D tasks.

The learned transition includes the analytic native controller. Future macro
parameters and wall-clock elapsed time are known at planning time; no future
sensor-dependent command generator or outcome head is needed. No PPO.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse,copy,hashlib,json,shutil,subprocess,sys
from pathlib import Path
import h5py,numpy as np,torch
from omegaconf import OmegaConf
ROOT=Path(__file__).resolve().parents[1];T=ROOT.parent/'results/experiments/bruce_hjepa_thesis_20261204'
sys.path.insert(0,str(ROOT/'control'))
import bruce_hjepa as b
from bruce_grounded_worldmodels import auxiliary_forward,refresh_goals
from skill_macro_actions import encode,NAMES


def macro_config(original,levels,action_space='skill_macro',profile='research_long'):
    cfg=original(levels,'task','research_long');cfg.bruce_action_space='skill_macro';cfg.level1.wm.action_dim=len(NAMES)
    if levels==1:cfg.level1.wm.rollout_n=100;cfg.data.dataset.level1.num_steps=109
    else:cfg.level3.wm.rollout_n=25;cfg.data.dataset.level3.num_steps=28
    return cfg


def equal_episode_dataset(original,directory,split,cfg,audits):
    ds=original(directory,split,cfg);chosen=[];span=int(ds.last_level['span'])
    for ep,length in enumerate(ds.lengths):
        last=int(length)-span
        if last<0:raise ValueError('Every episode must retain uncensored windows')
        first=min(75,last);candidates=sorted(set(range(first,min(last,240)+1,5))|{last})
        positions=np.rint(np.linspace(0,len(candidates)-1,8)).astype(int)
        chosen.extend((ep,candidates[i]) for i in positions)
    ds.clip_indices=chosen;audits.append(dict(split=split,episodes=len(ds.lengths),windows=len(chosen),span=span,
        repeated_training_windows=len(chosen)-len(set(chosen)),windows_per_episode=8,
        hash=hashlib.sha256(np.asarray(chosen,dtype='i8').tobytes()).hexdigest(),terminal_padding=False))
    return ds


def source_records():
    old=relocate_recorded_paths(json.loads((T/'dataset/native_multistrategy_206.json').read_text()))['episode_sources']
    added=relocate_recorded_paths(json.loads((T/'dataset/late_outcome_calibration_24.json').read_text()))['episode_sources']
    return old+added


def observed_config(source):
    run=Path(source['run']);result=relocate_recorded_paths(json.loads((run/'result.json').read_text()));a=result['arguments'].copy()
    if a.get('obstacle_y_min') is None or a.get('obstacle_y_max') is None:
        with np.load(run/'depth_observation.npz') as observation:
            cells=np.argwhere(observation['height_map']>.008)
            if not len(cells):raise ValueError('No observed obstacle footprint')
            origin=observation['origin'];resolution=float(observation['resolution'])
            a['obstacle_y_min']=float(origin[1]+cells[:,1].min()*resolution)
            a['obstacle_y_max']=float(origin[1]+(cells[:,1].max()+1)*resolution)
    decision=run/'typed_strategy_decision.json'
    when=float(relocate_recorded_paths(json.loads(decision.read_text())).get('clock',2.)) if decision.exists() else 2.
    return a,when


def prepare(out):
    out.mkdir(exist_ok=False);data=out/'data';data.mkdir();parent=T/'landing_worldmodels_v1';records=source_records();provenance=[]
    for split in ('train','val'):
        with h5py.File(parent/f'data/bruce_{split}.h5') as src,h5py.File(data/f'bruce_{split}.h5','x') as dst:
            for key in src:
                if key=='action':continue
                src.copy(key,dst)
            macros=[]
            for ep,(offset,length,source_id) in enumerate(zip(src['ep_offset'][:],src['ep_len'][:],src['source_episode'][:])):
                source=records[int(source_id)];config,clock=observed_config(source);strategy=source.get('strategy',{}).get('type','cross')
                times=np.arange(int(length))*.02;macros.append(encode(config,strategy,times,clock))
                provenance.append(dict(split=split,episode=ep,source_episode=int(source_id),run=source['run'],strategy=strategy,
                    decision_clock=clock,parameters_from='Observed depth/controller configuration only; no outcomes/shape IDs',config=config))
            dst['action']=np.concatenate(macros)
            dst.attrs['metadata']=json.dumps(dict(action_schema=NAMES,action_space='skill_macro',
                model_inputs=['pixels64','causal_proprio35','known_skill_parameters15'],
                future_feedback_commands_as_inputs=False,physics_truth_as_input=False,source_partition_unchanged=True))
    audit=relocate_recorded_paths(json.loads((parent/'data_audit.json').read_text()));audit['action_space']='skill_macro'
    audit['action_names']=NAMES;audit['macro_source_records']='macro_sources.json'
    for split in ('train','val'):
        audit['splits'][split]['dataset']=str(data/f'bruce_{split}.h5');audit['splits'][split]['sha256']=b.digest(data/f'bruce_{split}.h5')
    (out/'data_audit.json').write_text(json.dumps(audit,indent=2)+'\n');(out/'macro_sources.json').write_text(json.dumps(provenance,indent=2)+'\n')
    # Train-only affine initialization of the new action input projection.
    # It approximates the previous task embedding from known skill/clock;
    # inference receives the15D macro only, never the recorded130D commands.
    with h5py.File(data/'bruce_train.h5') as f:x=f['action'][:].astype('f8')
    mean=x.mean(0);std=np.maximum(x.std(0),1e-4);design=np.c_[(x-mean)/std,np.ones(len(x))]
    for name,level in [('hierarchy',3),('flat',1)]:
        exp=out/name;exp.mkdir();(exp/'data').symlink_to(data.resolve(),target_is_directory=True);shutil.copyfile(out/'data_audit.json',exp/'data_audit.json')
        origin=T/f'grounded_worldmodels_v1/{name}/l{level}_seed42/last.pt';checkpoint=torch.load(origin,map_location='cpu',weights_only=False)
        cfg=b.config(level,action_space='skill_macro',profile='research_long');b.seed_all(42)
        model,_=b.create_world_model(cfg);new_state=model.state_dict();old=checkpoint['model_state'];reinitialized=[]
        for key,value in old.items():
            if key in new_state and new_state[key].shape==value.shape:new_state[key]=value
            else:reinitialized.append(key)
        with h5py.File(parent/'data/bruce_train.h5') as f:task=f['action'][:].astype('f8')
        stats=checkpoint['normalizer']['stats']['action'];task=(task-stats['mean'])/np.maximum(stats['std'],1e-6)
        reg=np.eye(design.shape[1])*.01;reg[-1,-1]=0;beta=np.linalg.solve(design.T@design+reg,design.T@task)
        key='jepas.0.action_embed.embed.0.weight';bias='jepas.0.action_embed.embed.0.bias'
        new_state[key]=(old[key].double()@torch.from_numpy(beta[:-1].T)).float()
        new_state[bias]=(old[bias].double()+old[key].double()@torch.from_numpy(beta[-1])).float()
        artifact=copy.deepcopy(checkpoint['normalizer']);artifact['stats']['action']=dict(mean=mean.astype('f4'),std=std.astype('f4'),count=len(x))
        artifact['metadata']['skill_macro_schema']=NAMES
        transfer=dict(format='bruce_hjepa_v1',config=OmegaConf.to_container(cfg,resolve=True),model_state=new_state,epoch=94,
            normalizer=artifact,physical_robot_qualified=False)
        torch.save(transfer,exp/'macro_transfer_seed.pt')
        (exp/'macro_transfer.json').write_text(json.dumps(dict(origin=str(origin),sha256=b.digest(origin),
            changed_shapes=reinitialized,action_projection='Train-only affine task-embedding initialization; first-layer size130->15',
            train_only_fit=True,validation_used=False,test_used=False),indent=2)+'\n')
    paths=[Path(__file__),ROOT/'control/skill_macro_actions.py',ROOT/'control/observed_geometry_grounding.py',ROOT/'simulation/bruce_grounded_worldmodels.py']
    for name,level in [('hierarchy',3),('flat',1)]:paths.extend(T/f'grounded_worldmodels_v1/{name}/l{level}_seed42'/n for n in ('last.pt','landing_auxiliary.pt'))
    protocol=dict(frozen_sha256={str(p):b.digest(p) for p in paths},epochs=10,seed=42,batch_size=32,
        action_space='Known analytic skill+parameters+wall elapsed15D; low-level controller included in learned transition',
        horizon_s=2.,trained_horizons_s={'H_L1':.24,'H_L2':.48,'H_L3':2.,'flat':2.},span=109,
        equal_episode_training=True,windows_per_episode=8,repeated_existing_windows_not_new_data=True,
        train156_val58_unchanged=True,future_control_generation='No recursive predicted-state-to-low-level-command generation',
        physical_state_and_foot_ground_loss=True,outcome_labels_used_for_training=False,PPO=False,hardware=False,
        validation_gate=dict(max_foot_RMSE_first096_m=.02,min_contact_accuracy=.90),
        physical_trials_only_after_validation=True,default_promoted=False,whole_project_complete=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');snap=out/'source_snapshot'
    for path in paths:
        if path.suffix=='.py':
            target=snap/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--stage',choices=['pipeline','hierarchy','flat'],default='pipeline');a=p.parse_args();out=a.out.resolve()
    if not out.is_relative_to((ROOT).parent) or not torch.cuda.is_available():raise RuntimeError('Workspace and task-local CUDA required')
    original_config=b.config;b.config=lambda levels,action_space='skill_macro',profile='research_long':macro_config(original_config,levels,action_space,profile)
    if a.stage=='pipeline':
        prepare(out)
        for name in ('hierarchy','flat'):
            (out/'status.json').write_text(json.dumps(dict(stage='training_'+name,whole_project_complete=False),indent=2)+'\n')
            with (out/(name+'_train.log')).open('x') as log:subprocess.run([sys.executable,str(Path(__file__).resolve()),'--out',str(out),'--stage',name],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        proto=relocate_recorded_paths(json.loads((out/'protocol.json').read_text()))
        if any(b.digest(Path(path))!=sha for path,sha in proto['frozen_sha256'].items()):raise ValueError('Frozen macro inputs changed')
        (out/'status.json').write_text(json.dumps(dict(stage='macro_training_complete',whole_project_complete=False),indent=2)+'\n');return
    name=a.stage;level=3 if name=='hierarchy' else 1;origin=T/f'grounded_worldmodels_v1/{name}/l{level}_seed42/last.pt'
    decoder=torch.load(origin.parent/'landing_auxiliary.pt',map_location='cpu',weights_only=False);transfer=out/name/'macro_transfer_seed.pt'
    artifact=torch.load(transfer,map_location='cpu',weights_only=False)['normalizer'];sampling=[];original_dataset=b.dataset
    b.dataset=lambda directory,split,cfg:equal_episode_dataset(original_dataset,directory,split,cfg,sampling)
    b.hjepa_forward=auxiliary_forward(b.hjepa_forward,artifact,decoder)
    run=b.train(out/name,epochs=10,levels=level,seed=42,batch_size=32,pretrained=transfer)
    (out/name/'sampling_audit.json').write_text(json.dumps(sampling,indent=2)+'\n')
    model,cfg,art,device,_=b.load_checkpoint(run/'last.pt');aux=copy.deepcopy(decoder)
    aux['checkpoint_sha256']=b.digest(run/'last.pt');aux['goal_embeddings']=refresh_goals(model,cfg,art,device,out/name/'data/bruce_train.h5',aux['goal_training_frame'])
    aux['action_space']='skill_macro';torch.save(aux,run/'landing_auxiliary.pt')


if __name__=='__main__':main()
