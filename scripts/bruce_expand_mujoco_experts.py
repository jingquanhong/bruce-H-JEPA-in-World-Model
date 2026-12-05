"""Expand only box-fitting parents; never recycle shape-test outcomes into fit."""
from pathlib import Path
import json,sys,subprocess,os
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
from bruce_thesis_experiment import execute
from export_native_crossing_hjepa import export


def main():
    T=ROOT/'output/bruce_hjepa_thesis_20261204';folder=T/'expanded_expert_collection'
    bank=[dict(clearance=.02),dict(clearance=.001),dict(clearance=.04),dict(clearance=.02,constant_task_bias_x=.02,constant_task_bias_y=-.02)]
    cases=[]
    for height in (.02,.03,.04):
        for split,seeds in [('train',range(17001,17009)),('val',range(18001,18004))]:
            for seed in seeds:
                i=seed%4
                context=[{},dict(mass_scale=1.03,battery_voltage=15.2),dict(mass_scale=1.09,friction=.7),
                    dict(command_delay_ms=3.,motor_response_ms=3.,sensor_noise=.4,motor_noise=.4)][i]
                for option in bank:
                    cases.append(dict(family='box',height=height,core_depth=.05,seed=seed,split=split,method='fixed',
                        geometry_source='depth',depth_self_mask=True,physics_engine='mujoco',
                        initial_native_angles=str(T/'canonical_flat_pose.json'),stance_pitch_weight=.5,**context,**option))
    protocol=dict(suite='feedback',model_training_allowed=True,shape_families=['box'],cases=cases,
        new_parent_noise_seeds=dict(train=list(range(17001,17009)),val=list(range(18001,18004))),
        excludes_all_shape_test_seeds=True,PPO_used=False,contact_time_s=.01)
    (T/'expanded_expert_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    execute(folder,cases,jobs=2,suite='feedback')
    old=json.loads((T/'mujoco_expert_collection/manifest.json').read_text())['cases']
    new=json.loads((folder/'manifest.json').read_text())['cases'];all_cases=old+new
    runs=[Path(c['settings']['out']) for c in all_cases]
    audit=[]
    for i in range(0,len(runs),4):
        raw=[]
        for run in runs[i:i+4]:
            with np.load(run/'trace.npz') as a:
                keep=a['state'][:,0]<2.9-1e-8;raw.append((a['controller_proprio'][keep],a['motor_request'][keep]))
        difference=max(float(abs(x-y).max()) for values in raw[1:] for x,y in zip(values,raw[0]))
        if difference>1e-7:raise RuntimeError('Counterfactual prefix divergence')
        audit.append(dict(first_episode=i,max_prefix_difference=difference))
    source=T/'dataset/native_mujoco_expert_168.h5';export(runs,source)
    groups={str(i):f"mujoco_h{c['height']}_s{c['seed']}" for i,c in enumerate(all_cases)}
    gf=T/'dataset/expanded_mujoco_episode_groups.json';gf.write_text(json.dumps(groups,indent=2)+'\n')
    (T/'dataset/expanded_mujoco_prefix_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    splits={split:[str(i) for i,c in enumerate(all_cases) if c['split']==split] for split in ['train','val']}
    py='/home/user/miniconda3/envs/hjepa/bin/python'
    for name,level,parent in [('expanded_hierarchy',3,'mujoco_hierarchy/l3_seed42'),('expanded_flat',1,'mujoco_flat/l1_seed42')]:
        out=T/'models'/name
        commands=[
            [py,'scripts/bruce_hjepa.py','prepare','--source',str(source),'--out',str(out),'--train-episodes',*splits['train'],
                '--val-episodes',*splits['val'],'--action-space','task','--profile','structured','--episode-groups',str(gf)],
            [py,'scripts/bruce_hjepa.py','train','--out',str(out),'--epochs','20','--levels',str(level),'--seed','42','--batch-size','32',
                '--pretrained',str(T/'models'/parent/'last.pt')],
            [py,'scripts/bruce_hjepa.py','evaluate','--checkpoint',str(out/f'l{level}_seed42/last.pt'),'--out',str(out),'--skip-test']]
        for i,cmd in enumerate(commands):
            with (T/f'{name}_{i}.log').open('x') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    cmd=['/home/user/miniconda3/envs/nudt/bin/python','scripts/bruce_fit_option_outcome.py','--hierarchy-name','expanded_hierarchy','--flat-name','expanded_flat']
    with (T/'expanded_outcome_heads.log').open('x') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    (T/'expanded_fit_complete.json').write_text(json.dumps(dict(status='finished',new_physical_episodes=132,total_unique_mujoco_expert_episodes=168,
        box_only_fit=True,shape_test_data_used_for_fitting=False,PPO_used=False),indent=2)+'\n')


if __name__=='__main__':main()
