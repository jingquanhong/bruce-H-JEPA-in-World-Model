"""Matched MuJoCo expert branches, grouped data and JEPA adaptation, no PPO."""
import json,os,subprocess,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
from bruce_thesis_experiment import execute
from export_native_crossing_hjepa import export


def main():
    T=ROOT/'output/bruce_hjepa_thesis_20261204';out=T/'mujoco_expert_collection'
    base=json.loads((T/'adapted_development_cases.json').read_text())['cases'][0]
    variants=[dict(clearance=.02),dict(clearance=.001),dict(clearance=.04),
        dict(clearance=.02,constant_task_bias_x=.02,constant_task_bias_y=-.02)]
    cases=[]
    for height in (.02,.03,.04):
        for seed,split in [(10001,'train'),(10002,'train'),(10003,'val')]:
            for v in variants:
                c=dict(family='box',height=height,core_depth=.05,seed=seed,split=split,method='fixed',
                    geometry_source='depth',depth_self_mask=True,physics_engine='mujoco',
                    initial_native_angles=str(T/'canonical_flat_pose.json'),stance_pitch_weight=.5,**v)
                cases.append(c)
    protocol=dict(suite='feedback',model_training_allowed=True,cases=cases,physics_engine='mujoco',
        contact_time_s=.01,contact_calibrated=False,split_unit='height x seed, all four counterfactual branches stay in same split',
        expert='finite-horizon COM/foothold planner + native WBC + encoder/IMU/rolling contact estimator',PPO_used=False)
    (T/'mujoco_expert_protocol.json').write_text(json.dumps(protocol,indent=2))
    execute(out,cases,jobs=1,suite='feedback')
    manifest=json.loads((out/'manifest.json').read_text());runs=[Path(c['settings']['out']) for c in manifest['cases']]
    prefix=[]
    for start in range(0,len(runs),4):
        raw=[]
        for path in runs[start:start+4]:
            f=np.load(path/'trace.npz');keep=f['state'][:,0]<2.9-1e-8
            raw.append((f['controller_proprio'][keep],f['motor_request'][keep]))
        diff=max(float(abs(a-b).max()) for entry in raw[1:] for a,b in zip(entry,raw[0]))
        if diff>1e-7:raise RuntimeError('Same-start counterfactual branches diverged before action choice')
        prefix.append(dict(first_episode=start,max_prefix_difference=diff))
    source=T/'dataset/native_mujoco_expert_36.h5';export(runs,source)
    (T/'dataset/mujoco_prefix_audit.json').write_text(json.dumps(prefix,indent=2))
    groups={str(i):f"mujoco_h{c['height']}_s{c['seed']}" for i,c in enumerate(cases)}
    groupfile=T/'dataset/mujoco_episode_groups.json';groupfile.write_text(json.dumps(groups,indent=2))
    train=[str(i) for i,c in enumerate(cases) if c['split']=='train'];val=[str(i) for i,c in enumerate(cases) if c['split']=='val']
    py='/home/user/miniconda3/envs/hjepa/bin/python'
    for name,level,parent in [('mujoco_hierarchy',3,'adapted_experiment/l3_seed42'),('mujoco_flat',1,'adapted_flat_experiment/l1_seed42')]:
        target=T/'models'/name
        commands=[
            [py,'scripts/bruce_hjepa.py','prepare','--source',str(source),'--out',str(target),'--train-episodes',*train,
                '--val-episodes',*val,'--action-space','task','--profile','structured','--episode-groups',str(groupfile)],
            [py,'scripts/bruce_hjepa.py','train','--out',str(target),'--epochs','15','--levels',str(level),
                '--seed','42','--batch-size','32','--pretrained',str(T/'models'/parent/'last.pt')],
            [py,'scripts/bruce_hjepa.py','evaluate','--checkpoint',str(target/f'l{level}_seed42/last.pt'),'--out',str(target),'--skip-test']]
        for i,cmd in enumerate(commands):
            with (T/'models'/f'{name}_{i}.log').open('x') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':main()
