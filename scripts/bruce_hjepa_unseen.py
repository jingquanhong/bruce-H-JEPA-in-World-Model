"""Frozen H-JEPA vs fixed-clearance physics trials on unseen dimensions.

No training, hardware access, or future-command dataset reads for planning.
The manifest is written before outcomes. Every attempt is retained.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_OUT=ROOT/'output/bruce_hjepa_unseen_20261204'
MODEL=ROOT/'output/bruce_hjepa_paired_20261204/residual_experiment/l3_seed42/last.pt'
EXPERIMENT=ROOT/'output/bruce_hjepa_paired_20261204/residual_experiment'
BASE=ROOT/'output/bruce_hjepa_paired_20261204/collection/test_ood_group3_h5_seed9404_reference/arguments.json'


def cases():
    result=[]
    for h,d,seed in [(.045,.06,9501),(.055,.06,9502)]:
        for method in ('fixed','hjepa'):
            result.append(dict(id=f'h{round(h*1000)}_d{round(d*1000)}_s{seed}_{method}',
                height=h,depth=d,seed=seed,method=method))
    return result


def run(out,python,jobs):
    out.mkdir(parents=True,exist_ok=False)
    manifest=dict(checkpoint=str(MODEL),checkpoint_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        model_training_performed=False,hardware_access=False,obstacle_geometry_source='provided dimensions',
        cases=cases(),baseline='same estimator, WBC, landing feedback, noise, fixed 2cm clearance',
        hjepa='one current-observation choice of 1mm/2cm/4cm clearance before first swing',
        task_proposal='online controller clone, held measured state, nominal phase progression',
        policy='frozen checkpoint and costs; do not tune from these outcomes',
        trial_unit='one obstacle/seed pair; methods share initial conditions')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    base=json.loads(BASE.read_text())
    # Validate the claimed novelty against actual training metadata, not names.
    audit=json.loads((EXPERIMENT/'data_audit.json').read_text())
    import h5py
    with h5py.File(EXPERIMENT/'data/bruce_train.h5') as f:
        geometries=json.loads(f.attrs['metadata'])['episode_obstacles']
    for case in manifest['cases']:
        if any(abs(g['height_z_m']-case['height'])<1e-8 and abs(g['depth_x_m']-case['depth'])<1e-8 for g in geometries):
            raise ValueError('Requested unseen geometry occurs in training')
    manifest['training_obstacle_geometries']=geometries
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    def one(case):
        settings=dict(base,**{k:v for k,v in case.items() if k not in ('id','method')},out=str(out/case['id']))
        if case['method']=='hjepa':
            settings.update(hjepa_checkpoint=str(MODEL),hjepa_experiment=str(EXPERIMENT))
        command=[str(python),str(ROOT/'scripts/data/bruce/run_native_reference_sim.py')]
        for key,value in settings.items():
            if value is None:continue
            option='--'+key.replace('_','-')
            if isinstance(value,bool):
                if value:command.append(option)
            else:command.extend((option,str(value)))
        with (out/(case['id']+'.log')).open('x') as log:
            run=subprocess.run(command,cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
                stdout=log,stderr=subprocess.STDOUT)
        p=out/case['id']/'result.json'
        if not p.exists():return dict(case,error='No physical result',returncode=run.returncode)
        r=json.loads(p.read_text())
        decisions=out/case['id']/'hjepa_decisions.json'
        return dict(case,run=str(p.parent),success=r['success'],outcome=r['outcome'],
            returncode=run.returncode,time_s=r['time_s'],metrics=r['metrics'],
            decisions=json.loads(decisions.read_text()) if decisions.exists() else None)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results=list(pool.map(one,manifest['cases']))
    result=dict(manifest=manifest,results=results,independent_conditions=2,
        completed=sum('success' in x for x in results),world_model_selected_physics_trials=True,
        real_robot_verified=False,conclusion='inspect all results; no population success-rate claim')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if any('error' in r or r['returncode'] for r in results):raise RuntimeError('Inspect failed experiment logs')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEFAULT_OUT)
    p.add_argument('--python',type=Path,default=Path('/home/user/miniconda3/envs/nudt/bin/python'))
    p.add_argument('--jobs',type=int,choices=(1,2),default=2)
    a=p.parse_args();run(a.out,a.python,a.jobs)
