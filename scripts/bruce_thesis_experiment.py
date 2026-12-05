"""Reproducible shape-generalization research protocols, offline simulation.

Development cases are explicitly separate from final held-out cases. Geometry
files configure the simulator; the controller can receive calibrated depth only.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/data/bruce'))
from obstacle_shapes import shape_spec
from evaluation_labels import load_run_result,classify_observed_guard


def geometry_cases():
    return [dict(family=f,height=.035,core_depth=d,seed=9601+i,method='fixed',geometry_source='depth',depth_self_mask=True)
            for i,(f,d) in enumerate([('box',.05),('round',.05),('triangular',.05),('double',.07),('skew',.025)])]


def predictive_cases():
    return [dict(family=f,height=.035,core_depth=.05,seed=s,method='hjepa',geometry_source='depth',
        depth_self_mask=True,hjepa_controller='predictive') for f,s in [('box',9601),('triangular',9603)]]


def feedback_cases():
    return [dict(family='box',height=.035,core_depth=.05,seed=seed,method='fixed',geometry_source='provided',
        split=split,constant_task_bias_x=x,constant_task_bias_y=y)
        for split,seed in [('train',9701),('val',9702)]
        for x,y in [(-.02,0.),(.02,0.),(0.,-.02),(0.,.02),(0.,0.)]]


def execute(out,cases,jobs=2,suite='development',reserved=False,runtime=None,resume=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=resume)
    base=json.loads((ROOT/'output/bruce_hjepa_paired_20261204/collection/test_ood_group3_h5_seed9404_reference/arguments.json').read_text())
    plan=[]
    for i,case in enumerate(cases):
        spec=shape_spec(case['family'],case['height'],case['core_depth'],width=case.get('width',.5))
        spec_path=out/f'shape_{i}.json';spec_path.write_text(json.dumps(spec,indent=2)+'\n')
        identifier=f"{i:03d}_{case['family']}_{case['method']}_s{case['seed']}"
        e=spec['envelope'];settings=dict(base,height=e['height'],depth=e['far']-e['near'],near=e['near'],
            seed=case['seed'],obstacle_spec=str(spec_path.resolve()),geometry_source=case['geometry_source'],
            depth_self_mask=case.get('depth_self_mask',False),
            out=str((out/identifier).resolve()))
        if case['method'] in ('hjepa','flat'):
            settings.update(hjepa_checkpoint=str((ROOT/'output/bruce_hjepa_paired_20261204/residual_experiment/l3_seed42/last.pt').resolve()),
                hjepa_experiment=str((ROOT/'output/bruce_hjepa_paired_20261204/residual_experiment').resolve()))
        for key in ('hjepa_controller','hjepa_no_risk','hjepa_no_hierarchy','hjepa_replanning_interval','hjepa_dynamics_screen',
                    'constant_task_bias_x','constant_task_bias_y','physics_engine','initial_native_angles','motion_aware_imu',
                    'terminal_controller','tracking_law','hjepa_checkpoint','hjepa_experiment','stance_pitch_weight',
                    'clearance','transfer','swing','second_swing','x_delay','margin','seed','duration',
                    'hjepa_proposal','hjepa_candidate_mode','hjepa_coarse_horizon','hjepa_execution_mode','hjepa_outcome_probe','hjepa_subgoal_alignment',
                    'strategy','obstacle_width','bypass_lateral_m','lateral_workspace',
                    'mass_scale','friction','battery_voltage','sensor_noise','motor_noise',
                    'motor_response_ms','command_delay_ms'):
            if key in case:settings[key]=case[key]
        plan.append(dict(case,id=identifier,settings=settings))
    import hashlib
    source=Path(__file__).read_bytes()
    manifest=dict(status='running',suite=suite,used_for_algorithm_development=not reserved,
        reserved_final_test=reserved,model_training_allowed=suite=='feedback',cases=plan,hardware_access=False,
        orchestration_sha256=hashlib.sha256(source).hexdigest())
    if resume:
        previous=json.loads((out/'manifest.json').read_text())
        if previous['cases']!=plan:raise ValueError('Resume requires exactly the original declared cases')
        archive=out/'orchestration_history';archive.mkdir(exist_ok=True)
        (archive/(previous['orchestration_sha256']+'.json')).write_text(json.dumps(previous,indent=2)+'\n')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    def one(case):
        path=Path(case['settings']['out'])/'result.json'
        if resume and path.exists():
            classify_observed_guard(path.parent,out/(case['id']+'.log'))
            result=load_run_result(path.parent)
            if result['outcome'] not in ('software_error','interrupted'):
                return dict(id=case['id'],family=case['family'],method=case['method'],run=str(path.parent),
                    returncode=0,success=result['success'],outcome=result['outcome'],
                    geometry_input=result.get('geometry_input'),metrics=result['metrics'],reused_complete_physics=True)
        if resume:
            import time,shutil
            archive=out/'interrupted_attempts'/f"{case['id']}_{time.time_ns()}"
            old=Path(case['settings']['out']);oldlog=out/(case['id']+'.log')
            if old.exists() or oldlog.exists():
                archive.mkdir(parents=True)
                if old.exists():shutil.move(str(old),str(archive/'partial_run'))
                if oldlog.exists():shutil.move(str(oldlog),str(archive/'execution.log'))
        command=['/home/user/miniconda3/envs/nudt/bin/python',str((runtime or ROOT/'scripts/data/bruce')/'run_native_reference_sim.py')]
        for k,v in case['settings'].items():
            if v is None:continue
            flag='--'+k.replace('_','-')
            if isinstance(v,bool):
                if v:command.append(flag)
            else:command.extend((flag,str(v)))
        with (out/(case['id']+'.log')).open('x') as log:
            run=subprocess.run(command,cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
                               stdout=log,stderr=subprocess.STDOUT)
        path=Path(case['settings']['out'])/'result.json'
        if path.exists():
            audited_guard=classify_observed_guard(path.parent,out/(case['id']+'.log'))
            result=load_run_result(path.parent)
            return dict(id=case['id'],family=case['family'],method=case['method'],run=str(path.parent),
                returncode=0 if audited_guard else run.returncode,process_returncode=run.returncode,
                success=result['success'],outcome=result['outcome'],
                geometry_input=result.get('geometry_input'),metrics=result['metrics'])
        return dict(id=case['id'],family=case['family'],returncode=run.returncode,error='no result')
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results=list(pool.map(one,plan))
    manifest.update(status='finished',results=results)
    (out/'summary.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(results,indent=2))
    if any(x['returncode'] for x in results):raise RuntimeError('Development trials contain software failures; inspect logs')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'output/bruce_hjepa_thesis_20261204/development_geometry')
    p.add_argument('--jobs',type=int,default=2,choices=(1,2))
    p.add_argument('--suite',choices=('geometry','predictive','feedback'),default='geometry')
    p.add_argument('--cases',type=Path,help='Predeclared case list, or object with cases and reserved_final_test')
    p.add_argument('--runtime',type=Path,help='Frozen simulator/controller source directory')
    p.add_argument('--resume',action='store_true',help='Reuse complete physical trials; archive software failures before retry')
    a=p.parse_args()
    manifest=json.loads(a.cases.read_text()) if a.cases else None
    cases=manifest.get('cases') if isinstance(manifest,dict) else manifest
    if cases is None:cases=dict(geometry=geometry_cases,predictive=predictive_cases,feedback=feedback_cases)[a.suite]()
    execute(a.out,cases,a.jobs,suite=a.suite if manifest is None else manifest.get('suite','development') if isinstance(manifest,dict) else 'development',
        reserved=bool(isinstance(manifest,dict) and manifest.get('reserved_final_test',False)),runtime=a.runtime,resume=a.resume)
