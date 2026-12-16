"""Bounded autonomous development, adaptation, and frozen complex-scene study.

48 collection + 48 development + 192 frozen + 48 stress = 336 executions.
One predeclared larger training budget and 48 new development executions are
allowed if qualification fails: total ceiling384. No test-driven tuning.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

from bruce_contact_event_study import ROOT,P,PYTHON,write,digest
sys.path.insert(0,str(ROOT/'control'))
from obstacle_shapes import shape_spec

VARIANTS=['rule','fixed_h','old_event','hierarchy','flat','no_topdown']
SEEDS=[42,43,44]


def complex_geometry(family,height,width,near,depth):
    parts=[]
    def box(x,y,z,sx,sy,sz):parts.append(dict(kind='box',position=[x,y,z],size=[sx,sy,sz]))
    def prism(points,y0,y1):parts.append(dict(kind='convex',vertices=[[x,y,z] for y in [y0,y1] for x,z in points]))
    # Shared low foundation ensures each foot must clear actual material;
    # distinct superstructures create concavities, slants and varying tops.
    box(near+depth/2,0,height*.12,depth,width,height*.24)
    if family==0:
        for i in range(8):
            h=height*(.55 if i%2 else 1.)
            x=near+depth*(.28 if i%2 else .72)
            box(x,-width/2+(i+.5)*width/8,h/2,depth*.56,width/8,h)
    elif family==1:
        for i,x in enumerate([near+depth*.15,near+depth*.85]):
            h=height*(1. if i==0 else .72)
            box(x,0,h*.90,depth*.20,width,h*.20)
            for y in [-width*.42,width*.42]:box(x,y,h*.4,depth*.20,width*.16,h*.8)
    elif family==2:
        for sign in [-1,1]:
            y0,y1=(-width/2,0) if sign<0 else (0,width/2)
            prism([(near,0),(near+depth,0),(near+depth*(.2 if sign<0 else .8),height)],y0,y1)
    elif family==3:
        for i in range(5):
            y=-width/2+(i+.5)*width/5;h=height*(1. if i in [0,2,4] else .48)
            box(near+depth/2,y,h/2,depth*(.65 if i%2 else 1.),width/5,h)
        box(near+depth*.8,0,height*.9,depth*.2,width*.7,height*.2)
    elif family==4:
        for x0 in [near,near+depth*.6]:
            prism([(x0,height*.2),(x0+depth*.4,height*.2),(x0+depth*.12,height)],-width/2,width/2)
    elif family==5:
        for i in range(7):
            h=height*(.5+.5*np.cos(i*np.pi/3)**2)
            y=-width/2+(i+.5)*width/7
            prism([(near,0),(near+depth,0),(near+depth*.65,h),(near+depth*.35,h)],y-width/14,y+width/14)
    elif family==6:
        box(near+depth/2,0,height*.86,depth*.35,width,height*.28)
        for i,y in enumerate([-width*.35,width*.05,width*.35]):
            box(near+depth*(.2 if i%2 else .8),y,height*.42,depth*.4,width*.18,height*.84)
    elif family==7:
        for i in range(6):
            y0=-width/2+i*width/6;y1=y0+width/6
            peak=height*(1. if i%3==0 else .66)
            prism([(near,0),(near+depth,0),(near+depth*.8,peak),(near+depth*.2,peak*.6)],y0,y1)
    else:raise ValueError('Unknown shape')
    return dict(schema='fixed_obstacle_parts_v1',family=f'event_repair_compound_{family:02d}_v1',parts=parts,
        envelope=dict(near=near,far=near+depth,height=height,width=width,y_min=-width/2,y_max=width/2),
        source='Frozen physics construction only; planner receives rendered depth,not this part list')


def plan_cases(out,stage,count):
    folder=out/stage;folder.mkdir(exist_ok=False)
    template=relocate_recorded_paths(json.loads((P/'contact_event_study_v1/paired/rule_s97201_arguments.json').read_text()))
    cases=[]
    for index in range(count):
        stress=stage=='stress'
        height=([.035,.04,.045][index%3] if index%2==0 else [.055,.06,.065][index%3])
        width=.3 if index%4<2 else .5
        near=[.075,.085,.095][index%3];depth=[.045,.055,.065][(index//2)%3]
        if stage.startswith('development'):
            family=['box','round','trapezoid','stair_pair'][index//2]
            spec=shape_spec(family,height,depth,near,width)
            seed=(104101 if stage=='development' else 104201)+index
        else:
            family=index//4 if stage=='test' else index
            spec=complex_geometry(family,height,width,near,depth)
            seed=(105101 if stage=='test' else 106101)+index
        scene=folder/f'scene_{index:03d}.json';write(scene,spec)
        for variant in VARIANTS:
            name=f'{variant}_s{seed}';run=folder/name;arguments=folder/f'{name}_arguments.json'
            values=dict(template,out=str(run),seed=seed,height=height,depth=depth,near=near,
                obstacle_width=width,obstacle_spec=str(scene),step_route='auto',
                mass_scale=1.12 if stress else [.98,1.04,1.10][index%3],
                friction=.65 if stress else [.75,.85,.95][index%3],
                sensor_noise=1. if stress else [.25,.5,.75][index%3],
                motor_noise=1. if stress else [.25,.5,.75][index%3],
                motor_response_ms=5. if stress else [2.,3.,4.][index%3],
                command_delay_ms=5. if stress else [2.,3.,4.][index%3])
            write(arguments,values)
            cases.append(dict(id=name,variant=variant,method='rule' if variant=='rule' else 'hierarchy',
                seed=seed,family=spec['family'],width=width,height=height,arguments=str(arguments),run=str(run),
                split='development' if stage.startswith('development') else 'test_frozen',stage=stage,
                expected_route='cross' if height<=.045 else 'bypass'))
    return cases


def launch_job(cmd,log,timeout=7200):
    if log.exists():log.rename(log.with_suffix(f'.interrupted_{time.time_ns()}.log'))
    with log.open('x') as stream:
        subprocess.run(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
            check=True,timeout=timeout,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))


def execute(case,out,models):
    folder=out/case['stage'];saved=folder/f"{case['id']}_status.json"
    if saved.exists():
        row=relocate_recorded_paths(json.loads(saved.read_text()))
        if not row['software_error'] and (Path(case['run'])/'result.json').exists():return row
        raise ValueError('Recorded software failure requires inspection')
    run=Path(case['run'])
    if run.exists():run.rename(Path(str(run)+f'_interrupted_{time.time_ns()}'))
    mode=case['variant'] if case['variant'] not in ['fixed_h','rule'] else 'hierarchy'
    policy='fixed' if case['variant'] in ['fixed_h','rule'] else 'event_gate'
    cmd=['python3',str(ROOT/'simulation/bruce_gpu_exec.py'),PYTHON,str(ROOT/'simulation/bruce_event_repair_sim.py'),
        '--arguments',case['arguments'],'--out',case['run'],'--method',case['method'],'--policy',policy,
        '--repair-mode',mode,'--repair-models',str(models),
        '--models',str(P/'common_capture_worldmodels_v1'),
        '--event-models',str(P/'event_representation_v3/models/scaled_h'),
        '--route-models',str(P/'macro_route_worldmodels_v1'),'--route-envelope',str(P/'macro_route_envelope_v3')]
    write(folder/f"{case['id']}_command.json",cmd)
    begin=time.monotonic();error=''
    try:launch_job(cmd,folder/f"{case['id']}.log",timeout=1800);rc=0
    except subprocess.CalledProcessError as e:rc=e.returncode;error=str(e)
    except subprocess.TimeoutExpired as e:rc=124;error=str(e)
    path=run/'result.json';r=relocate_recorded_paths(json.loads(path.read_text())) if path.exists() else {}
    row=dict(case,returncode=rc,software_error=rc!=0 or not path.exists(),success=r.get('success'),
        outcome=r.get('outcome','software_error'),execution_wall_s=time.monotonic()-begin,error=error)
    write(saved,row);return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args();out=a.out.resolve()
    if not out.is_relative_to((ROOT).parent):raise ValueError('Workspace output required')
    # The independently started collection already owns this campaign folder.
    if not (out/'collection/protocol.json').exists():raise ValueError('Start development collection first')
    if a.resume:plan=relocate_recorded_paths(json.loads((out/'plan.json').read_text()))
    else:
        if (out/'plan.json').exists():raise FileExistsError('Existing campaign; inspect or --resume')
        cases={stage:plan_cases(out,stage,n) for stage,n in [('development',8),('development_retry',8),('test',32),('stress',8)]}
        paths=list(ROOT.glob('simulation/bruce_*.py'))+list((ROOT/'control').glob('*.py'))
        paths+=list((ROOT/'h_jepa').rglob('*.py'))
        paths+=list(out.glob('*/*_arguments.json'))+list(out.glob('*/scene_*.json'))+[out/'collection/protocol.json']
        for folder in [P/'common_capture_worldmodels_v1',P/'macro_route_worldmodels_v1',P/'macro_route_envelope_v3',P/'event_representation_v3/models/scaled_h']:
            paths+=[x for x in folder.rglob('*') if x.is_file() and x.suffix in ['.pt','.npz','.json']]
        for architecture,level in [('hierarchy',3),('flat',1)]:
            paths.append(P.parent/'bruce_hjepa_thesis_20261204'/f'physical_hierarchy_worldmodels_v2/{architecture}/l{level}_seed42/last.pt')
        paths += [P/'reliability64_report_v1/report.json',P/'event_mechanism_frozen_v2/report/report.json']
        plan=dict(cases=cases,frozen_sha256={str(x):digest(x) for x in paths},normal_physics_budget=336,maximum_physics_budget=384,
            stages=['48development_collection','self_supervised_adapter_training','48development_qualification',
                    'optional_larger_fit_and48development','192frozen_test','48stress_test','automatic_full_export'],
            seeds=SEEDS,updates=800,retry_updates=1600,workers=3,
            qualification='hierarchy >=4/8 complete physical successes; never require beating a baseline',
            fallback='At most one1600update refit and8fresh development conditions;never test-driven tuning',
            primary_control='Paired hierarchy vs no_topdown and flat event adapters;common fixed H and macro base',
            primary_prediction='Third contact foot error on same independent rule observations',
            multiple_training_seeds='Three adaptation seeds share original pretrained seed42;not three independent from-scratch backbones',
            new_method='Self-supervised fine-tuned HJEPA encoders,EMA event latent targets,coarse-to-fine conditioning,real local sensor auxiliary,event-aligned capture cost',
            not_unmodified_original_paper_planner=True,old_frozen_test_data_not_fitted=True,
            all_physical_guards_unchanged=True,no_test_based_additional_samples=True,
            hardware=False,PPO=False,whole_project_complete=False)
        write(out/'plan.json',plan)
        for path in paths:
            if path.suffix=='.py':
                target=out/'source_snapshot'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    def check():
        changed=[path for path,h in plan['frozen_sha256'].items() if digest(path)!=h]
        if changed:raise ValueError('Frozen campaign sources changed: '+repr(changed))
        if shutil.disk_usage(out).free<7*1024**3:raise RuntimeError('Low storage;retain all raw data,do not delete failures')
    def status(stage,**kw):write(out/'status.json',dict(stage=stage,pid=os.getpid(),maximum_physics_budget=384,
        normal_physics_budget=336,PPO=False,hardware=False,whole_project_complete=False,**kw))
    def cohort(stage,models):
        result_path=out/stage/'summary.json'
        if result_path.exists():
            previous=relocate_recorded_paths(json.loads(result_path.read_text()))
            if previous['software_errors']:raise ValueError('Cohort has software failures')
            return previous['results']
        rows=[];iterator=iter(plan['cases'][stage]);failed=False
        with ThreadPoolExecutor(max_workers=3) as pool:
            pending={pool.submit(execute,c,out,models):c for c in [next(iterator),next(iterator),next(iterator)]}
            while pending:
                done,_=wait(pending,return_when=FIRST_COMPLETED)
                for future in done:
                    pending.pop(future);row=future.result();rows.append(row);failed|=row['software_error'];check()
                    status(stage,completed_in_stage=len(rows),planned_in_stage=len(plan['cases'][stage]),
                        software_errors=sum(r['software_error'] for r in rows),models=str(models))
                    case=next(iterator,None) if not failed else None
                    if case:pending[pool.submit(execute,case,out,models)]=case
        write(result_path,dict(results=rows,software_errors=sum(r['software_error'] for r in rows),source_integrity=True))
        if failed:raise RuntimeError('Software error;finite cohort stopped,all logs retained')
        return rows
    def fit(budget):
        folder=out/f'adapted_models_u{budget}';folder.mkdir(exist_ok=True);results=[]
        for seed in SEEDS:
            for mode in ['hierarchy','flat','no_topdown']:
                arm=folder/f'{mode}_s{seed}';status('self_supervised_adaptation',mode=mode,seed=seed,updates=budget)
                if not (arm/'last.pt').exists():
                    if arm.exists():arm.rename(Path(str(arm)+f'_interrupted_{time.time_ns()}'))
                    cmd=['python3',str(ROOT/'simulation/bruce_gpu_exec.py'),PYTHON,str(ROOT/'simulation/bruce_event_repair_model.py'),
                         '--stage','train','--data',str(out/'fit_data'),'--out',str(arm),'--mode',mode,'--seed',str(seed),'--updates',str(budget)]
                    write(folder/f'{mode}_s{seed}_command.json',cmd);launch_job(cmd,folder/f'{mode}_s{seed}.log',timeout=14400)
                results.append(relocate_recorded_paths(json.loads((arm/'result.json').read_text())));check()
        parent=relocate_recorded_paths(json.loads((P/'common_capture_worldmodels_v1/data_audit.json').read_text()))['parent']['hierarchy']
        from bruce_event_repair_model import SCHEMA
        write(folder/'protocol.json',dict(schema=SCHEMA,seeds=SEEDS,updates=budget,common_fixed_parent=parent,
            all_arms_complete=True,results=results,real_shared_encoder_auxiliary=True,
            source_partition=str(out/'fit_data/protocol.json'),same_adapter_parameter_budget=True,
            total_pretrained_parent_capacity_not_matched=True,original_encoder_checkpoints_unchanged=True))
        return folder
    try:
        check();status('waiting_for_development_collection')
        while not (out/'collection/summary.json').exists():
            state=relocate_recorded_paths(json.loads((out/'collection/status.json').read_text()))
            if state['stage'] in ['failed','stopped_software_error']:raise RuntimeError('Collection failed;inspect its logs')
            time.sleep(10)
        summary=relocate_recorded_paths(json.loads((out/'collection/summary.json').read_text()))
        if summary['software_errors']:raise RuntimeError('Collection contains software failures')
        if not (out/'fit_data/protocol.json').exists():
            if (out/'fit_data').exists():(out/'fit_data').rename(out/f'fit_data_interrupted_{time.time_ns()}')
            status('preparing_self_supervised_targets')
            cmd=['python3',str(ROOT/'simulation/bruce_gpu_exec.py'),PYTHON,str(ROOT/'simulation/bruce_event_repair_model.py'),
                 '--stage','prepare','--collection',str(out/'collection'),'--out',str(out/'fit_data')]
            launch_job(cmd,out/'prepare_fit_data.log')
        fit_card=relocate_recorded_paths(json.loads((out/'fit_data/protocol.json').read_text()))
        if any(digest(path)!=h for path,h in fit_card['frozen_sha256'].items()):
            raise ValueError('Prepared training source changed')
        write(out/'fit_input_freeze.json',dict(frozen_sha256={str(out/'fit_data'/name):digest(out/'fit_data'/name)
              for name in ['train.pt','val.pt','protocol.json']},no_prior_frozen_test_data=True))
        models=fit(800);development=cohort('development',models)
        qualified=sum(bool(r['success']) for r in development if r['variant']=='hierarchy')>=4
        if not qualified:
            models=fit(1600);retry=cohort('development_retry',models);development+=retry
            qualified=sum(bool(r['success']) for r in retry if r['variant']=='hierarchy')>=4
        write(out/'qualification.json',dict(qualified=qualified,models=str(models),all_development_results=development,
            criterion=plan['qualification'],test_outcomes_used=False))
        if not qualified:
            status('exporting_unqualified_development',models=str(models))
            cmd=['python3',str(ROOT/'simulation/bruce_gpu_exec.py'),PYTHON,str(ROOT/'simulation/bruce_event_repair_report.py'),
                 '--campaign',str(out),'--models',str(models)]
            launch_job(cmd,out/'export_report.log',timeout=14400)
            status('development_not_qualified',reason='Both bounded budgets failed;no frozen performance claim',
                   raw_data_retained=True,qualification=str(out/'qualification.json'),report=str(out/'report/results_notes.txt'))
            return
        frozen={str(p):digest(p) for p in models.glob('*/last.pt')}
        write(out/'model_freeze.json',dict(models=str(models),frozen_sha256=frozen,
            selected_before_test=True,no_test_feedback=True))
        test=cohort('test',models);stress=cohort('stress',models)
        status('auditing_prediction_and_export',models=str(models))
        cmd=['python3',str(ROOT/'simulation/bruce_gpu_exec.py'),PYTHON,str(ROOT/'simulation/bruce_event_repair_report.py'),
             '--campaign',str(out),'--models',str(models)]
        launch_job(cmd,out/'export_report.log',timeout=14400)
        check()
        if any(digest(path)!=h for path,h in frozen.items()):raise ValueError('Weights changed after freeze')
        fit_freeze=relocate_recorded_paths(json.loads((out/'fit_input_freeze.json').read_text()))
        if any(digest(path)!=h for path,h in fit_freeze['frozen_sha256'].items()):raise ValueError('Training cache changed')
        status('completed',completed_physics=48+len(development)+len(test)+len(stress),report=str(out/'report/results_notes.txt'))
    except BaseException as error:
        status('failed',error=str(error),traceback=traceback.format_exc(),raw_data_retained=True);raise


if __name__=='__main__':main()
