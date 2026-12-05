"""Collect diverse free-base BRUCE physics episodes, retaining every outcome.

Uses a frozen previously successful controller; never accesses the real robot.
The 5cm-height cases are reserved OOD tests and must not enter model selection.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT/'output/bruce_hjepa_20261204/diverse_collection'
BASE = ROOT/'output/bruce_response_identification_20261129/candidate_v3_success_video/result.json'
FROZEN = ROOT/'output/bruce_response_identification_20261129/frozen_candidate_source/run_native_reference_sim.py'


def cases():
    result = []
    for i,(height,depth) in enumerate([(.02,.05),(.03,.05),(.04,.05),(.03,.07),
                                      (.03,.05),(.04,.05),(.05,.05),(.05,.07)]):
        split = 'train' if i<4 else 'val' if i<6 else 'test_ood'
        result.append(dict(id=f'{split}_{i:02d}_h{round(height*100)}_d{round(depth*100)}',
            split=split,height=height,depth=depth,near=.08,seed=9300+i,
            motor_noise=.25,sensor_noise=.25,video=True))
    return result


def paired_cases():
    """Branch only after common initialization; keep each group in one split."""
    groups=[('train',.03,9401),('train',.04,9402),('val',.04,9403),('test_ood',.05,9404)]
    variants=[('reference',.02,.065),('low_clearance',.001,.065),
              ('short_landing',.02,.005),('higher_longer',.04,.075)]
    result=[]
    for gi,(split,height,seed) in enumerate(groups):
        group=f'group{gi}_h{round(height*100)}_seed{seed}'
        for variant,clearance,margin in variants:
            result.append(dict(id=f'{split}_{group}_{variant}',group=group,variant=variant,
                split=split,height=height,depth=.05,near=.08,seed=seed,clearance=clearance,
                margin=margin,motor_noise=.25,sensor_noise=.25,video=True))
    return result


def collect(out, python, jobs, suite='diverse'):
    out.mkdir(parents=True,exist_ok=True)
    base = json.loads(BASE.read_text())['arguments']
    supported = set(re.findall(r"['\"]--([a-z0-9-]+)['\"]",FROZEN.read_text()))
    plan = dict(expert='frozen preview planner + contact-aware WBC',suite=suite,
        simulator='Genesis free floating base, no root support',
        source_script=str(FROZEN),source_sha256=hashlib.sha256(FROZEN.read_bytes()).hexdigest(),
        parent_result=str(BASE),test_geometry_excluded_from_training=True,
        cases=paired_cases() if suite=='paired' else cases())
    (out/'collection_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    def one(case):
        directory = out/case['id']
        if directory.exists():
            raise FileExistsError(directory)
        settings = dict(base,**{k:v for k,v in case.items() if k not in ('id','split')},out=str(directory))
        command = [str(python),str(FROZEN)]
        for key,value in settings.items():
            option = key.replace('_','-')
            if option not in supported or value is None:
                continue
            if isinstance(value,bool):
                if value:
                    command.append('--'+option)
            else:
                command.extend(['--'+option,str(value)])
        env = dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with (out/(case['id']+'.log')).open('x') as log:
            run = subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if run.returncode:
            return dict(case,error='Simulation subprocess failed',returncode=run.returncode)
        result = json.loads((directory/'result.json').read_text())
        return dict(case,run=str(directory.resolve()),success=result['success'],outcome=result['outcome'],
                    obstacle=result['obstacle'],no_base_support=result['no_base_support'])
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(one,plan['cases']))
    summary = dict(plan,results=results,completed=sum('success' in r for r in results),
                   successes=sum(r.get('success',False) for r in results),
                   failures=sum('success' in r and not r['success'] for r in results))
    (out/'collection_results.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    if any('error' in r for r in results):
        raise RuntimeError('Some simulations failed to produce a result; inspect per-case logs')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEFAULT_OUT)
    p.add_argument('--python',type=Path,default=Path('/home/user/miniconda3/envs/nudt/bin/python'))
    p.add_argument('--jobs',type=int,choices=(1,2),default=2)
    p.add_argument('--suite',choices=('diverse','paired'),default='diverse')
    a=p.parse_args()
    collect(a.out,a.python,a.jobs,a.suite)
