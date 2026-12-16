"""Bounded grouped collection/evaluation for the prepared per-cycle JEPA."""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
T=ROOT.parent/'results/experiments/bruce_hjepa_thesis_20261204'
PYTHON='/home/user/miniconda3/envs/nudt/bin/python'


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',choices=('collect','evaluate'),default='collect')
    p.add_argument('--models',type=Path);p.add_argument('--workers',type=int,default=3)
    p.add_argument('--seed-start',type=int,default=61001);p.add_argument('--count',type=int,default=12)
    a=p.parse_args();a.out=a.out.resolve()
    if not a.out.is_relative_to((ROOT).parent):raise ValueError('Outputs must stay in project workspace')
    a.out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(ROOT/'control'))
    from obstacle_shapes import shape_spec
    from bruce_skill_block_exploration import scene
    template=relocate_recorded_paths(json.loads((T/'wide_prepared_frozen_v4/wide_s58001/arguments.json').read_text()))
    cases=[]
    if a.stage=='collect':
        geometry=[('box',.2),('box',.5)]
        methods=['collect']
    else:
        if a.models is None:raise ValueError('Frozen models required')
        geometry=[('low_arch',.5),('opposed_wedges',.3),('chamfered',.5)]
        methods=['rule','flat','hierarchy']
    for index in range(a.count):
        seed=a.seed_start+index
        family,width=geometry[index%len(geometry)]
        spec=scene(family,width,0.) if family in ('low_arch','opposed_wedges') else shape_spec(family,width=width)
        spec['envelope'].update(y_min=-width/2,y_max=width/2)
        scene_path=a.out/f'{family}_w{width}_s{seed}_scene.json'
        scene_path.write_text(json.dumps(spec,indent=2)+'\n')
        split='train' if index%3!=2 else 'val'
        for method in methods:
            name=f'{family}_s{seed}_{method}';run=a.out/name
            values=dict(template,out=str(run),seed=seed,obstacle_spec=str(scene_path),obstacle_width=width)
            arg=a.out/(name+'_arguments.json');arg.write_text(json.dumps(values,indent=2)+'\n')
            cases.append(dict(id=name,run=str(run),arguments=str(arg),method=method,seed=seed,
                family=family,width=width,split=split if a.stage=='collect' else 'test'))
    paths=list((ROOT/'control').glob('*.py'))
    paths += list(ROOT.glob('simulation/bruce_*detour.py'))+[ROOT/'simulation/bruce_calibrated_start_detour.py',
        ROOT/'simulation/bruce_recovery_replanning.py',ROOT/'simulation/bruce_stationary_gyro_calibration.py',
        ROOT/'simulation/bruce_step_worldmodel_sim.py',Path(__file__)]
    paths += list(a.out.glob('*_scene.json'))+list(a.out.glob('*_arguments.json'))
    if a.models is not None:paths+=list(a.models.glob('*/last.pt'))
    hashes={str(x):digest(x) for x in paths}
    protocol=dict(cases=cases,stage=a.stage,seed_group_disjoint_train_val=True,
        frozen_sha256=hashes,action_schema='prepared_rolling_step_v1',
        all_branches_of_same_seed_share_partition=True,success_labels_used_for_fit=False,
        physical_guards_unchanged=True,root_support=False,PPO=False,hardware=False,
        collection='Random reachable step length .03/.04/.05m at each stabilized cycle; box only',
        evaluation='Known research shapes excluded from new fitting; fresh frozen noise clusters, not pristine shape discovery',
        success='Both full soles and body beyond far face, no collision,3sec stable hold; additional1ms XY sole-route audit for bypass')
    (a.out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for path in paths:
        if path.suffix=='.py':
            dest=a.out/'source_snapshot'/path.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(path.read_bytes())
    def one(case):
        command=[sys.executable,str(ROOT/'simulation/bruce_gpu_exec.py'),PYTHON,
            str(ROOT/'simulation/bruce_step_worldmodel_sim.py'),'--arguments',case['arguments'],
            '--out',case['run'],'--method',case['method']]
        if a.models:command+=['--models',str(a.models.resolve())]
        with (a.out/(case['id']+'.log')).open('x') as log:
            result=subprocess.run(command,cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
        path=Path(case['run'])/'result.json'
        r=relocate_recorded_paths(json.loads(path.read_text())) if path.exists() else dict(success=False,outcome='software_error')
        row=dict(case,returncode=result.returncode,success=r['success'],outcome=r['outcome'])
        (a.out/(case['id']+'_status.json')).write_text(json.dumps(row,indent=2)+'\n')
        print(json.dumps(row),flush=True);return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(one,cases))
    changed=[k for k,v in hashes.items() if digest(k)!=v]
    report=dict(results=rows,source_integrity=not changed,changed=changed,
        physical_successes=sum(x['success'] for x in rows),software_errors=sum(x['returncode']!=0 for x in rows),
        physical_failures=sum(not x['success'] and x['returncode']==0 for x in rows))
    (a.out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    if changed or report['software_errors']:raise RuntimeError('Study software/integrity error; inspect all retained logs')


if __name__=='__main__':main()
