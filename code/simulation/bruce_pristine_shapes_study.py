"""Predeclared new composite geometries; unchanged released bypass controller.

No geometric tuning or weight fitting on these shapes. The bounding-envelope
rule can handle internal topology too; success alone is not learned shape
reasoning or evidence of superiority. This is separate from the new cross arm.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import time

from bruce_step_study import ROOT, T, PYTHON, digest
P=ROOT.parent/'results/experiments/bruce_hjepa_finish_20261206'


def geometry(family,width):
    near,depth,height=.08,.05,.04
    parts=[]
    def box(x,y,z,dx,dy,dz):
        parts.append(dict(kind='box',position=[x,y,z],size=[dx,dy,dz]))
    if family=='crenellated_bridge_v1':
        box(.105,0,.006,.05,width,.012)
        for i in range(7):
            span=width/7;h=.028 if i%2 else .04
            box(.105,-width/2+(i+.5)*span,(.012+h)/2,.05,span*.62,h-.012)
    elif family=='zigzag_chain_v1':
        for i in range(5):
            span=width/5;start=.08 if i%2==0 else .10
            box(start+.015,-width/2+(i+.5)*span,.02,.03,span,.04)
    elif family=='triple_window_frame_v1':
        box(.105,0,.035,.05,width,.01)
        box(.105,0,.004,.05,width,.008)
        for i in range(4):
            y=-width/2+.006+i*(width-.012)/3
            box(.105,y,.019,.05,.012,.022)
    else:raise ValueError(family)
    return dict(schema='fixed_obstacle_parts_v1',family=family,parts=parts,
        envelope=dict(near=near,far=near+depth,height=height,width=width,y_min=-width/2,y_max=width/2),
        source='Frozen physics construction only; planner receives rendered depth, not this specification')


def main():
    # Avoid exceeding the three-worker physical simulation budget.
    limit=time.monotonic()+1800
    while not (P/'feedback_cross_frozen_v1/summary.json').exists() or not (P/'shared_start_pilot_v1/summary.json').exists():
        if time.monotonic()>limit:raise TimeoutError('Previous batches did not finish')
        time.sleep(10)
    out=P/'pristine_shapes_frozen_v1';out.mkdir(exist_ok=False)
    models=ROOT.parent/'results/experiments/bruce_hjepa_completion_20261206/robust_event_worldmodels_v1'
    template=relocate_recorded_paths(json.loads((T/'wide_prepared_frozen_v4/wide_s58001/arguments.json').read_text()))
    shapes=['crenellated_bridge_v1','zigzag_chain_v1','triple_window_frame_v1'];cases=[]
    for i in range(6):
        family=shapes[i%3];seed=88401+i;width=.5 if i<3 else .3
        scene=out/f'{family}_s{seed}_scene.json';scene.write_text(json.dumps(geometry(family,width),indent=2)+'\n')
        for method in ('rule','flat','hierarchy'):
            name=f'{family}_s{seed}_{method}';run=out/name
            values=dict(template,out=str(run),seed=seed,obstacle_spec=str(scene),obstacle_width=width,
                height=.04,capture_launch_margin=.065,step_route='auto')
            args=out/f'{name}_arguments.json';args.write_text(json.dumps(values,indent=2)+'\n')
            cases.append(dict(id=name,run=str(run),arguments=str(args),method=method,seed=seed,
                family=family,width=width,height=.04,split='test'))
    paths=list(ROOT.glob('simulation/bruce_*.py'))+list((ROOT/'control').glob('*.py'))
    paths+=list(out.glob('*_scene.json'))+list(out.glob('*_arguments.json'))+list(models.glob('*/last.pt'))
    hashes={str(path):digest(path) for path in paths}
    protocol=dict(cases=cases,models=str(models),frozen_sha256=hashes,
        geometry_role='New physical combinations defined after released model freeze; no fitting or shape-specific retuning',
        all_methods_identical_candidate_sets_and_guards=True,
        limitation='Whole-envelope bypass is sufficient; this does not establish topology-aware latent reasoning',
        learned_route_and_per_cycle_selection=True,rule_always_uses_successful_bypass=True,
        PPO=False,hardware=False,whole_project_complete=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for path in paths:
        if path.suffix=='.py':
            dest=out/'source_snapshot'/path.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(path.read_bytes())
    def one(case):
        with (out/f"{case['id']}.log").open('x') as log:
            rc=subprocess.run(['python3',str(ROOT/'simulation/bruce_gpu_exec.py'),PYTHON,
                str(ROOT/'simulation/bruce_robust_event_capture_sim.py'),'--arguments',case['arguments'],
                '--out',case['run'],'--method',case['method'],'--models',str(models)],
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')).returncode
        f=Path(case['run'])/'result.json';r=relocate_recorded_paths(json.loads(f.read_text())) if f.exists() else dict(success=False,outcome='software_error')
        row=dict(case,success=r['success'],outcome=r['outcome'],returncode=rc,result_present=f.exists())
        (out/f"{case['id']}_status.json").write_text(json.dumps(row,indent=2)+'\n');return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:rows=list(pool.map(one,cases))
    changed=[s for s,h in hashes.items() if digest(s)!=h]
    summary=dict(results=rows,source_integrity=not changed,changed=changed,
        software_errors=sum(r['returncode']!=0 or not r['result_present'] for r in rows))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if changed or summary['software_errors']:raise RuntimeError('Source/software error')
    print(json.dumps({method:sum(r['success'] for r in rows if r['method']==method)
                      for method in ('rule','flat','hierarchy')}),flush=True)


if __name__=='__main__':main()
