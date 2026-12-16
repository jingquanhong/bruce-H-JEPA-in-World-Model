"""Frozen simulation diagnostic on two newly specified non-box geometries."""

from tools.project_paths import relocate as relocate_recorded_paths
import concurrent.futures
import hashlib
import json
import os
import subprocess
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
T=ROOT.parent/'results/experiments/bruce_hjepa_thesis_20261204'


def scene(family,width,center_y):
    near,depth,height=.08,.05,.04
    if family=='low_arch':
        parts=[dict(kind='box',position=[near+depth/2,center_y, .0325],size=[depth,width,.015])]
        for sign in (-1,1):
            parts.append(dict(kind='box',position=[near+depth/2,center_y+sign*(width/2-.0075),.0125],size=[depth,.015,.025]))
    elif family=='opposed_wedges':
        parts=[]
        for i in (0,1):
            x=near+i*depth/2
            top=x+depth*(.2 if i==0 else .3)
            xz=[(x,0.),(x+depth/2,0.),(top,height*(.7 if i==0 else 1.))]
            vertices=[[xx,y,z] for y in (center_y-width/2,center_y+width/2) for xx,z in xz]
            parts.append(dict(kind='convex',vertices=vertices))
    else:raise ValueError('Unfrozen shape')
    return dict(family=family,parts=parts,envelope=dict(near=near,far=near+depth,depth=depth,height=height,width=width,y_min=center_y-width/2,y_max=center_y+width/2))


def main():
    out=T/'skill_block_shape_exploration_v1';out.mkdir(exist_ok=False);cases=[]
    for family in ('low_arch','opposed_wedges'):
        for layout,width,y in [('wide',.5,0.),('narrow',.1,-.135)]:
            spec=scene(family,width,y);path=out/f'{family}_{layout}_scene.json';path.write_text(json.dumps(spec,indent=2)+'\n')
            for seed in (42001,42002):
                parent=f'{family}_{layout}_s{seed}'
                for method in ('height_rule','hierarchy','flat'):
                    name=parent+'_'+method;run=out/name
                    values=relocate_recorded_paths(json.loads((T/'late_outcome_frozen_v1/calibration/box_h04_s27004_cross_arguments.json').read_text()))
                    values.pop('typed_force_strategy',None)
                    model='flat' if method=='flat' else 'hierarchy';level=1 if model=='flat' else 3
                    exp=T/'masked_skill_worldmodels_v1'/model
                    values.update(out=str(run),seed=seed,obstacle_spec=str(path),obstacle_width=width,
                        height=.04,depth=.05,near=.08,hjepa_checkpoint=str(exp/f'l{level}_seed42/last.pt'),
                        hjepa_experiment=str(exp),skill_block_root=str(T/'masked_skill_worldmodels_v1'),typed_outcome_probe=None)
                    args=out/(name+'_arguments.json');args.write_text(json.dumps(values,indent=2)+'\n')
                    cases.append(dict(id=name,parent=parent,family=family,height=.04,layout=layout,seed=seed,method=method,run=str(run),arguments=str(args)))
    paths=list((ROOT/'control').glob('*.py'))+[Path(__file__),ROOT/'simulation/bruce_hjepa.py',ROOT/'simulation/bruce_geometry_decoder.py']
    paths.extend(out.glob('*_arguments.json'));paths.extend(out.glob('*_scene.json'))
    for name,level in [('hierarchy',3),('flat',1)]:
        paths.extend([T/f'masked_skill_worldmodels_v1/{name}/block_predictors.pt',T/f'physical_hierarchy_worldmodels_v2/{name}/l{level}_seed42/last.pt'])
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    protocol=dict(role='Predeclared exploratory physics diagnosis on newly specified shapes; failed world-model precision qualification remains failed',
        amendment='Previous2cm gate prohibited qualification runs. This separate offline diagnostic explicitly studies imperfect models,without promoting them or changing old gate results.',
        cases=cases,frozen_sha256=hashes,independent_noise_clusters=2,model_fitting_allowed=False,
        families_outside_training='All JEPA training obstacles remain box; new decompositions were specified after weights frozen',
        planner='Oneprelift skill choice;2sec known-skill latent forecasts +observed depth/full-body risk +both-sole progress; native feedback executes',
        high_level_mpc_replanning=False,control_bias_added=False,low_level='Originalv4 contact-awareWBC and all actuator/contact/tilt guards',
        precision_gate_passed=False,precision_gate_exception_for_simulation_diagnostic=True,
        physical_success='Full soles/body beyond obstacle,no collision,no externalbaseforce,3sec continuous stable hold',
        bypass_success='Additional1ms whole-sole horizontal route audit; crossing above obstacle is not bypass',
        hardware=False,PPO=False,whole_project_complete=False,default_promoted=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for p in paths:
        if p.suffix=='.py':
            dest=out/'source_snapshot'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())
    def one(case):
        with (out/(case['id']+'.log')).open('x') as log:
            process=subprocess.run(['/home/user/miniconda3/envs/nudt/bin/python',str(ROOT/'control/run_skill_block_strategy_sim.py'),
                '--arguments',case['arguments'],'--out',case['run'],'--method','rule' if case['method']=='height_rule' else 'hjepa'],
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES=''))
        path=Path(case['run'])/'result.json';r=relocate_recorded_paths(json.loads(path.read_text())) if path.exists() else dict(success=False,outcome='software_error')
        row=dict(case,returncode=process.returncode,success=r['success'],outcome=r['outcome'])
        (out/(case['id']+'_status.json')).write_text(json.dumps(row,indent=2)+'\n');print(json.dumps(row),flush=True);return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(one,cases))
    changed=[p for p,value in hashes.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=value]
    (out/'summary.json').write_text(json.dumps(dict(results=rows,source_integrity=not changed,changed=changed),indent=2)+'\n')
    if changed or any(r['outcome'] in ('software_error','interrupted') for r in rows):raise RuntimeError('Input/software failure in exploratory batch')


if __name__=='__main__':main()
