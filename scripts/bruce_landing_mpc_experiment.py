"""Bounded development or frozen new-seed physical evaluation of landing MPC."""
import argparse,concurrent.futures,hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'
sys.path.insert(0,str(ROOT/'scripts/data/bruce'))
from obstacle_shapes import shape_spec
PYTHON='/home/user/miniconda3/envs/nudt/bin/python'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--role',choices=['development','test'],required=True);a=p.parse_args();out=a.out.resolve()
    if not out.is_relative_to(ROOT):raise ValueError('Keep output in workspace')
    out.mkdir(exist_ok=False);cases=[]
    families=['box'] if a.role=='development' else ['double','skew']
    seeds=[27004] if a.role=='development' else [30001,30002]
    methods=['hierarchy_long'] if a.role=='development' else ['height_rule','hierarchy_fine','flat_long','hierarchy_long']
    for family in families:
        for height in (.04,.06):
            for seed in seeds:
                parent=f'{family}_h{round(height*100):02d}_s{seed}';spec=shape_spec(family,height,.05,width=.1)
                for part in spec['parts']:
                    if part['kind']=='box':part['position'][1]-=.135
                    else:
                        for vertex in part['vertices']:vertex[1]-=.135
                scene=out/(parent+'_scene.json');scene.write_text(json.dumps(spec,indent=2)+'\n')
                for method in methods:
                    name=parent+'_'+method;run=out/name
                    values=json.loads((T/'late_outcome_frozen_v1/calibration/box_h04_s27004_cross_arguments.json').read_text())
                    values.pop('typed_force_strategy',None)
                    model='flat' if method=='flat_long' else 'hierarchy';level=1 if model=='flat' else 3
                    exp=T/'landing_worldmodels_v1'/model;e=spec['envelope']
                    values.update(out=str(run),seed=seed,height=e['height'],depth=e['far']-e['near'],near=e['near'],
                        obstacle_spec=str(scene),obstacle_width=e['width'],hjepa_checkpoint=str(exp/f'l{level}_seed42/last.pt'),
                        hjepa_experiment=str(exp),typed_outcome_probe=None,landing_horizon_steps=12 if method=='hierarchy_fine' else 48)
                    args=out/(name+'_arguments.json');args.write_text(json.dumps(values,indent=2)+'\n')
                    cases.append(dict(id=name,parent=parent,family=family,height=height,seed=seed,method=method,
                        worker_method={'height_rule':'rule','hierarchy_fine':'no_hierarchy','flat_long':'flat','hierarchy_long':'hjepa'}[method],
                        arguments=str(args),run=str(run)))
    paths=list((ROOT/'scripts/data/bruce').glob('*.py'))+[Path(__file__),ROOT/'scripts/bruce_hjepa.py',ROOT/'scripts/bruce_geometry_decoder.py']
    for model,level in [('hierarchy',3),('flat',1)]:
        directory=T/'landing_worldmodels_v1'/model/f'l{level}_seed42'
        paths.extend(directory/n for n in ('last.pt','normalizer.pt','config.yaml','landing_auxiliary.pt'))
    paths.extend(out.glob('*_arguments.json'));paths.extend(out.glob('*_scene.json'))
    hashes={str(path):sha(path) for path in paths};snap=out/'source_snapshot'
    for path in paths:
        if path.suffix=='.py':
            dest=snap/path.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(path.read_bytes())
    protocol=dict(role=a.role,cases=cases,frozen_sha256=hashes,model_fitting_allowed=False,
        test_for_hyperparameter_selection=False,low_level_profile='unchanged v4 nativeWBC/contact/motor/tilt guards',
        strategies=['cross','bypass'],selection_clock_s=2.9,replanning_interval_s=.24,
        planning='Full trained horizon physical state risk +hierarchical subgoal alignment +bounded2cm/s velocity bias',
        risk_readout='Train-only observed-state readout +URDF/native FK; no geometric diagnostic probe or outcome head',
        support_geometry='Outer rectangles and LIP capture, approximate risk not stability certificate',
        coarse_fallback='Unusable long feedback ->0.24s forecast with2cost penalty; unavailable model ->retain live reference, zero addedbias',
        actual_guards_disabled=False,physical_success='Full soles/body clear +no collision/rootforce +3sec continuoushold',
        bypass_success='Additionally independent1ms horizontal full-sole route audit',
        original_test_data_used_for_fit=False,independent_noise_seed_clusters=len(seeds),
        families_previously_studied=True,whole_project_complete=False,PPO=False,hardware=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    def one(case):
        run=Path(case['run'])
        with (out/(case['id']+'.log')).open('x') as log:
            proc=subprocess.run([PYTHON,str(ROOT/'scripts/data/bruce/run_landing_mpc_sim.py'),'--arguments',case['arguments'],
                '--out',str(run),'--method',case['worker_method']],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2'))
        result=json.loads((run/'result.json').read_text()) if (run/'result.json').exists() else dict(success=False,outcome='software_error')
        row=dict(case,returncode=proc.returncode,success=result['success'],outcome=result['outcome'])
        (out/(case['id']+'_status.json')).write_text(json.dumps(row,indent=2)+'\n')
        print(json.dumps(row),flush=True);return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(one,cases))
    changed=[path for path,expected in hashes.items() if sha(Path(path))!=expected]
    (out/'summary.json').write_text(json.dumps(dict(results=rows,source_integrity=not changed,changed=changed),indent=2)+'\n')
    if changed:raise RuntimeError('Frozen input changed during experiment')
    if any(r['outcome'] in ('software_error','interrupted') for r in rows):raise RuntimeError('Software failure is not a physical failure sample')


if __name__=='__main__':main()
