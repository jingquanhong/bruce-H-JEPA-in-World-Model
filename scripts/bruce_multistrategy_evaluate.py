"""Bounded follow-on: train-only readouts, freeze, then new paired physics."""
import argparse,concurrent.futures,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts/data/bruce'))
from obstacle_shapes import shape_spec
from evaluation_labels import classify_observed_guard,load_run_result


def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve()
    status=root/'multistrategy_evaluation_status.json'
    def record(stage,**kw):save(status,dict(stage=stage,hardware_access=False,overall_project_complete=False,**kw))
    record('waiting_for_matched_model_adaptation');deadline=time.monotonic()+14400
    while True:
        f=root/'multistrategy_pipeline_status.json'
        if f.exists() and json.loads(f.read_text())['stage']=='data_and_matched_adaptation_complete':break
        if time.monotonic()>deadline:raise TimeoutError('Model adaptation not completed')
        time.sleep(10)
    for name,level in [('multistrategy_hierarchy',3),('multistrategy_flat',1)]:
        exp=root/'models'/name;record('fitting_'+name+'_readout')
        with (root/(name+'_typed_readout.log')).open('x') as log:
            subprocess.run([sys.executable,'scripts/bruce_fit_typed_outcome.py','--checkpoint',str(exp/f'l{level}_seed42/last.pt'),
                '--experiment',str(exp),'--out',str(exp/'typed_outcome')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    out=root/'typed_multistrategy_frozen_v1';out.mkdir(exist_ok=False)
    base=json.loads((root/'multistrategy_experts_v1/00_cross_arguments.json').read_text())
    cases=[]
    for family in ('round','triangular'):
        for height in (.04,.08):
            for seed in (24001,24002):
                scene=shape_spec(family,height,.05,width=.1)
                for part in scene['parts']:
                    if part['kind']=='box':part['position'][1]-=.135
                    else:
                        for v in part['vertices']:v[1]-=.135
                scene['envelope'].update(center_y=-.135,y_min=-.185,y_max=-.085)
                scene_path=out/f'{family}_h{round(height*100)}_s{seed}.json';save(scene_path,scene)
                for method in ('rule','flat','hjepa','no_hierarchy','no_outcome'):
                    name='multistrategy_flat' if method=='flat' else 'multistrategy_hierarchy';level=1 if method=='flat' else 3
                    exp=root/'models'/name;identifier=f'{family}_h{round(height*100)}_s{seed}_{method}'
                    args=dict(base,seed=seed,height=height,depth=.05,near=.08,obstacle_width=.1,obstacle_spec=str(scene_path),duration=10.,
                        hjepa_checkpoint=str(exp/f'l{level}_seed42/last.pt'),hjepa_experiment=str(exp),
                        typed_outcome_probe=str(exp/'typed_outcome/typed_outcome.pt'))
                    path=out/(identifier+'_arguments.json');save(path,args)
                    cases.append(dict(id=identifier,family=family,height=height,seed=seed,method=method,arguments=str(path)))
    model_paths=[root/'models'/n/f'l{l}_seed42/last.pt' for n,l in [('multistrategy_hierarchy',3),('multistrategy_flat',1)]]
    model_paths += [root/'models'/n/'typed_outcome/typed_outcome.pt' for n in ('multistrategy_hierarchy','multistrategy_flat')]
    sources=[Path(__file__)]
    sources += [ROOT/'scripts/data/bruce'/n for n in ('run_typed_strategy_sim.py','typed_strategy_tasks.py','hjepa_typed_strategy.py','diagonal_detour_tasks.py','native_crossing_tasks.py','native_crossing_feedback.py','native_contact_constraints.py','native_wbc_private.py')]
    hashes={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in model_paths+sources}
    save(out/'protocol.json',dict(cases=cases,frozen_sha256=hashes,models_and_readouts_fit_without_test=True,
        domain='narrow10cm off-center obstacles;4/8cm heights;round/triangular withheld from adaptation',
        notes=['8cm experts have no qualified training success; do not claim feasibility','Only2 shared noise-seed clusters; no significance claim'],
        hardware_access=False,PPO_used=False))
    results=[];record('running40_frozen_joint_trials',completed=0,total=len(cases))
    def one(case):
        run=out/case['id'];log_path=out/(case['id']+'.log')
        with log_path.open('x') as log:
            result=subprocess.run([sys.executable,'scripts/data/bruce/run_typed_strategy_sim.py','--arguments',case['arguments'],
                '--out',str(run),'--method',case['method']],cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
        if not (run/'result.json').exists():return dict(case,success=False,outcome='software_error',process_returncode=result.returncode)
        classify_observed_guard(run,log_path);physical=load_run_result(run)
        return dict(case,run=str(run),success=physical['success'],outcome=physical['outcome'],strategy=physical.get('strategy'),
            process_returncode=result.returncode,metrics=physical.get('metrics'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for future in concurrent.futures.as_completed([pool.submit(one,case) for case in cases]):
            results.append(future.result());save(out/'progress.json',dict(completed=len(results),total=len(cases),results=results))
            record('running40_frozen_joint_trials',completed=len(results),total=len(cases))
    integrity=all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha for path,sha in hashes.items())
    save(out/'summary.json',dict(results=results,frozen_integrity_match=integrity,overall_project_complete=False))
    record('joint_physics_complete',completed=len(results),total=len(cases),frozen_integrity_match=integrity)


if __name__=='__main__':main()
