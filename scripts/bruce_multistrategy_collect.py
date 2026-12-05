"""Paired analytic crossing/bypass experts, complete episodes and grouped splits.

No PPO or hardware. All cases are declared before physics; test families remain
excluded from fitting. This is a bounded narrow/off-center bypass experiment.
"""
import argparse,concurrent.futures,hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/data/bruce'))
from obstacle_shapes import shape_spec
from evaluation_labels import classify_observed_guard,load_run_result


def save(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')


def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    base=json.loads((ROOT/'output/bruce_hjepa_thesis_20261204/bypass_route_release_height_arguments.json').read_text())
    conditions=[dict(split='train',family='box',height=h,seed=s) for s in (21001,21002,21003) for h in (.04,.06,.08)]
    conditions += [dict(split='val',family='box',height=h,seed=21004) for h in (.04,.08)]
    conditions += [dict(split='test',family=f,height=h,seed=s) for f in ('round','triangular') for s in (23001,23002) for h in (.04,.08)]
    cases=[]
    for group,c in enumerate(conditions):
        spec=shape_spec(c['family'],c['height'],.05,width=.10)
        offset=-.135
        for part in spec['parts']:
            if part['kind']=='box':part['position'][1]+=offset
            else:
                for vertex in part['vertices']:vertex[1]+=offset
        spec['envelope'].update(center_y=offset,y_min=offset-.05,y_max=offset+.05)
        scene=out/f'scene_{group:02d}.json';save(scene,spec)
        for strategy in ('cross','bypass'):
            case=dict(c,group=f"{c['split']}_{c['family']}_h{round(c['height']*100)}_s{c['seed']}",strategy=strategy)
            case['id']=f'{group:02d}_{strategy}'
            args=dict(base,height=c['height'],depth=.05,near=.08,obstacle_width=.1,obstacle_spec=str(scene.resolve()),
                seed=c['seed'],out=str((out/case['id']).resolve()),strategy='cross')
            save(out/(case['id']+'_arguments.json'),args);case['arguments']=str((out/(case['id']+'_arguments.json')).resolve())
            cases.append(case)
    paths=sorted((ROOT/'scripts/data/bruce').glob('*.py'))+[Path(__file__)]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    save(out/'protocol.json',dict(cases=cases,source_sha256=hashes,split_unit='whole paired initial condition',
        test_split_families_not_used_for_fitting=['round','triangular'],hardware_access=False,PPO_used=False,
        scope='10cm wide off-center obstacles only; does not validate bypass of centered50cm beam',
        success='full body passage +3sec standing; bypass additionally requires1ms horizontal full-sole route audit'))


def execute(out,jobs):
    protocol=json.loads((out/'protocol.json').read_text())
    for path,sha in protocol['source_sha256'].items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=sha:raise ValueError('Frozen collection source changed: '+path)
    completed=[]
    def one(case):
        run=out/case['id'];log=out/(case['id']+'.log')
        if run.exists():raise FileExistsError(run)
        script='run_native_detour_sim.py' if case['strategy']=='bypass' else 'run_native_crossing_arguments.py'
        command=[sys.executable,str(ROOT/'scripts/data/bruce'/script),'--arguments',case['arguments'],'--out',str(run)]
        if case['strategy']=='bypass':command+=['--task-mode','diagonal']
        with log.open('x') as stream:
            process=subprocess.run(command,cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdout=stream,stderr=subprocess.STDOUT)
        if not (run/'result.json').exists():return dict(case,process_returncode=process.returncode,outcome='software_error',success=False)
        classify_observed_guard(run,log);result=load_run_result(run)
        return dict(case,run=str(run.resolve()),process_returncode=process.returncode,outcome=result['outcome'],success=result['success'],
            qualified_bypass=result.get('strategy',{}).get('qualified_bypass'),metrics=result.get('metrics'),
            source_files_match_start=all(result.get('source_sha256',{}).get(str(ROOT/path),sha)==sha for path,sha in protocol['source_sha256'].items()))
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futures=[pool.submit(one,c) for c in protocol['cases']]
        for future in concurrent.futures.as_completed(futures):
            completed.append(future.result());save(out/'progress.json',dict(completed=len(completed),total=len(futures),results=sorted(completed,key=lambda c:c['id'])))
            print(json.dumps({k:completed[-1].get(k) for k in ('id','split','outcome','success')},ensure_ascii=False),flush=True)
    save(out/'summary.json',dict(protocol=protocol,results=sorted(completed,key=lambda c:c['id'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--jobs',type=int,choices=(1,2),default=2)
    p.add_argument('--prepare-only',action='store_true');a=p.parse_args()
    prepare(a.out)
    if not a.prepare_only:execute(a.out,a.jobs)
