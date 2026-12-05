"""Resume a predeclared physics manifest, preserving all interrupted attempts."""
import argparse,json,os,subprocess,time,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path)
    p.add_argument('--jobs',type=int,default=2,choices=(1,2));p.add_argument('--contact-time',type=float)
    p.add_argument('--runner',type=Path,default=ROOT/'scripts/data/bruce/run_native_reference_sim.py')
    a=p.parse_args();manifest=json.loads((a.folder/'manifest.json').read_text())
    audit=dict(resumed_unix=time.time(),pid=os.getpid(),preserves_finished=True,partial_attempts=[])
    pending=[];results=[]
    for case in manifest['cases']:
        run=Path(case['settings']['out']);result=run/'result.json'
        if result.exists() and json.loads(result.read_text())['outcome'] not in ('software_error','interrupted'):
            actual=json.loads((run/'arguments.json').read_text())
            mismatches={k:dict(declared=v,executed=actual.get(k)) for k,v in case['settings'].items() if actual.get(k)!=v}
            if mismatches:raise ValueError(f"Completed result/config mismatch for {case['id']}: {mismatches}; use a new output directory")
            continue
        if run.exists():
            attempts=a.folder/'interrupted_attempts';attempts.mkdir(exist_ok=True)
            dest=attempts/f"{case['id']}_{time.time_ns()}";shutil.move(str(run),str(dest))
            log=a.folder/(case['id']+'.log')
            if log.exists():shutil.move(str(log),str(dest/'outer.log'))
            audit['partial_attempts'].append(dict(id=case['id'],preserved_as=str(dest)))
        pending.append(case)
    (a.folder/f'resume_{time.time_ns()}.json').write_text(json.dumps(audit,indent=2))
    def one(case):
        command=['/home/user/miniconda3/envs/nudt/bin/python',str(a.runner.resolve())]
        for k,v in case['settings'].items():
            if v is None:continue
            if isinstance(v,bool):
                if v:command.append('--'+k.replace('_','-'))
            else:command.extend(['--'+k.replace('_','-'),str(v)])
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        env['PYTHONPATH']=str(ROOT/'scripts/data/bruce')+os.pathsep+str(ROOT/'scripts')+os.pathsep+env.get('PYTHONPATH','')
        if a.contact_time is not None:env['BRUCE_MUJOCO_CONTACT_TIME']=str(a.contact_time)
        with (a.folder/(case['id']+'.log')).open('x') as f:r=subprocess.run(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        print(case['id'],r.returncode,flush=True)
        if r.returncode:raise RuntimeError(f"Software failure in {case['id']}; retained log")
    with ThreadPoolExecutor(a.jobs) as pool:list(pool.map(one,pending))
    for case in manifest['cases']:
        run=Path(case['settings']['out']);result=json.loads((run/'result.json').read_text())
        results.append(dict(id=case['id'],family=case['family'],method=case['method'],run=str(run),returncode=0,
            success=result['success'],outcome=result['outcome'],geometry_input=result.get('geometry_input'),metrics=result['metrics']))
    manifest.update(status='finished',results=results)
    (a.folder/'summary.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':main()
