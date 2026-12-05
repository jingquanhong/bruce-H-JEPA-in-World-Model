"""Post-hoc matched-condition analytic ablation; not a new untouched test."""
import argparse,concurrent.futures,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve()
    suite=root/'typed_multistrategy_frozen_v1';deadline=time.monotonic()+7200
    while not (suite/'summary.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('Joint trial not completed')
        time.sleep(10)
    protocol=json.loads((suite/'protocol.json').read_text());cases=[c for c in protocol['cases'] if c['method']=='hjepa']
    out=root/'typed_effort_only_ablation';out.mkdir(exist_ok=False)
    (out/'protocol.json').write_text(json.dumps(dict(cases=cases,role='post-hoc matched-condition ablation; not fresh OOD test',
        world_model_loaded=False,outcome_head_loaded=False,parameters_tuned=False),indent=2)+'\n')
    def one(case):
        run=out/case['id'];log_path=out/(case['id']+'.log')
        with log_path.open('x') as log:
            process=subprocess.run([sys.executable,'scripts/data/bruce/run_effort_strategy_sim.py','--arguments',case['arguments'],
                '--out',str(run),'--method','rule'],cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
        if not (run/'result.json').exists():return dict(case,outcome='software_error',process_returncode=process.returncode)
        result=json.loads((run/'result.json').read_text())
        reference=suite/case['id'];eq={}
        with np.load(reference/'trace.npz') as lhs,np.load(run/'trace.npz') as rhs:
            eq={key:bool(np.array_equal(lhs[key],rhs[key])) for key in ('state','motor_request','tasks','applied_motor_torque')}
        return dict(case,run=str(run),outcome=result['outcome'],success=result['success'],strategy=result['strategy']['type'],
            complete_hjepa_trajectory_bit_identical=all(eq.values()),trajectory_checks=eq)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(one,cases))
    report=dict(results=results,trials=len(results),successes=sum(r.get('success',False) for r in results),
        identical_hjepa_trajectories=sum(r.get('complete_hjepa_trajectory_bit_identical',False) for r in results),
        software_failures=[r['id'] for r in results if r['outcome']=='software_error'],
        interpretation='If trajectories match, observed decisions/successes do not establish added value from the world model',
        role='post-hoc matched-condition ablation; no claim of a new untouched test')
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='results'}),flush=True)


if __name__=='__main__':main()
