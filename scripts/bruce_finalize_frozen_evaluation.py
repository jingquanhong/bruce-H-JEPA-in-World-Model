"""Bounded follow-on reporting/archive for the two declared offline batches."""
import argparse,datetime,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'
PYTHON='/home/user/miniconda3/envs/nudt/bin/python'


def run(script,*args):
    subprocess.run([PYTHON,str(ROOT/'scripts'/script),*map(str,args)],cwd=ROOT,check=True)


def runtime_comparison():
    main=json.loads((T/'fresh_shape_frozen_expanded/manifest.json').read_text())
    extra=json.loads((T/'fresh_shape_runtime_ablation/manifest.json').read_text())
    cases=[c for c in main['cases'] if c['method']=='hjepa' and c['height']==.04]+extra['cases']
    folder=T/'fresh_runtime_comparison';folder.mkdir(exist_ok=True)
    # References to existing physical executions, not new or duplicate runs.
    (folder/'manifest.json').write_text(json.dumps(dict(suite='fresh_runtime_comparison',cases=cases,
        status='finished',reserved_final_test=False,posthoc_ablation=True,physical_runs_reused=True),indent=2)+'\n')
    run('bruce_thesis_report.py',folder)
    grouped={}
    for case in cases:grouped.setdefault((case['family'],case['seed']),{})[case['method']]=case
    comparisons=[]
    for condition,group in grouped.items():
        base=group['hjepa'];base_run=Path(base['settings']['out'])
        with np.load(base_run/'trace.npz') as f:baseline={k:f[k].copy() for k in ('state','motor_request','tasks','applied_motor_torque')}
        for method in ('hjepa_adaptive','hjepa_fast'):
            case=group[method];run_path=Path(case['settings']['out']);differences={}
            with np.load(run_path/'trace.npz') as f:
                for key,reference in baseline.items():
                    differences[key]=float(np.max(abs(reference-f[key]))) if reference.shape==f[key].shape else None
            def calls(path):
                events=json.loads((path/'hjepa_mpc.json').read_text())['decisions']
                return dict(selection=sum(not e['monitoring_only'] for e in events),monitoring=sum(e['monitoring_only'] for e in events))
            comparisons.append(dict(family=condition[0],seed=condition[1],method=method,
                complete_trajectory_bit_identical=all(d==0. for d in differences.values()),
                max_absolute_differences=differences,baseline_calls=calls(base_run),variant_calls=calls(run_path)))
    (folder/'runtime_equivalence.json').write_text(json.dumps(dict(comparisons=comparisons,
        timing_limit='Batch wall clocks share a loaded host; call counts and trajectory equality are valid, raw wall times do not establish speedup',
        hardware_qualified=False),indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--timeout-s',type=float,default=10800);a=p.parse_args()
    start=time.monotonic();names=['fresh_shape_frozen_expanded','fresh_shape_runtime_ablation']
    status=T/'frozen_evaluation_finalize_status.json'
    while True:
        finished=[]
        for name in names:
            f=T/name/'summary.json'
            if f.exists() and json.loads(f.read_text()).get('status')=='finished':finished.append(name)
        status.write_text(json.dumps(dict(status='waiting_for_declared_batches',finished=finished,
            elapsed_s=time.monotonic()-start,hardware_access=False),indent=2)+'\n')
        if len(finished)==len(names):break
        if time.monotonic()-start>a.timeout_s:raise TimeoutError('Declared batch did not finish within bounded reporting wait')
        time.sleep(10)
    for name,card in zip(names,['evaluation_fresh_shapes_225','evaluation_fresh_runtime_30']):
        folder=T/name
        summary=json.loads((folder/'summary.json').read_text())
        if any(r['returncode'] for r in summary['results']):raise RuntimeError('Software failures must be fixed before evaluation is finalized')
        run('bruce_thesis_report.py',folder)
        run('bruce_online_forecast_report.py',folder)
        output=T/'dataset'/f'{card}.h5'
        if not output.exists():run('bruce_export_evaluation.py','--suite',folder,'--out',output)
    runtime_comparison()
    run('bruce_research_inventory.py');run('bruce_research_report.py')
    status.write_text(json.dumps(dict(status='evaluation_and_archives_complete',finished=names,
        updated_at=datetime.datetime.now().astimezone().isoformat(),overall_project_complete=False,
        remaining='Autonomous bypass and combined typed multi-strategy validation; see project_status.json',
        hardware_access=False),indent=2)+'\n')
    print('Frozen evaluation archives complete; overall project remains active.',flush=True)


if __name__=='__main__':main()
