"""Two predeclared live simulation replays of the frozen supervised selector."""
import argparse,concurrent.futures,hashlib,json,os,subprocess,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'
PYTHON='/home/user/miniconda3/envs/nudt/bin/python'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve()
    if not out.is_relative_to(ROOT):raise ValueError('Workspace output required')
    protocol=json.loads((T/'late_outcome_live_protocol.json').read_text());worker=ROOT/'scripts/data/bruce/run_late_learned_strategy_sim.py'
    if hashlib.sha256(worker.read_bytes()).hexdigest()!=protocol['source_sha256']:raise ValueError('Live worker changed after declaration')
    pipeline=T/'late_outcome_frozen_v1';deadline=time.monotonic()+2400
    while True:
        status=json.loads((pipeline/'status.json').read_text())
        if status['stage']=='complete_bounded_readout_experiment':break
        if time.monotonic()>deadline:raise TimeoutError('Readout experiment not complete; preserve data and inspect pipeline')
        time.sleep(5)
    head=pipeline/'late_outcome_readouts.pt';sha=hashlib.sha256(head.read_bytes()).hexdigest()
    if sha!=status['head_sha256']:raise ValueError('Frozen head integrity failed')
    bank=json.loads((pipeline/'protocol.json').read_text());comparison=json.loads((pipeline/'test_comparison.json').read_text())
    out.mkdir(exist_ok=False)
    def one(case):
        parent=f"{case['family']}_h{round(case['height']*100):02d}_s{case['seed']}"
        fixture=next(c for c in bank['stages']['test'] if c['parent']==parent and c['strategy']=='cross')
        values=json.loads(Path(fixture['arguments']).read_text());run=out/parent
        values.update(out=str(run),late_outcome_readout=str(head));values.pop('typed_force_strategy',None)
        args=out/(parent+'_arguments.json');args.write_text(json.dumps(values,indent=2)+'\n')
        with (out/(parent+'.log')).open('x') as log:
            process=subprocess.run([PYTHON,str(worker),'--arguments',str(args),'--out',str(run),'--method','hjepa'],cwd=ROOT,
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
        r=json.loads((run/'result.json').read_text()) if (run/'result.json').exists() else dict(success=False,outcome='software_error')
        if r['outcome'] in ('software_error','interrupted'):raise ValueError('Software failure in live replay: '+parent)
        decision=json.loads((run/'typed_strategy_decision.json').read_text());expected=next(c for c in comparison['methods']['hierarchy']['selections'] if c['parent']==parent)
        with np.load(run/'trace.npz') as actual,np.load(Path(expected['run'])/'trace.npz') as recorded:
            equivalence={k:np.array_equal(actual[k],recorded[k]) for k in ('state','tasks','motor_request','applied_motor_torque')}
        row=dict(case,run=str(run),method='live_supervised_hierarchy_model',success=r['success'],outcome=r['outcome'],
            returncode=process.returncode,selected=decision['selected'],bank_selected=expected['strategy'],
            bank_equivalence=equivalence,head_sha256=sha,readout_sha256_matches=decision['readout_sha256']==sha,
            same_choice=decision['selected']==expected['strategy'],bank_is_counterfactual_not_live=True,
            video=str(run/'execution.mp4'))
        print(json.dumps(row),flush=True);return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(one,protocol['cases']))
    report=dict(results=rows,protocol=protocol,head_sha256=sha,all_choices_match=all(r['same_choice'] for r in rows),
        all_full_trajectories_match=all(all(r['bank_equivalence'].values()) for r in rows),
        success_trials=sum(r['success'] for r in rows),trials=len(rows),hardware=False,model_updated=False,
        scope='Functional live simulation verification on2 declared cases; not independent generalization trials')
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    import sys
    sys.path.insert(0,str(ROOT/'scripts/data/bruce'))
    from export_native_crossing_hjepa import export
    data=T/'dataset/evaluation_late_outcome_live_2.h5';export([Path(r['run']) for r in rows],data,allowed_strategies=('cross','bypass'))
    card=data.with_suffix('.json');meta=json.loads(card.read_text());meta.update(partition='evaluation_only_do_not_train; exact live replays of2 bank conditions; not independent parents')
    card.write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':main()
