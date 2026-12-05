"""Audit and export the completed2+8posthoc runs without erasing prior results."""
import collections,hashlib,json,sys
from pathlib import Path
import h5py,numpy as np
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'
sys.path.insert(0,str(ROOT/'scripts/data/bruce'))
from export_native_crossing_hjepa import export


def compare_prefix(one,two):
    checks={}
    with np.load(one/'trace.npz') as a,np.load(two/'trace.npz') as b:
        for key in ('state','controller_proprio','truth_robot_state','tasks','motor_request'):
            checks[key]=bool(np.array_equal(a[key][:1450],b[key][:1450]))
    with h5py.File(one/'causal_rgb.h5') as a,h5py.File(two/'causal_rgb.h5') as b:
        checks['preaction_RGB']=bool(np.array_equal(a['pixels'][:146],b['pixels'][:146]))
    if not all(checks.values()):raise ValueError('Unequal decision prefixes '+str(checks))
    return checks


def main():
    for suite,dataset in [('skill_block_shape_counterfactual_v1','evaluation_skill_block_counterfactual_2'),
                          ('canonical_skill_shape_ablation_v1','evaluation_canonical_skill_ablation_8')]:
        out=T/suite;p=json.loads((out/'protocol.json').read_text());s=json.loads((out/'summary.json').read_text())
        changed=[path for path,h in p['frozen_sha256'].items() if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=h]
        if changed or not s['source_integrity']:raise ValueError('Frozen source integrity failed '+str(changed))
        rows=[]
        for row in s['results']:
            run=Path(row['run']);r=json.loads((run/'result.json').read_text());d=json.loads((run/'typed_strategy_decision.json').read_text())
            if r['outcome'] in ('software_error','interrupted'):raise ValueError('Not a physical failure')
            with np.load(run/'trace.npz') as trace:force=float(abs(trace['physics'][:,3]).max())
            if force>1e-7:raise ValueError('External base support')
            strategy=d['selected']
            if strategy=='bypass' and r['success'] and not r['strategy'].get('qualified_bypass'):raise ValueError('False bypass')
            baseline=Path(row['baseline']);old=json.loads((baseline/'result.json').read_text())
            old_d=json.loads((baseline/'typed_strategy_decision.json').read_text())
            prefix=compare_prefix(run,baseline);same=True
            with np.load(run/'trace.npz') as a,np.load(baseline/'trace.npz') as b:
                for key in ('state','tasks','motor_request','applied_motor_torque'):same &= bool(np.array_equal(a[key],b[key]))
            rows.append(dict(row,strategy=strategy,baseline_success=old['success'],baseline_strategy=old_d['selected'],
                same_prefix=prefix,full_trajectory_same_as_baseline=same,root_force_peak=force,
                qualified_bypass=r['strategy'].get('qualified_bypass',False),video=str(run/'execution.mp4')))
        methods={}
        for row in rows:
            value=methods.setdefault(row['method'],dict(trials=0,successes=0,strategies=collections.Counter(),wins=0,losses=0))
            value['trials']+=1;value['successes']+=row['success'];value['strategies'][row['strategy']]+=1
            value['wins']+=bool(row['success'] and not row['baseline_success']);value['losses']+=bool(row['baseline_success'] and not row['success'])
        report=dict(role=p['role'],methods=methods,results=rows,source_integrity=True,all_prefixes_equal=True,
            all_root_forces_zero=True,independent_new_conditions=False,default_promoted=False,whole_project_complete=False)
        (out/'statistics.json').write_text(json.dumps(report,indent=2)+'\n')
        path=T/f'dataset/{dataset}.h5'
        if not path.exists():export([Path(r['run']) for r in rows],path,allowed_strategies=('cross','bypass'))
        card=json.loads(path.with_suffix('.json').read_text());card.update(partition='evaluation_only_do_not_train',
            study_role=p['role'],protocol=str(out/'protocol.json'),fitting_allowed=False,independent_new_conditions=False)
        path.with_suffix('.json').write_text(json.dumps(card,indent=2)+'\n')
        print(json.dumps(dict(suite=suite,methods=methods,frames=card['frames'])))


if __name__=='__main__':main()
