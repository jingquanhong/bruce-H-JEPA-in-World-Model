"""Audit all paired exploratory runs, export both labels and preserve failures."""
import collections
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import h5py
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'output/bruce_hjepa_thesis_20261204'
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
from export_native_crossing_hjepa import export


def main():
    out=T/'skill_block_shape_exploration_v1';summary=json.loads((out/'summary.json').read_text());protocol=json.loads((out/'protocol.json').read_text())
    changed=[p for p,value in protocol['frozen_sha256'].items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=value]
    if changed or not summary['source_integrity']:raise ValueError('Frozen exploratory inputs changed')
    rows=[];methods={};groups=collections.defaultdict(list)
    for row in summary['results']:
        run=Path(row['run']);r=json.loads((run/'result.json').read_text());decision=json.loads((run/'typed_strategy_decision.json').read_text())
        if r['outcome'] in ('software_error','interrupted'):raise ValueError('Software errors are not physical failure samples')
        with np.load(run/'trace.npz') as trace:
            root_force=float(abs(trace['physics'][:,3]).max())
        if root_force>1e-7:raise ValueError('Supported motion cannot count')
        if r['success'] and decision['selected']=='bypass' and not r['strategy'].get('qualified_bypass'):raise ValueError('False bypass')
        new=dict(row,strategy=decision['selected'],selected_by_model=decision.get('selected_by_model',False),
            requested_model=(row['method']!='height_rule'),model_horizon_s=decision.get('forecast_horizon_s'),
            reference_retained=decision.get('existing_reference_retained',False),
            qualified_bypass=r['strategy'].get('qualified_bypass',False),root_force_peak=root_force,
            motor_speed_peak=r['metrics']['max_motor_speed_rad_s'],tilt_peak=r['max_tilt_deg'],
            absent_contact_over1N=r.get('contact_force_audit',{}).get('absent_contact_points_with_over_1N_requested'),
            video=str(run/'execution.mp4'),strategy_wall_s=decision.get('wall_s'))
        rows.append(new);groups[row['parent']].append(new)
        method=methods.setdefault(row['method'],dict(trials=0,successes=0,strategies=collections.Counter(),outcomes=collections.Counter(),model_selections=0,reference_retained=0))
        method['trials']+=1;method['successes']+=r['success'];method['strategies'][new['strategy']]+=1;method['outcomes'][r['outcome']]+=1
        method['model_selections']+=new['selected_by_model'];method['reference_retained']+=new['reference_retained']
    prefixes=[];pairs=[]
    for parent,members in groups.items():
        checks={};reference=Path(members[0]['run'])
        with np.load(reference/'trace.npz') as ref:
            for key in ('state','controller_proprio','truth_robot_state','tasks','motor_request'):
                checks[key]=all(np.array_equal(ref[key][:1450],np.load(Path(other['run'])/'trace.npz')[key][:1450]) for other in members[1:])
        with h5py.File(reference/'causal_rgb.h5') as ref:
            checks['preaction_RGB_through_decision']=True
            for other in members[1:]:
                with h5py.File(Path(other['run'])/'causal_rgb.h5') as camera:
                    checks['preaction_RGB_through_decision'] &= bool(np.array_equal(ref['pixels'][:146],camera['pixels'][:146]))
        if not all(checks.values()):raise ValueError('Unequal decision history: '+parent+str(checks))
        prefixes.append(dict(parent=parent,checks=checks,passed=True))
        by={r['method']:r for r in members}
        for baseline in ('height_rule','flat'):
            a,c=by['hierarchy'],by[baseline]
            identical=True
            for key in ('state','tasks','motor_request','applied_motor_torque'):
                with np.load(Path(a['run'])/'trace.npz') as one,np.load(Path(c['run'])/'trace.npz') as two:
                    identical &= bool(np.array_equal(one[key],two[key]))
            pairs.append(dict(parent=parent,baseline=baseline,H_success=a['success'],baseline_success=c['success'],
                H_strategy=a['strategy'],baseline_strategy=c['strategy'],whole_trajectory_identical=identical,
                outcome='H_win' if a['success'] and not c['success'] else 'H_loss' if c['success'] and not a['success'] else 'tie'))
    for name,m in methods.items():
        for dimension in ('layout','family'):
            m['by_'+dimension]={value:dict(trials=sum(r['method']==name and r[dimension]==value for r in rows),
                successes=sum(r['success'] for r in rows if r['method']==name and r[dimension]==value)) for value in sorted({r[dimension] for r in rows})}
    paired={name:dict(collections.Counter(p['outcome'] for p in pairs if p['baseline']==name)) for name in ('height_rule','flat')}
    report=dict(role=protocol['role'],methods=methods,paired=paired,results=rows,prefix=prefixes,pairs=pairs,
        prefix_all_passed=True,frozen_integrity_match=True,all_base_forces_zero=True,
        precision_gate_still_failed=True,default_promoted=False,independent_noise_seed_clusters=2,
        high_level_decisions_per_trial=1,high_level_mpc=False,whole_project_complete=False)
    (out/'statistics.json').write_text(json.dumps(report,indent=2)+'\n')
    path=T/'dataset/evaluation_skill_block_shape_exploration_24.h5'
    if not path.exists():
        export([Path(r['run']) for r in rows],path,allowed_strategies=('cross','bypass'))
        card=json.loads(path.with_suffix('.json').read_text());card.update(partition='evaluation_only_do_not_train',
            study_role=protocol['role'],protocol=str(out/'protocol.json'),fitting_allowed=False,precision_gate_qualification=False)
        path.with_suffix('.json').write_text(json.dumps(card,indent=2)+'\n')
    subprocess.run([sys.executable,str(ROOT/'scripts/bruce_research_inventory.py')],cwd=ROOT,check=True)
    print(json.dumps(dict(methods=methods,paired=paired),indent=2))


if __name__=='__main__':main()
