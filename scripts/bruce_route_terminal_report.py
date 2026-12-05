"""Audit both fresh route selections and rejected terminal controller variant."""
import collections,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
from bruce_skill_followup_report import compare_prefix
from export_native_crossing_hjepa import export


def main():
    for suite,dataset in [('route_geometry_fresh_v1','evaluation_route_geometry_fresh_8'),
                          ('terminal_capture_ablation_v1','evaluation_terminal_capture_ablation_4')]:
        out=T/suite;s=json.loads((out/'summary.json').read_text());p=json.loads((out/'protocol.json').read_text())
        if not s['source_integrity'] or any(hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h for f,h in p['frozen_sha256'].items()):raise ValueError('Source changed')
        rows=[]
        for c in s['results']:
            run=Path(c['run']);r=json.loads((run/'result.json').read_text());d=json.loads((run/'typed_strategy_decision.json').read_text())
            if r['outcome'] in ('software_error','interrupted'):raise ValueError('Not a physical sample')
            if d['selected']!='bypass':raise ValueError('Unexpected strategy; audit separately')
            if r['success'] and not r['strategy'].get('qualified_bypass'):raise ValueError('False bypass')
            with np.load(run/'trace.npz') as z:
                force=float(abs(z['physics'][:,3]).max())
                crossed_before_stop=bool((z['physics'][-1,7:9]>r['metrics']['required_foot_rear_x_m']).all())
            if force>1e-7:raise ValueError('External base support')
            row=dict(c,strategy=d['selected'],qualified_bypass=r['strategy'].get('qualified_bypass',False),
                full_soles_past_far_at_end=crossed_before_stop,root_force_peak=force,tilt_peak=r['max_tilt_deg'],
                collision=r['metrics']['obstacle_contact'],video=str(run/'execution.mp4'))
            if c.get('baseline'):
                baseline=Path(c['baseline']);row['same_prelift_prefix']=compare_prefix(run,baseline)
                with np.load(run/'trace.npz') as a,np.load(baseline/'trace.npz') as b:
                    checks={key:bool(np.array_equal(a[key][:2000],b[key][:2000])) for key in ('state','tasks','motor_request')}
                if not all(checks.values()):raise ValueError('Terminal-only variant changed preterminal trajectory')
                row['same_preterminal_4s_prefix']=checks
                row['baseline_success']=json.loads((baseline/'result.json').read_text())['success']
            rows.append(row)
        families={f:dict(trials=sum(r['family']==f for r in rows),successes=sum(r['success'] for r in rows if r['family']==f)) for f in sorted({r['family'] for r in rows})}
        report=dict(role=p['role'],trials=len(rows),successes=sum(r['success'] for r in rows),families=families,results=rows,
            outcomes=dict(collections.Counter(r['outcome'] for r in rows)),source_integrity=True,all_base_forces_zero=True,
            learned_model_used=False,not_HJEPA_success_claim=True,default_promoted=False,whole_project_complete=False)
        if c.get('baseline'):
            report.update(paired_wins=sum(r['success'] and not r['baseline_success'] for r in rows),paired_losses=sum(r['baseline_success'] and not r['success'] for r in rows))
        (out/'statistics.json').write_text(json.dumps(report,indent=2)+'\n')
        path=T/f'dataset/{dataset}.h5'
        if not path.exists():export([Path(r['run']) for r in rows],path,allowed_strategies=('cross','bypass'))
        card=json.loads(path.with_suffix('.json').read_text());card.update(partition='evaluation_only_do_not_train',
            study_role=p['role'],protocol=str(out/'protocol.json'),fitting_allowed=False)
        path.with_suffix('.json').write_text(json.dumps(card,indent=2)+'\n')
        print(json.dumps({k:report[k] for k in ('role','trials','successes','outcomes')}))


if __name__=='__main__':main()
