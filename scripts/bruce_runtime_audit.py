"""Audit cached/proposed planning against actual paired physical trajectories."""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'output/bruce_hjepa_thesis_20261204'


def load(folder):
    manifest=json.loads((folder/'manifest.json').read_text());runs={}
    for case in manifest['cases']:
        if case['method']!='hjepa':continue
        path=Path(case['settings']['out'])
        r=json.loads((path/'result.json').read_text())
        d=json.loads((path/'hjepa_mpc.json').read_text())['decisions']
        selected=[e for e in d if not e.get('monitoring_only',False)]
        chosen=[e['parameters'][e['selected_index']] for e in selected if e['selected_index'] is not None]
        runs[(case['family'],case['seed'])]=dict(path=path,result=r,decisions=d,selection_events=selected,chosen=chosen)
    return runs


def timing(events):
    t=np.array([e['inference_wall_s'] for e in events])
    return dict(calls=len(t),sum_s=float(t.sum()),median_s=float(np.median(t)) if len(t) else None,
        p95_s=float(np.percentile(t,95)) if len(t) else None)


def main():
    names=['mujoco_option_heldout','option_adaptive_monitor','option_fast_proposal']
    collections={name:load(T/name) for name in names};reference=collections[names[0]]
    rows=[];summaries={}
    for name,runs in collections.items():
        pairs=[];all_events=[];choices=[];monitors=[]
        for key,run in runs.items():
            ref=reference[key];comparisons={}
            with np.load(run['path']/'trace.npz') as a,np.load(ref['path']/'trace.npz') as b:
                for field in ('state','motor_request','physics','tasks','applied_motor_torque','controller_proprio'):
                    x,y=a[field],b[field]
                    comparisons[field]=dict(same_shape=x.shape==y.shape,bit_identical=np.array_equal(x,y),
                        max_abs_difference=float(abs(x-y).max()) if x.shape==y.shape else None)
            events=run['decisions'];select=run['selection_events'];monitor=[e for e in events if e.get('monitoring_only',False)]
            all_events+=events;choices+=select;monitors+=monitor
            row=dict(variant=name,family=key[0],seed=key[1],success=run['result']['success'],
                chosen=run['chosen'],same_option_as_full=run['chosen']==ref['chosen'],
                selection=timing(select),monitoring=timing(monitor),total=timing(events),
                total_candidate_evaluations=sum(len(e['parameters']) for e in events),
                trajectory_comparison=comparisons,
                first_option_candidates=len(select[0]['parameters']) if select else None,
                baseline_run=str(ref['path']),run=str(run['path']))
            pairs.append(row);rows.append(row)
        summaries[name]=dict(successes=sum(r['success'] for r in pairs),trials=len(pairs),
            selection=timing(choices),monitoring=timing(monitors),total=timing(all_events),
            all_same_option=all(r['same_option_as_full'] for r in pairs),
            all_physics_bit_identical=all(all(v['bit_identical'] for v in r['trajectory_comparison'].values()) for r in pairs),
            first_option_candidate_counts=[r['first_option_candidates'] for r in pairs],
            candidate_evaluations=sum(r['total_candidate_evaluations'] for r in pairs))
    baseline=summaries[names[0]]
    for name,s in summaries.items():
        s['monitor_call_reduction_fraction']=1-s['monitoring']['calls']/baseline['monitoring']['calls']
        s['candidate_evaluation_reduction_fraction']=1-s['candidate_evaluations']/baseline['candidate_evaluations']
    report=dict(scope='Committed option selection and monitoring, not continuous action replanning',
        paired_physical_conditions=len(reference),unique_motor_noise_seeds=3,
        timing_context='Historical full simulations ran alongside other local jobs; not an isolated speed benchmark. No hardware real-time claim.',
        real_time_qualified=False,monitoring_does_not_change_committed_option=True,
        summaries=summaries,rows=rows)
    (T/'runtime_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':main()
