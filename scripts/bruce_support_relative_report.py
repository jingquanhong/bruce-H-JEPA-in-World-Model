"""Audit/export support-relative controller experiments, including failures."""
import argparse,hashlib,json,sys
from pathlib import Path
import h5py,numpy as np
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'
sys.path.insert(0,str(ROOT/'scripts/data/bruce'))
from export_native_crossing_hjepa import export


def prefix_checks(run,baseline,until,require_equal=True):
    with np.load(run/'trace.npz') as a,np.load(baseline/'trace.npz') as b:
        n=min(len(a['state']),len(b['state']))
        mask=a['state'][:n,0]<until-1e-8
        checks={k:bool(np.array_equal(a[k][:n][mask],b[k][:n][mask]))
                for k in ['state','sensor_packets','controller_proprio','truth_robot_state','tasks','motor_request']}
        changed=np.flatnonzero(np.any(a['motor_request'][:n]!=b['motor_request'][:n],axis=1))
        first=None if not len(changed) else float(a['state'][changed[0],0])
    with h5py.File(run/'causal_rgb.h5') as a,h5py.File(baseline/'causal_rgb.h5') as b:
        count=int(round(until/.02));x=a['pixels'][:count];y=b['pixels'][:count]
        checks['pre_action_RGB']=bool(np.array_equal(x,y))
        error=abs(x.astype('i2')-y.astype('i2'))
        rgb_error=dict(maximum=int(error.max()),mean=float(error.mean()))
    with np.load(run/'depth_observation.npz') as a,np.load(baseline/'depth_observation.npz') as b:
        for key in ['depth','intrinsics','world_from_cv']:
            checks['decision_'+key]=bool(np.array_equal(a[key],b[key]))
    equal=all(checks.values())
    # These studies use RuleSelector.observe (a no-op), never a visual JEPA.
    # Keep the strict RGB mismatch visible; it cannot be a causal control
    # input here. Depth, sensors, states and commands must match exactly.
    causal_equal=all(v for k,v in checks.items() if k!='pre_action_RGB')
    if require_equal and not causal_equal:raise ValueError('Unexpected causal pre-intervention difference '+str(checks))
    return dict(until_s=until,checks=checks,all_equal=equal,causal_control_prefix_equal=causal_equal,
                RGB_used_by_controller=False,unused_RGB_absolute_error=rgb_error,
                first_motor_command_difference_s=first)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['development','paired_development','confirmation','height_handoff','handoff_confirmation','contact_rejection'],required=True)
    stage=parser.parse_args().stage
    out=T/('observed_contact_terminal_development_v1' if stage=='contact_rejection' else f'support_relative_{stage}_v1')
    p=json.loads((out/'protocol.json').read_text())
    changed=[f for f,h in p['frozen_sha256'].items() if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h]
    if changed:raise ValueError('Frozen study code changed '+str(changed))
    cases=p['cases']
    rows=[]
    for c in cases:
        run=Path(c['run']);r=json.loads((run/'result.json').read_text())
        if r['outcome'] in ['software_error','interrupted']:raise ValueError('Incomplete physical sample')
        with np.load(run/'trace.npz') as z:
            force=float(abs(z['physics'][:,3]).max())
            max_speed=float(z['physics'][:,1].max())
        if force>1e-7:raise ValueError('Root actuation')
        if r['success'] and not r['strategy'].get('qualified_bypass'):raise ValueError('Not a qualified bypass')
        row=dict(c,method=c.get('method',r.get('experimental_terminal',{}).get('name','unknown')),
                 family=c.get('family',r['obstacle'].get('family','unknown')),seed=c.get('seed',r['arguments']['seed']),
                 success=r['success'],outcome=r['outcome'],time_s=r['time_s'],tilt=r['max_tilt_deg'],
                 root_force_peak=force,peak_motor_speed=max_speed,qualified_bypass=r['strategy'].get('qualified_bypass',False),
                 video=str(run/'execution.mp4'),collision=r['metrics']['obstacle_contact'])
        baseline=Path(c['baseline']) if c.get('baseline') else None
        if stage in ['paired_development','confirmation'] and c['method']=='support_relative':
            baseline=out/f"{c['family']}_narrow_s{c['seed']}_baseline"
        if baseline:
            old=json.loads((baseline/'result.json').read_text())
            row.update(baseline=str(baseline),baseline_success=old['success'],baseline_outcome=old['outcome'],
                       prefix=prefix_checks(run,baseline,4. if stage in ['contact_rejection','height_handoff'] else 3.5,
                                            require_equal=stage!='development'))
        if stage=='handoff_confirmation' and c['method']=='planned_height':
            intermediate=out/f"{c['family']}_narrow_s{c['seed']}_support_relative"
            old=json.loads((intermediate/'result.json').read_text())
            row.update(intermediate_success=old['success'],vertical_only_prefix=prefix_checks(run,intermediate,4.))
        rows.append(row)
    all_pairs=[r for r in rows if 'baseline_success' in r]
    pairs=[r for r in all_pairs if r['method']=='planned_height'] if stage=='handoff_confirmation' else all_pairs
    report=dict(stage=stage,role=p['role'],trials=len(rows),successes=sum(r['success'] for r in rows),
        pairs=len(pairs),paired_wins=sum(r['success'] and not r['baseline_success'] for r in pairs),
        paired_losses=sum(r['baseline_success'] and not r['success'] for r in pairs),
        baseline_successes=sum(r['baseline_success'] for r in pairs),candidate_successes=sum(r['success'] for r in pairs),
        families={f:dict(trials=sum(r.get('family')==f for r in rows),successes=sum(r['success'] for r in rows if r.get('family')==f)) for f in sorted({r.get('family','unknown') for r in rows})},
        source_integrity=True,root_actuation=False,learned_model_used=False,whole_project_complete=False,
        default_promoted=False,results=rows)
    report['methods']={method:dict(trials=sum(r.get('method')==method for r in rows),
        successes=sum(r['success'] for r in rows if r.get('method')==method),
        paired_wins=sum(r['success'] and not r['baseline_success'] for r in all_pairs if r.get('method')==method),
        paired_losses=sum(r['baseline_success'] and not r['success'] for r in all_pairs if r.get('method')==method))
        for method in sorted({r.get('method','unknown') for r in rows})}
    if stage=='handoff_confirmation':
        report['vertical_handoff_ablation']=dict(wins=sum(r['success'] and not r['intermediate_success'] for r in pairs),
            losses=sum(r['intermediate_success'] and not r['success'] for r in pairs),
            all_preterminal_control_prefixes_equal=all(r['vertical_only_prefix']['causal_control_prefix_equal'] for r in pairs))
    report['all_pair_prefixes_equal']=all(r['prefix']['all_equal'] for r in pairs)
    report['all_causal_control_prefixes_equal']=all(r['prefix']['causal_control_prefix_equal'] for r in pairs)
    seeds=sorted({r.get('seed') for r in pairs if r.get('seed') is not None})
    report['noise_cluster_effects']={str(seed):dict(
        conditions=sum(r.get('seed')==seed for r in pairs),
        wins=sum(r['success'] and not r['baseline_success'] for r in pairs if r.get('seed')==seed),
        losses=sum(r['baseline_success'] and not r['success'] for r in pairs if r.get('seed')==seed)) for seed in seeds}
    report['independent_noise_clusters']=len(seeds)
    report['statistically_established_superiority']=False
    if stage in ['development','paired_development']:
        report['development_acceptance_met']=report['all_causal_control_prefixes_equal'] and report['paired_wins']>=1 and report['paired_losses']==0
    dataset=T/'dataset'/f'evaluation_{out.name}.h5'
    if not dataset.exists():export([Path(r['run']) for r in rows],dataset,allowed_strategies=('cross','bypass'))
    card=json.loads(dataset.with_suffix('.json').read_text());card.update(partition='evaluation_only_do_not_train',
        fitting_allowed=False,study_role=p['role'],protocol=str(out/'protocol.json'),controller_development=True,
        learned_model_used=False)
    dataset.with_suffix('.json').write_text(json.dumps(card,indent=2)+'\n')
    report.update(dataset=str(dataset),dataset_frames=card['frames'])
    (out/'statistics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['results','families']},ensure_ascii=False))


if __name__=='__main__':main()
