"""Report frozen landing-MPC trials and separately labeled control ablations."""
import argparse,collections,hashlib,json,sys
from pathlib import Path
import h5py,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
from export_native_crossing_hjepa import export
from bruce_geometry_decoder import decode_geometry,constant_velocity_geometry
from bruce_late_forecast_report import physical_targets


def summarize(directory):
    summary=json.loads((directory/'summary.json').read_text());protocol=json.loads((directory/'protocol.json').read_text())
    if not summary['source_integrity']:raise ValueError('Input changed during experiment')
    changed=[path for path,sha in protocol['frozen_sha256'].items() if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=sha]
    if changed:raise ValueError('Frozen dependencies changed: '+str(changed))
    rows=[];methods={};software=[]
    for row in summary['results']:
        path=Path(row['run']);r=json.loads((path/'result.json').read_text())
        if r['outcome'] in ('software_error','interrupted'):software.append(row['id']);continue
        decision=json.loads((path/'typed_strategy_decision.json').read_text()) if (path/'typed_strategy_decision.json').exists() else {}
        mpc=json.loads((path/'landing_mpc.json').read_text())['events'] if (path/'landing_mpc.json').exists() else []
        with np.load(path/'trace.npz') as trace:
            root=float(np.max(abs(trace['physics'][:,3])));speed=float(trace['physics'][:,1].max())
        enriched=dict(row,strategy=r['strategy']['type'],qualified_bypass=r['strategy'].get('qualified_bypass'),
            root_force_peak=root,peak_motor_speed_rad_s=speed,max_tilt_deg=r['max_tilt_deg'],
            selected_by_model=decision.get('selected_by_model'),model_calls=len(mpc),
            full_requested_calls=sum(e['requested_horizon_s']>.9 for e in mpc),
            full_selected_calls=sum(e['selected_effective_horizon_s'] is not None and e['selected_effective_horizon_s']>.9 for e in mpc),
            fallback_calls=sum(e['selected_strategy'] is None for e in mpc),
            coarse_rejected_candidate_scores=sum(c['risk'].get('coarse_rejection') is not None for e in mpc for c in e['candidates']),
            nonzero_bias_choices=sum(bool(np.linalg.norm(e['selected_bias'])>0) for e in mpc),
            model_wall_s=[e['wall_s'] for e in mpc],
            absent_contacts_over1N=r.get('contact_force_audit',{}).get('absent_contact_points_with_over_1N_requested'),
            video=str(path/'execution.mp4'))
        if root>1e-7:raise ValueError('Supported motion cannot count')
        if row['success'] and enriched['strategy']=='bypass' and not enriched['qualified_bypass']:raise ValueError('False bypass success')
        rows.append(enriched)
        m=methods.setdefault(row['method'],dict(trials=0,successes=0,outcomes=collections.Counter(),strategies=collections.Counter(),
            model_calls=0,full_requested_calls=0,full_selected_calls=0,fallback_calls=0,nonzero_bias_choices=0,coarse_rejected_candidate_scores=0))
        m['trials']+=1;m['successes']+=int(row['success']);m['outcomes'][row['outcome']]+=1;m['strategies'][enriched['strategy']]+=1
        for k in ('model_calls','full_requested_calls','full_selected_calls','fallback_calls','nonzero_bias_choices','coarse_rejected_candidate_scores'):m[k]+=enriched[k]
    if software:raise ValueError('Software failures require separate handling, not physical failure labels: '+str(software))
    for name,m in methods.items():
        subset=[r for r in rows if r['method']==name];wall=[t for r in subset for t in r['model_wall_s']]
        m['wall_median_s']=None if not wall else float(np.median(wall));m['wall_p95_s']=None if not wall else float(np.quantile(wall,.95))
        m['by_height']={str(h):dict(trials=sum(r['height']==h for r in subset),successes=sum(r['success'] for r in subset if r['height']==h)) for h in (.04,.06)}
    groups=collections.defaultdict(list)
    for row in rows:groups[row['parent']].append(row)
    prefix=[]
    for parent,members in groups.items():
        if len(members)<2:continue
        checks={}
        with np.load(Path(members[0]['run'])/'trace.npz') as reference:
            for k in ('state','controller_proprio','truth_robot_state','tasks','motor_request'):
                checks[k]=True
                for other in members[1:]:
                    with np.load(Path(other['run'])/'trace.npz') as trace:
                        if len(trace[k])<1450 or not np.array_equal(reference[k][:1450],trace[k][:1450]):checks[k]=False
        with h5py.File(Path(members[0]['run'])/'causal_rgb.h5') as ref:
            checks['RGB_preaction_through_decision']=True
            for other in members[1:]:
                with h5py.File(Path(other['run'])/'causal_rgb.h5') as camera:
                    if not np.array_equal(ref['pixels'][:146],camera['pixels'][:146]):checks['RGB_preaction_through_decision']=False
        if not all(checks.values()):raise ValueError('Unmatched decision histories: '+parent+' '+str(checks))
        prefix.append(dict(parent=parent,checks=checks,passed=True))
    report=dict(role=protocol['role'],methods=methods,results=rows,prefix=prefix,prefix_all_passed=all(p['passed'] for p in prefix),
        source_integrity=True,zero_root_force=all(r['root_force_peak']<1e-7 for r in rows),
        contact_force_checks_pass=all(r['absent_contacts_over1N']==0 for r in rows),
        independent_noise_seed_clusters=len({r['seed'] for r in rows}),
        interpretation='New controller full-horizon physical risk +bounded task velocity changes; no whole-option outcome head',
        desktop_synchronous_physics=True,Khadas_realtime_qualification=False,overall_project_complete=False,
        limits=['Only two new test noise-seed clusters; no population significance claim',
            'All physical actuator/tilt/contact guards retained','Model risk costs are approximate, not stability certificates',
            'Original v4 success records and negative studies are not replaced by these trials'])
    (directory/'statistics.json').write_text(json.dumps(report,indent=2)+'\n');return report


def choice_prediction_audit(directory):
    records=[]
    for row in json.loads((directory/'summary.json').read_text())['results']:
        run=Path(row['run']);events=json.loads((run/'landing_mpc.json').read_text())['events']
        if len(events)!=1:raise ValueError('Choice-only audit requires no later task intervention')
        event=events[0];name=event['selected_strategy']
        if name is None:continue
        with np.load(run/'landing_imagination_001.npz') as prediction,np.load(run/'trace.npz') as trace:
            state=prediction[name+'_observed_states'][0];times=prediction[name+'_times'];estimate=decode_geometry(state)
            current=round(event['clock']/.02);truth=physical_targets(trace,current,48)
            indices=np.rint(times/.02).astype(int)-1;valid=indices<len(truth)
            cv=constant_velocity_geometry(prediction['proprio'][-1],48)
            for horizon in (.24,.96):
                mask=valid&(times<=horizon+1e-8)
                if not mask.any() or times[mask][-1]<horizon-1e-8:
                    records.append(dict(parent=row['parent'],horizon_s=horizon,censored=True));continue
                error=estimate[mask]-truth[indices[mask]];baseline=cv[indices[mask]]-truth[indices[mask]]
                observation_indices=(current+indices[mask]+1)*10
                observed=observation_indices<len(trace['controller_proprio'])
                actual=trace['controller_proprio'][observation_indices[observed],30:32]
                contact_accuracy=None if not observed.any() else float(np.mean((state[mask,30:32][observed]>.5)==(actual>.5)))
                records.append(dict(parent=row['parent'],horizon_s=horizon,censored=False,
                    geometry_rmse=np.sqrt(np.mean(error**2,axis=0)).tolist(),constant_velocity_rmse=np.sqrt(np.mean(baseline**2,axis=0)).tolist(),
                    contact_accuracy=contact_accuracy,decision_recorded_before_execution=True,
                    actual_strategy=row.get('strategy'),selected=name))
    report=dict(records=records,diagnostic_only=True,truth_read_after_saved_preaction_forecast=True,
        recorded_future_commands_used_for_prediction=False,comparison='Own executed zero-bias strategy vs causal constant velocity; not a matched H/flat benchmark')
    (directory/'prediction_audit.json').write_text(json.dumps(report,indent=2)+'\n');return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--export',action='store_true');a=p.parse_args();root=a.root.resolve()
    reports={}
    for folder,name in [('landing_mpc_development_v1','evaluation_landing_development_2'),('landing_mpc_frozen_v1','evaluation_landing_mpc_32'),
                        ('landing_choice_only_ablation_v1','evaluation_landing_choice_ablation_8')]:
        directory=root/folder;report=summarize(directory);reports[folder]=report
        if a.export:
            path=root/'dataset'/f'{name}.h5';export([Path(r['run']) for r in report['results']],path,allowed_strategies=('cross','bypass'))
            card=path.with_suffix('.json');meta=json.loads(card.read_text());meta.update(partition='evaluation_only_do_not_train',
                study_role=report['role'],protocol=str(directory/'protocol.json'),world_model_training_used=False)
            card.write_text(json.dumps(meta,indent=2)+'\n')
    prediction=choice_prediction_audit(root/'landing_choice_only_ablation_v1')
    full={r['parent']:r for r in reports['landing_mpc_frozen_v1']['results'] if r['method']=='hierarchy_long'}
    controls=[]
    for row in reports['landing_choice_only_ablation_v1']['results']:
        other=full[row['parent']];controls.append(dict(parent=row['parent'],full_strategy=other['strategy'],choice_only_strategy=row['strategy'],
            same_strategy=other['strategy']==row['strategy'],full_success=other['success'],choice_only_success=row['success']))
    final=dict(studies={k:v['methods'] for k,v in reports.items()},ablation_controls=controls,
        ablation_role='Post-hoc candidate-bank and execution ablation; no untouched test claim',
        hierarchy_advantage_claim=False,default_promoted=False,overall_project_complete=False,hardware=False,PPO=False)
    (root/'landing_mpc_summary.json').write_text(json.dumps(final,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['height_rule','hierarchy_fine','flat_long','hierarchy_long'];m=reports['landing_mpc_frozen_v1']['methods'];ab=reports['landing_choice_only_ablation_v1']['methods']['hierarchy_choice_only']
    fig,ax=plt.subplots(figsize=(9,4));ax.bar(['Height rule','H fine MPC','Flat long MPC','H long MPC','H long choice\npost-hoc ablation'],
        [m[k]['successes'] for k in names]+[ab['successes']],color=['#888','#7eacd2','#d99552','#275f9f','#3c8f72'])
    ax.set_ylim(0,8);ax.set_ylabel('Successful parent conditions /8');ax.set_title('Landing-risk physical evaluation;2 noise-seed clusters\nFinal bar: post-hoc same-condition ablation, not an independent test');ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(root/'landing_mpc_frozen_v1/comparison.png',dpi=160);plt.close(fig)
    print(json.dumps(final,indent=2))


if __name__=='__main__':main()
