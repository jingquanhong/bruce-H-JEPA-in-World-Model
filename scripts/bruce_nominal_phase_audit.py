"""Validation-only phase-generation mechanism audit, before physical trials."""
import argparse,json,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204';sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
import bruce_hjepa as b
from bruce_grounding_forecast_audit import replay
from native_wbc_private import NativeWBCPrivate
from nominal_phase_imagination import nominal_coupled_candidates
from landing_forecast_risk import observed_forecast
from observed_geometry_grounding import foot_centers


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve();out.mkdir(exist_ok=False)
    previous=json.loads((T/'grounding_forecast_validation_v1/report.json').read_text())
    rows=json.loads((T/'late_outcome_frozen_v1/calibration/summary.json').read_text())['results'];groups={}
    for row in rows:
        if row['split']=='val':groups.setdefault(row['parent'],{})[row['strategy']]=Path(row['run'])
    run=next(iter(groups.values()))['cross'];config=json.loads((run/'result.json').read_text())['arguments']
    ctl=NativeWBCPrivate(Path(config['repo']),json.loads(Path(config['fixture']).read_text()))
    replays={p:replay(v['cross'],ctl) for p,v in groups.items()};models={}
    for name,level in [('hierarchy',3),('flat',1)]:models[name]=T/f'grounded_worldmodels_v1/{name}/l{level}_seed42/last.pt'
    rule=json.loads((T/'grounded_worldmodels_v1/protocol.json').read_text())['validation_gate']
    protocol=dict(checkpoint_sha256={k:b.digest(p) for k,p in models.items()},
        role='Additional mechanism hypothesis on existing isolatedval, prompted by recorded phase mismatch; not unseen test',
        change='Do not stall imagined future phase using point-estimated future contact; actual execution gates unchanged',
        prior_feedback_gate_failed=True,quality_thresholds_unchanged=rule,
        physical_test_allowed_only_if_both_new_variant_forecast_gates_pass=True,
        source_sha256={str(p):b.digest(p) for p in [Path(__file__),ROOT/'scripts/data/bruce/nominal_phase_imagination.py']},
        actual_guard_modification=False,model_refit=False,physical_trials=0)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');records=[]
    for name,path in models.items():
        model,cfg,artifact,device,_=b.load_checkpoint(path);aux=torch.load(path.parent/'landing_auxiliary.pt',map_location='cpu',weights_only=False)
        dec=aux['state_decoders'] if model.num_levels>1 else None
        for parent,pair in groups.items():
            tasks,error=replays[parent]
            with np.load(pair['cross']/'forecast_input.npz') as f:obs={k:f[k] for k in ('pixels','proprio')};past=f['past_actions']
            for strategy,run in pair.items():
                try:
                    action,prediction=nominal_coupled_candidates(b,model,cfg,artifact,device,obs,past,tasks.strategy_candidate(strategy),
                        ctl.estimate,2.9,[dict(clearance=None,bias=[0.,0.])],horizon=48,state_decoders=dec)
                    state,t=observed_forecast(prediction,artifact,dec,48);keep=np.isclose(t/.08,np.rint(t/.08),atol=1e-7);state=state[0,keep];t=t[keep]
                    np.savez_compressed(out/f'{name}_{parent}_{strategy}.npz',state=state,times=t,action=action)
                    with np.load(run/'trace.npz') as trace:
                        future=np.c_[trace['controller_proprio'][::10],trace['state'][::10,3:6]][146:194]
                        actual_commands=np.c_[trace['state'][1450:1930,1],trace['tasks'][1450:1930,:12]]
                    index=np.rint(t/.02).astype(int)-1
                    if len(future)<=index[-1] or len(actual_commands)!=480:raise ValueError('Censored targets; no padding')
                    target=future[index]
                    with torch.no_grad():difference=foot_centers(torch.as_tensor(state)).numpy()-foot_centers(torch.as_tensor(target)).numpy()
                    predphase=action[0].reshape(480,13)[:,0];realphase=actual_commands[:,0]
                    def onset(x,phase):
                        ids=np.flatnonzero(x==phase);return None if not len(ids) else float(ids[0])*.002
                    records.append(dict(model=name,parent=parent,strategy=strategy,valid=True,foot_xyz_mse=np.mean(difference**2,axis=0).tolist(),
                        contact_correct=int(np.count_nonzero((state[:,30:32]>.5)==(target[:,30:32]>.5))),contact_total=target[:,30:32].size,
                        phase_accuracy=float(np.mean(predphase==realphase)),actual_right_onset=onset(realphase,2),predicted_right_onset=onset(predphase,2),
                        replay_error=error,actual_support_guard_preserved=tasks.config.support_gate))
                except (ValueError,RuntimeError) as error:records.append(dict(model=name,parent=parent,strategy=strategy,valid=False,reason=str(error)))
        del model;torch.cuda.empty_cache()
    metrics={};gate={}
    for name in models:
        items=[r for r in records if r['model']==name and r['valid']]
        if len(items)!=6:metrics[name]=dict(complete_branches=len(items));gate[name]=False;continue
        feet=np.sqrt(np.mean([r['foot_xyz_mse'] for r in items],axis=0).sum(-1));contact=sum(r['contact_correct'] for r in items)/sum(r['contact_total'] for r in items)
        baseline=previous['metrics']['parent_'+name+'/coupled_feedback']['max_foot_RMSE_m'];drop=1-feet.max()/baseline
        metrics[name]=dict(complete_branches=6,right_foot_center_RMSE_m=float(feet[0]),left_foot_center_RMSE_m=float(feet[1]),max_foot_RMSE_m=float(feet.max()),
            contact_accuracy=contact,phase_accuracy=float(np.mean([r['phase_accuracy'] for r in items])),relative_parent_feedback_foot_error_drop=float(drop))
        gate[name]=bool(drop>=rule['min_relative_foot_RMSE_drop'] and feet.max()<=rule['max_foot_RMSE_m'] and contact>=rule['min_contact_accuracy'])
    report=dict(protocol=protocol,records=records,metrics=metrics,gate=gate,further_physical_tests_allowed=all(gate.values()),
        val_only=True,model_fitted=False,new_policy_validated=False,actual_support_guards_changed=False,
        caveat='Nominal hypothetical phase may differ if real contact gates wait; this diagnostic is not an execution safety certificate')
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(metrics=metrics,gate=gate,further_physical_tests_allowed=report['further_physical_tests_allowed']),indent=2),flush=True)


if __name__=='__main__':main()
