"""Score saved causal online forecasts against later physical measurements.

No model fitting or new rollout. Future truth is accessed only after loading
the prediction saved during execution. Methods follow their own closed-loop
histories: this is not a same-action pure prediction comparison.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'scripts/data/bruce'))
from bruce_geometry_decoder import decode_latent_geometry,constant_velocity_geometry
from evaluation_labels import load_run_result
NAMES=['base_x_m','tilt_deg','right_rear_x_m','left_rear_x_m',
       'right_front_x_m','left_front_x_m','right_bottom_z_m','left_bottom_z_m']


def report(suite):
    suite=Path(suite);manifest=json.loads((suite/'manifest.json').read_text());cache={};episodes=[]
    for case in manifest['cases']:
        run=Path(case['settings']['out']);events=run/'hjepa_mpc.json'
        if not events.exists():continue
        if not (run/'result.json').exists():continue
        result=load_run_result(run)
        if result['outcome'] in ('software_error','interrupted'):continue
        checkpoint=case['settings']['hjepa_checkpoint'];folder=Path(checkpoint).parent
        if checkpoint not in cache:cache[checkpoint]=torch.load(folder/'normalizer.pt',map_location='cpu',weights_only=False)
        artifact=cache[checkpoint]
        with np.load(run/'trace.npz') as trace:
            n=len(trace['physics']);truth=trace['truth_robot_state'][:n*10:10];bounds=trace['foot_bounds']
            q=truth[:,4:8];tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,1]**2+q[:,2]**2),-1,1)))
            # bounds[j-1] is physical geometry at observation j (end of
            # previous20ms block). Observation0 has no preceding record.
            target=np.full((len(truth),8),np.nan)
            target[1:]=np.c_[truth[1:,1],tilt[1:],bounds[:-1,:,0,0],bounds[:-1,:,1,0],bounds[:-1,:,0,2]]
        errors=[];cv_errors=[];excluded=dict(no_selected_forecast=0,right_censored=0,invalid_geometry=0)
        for i,event in enumerate(json.loads(events.read_text())['decisions'],1):
            selected=event['selected_index'];file=run/f'hjepa_mpc_{i:04d}.npz'
            if selected is None or not file.exists():excluded['no_selected_forecast']+=1;continue
            current=round(event['clock_s']/.02)
            if current+12>=len(target):excluded['right_censored']+=1;continue
            with np.load(file) as prediction:
                try:
                    physical=decode_latent_geometry(prediction['level1'][selected,:12],{'bruce_identity_proprio':True},artifact)
                    cv=constant_velocity_geometry(prediction['proprio'][-1],12)
                except ValueError:excluded['invalid_geometry']+=1;continue
            future=target[current+1:current+13]
            if len(physical)!=12 or not np.isfinite(future).all():raise ValueError('Forecast/physical alignment invalid')
            errors.append((physical-future)**2);cv_errors.append((cv-future)**2)
        if errors:
            episodes.append(dict(id=case['id'],method=case['method'],family=case['family'],seed=case['seed'],
                height_m=case['height'],success=result['success'],windows=len(errors),excluded=excluded,
                model_mse=np.mean(errors,axis=0).tolist(),constant_velocity_mse=np.mean(cv_errors,axis=0).tolist()))
    methods={}
    for method in sorted({e['method'] for e in episodes}):
        rows=[e for e in episodes if e['method']==method]
        methods[method]=dict(episodes=len(rows),windows=sum(e['windows'] for e in rows),
            perturbation_seed_clusters=len({e['seed'] for e in rows}),
            equal_episode_rmse=np.sqrt(np.mean([e['model_mse'] for e in rows],axis=(0,1))).tolist(),
            constant_velocity_equal_episode_rmse=np.sqrt(np.mean([e['constant_velocity_mse'] for e in rows],axis=(0,1))).tolist())
    output=dict(suite=str(suite.resolve()),target_names=NAMES,horizon_s=.24,methods=methods,episodes=episodes,
        model_fitting=False,recorded_future_actions_used_as_model_inputs=False,
        future_truth_access='Evaluation only; predictions were saved before physical future occurred',
        time_alignment='Decision at t; truth at t+20..240ms; preceding physical step geometry',
        comparison_scope='Each method follows its own causal closed-loop trajectory; not controlled same-action model comparison',
        limitations=['Equal episode weighting, but paired methods/heights share perturbation seeds',
            'Right-censored future windows excluded without terminal padding',
            'Invalid/rejected predictions counted; failure trajectories preserved',
            'Constant-velocity baseline receives same latest measured state; no contact/balance dynamics'],
        hardware_qualified=False)
    (suite/'online_forecast_audit.json').write_text(json.dumps(output,indent=2)+'\n')
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('suite',type=Path);a=p.parse_args()
    print(json.dumps(report(a.suite)['methods'],indent=2))
