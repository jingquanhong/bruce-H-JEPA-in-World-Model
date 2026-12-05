"""Grouped, same-history action-conditional forecast audits; never a policy trial.

The validation feedback branches share a physics/noise seed. They count as one
independent initial condition, not five independent generalization successes.
Recorded future commands are legitimate conditioning here, never online input.
"""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np
import torch
import bruce_hjepa as b
from bruce_geometry_decoder import decode_latent_geometry, constant_velocity_geometry

ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'output/bruce_hjepa_thesis_20261204'


def audit(checkpoint,data,out):
    torch.set_num_threads(2)
    model,cfg,artifact,device,_=b.load_checkpoint(checkpoint)
    current=144;history=9;horizon=48
    with h5py.File(data) as f:
        ids=[i for i,s in enumerate(f['source_episode'][:]) if 34<=s<=38]
        if len(ids)!=5:raise ValueError('Expected all five held-out feedback branches')
        offsets=[int(f['ep_offset'][i]) for i in ids]
        if any(f['ep_len'][i]<=current+horizon for i in ids):raise ValueError('Terminal padding forbidden')
        start=current-history+1;first=offsets[0]
        obs={k:f[k][first+start:first+current+1] for k in ('pixels','proprio')}
        past=f['action'][first+start:first+current]
        for offset in offsets[1:]:
            for k in obs:np.testing.assert_allclose(f[k][offset+start:offset+current+1],obs[k],atol=1e-7,rtol=0)
            np.testing.assert_allclose(f['action'][offset+start:offset+current],past,atol=1e-7,rtol=0)
        candidates=np.stack([f['action'][i+current:i+current+horizon] for i in offsets])
        prediction=b.imagine(model,cfg,obs,past,candidates,artifact,device)
        physical=decode_latent_geometry(prediction[1],cfg,artifact)
        # Future targets are accessed only after model inference.
        truth=np.stack([f['diagnostic_target'][i+current+1:i+current+horizon+1] for i in offsets])
        success=[bool(f['ep_success'][i]) for i in ids]
    cv=np.broadcast_to(constant_velocity_geometry(obs['proprio'][-1],horizon),truth.shape)
    metrics={}
    for n in (12,24,48):
        error=physical[:,:n]-truth[:,:n];wrong=np.roll(physical[:,:n],1,axis=0)-truth[:,:n]
        def rmse(e):return dict(zip(b.PROBE_NAMES,np.sqrt(np.mean(e**2,axis=(0,1))).tolist()))
        metrics[str(n*.02)]=dict(rmse=rmse(error),permuted_actions_rmse=rmse(wrong),
            constant_velocity_rmse=rmse(cv[:,:n]-truth[:,:n]),
            action_sensitivity_ratio=float(np.mean(wrong[:,:,[2,3,6,7]]**2)/max(1e-12,np.mean(error[:,:,[2,3,6,7]]**2))),
            within_fine_training_horizon=n<=int(cfg.level1.wm.rollout_n))
    report=dict(checkpoint=str(checkpoint),checkpoint_sha256=b.digest(checkpoint),data=str(data),
        independent_initial_conditions=1,branches=5,split='validation',current_s=current*.02,
        recorded_successes=success,recorded_future_commands_used=True,future_observations_used=False,
        online_policy_success_measured=False,metrics=metrics,prediction=physical.tolist(),truth=truth.tolist())
    b.save_json(out,report);return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=T/'forecast_audit')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    models={
        'hierarchy_original':ROOT/'output/bruce_hjepa_paired_20261204/residual_experiment/l3_seed42/last.pt',
        'flat_original':T/'models/flat_experiment/l1_seed42/last.pt',
        'hierarchy_feedback':T/'models/adapted_experiment/l3_seed42/last.pt',
        'flat_feedback':T/'models/adapted_flat_experiment/l1_seed42/last.pt',
        'hierarchy_long':T/'models/long_experiment/l3_seed42/last.pt'}
    data=T/'models/adapted_experiment/data/bruce_val.h5';summary={}
    for name,path in models.items():
        report=audit(path,data,a.out/f'{name}.json');summary[name]=report['metrics']
        print(name,json.dumps(report['metrics']['0.24']),flush=True)
    b.save_json(a.out/'summary.json',dict(models=summary,independent_initial_conditions=1,
        purpose='validation diagnostics, not final unseen-shape evaluation'))


if __name__=='__main__':main()
