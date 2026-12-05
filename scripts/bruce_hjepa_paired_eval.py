"""Same-observation, different-action forecast evaluation on paired rollouts.

Candidate commands are recorded closed-loop task references. This evaluates
conditional prediction, not an online planner or real robot control policy.
"""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np
import torch

import bruce_hjepa as b
from bruce_geometry_decoder import decode_latent_geometry,constant_velocity_geometry


def paired_evaluate(checkpoint,experiment,split,out,clearance_pair=False):
    torch.set_num_threads(2)
    model,cfg,artifact,device,ckpt=b.load_checkpoint(checkpoint)
    if not cfg.get('bruce_identity_proprio',False):
        raise ValueError('This audit requires the explicit observable-pose stream')
    audit=json.loads((experiment/'data_audit.json').read_text())
    group_ids=audit['episode_groups'];members={}
    with h5py.File(experiment/'data'/f'bruce_{split}.h5') as f:
        for local,source in enumerate(f['source_episode'][:]):
            group=group_ids.get(str(source),f'episode_{source}')
            if group.startswith('group'):members.setdefault(group,[]).append((local,int(source)))
        results=[]
        for group,episodes in members.items():
            if len(episodes)<2:continue
            if clearance_pair:episodes=episodes[:2] # manifest order: reference, low_clearance
            current=150 if clearance_pair else 99
            history=9;start=current-history+1;horizon=24 if clearance_pair else 60
            evaluated_lengths=(12,24) if clearance_pair else (12,40,60)
            offsets=[int(f['ep_offset'][ep]) for ep,_ in episodes]
            if any(f['ep_len'][ep]<=current+horizon for ep,_ in episodes):
                raise ValueError('Paired trajectory too short; padding terminal futures is forbidden')
            first=offsets[0]
            obs=dict(pixels=f['pixels'][first+start:first+current+1],proprio=f['proprio'][first+start:first+current+1])
            past=f['action'][first+start:first+current]
            for offset in offsets[1:]:
                np.testing.assert_allclose(f['proprio'][offset+start:offset+current+1],obs['proprio'],atol=1e-7,rtol=0)
                np.testing.assert_allclose(f['action'][offset+start:offset+current],past,atol=1e-7,rtol=0)
            candidates=np.stack([f['action'][offset+current:offset+current+horizon] for offset in offsets])
            predictions=b.imagine(model,cfg,obs,past,candidates,artifact,device)
            decoded=decode_latent_geometry(predictions[1],cfg,artifact)
            # Ground-truth evaluation targets are read after making predictions.
            truth=np.stack([f['diagnostic_target'][offset+current+1:offset+current+horizon+1] for offset in offsets])
            constant=np.broadcast_to(constant_velocity_geometry(obs['proprio'][-1],horizon),truth.shape)
            metrics={}
            static=np.broadcast_to(constant_velocity_geometry(obs['proprio'][-1],1)[0],truth.shape).copy()
            # Proper persistence uses current geometry, not the one-step CV result.
            from bruce_geometry_decoder import decode_geometry
            static[:]=decode_geometry(obs['proprio'][-1])
            for length in evaluated_lengths:
                true_err=decoded[:,:length]-truth[:,:length]
                wrong_err=np.roll(decoded[:,:length],1,axis=0)-truth[:,:length]
                cv_err=constant[:,:length]-truth[:,:length]
                static_err=static[:,:length]-truth[:,:length]
                def rmse(error):return dict(zip(b.PROBE_NAMES,np.sqrt(np.mean(error**2,axis=(0,1))).tolist()))
                metrics[str(length*.02)]=dict(true_actions_rmse=rmse(true_err),
                    permuted_actions_rmse=rmse(wrong_err),constant_velocity_rmse=rmse(cv_err),
                    persistence_rmse=rmse(static_err),
                    foot_x_mse_ratio_over_constant_velocity=float(np.mean(true_err[:,:,2:6]**2)/max(np.mean(cv_err[:,:,2:6]**2),1e-12)),
                    permuted_over_true_foot_x_mse=float(np.mean(wrong_err[:,:,2:6]**2)/max(np.mean(true_err[:,:,2:6]**2),1e-12)),
                    foot_xz_mse_ratio_over_constant_velocity=float(np.mean(true_err[:,:,[2,3,6,7]]**2)/max(np.mean(cv_err[:,:,[2,3,6,7]]**2),1e-12)),
                    foot_xz_mse_ratio_over_persistence=float(np.mean(true_err[:,:,[2,3,6,7]]**2)/max(np.mean(static_err[:,:,[2,3,6,7]]**2),1e-12)),
                    permuted_over_true_foot_xz_mse=float(np.mean(wrong_err[:,:,[2,3,6,7]]**2)/max(np.mean(true_err[:,:,[2,3,6,7]]**2),1e-12)))
            results.append(dict(group=group,source_episodes=[src for _,src in episodes],
                common_observation_clock_s=current*.02,horizon_s=horizon*.02,
                recorded_successes=[bool(f['ep_success'][ep]) for ep,_ in episodes],
                metrics=metrics,prediction=decoded.tolist(),truth=truth.tolist()))
    report=dict(checkpoint=str(checkpoint.resolve()),checkpoint_sha256=b.digest(checkpoint),split=split,
        shared_observation_per_group=True,clearance_pair=clearance_pair,future_observations_used_by_predictor=False,
        future_commands_source='recorded closed-loop task commands; these are not an online-generated proposal policy',
        actual_world_model_control_trial=False,results=results)
    b.save_json(out,report)
    plot(out,report)
    return report


def plot(out,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if not report['results']:return
    case=report['results'][0];pred=np.asarray(case['prediction']);truth=np.asarray(case['truth'])
    count=len(pred);fig,axes=plt.subplots(count,2,figsize=(11,2.2*count),squeeze=False)
    time=.02*np.arange(1,pred.shape[1]+1)
    for i in range(count):
        axes[i,0].plot(time,truth[i,:,3],label='Recorded left rear X')
        axes[i,0].plot(time,pred[i,:,3],'--',label='Predicted left rear X')
        axes[i,0].set(ylabel='X (m)',title=f'Candidate {i+1}; recorded success={case["recorded_successes"][i]}')
        axes[i,1].plot(time,truth[i,:,7],label='Recorded left bottom Z')
        axes[i,1].plot(time,pred[i,:,7],'--',label='Predicted left bottom Z')
        axes[i,1].set(ylabel='Z (m)')
        for ax in axes[i]:ax.legend(fontsize=7);ax.grid(alpha=.2)
    for ax in axes[-1]:ax.set_xlabel('Future time (s)')
    fig.suptitle(f'{case["group"]}: identical observed history; different recorded commands\nForecast evaluation only; no H-JEPA-controlled success claim',fontsize=11)
    fig.tight_layout();fig.savefig(out.with_suffix('.png'),dpi=140);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--experiment',type=Path,required=True)
    p.add_argument('--split',choices=('train','val','test'),default='val')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--clearance-pair',action='store_true')
    a=p.parse_args();paired_evaluate(a.checkpoint,a.experiment,a.split,a.out,a.clearance_pair)
