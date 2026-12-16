"""Train-only observed-state readouts for 40/80ms hierarchical feedback."""
import argparse,json
from pathlib import Path
import h5py,numpy as np,torch
import bruce_hjepa as b


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--experiment',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);model,cfg,artifact,device,_=b.load_checkpoint(a.checkpoint)
    if model.num_levels!=3:raise ValueError('Coarse readouts are for hierarchical state feedback')
    embeddings={s:b.frame_embeddings(model,a.experiment/f'data/bruce_{s}.h5',artifact,device) for s in ('train','val')}
    with h5py.File(a.experiment/'data/bruce_train.h5') as f:y=f['proprio'][:]
    with h5py.File(a.experiment/'data/bruce_val.h5') as f:vy=f['proprio'][:]
    decoders={level:b.fit_probe(embeddings['train'][level],y) for level in (2,3)}
    reports={level:np.sqrt(np.mean((b.apply_probe(embeddings['val'][level],decoder)-vy)**2,axis=0)).tolist() for level,decoder in decoders.items()}
    path=a.checkpoint.parent/'hierarchy_state_decoders.pt'
    torch.save(dict(decoders=decoders,checkpoint_sha256=b.digest(a.checkpoint),train_only_fit=True,uses_simulator_truth=False),path)
    b.save_json(path.with_suffix('.json'),dict(checkpoint_sha256=b.digest(a.checkpoint),train_only_fit=True,
        validation_rmse_proprio35=reports,readout_target='causal observed q,dq,IMU rotation/gyro,rolling velocity/contacts/position; not ground-truth pose',
        scope='State feedback uses L1 through .24s, L2 through .48s, L3 through .96s; constant-velocity interpolation between coarse states',
        physical_safety_qualified=False))
    print(path)


if __name__=='__main__':main()
