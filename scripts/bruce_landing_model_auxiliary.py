"""Train-only coarse observation decoders and stable training-goal embeddings."""
import argparse,json
from pathlib import Path
import h5py,numpy as np,torch
import bruce_hjepa as b


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('experiment',type=Path);p.add_argument('--levels',type=int,required=True);a=p.parse_args()
    ck=a.experiment/f'l{a.levels}_seed42/last.pt';model,cfg,artifact,device,_=b.load_checkpoint(ck);torch.set_num_threads(2)
    train=b.frame_embeddings(model,a.experiment/'data/bruce_train.h5',artifact,device)
    with h5py.File(a.experiment/'data/bruce_train.h5') as f:
        proprio=f['proprio'][:];ep=int(np.flatnonzero(f['ep_success'][:])[0]);goal=int(f['ep_offset'][ep]+f['ep_len'][ep]-1)
    decoders={}
    for level in (range(2,a.levels+1)):
        x=train[level];mean=x.mean(0);std=np.maximum(x.std(0),.05);z=(x-mean)/std
        design=np.c_[z,np.ones(len(z))];reg=np.eye(design.shape[1]);reg[-1,-1]=0
        weight=np.linalg.solve(design.T@design+reg,design.T@proprio)
        decoders[level]=dict(xmean=mean,xstd=std,ymean=np.zeros(35),ystd=np.ones(35),weights=weight.astype('float32'))
    # Match apply_probe's exact artifact schema; fixed feature floor stops
    # tiny-variance train features from dominating OOD readout extrapolation.
    auxiliary=dict(checkpoint_sha256=b.digest(ck),state_decoders=decoders,
        goal_embeddings={k:value[goal] for k,value in train.items()},goal_training_frame=goal,
        train_only_fit=True,uses_simulator_truth=False,feature_std_floor=.05,ridge=1.,
        observed_state_target='q,dq,IMU,causal rolling velocity/contact/position35')
    torch.save(auxiliary,ck.parent/'landing_auxiliary.pt')
    # Validate observed-state readouts on the existing val split, not a new
    # test; no physical-success label enters any decoder fit or threshold.
    reports={}
    if decoders:
        val=b.frame_embeddings(model,a.experiment/'data/bruce_val.h5',artifact,device)
        with h5py.File(a.experiment/'data/bruce_val.h5') as f:truth=f['proprio'][:]
        for level,decoder in decoders.items():
            predicted=b.apply_probe(val[level],decoder)
            reports[level]=np.sqrt(np.mean((predicted-truth)**2,axis=0)).tolist()
    (ck.parent/'landing_auxiliary.json').write_text(json.dumps(dict(checkpoint_sha256=b.digest(ck),train_only_fit=True,
        state_readout_val_rmse=reports,feature_std_floor=.05,ridge=1.,physical_qualification=False),indent=2)+'\n')


if __name__=='__main__':main()
