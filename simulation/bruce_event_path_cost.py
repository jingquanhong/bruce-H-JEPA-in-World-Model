"""Score supported intermediate events as well as terminal capture geometry."""
import numpy as np


def path_capture_cost(predictions,actions):
    state=predictions[...,1:];times=predictions[...,0]
    horizon=np.where(np.all(actions[:,7:10]==0,axis=-1),.96,3.2)
    valid=(times>0)&(times<=horizon[None,:,None])
    double=(state[...,23:25]>.5).all(-1)&valid
    omega=np.sqrt(9.81/np.clip(state[...,27],.2,.5))
    dcm=state[...,25:27]+state[...,28:30]/omega[...,None]
    feet=state[...,31:37].reshape(*state.shape[:-1],2,3)
    center=feet[...,:2].mean(-2)+[.02,0.]
    capture=np.sum(((dcm-center)/.02)**2,-1)
    speed=np.sum((state[...,28:30]/.06)**2,-1)
    tilt=np.sum((state[...,37:39]/.08)**2,-1)
    contacts=np.maximum(.8-state[...,23:25],0).sum(-1)
    # Evaluate capture/speed at every supported double-support event. Planned
    # single support can legitimately have DCM beyond the current sole.
    count=double.sum(-1)
    stability=np.sum(np.where(double,capture+.15*speed+contacts,0.),axis=-1)/np.maximum(count,1)
    path_tilt=np.sum(np.where(valid,tilt,0.),axis=-1)/np.maximum(valid.sum(-1),1)
    index=np.max(np.where(double,np.arange(predictions.shape[2])[None,None],-1),axis=-1)
    last=np.take_along_axis(state,np.maximum(index,0)[...,None,None],axis=2)[...,0,:]
    # Final target tracking is only a terminal objective: the trailing foot
    # need not already be at its final target at the first touchdown.
    tracking=np.mean(((last[...,31:37]-actions[None,:,:6])/.02)**2,-1)
    per_model=np.where(count>0,stability+.1*tracking,0.)+.2*path_tilt
    if not np.isfinite(per_model).all():raise ValueError('Nonfinite path event score')
    return per_model.mean(0)+per_model.std(0),double.any(-1)
