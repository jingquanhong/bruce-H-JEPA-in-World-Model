"""Small compiled coordinate/velocity kernels; same BRUCE Euler convention."""
import numpy as np
from numba import njit


@njit(cache=True)
def native_to_urdf_state(q,dq):
    out=q.copy();velocity=dq.copy()
    for o in (0,5):
        a=q[o]+np.pi/2;b=q[o+1]-np.pi/2;d=q[o+2]
        sb,cb,sd,cd=np.sin(b),np.cos(b),np.sin(d),np.cos(d)
        sine=cb*sd;den=1-sine*sine
        if den<.04:raise ValueError('Hip Euler singularity margin')
        root=np.sqrt(den)
        out[o]=a-np.arctan2(sb*sd,cd)
        out[o+1]=np.arcsin(sine);out[o+2]=np.arctan2(sb,cb*cd)
        velocity[o]=dq[o]-cb*sd*cd/den*dq[o+1]-sb/den*dq[o+2]
        velocity[o+1]=-sb*sd/root*dq[o+1]+cb*cd/root*dq[o+2]
        velocity[o+2]=cd/den*dq[o+1]+sb*cb*sd/den*dq[o+2]
    return out,velocity


@njit(cache=True)
def urdf_to_native_state(q,dq):
    out=q.copy();velocity=dq.copy()
    for o in (0,5):
        y,p,r=q[o],q[o+1],q[o+2]
        sp,cp,sr,cr=np.sin(p),np.cos(p),np.sin(r),np.cos(r)
        sine=cp*sr;den=1-sine*sine
        if den<.04:raise ValueError('Hip Euler singularity margin')
        root=np.sqrt(den)
        out[o]=y+np.arctan2(sp*sr,cr)-np.pi/2
        out[o+1]=np.arcsin(sine)+np.pi/2;out[o+2]=np.arctan2(sp,cp*cr)
        velocity[o]=dq[o]+cp*sr*cr/den*dq[o+1]+sp/den*dq[o+2]
        velocity[o+1]=-sp*sr/root*dq[o+1]+cp*cr/root*dq[o+2]
        velocity[o+2]=cr/den*dq[o+1]+sp*cp*sr/den*dq[o+2]
    return out,velocity
