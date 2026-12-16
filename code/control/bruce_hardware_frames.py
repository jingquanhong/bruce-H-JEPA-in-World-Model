"""URDF <-> legacy BRUCE DH leg coordinates; no hardware or shared-memory I/O.

The hip coordinate change is nonlinear: URDF yaw/pitch/roll and legacy
DH yaw/roll/pitch use different Euler orders. A permutation alone is wrong.
"""
import numpy as np


NATIVE_BEAR_TO_DH=np.zeros((10,10))
for offset,sign in [(0,-1),(5,1)]:
    NATIVE_BEAR_TO_DH[offset:offset+5,offset:offset+5]=np.array([
        [-1,0,0,0,0],[0,-.5,-.5,0,0],[0,.5,-.5,0,0],
        [0,0,0,sign,0],[0,0,0,-sign,-sign]])
MOTOR_TO_DH_OFFSET=np.tile([0,np.pi/2,0,0,0],2)
NATIVE_DH_TO_BEAR=np.linalg.inv(NATIVE_BEAR_TO_DH)


def urdf_to_native(q):
    q=np.asarray(q,dtype=float)
    if q.shape!=(10,) or not np.isfinite(q).all():raise ValueError('Expected ten finite URDF leg angles')
    native=q.copy()
    for o in (0,5):
        y,p,r=q[o:o+3]
        sp,cp,sr,cr=np.sin(p),np.cos(p),np.sin(r),np.cos(r)
        sine=cp*sr
        if 1-sine*sine<.04:raise ValueError('Hip Euler singularity margin')
        native[o:o+3]=[y+np.arctan2(sp*sr,cr)-np.pi/2,
                       np.arcsin(np.clip(sine,-1,1))+np.pi/2,np.arctan2(sp,cp*cr)]
    return native


def native_to_urdf(q):
    q=np.asarray(q,dtype=float)
    if q.shape!=(10,) or not np.isfinite(q).all():raise ValueError('Expected ten finite native leg angles')
    urdf=q.copy()
    for o in (0,5):
        a,b,d=q[o:o+3]-np.array([-np.pi/2,np.pi/2,0])
        sb,cb,sd,cd=np.sin(b),np.cos(b),np.sin(d),np.cos(d)
        sine=cb*sd
        if 1-sine*sine<.04:raise ValueError('Hip Euler singularity margin')
        urdf[o:o+3]=[a-np.arctan2(sb*sd,cd),np.arcsin(np.clip(sine,-1,1)),np.arctan2(sb,cb*cd)]
    return urdf


def native_jacobian(q):
    """Return d(native DH angles)/d(URDF angles), including hip cross terms."""
    q=np.asarray(q,dtype=float);J=np.eye(10)
    for o in (0,5):
        _,p,r=q[o:o+3];sp,cp,sr,cr=np.sin(p),np.cos(p),np.sin(r),np.cos(r)
        denominator=1-(cp*sr)**2
        if denominator<.04:raise ValueError('Hip Euler singularity margin')
        cb=np.sqrt(denominator)
        J[o:o+3,o:o+3]=[[1,cp*sr*cr/denominator,sp/denominator],
            [0,-sp*sr/cb,cp*cr/cb],[0,cr/denominator,sp*cp*sr/denominator]]
    return J


def urdf_torque_to_native(q,torque):
    return np.linalg.solve(native_jacobian(q).T,np.asarray(torque,dtype=float))


def motor_state(q,dq):
    native=urdf_to_native(q);J=native_jacobian(q)
    return (NATIVE_DH_TO_BEAR@(native-MOTOR_TO_DH_OFFSET),NATIVE_DH_TO_BEAR@J@np.asarray(dq))


def motor_torque(q,torque):
    return NATIVE_BEAR_TO_DH.T@urdf_torque_to_native(q,torque)
