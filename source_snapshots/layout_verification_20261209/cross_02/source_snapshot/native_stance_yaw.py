"""Make stance hip-yaw hold part of inverse dynamics, before torque output."""
import numpy as np


def wrap_stance_yaw_constraint(constraint_update,leg_provider,phase_provider,kp=50.,kd=10.,preparation_only=False):
    if not (0<kp<=100 and 0<kd<=30):raise ValueError('Invalid stance yaw gains')
    reference=[None]
    swing_started=[False]
    def constraints(*args):
        A,l,u=constraint_update(*args)
        if np.asarray(A).shape[1]!=28:raise ValueError('Unexpected native inverse-dynamics layout')
        leg=leg_provider();q=np.asarray(leg['joint_positions']);v=np.asarray(leg['joint_velocities'])
        if q.shape!=(10,) or v.shape!=(10,) or not np.isfinite(np.r_[q,v]).all():raise ValueError('Invalid stance yaw state')
        phase=int(phase_provider())
        if phase not in (0,1,2):raise ValueError('Invalid native stance phase')
        if phase:swing_started[0]=True
        if reference[0] is None:reference[0]=q[[0,5]].copy()
        extra=np.zeros((2,28));extra[0,6]=1.;extra[1,11]=1.
        lower=np.full(2,-np.inf);upper=np.full(2,np.inf)
        for side,active in enumerate((phase!=2,phase!=1)):
            if active and not (preparation_only and swing_started[0]):
                acceleration=kp*(reference[0][side]-q[side*5])-kd*v[side*5]
                lower[side]=upper[side]=acceleration
        return np.vstack((A,extra)),np.r_[l,lower],np.r_[u,upper]
    return constraints
