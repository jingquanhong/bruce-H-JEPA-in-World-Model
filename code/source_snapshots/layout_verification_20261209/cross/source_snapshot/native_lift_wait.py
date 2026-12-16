"""Double-support DCM regulation while a scheduled lift waits for readiness.

All inputs are estimated kinematics and contact geometry. This computes a COM
task, never a base force, motor command, or relaxed lift-off condition.
"""
import numpy as np
from native_crossing_feedback import DCMStandingReference


def lift_wait_velocity(position,velocity,expected_dcm,feet,omega,rate=6.):
    position=np.asarray(position,dtype=float);velocity=np.asarray(velocity,dtype=float)
    expected_dcm=np.asarray(expected_dcm,dtype=float)
    if omega<=0 or not np.isfinite(np.r_[position,velocity,expected_dcm,np.asarray(feet).ravel(),omega]).all():
        raise ValueError('Invalid estimated lift-wait state')
    dcm=position[:2]+velocity[:2]/omega
    desired_cop=dcm+rate/omega*(dcm-expected_dcm[:2])
    cop=DCMStandingReference.project(desired_cop,DCMStandingReference.support_hull(np.asarray(feet)))
    acceleration=np.clip(omega**2*(position[:2]-cop),-2.,2.)
    # Native double support: a = 50*(p_goal-p) + 10*(v_goal-v).
    # Position reference is the current horizontal COM, so no duplicate Kp.
    reference=position.copy();goal_velocity=velocity.copy()
    goal_velocity[:2]+=acceleration/10.
    return reference,goal_velocity,dict(dcm=dcm.tolist(),target=expected_dcm[:2].tolist(),
        cop=cop.tolist(),desired_cop=desired_cop.tolist(),acceleration=acceleration.tolist())
