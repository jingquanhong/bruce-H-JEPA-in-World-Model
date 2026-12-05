"""Original v0.0.5 ankle IK and motor-space command assembly; no robot I/O.
Geometry is copied from the actual Khadas BRUCE_macros.py, not current v0.0.7.
Force-mode goals use original register gains; motor current/angle/speed guards
must still be applied by the actuator/driver.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from bruce_hardware_frames import (urdf_to_native, native_jacobian,
    NATIVE_DH_TO_BEAR, NATIVE_BEAR_TO_DH, MOTOR_TO_DH_OFFSET)
hx=.029216;hy=.075856;hz=.039765;d2=0.;a3=.204949;a4=.199881

def legIK_ankle(bp_foot, bx_foot, leg):
    # bp_foot is foot position in body frame
    # bx_foot is foot pointing direction in body frame

    r11 = bx_foot[0]
    r21 = bx_foot[1]
    r31 = bx_foot[2]
    dx  = bp_foot[0] - hx
    dy  = bp_foot[1] + hy * leg   # leg = -1. if left; +1. if right
    dz  = bp_foot[2] + hz

    k1 = dx * r31 - dz * r11
    k2 = dy * r31 - dz * r21
    t1 = np.arctan2(-k1, k2)
    c1 = np.cos(t1)
    s1 = np.sin(t1)

    dxc1_dys1 = dx * c1 + dy * s1

    t2 = np.arctan2(-dz, dxc1_dys1)
    c2 = np.cos(t2)
    s2 = np.sin(t2)

    c345 = r21 * c1 - r11 * s1

    s2n = np.abs(s2)
    if s2n > 1e-6:
        s345 = r31 / s2
        k3   = -dz / s2
    else:
        s345 = -(r11 * c1 + r21 * s1) / c2
        k3   = dxc1_dys1 / c2

    k4 = dy * c1 - dx * s1 - d2
    c4 = (k3 ** 2. + k4 ** 2. - a3 ** 2. - a4 ** 2.) / 2. / a3 / a4
    if c4 > 1.:
        c4 = 1.
    elif c4 < -1.:
        c4 = -1.
    s4 = -np.sqrt(1 - c4 ** 2.)
    t4 = np.arctan2(s4, c4)

    a34 = a3 + a4 * c4
    as4 = a4 * s4
    t3  = np.arctan2(a34 * k4 - as4 * k3, a34 * k3 + as4 * k4)
    t5  = np.arctan2(s345, c345) - t3 - t4
    return t1, t2, t3, t4, t5

class BearForceReference:
    def __init__(self,contact_landing_ik=False):
        self.previous_goal=None
        self.contact_landing_ik=contact_landing_ik

    def command(self,state,reference,torque,dt=.005,measured=None):
        phase,_,_,_,feet,velocity,_,stance=reference
        q=state['dof_pos'][6:16]
        native=urdf_to_native(q)
        goals=native.copy()
        pending=set()
        if self.contact_landing_ik and phase==4:
            confirmed=measured['stance'] if measured is not None else np.flatnonzero(state['contact'])
            pending=set(stance)-set(confirmed)
        R=Rotation.from_quat(np.r_[state['base_quat'][1:],state['base_quat'][0]]).as_matrix()
        for k,side in enumerate((1.,-1.)):
            if k in stance and k not in pending:continue
            goal=feet[k].copy()
            if k in pending:goal[2]-=.003
            point=R.T@(goal-state['base_pos'])
            direction=R.T@np.array([1.,0.,0.])
            goals[5*k:5*k+5]=legIK_ankle(point,direction,side)
            goals[5*k+3]=min(goals[5*k+3],-.1)
        positions=NATIVE_DH_TO_BEAR@(goals-MOTOR_TO_DH_OFFSET)
        motor_velocity=np.zeros(10)
        if self.previous_goal is not None:
            for k in range(2):
                if k not in stance or k in pending:
                    motor_velocity[5*k:5*k+5]=(positions-self.previous_goal)[5*k:5*k+5]/dt
        self.previous_goal=positions.copy()
        motor_velocity=np.clip(motor_velocity,-8.,8.)
        motor=NATIVE_BEAR_TO_DH.T@np.linalg.solve(native_jacobian(q).T,torque)
        return np.r_[motor,positions,motor_velocity]
