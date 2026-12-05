"""Experimental whole-body IK impedance on top of inverse-dynamics torque.

Uses estimated state and desired feet/COM only. No simulator API or hardware
I/O. All output still passes through the existing motor operating limits.
"""
import numpy as np
from bear_force_reference import legIK_ankle
from bruce_hardware_frames import (NATIVE_DH_TO_BEAR,NATIVE_BEAR_TO_DH,
    MOTOR_TO_DH_OFFSET,motor_state,native_jacobian)


class WholeBodyIKImpedance:
    def __init__(self,kp=10.,kd=.5):
        self.kp=kp;self.kd=kd;self.previous=None

    def command(self,state,reference,torque,dt=.005,measured=None):
        if measured is None:raise ValueError('Measured COM required for whole-body IK impedance')
        phase,c,_,_,feet,_,_,stance=reference
        q=state['dof_pos'][6:16];dq=state['dof_vel'][6:16]
        # A level body is the same attitude target as the WBC. Translate its
        # reference using current estimated COM, including changing leg mass.
        root=state['base_pos']+np.clip(c-measured['com'],-.04,.04)
        native=[]
        for k,side in enumerate((1.,-1.)):
            goal=list(legIK_ankle(feet[k]-root,np.array([1.,0.,0.]),side))
            goal[3]=min(goal[3],-.1)
            native.extend(goal)
        goal=NATIVE_DH_TO_BEAR@(np.asarray(native)-MOTOR_TO_DH_OFFSET)
        actual,velocity=motor_state(q,dq)
        error=np.clip(goal-actual,-.35,.35)
        feedforward=NATIVE_BEAR_TO_DH.T@np.linalg.solve(native_jacobian(q).T,torque)
        feedforward=feedforward+self.kp*error-self.kd*velocity
        goal_velocity=np.zeros(10) if self.previous is None else np.clip((goal-self.previous)/dt,-8.,8.)
        self.previous=goal.copy()
        return np.r_[feedforward,goal,goal_velocity]
