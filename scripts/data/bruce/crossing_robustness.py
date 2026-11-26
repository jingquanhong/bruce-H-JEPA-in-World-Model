"""Seeded feedback perturbations for simulation qualification, no hardware I/O.

These are engineering stress-test assumptions, not measured BRUCE sensor specs.
Attitude/position/velocity errors approximate fused state-estimator outputs;
this module does not claim to implement a raw-IMU navigation estimator.
"""
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation


class FeedbackNoise:
    def __init__(self,seed,level=1.,delay_steps=1):
        self.rng=np.random.default_rng(seed);self.level=level
        self.delay_steps=delay_steps;self.history=deque(maxlen=delay_steps+1)
        self.attitude_bias=self.rng.normal(0,.0007*level,3)
        self.gyro_bias=self.rng.normal(0,.001*level,3)
        self.encoder_bias=self.rng.normal(0,.0003*level,10)
        self.config=dict(calibrated=False,scope='assumed fused-state feedback errors, not raw-IMU estimator validation',
            level=level,delay_s=delay_steps*.005,attitude_white_std_rad=.0007*level,
            attitude_bias_std_rad=.0007*level,gyro_white_std_rad_s=.003*level,
            gyro_bias_std_rad_s=.001*level,gyro_bias_walk_rad_s_sqrt_s=.00005*level,
            encoder_white_std_rad=.0003*level,encoder_bias_std_rad=.0003*level,
            encoder_velocity_std_rad_s=.006*level,position_estimate_std_m=.0003*level,
            velocity_estimate_std_m_s=.003*level,contact_dropout_probability=.001*level)

    def apply(self,truth):
        state={k:np.array(v,copy=True) for k,v in truth.items()}
        r=self.rng;L=self.level
        R=Rotation.from_quat(np.r_[state['base_quat'][1:],state['base_quat'][0]])
        Rm=R*Rotation.from_rotvec(self.attitude_bias+r.normal(0,.0007*L,3))
        xyzw=Rm.as_quat();state['base_quat']=np.r_[xyzw[3],xyzw[:3]]
        self.gyro_bias+=r.normal(0,.00005*L*np.sqrt(.005),3)
        gyro=R.inv().apply(state['base_ang'])+self.gyro_bias+r.normal(0,.003*L,3)
        state['base_ang']=Rm.apply(gyro)
        state['base_pos']+=r.normal(0,.0003*L,3)
        state['base_vel']+=r.normal(0,.003*L,3)
        state['dof_pos'][6:16]+=self.encoder_bias+r.normal(0,.0003*L,10)
        state['dof_vel'][6:16]+=r.normal(0,.006*L,10)
        state['contact'] &= r.random(2)>=.001*L
        self.local_encoders=(state['dof_pos'][6:16].copy(),state['dof_vel'][6:16].copy())
        self.history.append(state)
        return self.history[0]

    def predict(self,measurement):
        """Constant-velocity prediction over known feedback age; no truth input."""
        state={k:np.array(v,copy=True) for k,v in measurement.items()}
        dt=self.delay_steps*.005
        state['base_pos']+=state['base_vel']*dt
        state['dof_pos'][6:16]+=state['dof_vel'][6:16]*dt
        R=Rotation.from_quat(np.r_[state['base_quat'][1:],state['base_quat'][0]])
        R=Rotation.from_rotvec(state['base_ang']*dt)*R
        q=R.as_quat();state['base_quat']=np.r_[q[3],q[:3]]
        return state
