"""BRUCE 0.0.5 orientation equations, with 500 Hz sample-and-hold timing.

Matches BRUCE_ORIENTATION_AOT.py: previous gyro predicts rotation, gravity
correction kR=.002 standing/.001 moving. Inputs are raw body IMU only.
The state carries an initial level, zero-heading calibration, no pose truth.
"""
import numpy as np
from scipy.spatial.transform import Rotation


class NativeIMUOrientation:
    def __init__(self):
        self.R=np.eye(3)
        self.previous_gyro=np.zeros(3)
        self.remainder=0.
        self.updates=0

    def update(self, gyro_body, specific_force_body, moving, dt=.005):
        self.remainder+=dt
        gain=.001 if moving else .002
        gyro=np.asarray(gyro_body);accel=np.asarray(specific_force_body)
        while self.remainder>=.002-1e-12:
            self.R=self.R@Rotation.from_rotvec(self.previous_gyro*.002).as_matrix()
            gravity=self.R@accel
            norm=np.linalg.norm(gravity)
            if norm<1e-6:raise RuntimeError('Invalid IMU acceleration norm')
            direction=gravity/norm
            angle=np.arccos(np.clip(direction[2],-1.,1.))
            if angle>=1e-10:
                axis=np.cross(direction,[0.,0.,1.])/np.sin(angle)
                self.R=Rotation.from_rotvec(gain*angle*axis).as_matrix()@self.R
            self.previous_gyro=gyro.copy()
            self.remainder-=.002;self.updates+=1
        xyzw=Rotation.from_matrix(self.R).as_quat()
        return np.r_[xyzw[3],xyzw[:3]], self.R@gyro
