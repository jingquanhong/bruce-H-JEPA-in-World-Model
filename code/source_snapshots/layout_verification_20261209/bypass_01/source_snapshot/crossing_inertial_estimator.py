"""Contact-anchored position and accelerometer-aided horizontal velocity.

Inputs are fused IMU attitude/rate, measured interval-mean accelerometer specific
force, encoders and foot contacts. No input base position/velocity is read after
initial alignment. A real adapter must integrate IMU samples over each control
interval, rather than using a single stale shared-memory acceleration sample.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from crossing_anchored_estimator import AnchoredContactEstimator


class InertialContactEstimator(AnchoredContactEstimator):
    def __init__(self,*args,velocity_tau_s=.1):
        super().__init__(*args)
        self.velocity_tau_s=velocity_tau_s

    def update(self,sensors,dt=.005):
        previous=self.velocity.copy()
        result=super().update(sensors,dt)
        if 'imu_specific_force_body' not in sensors:
            raise ValueError('Interval-mean IMU specific force is required')
        R=Rotation.from_quat(np.r_[sensors['base_quat'][1:],sensors['base_quat'][0]])
        acceleration=R.apply(sensors['imu_specific_force_body'])-[0,0,9.81]
        prediction=previous+acceleration*dt
        correction=1-np.exp(-dt/self.velocity_tau_s) if np.any(sensors['contact']) else 0.
        self.velocity[:2]=(1-correction)*prediction[:2]+correction*self.velocity[:2]
        result['base_vel']=self.velocity.copy()
        return result
