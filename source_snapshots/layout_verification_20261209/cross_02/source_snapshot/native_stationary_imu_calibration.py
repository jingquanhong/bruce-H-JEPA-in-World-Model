"""Estimate stationary IMU offsets during the existing two-second stance.

Uses encoder speed, four contact switches and the current IMU attitude only.
No extra waiting phase and no simulator state or force input is available.
"""
import numpy as np


class StationaryIMUCalibration:
    def __init__(self):
        self.gyro_sum=np.zeros(3);self.accel_sum=np.zeros(3);self.samples=0

    def update(self,packet,rotation,moving):
        gyro=np.asarray(packet['imu_ang_rate']);accel=np.asarray(packet['imu_acceleration'])
        stable=(not moving and 1.4<=packet['timestamp_s']<=1.9
            and np.asarray(packet['foot_switches']).reshape(2,2).any(axis=1).all()
            and np.max(np.abs(packet['joint_velocities']))<.02
            and np.linalg.norm(gyro)<.005 and abs(np.linalg.norm(accel)-9.81)<.1)
        if stable:
            self.gyro_sum+=gyro
            self.accel_sum+=accel-rotation.T@np.array([0.,0.,9.81])
            self.samples+=1
        corrected={key:np.array(value,copy=True) if key!='timestamp_s' else value for key,value in packet.items()}
        if self.samples>=100 and packet['timestamp_s']>=1.95:
            corrected['imu_ang_rate']=gyro-self.gyro_sum/self.samples
            corrected['imu_acceleration']=accel-self.accel_sum/self.samples
        return corrected

    def diagnostics(self):
        return dict(samples=self.samples,applied=self.samples>=100,
            gyro_bias_rad_s=(self.gyro_sum/max(self.samples,1)).tolist(),
            accel_residual_bias_m_s2=(self.accel_sum/max(self.samples,1)).tolist(),
            limitation='Assumes near-stationary supported-by-feet stance; orientation and accelerometer bias are not independently identifiable from one static pose')
