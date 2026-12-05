"""Causal stationarity hysteresis for gravity correction; no world-state input."""
import numpy as np


class SensorMotionGate:
    def __init__(self,quiet_duration=.30):self.last_motion=0.;self.quiet_duration=quiet_duration
    def moving(self,packet,planned_motion=False):
        t=float(packet['timestamp_s'])
        active=(np.max(abs(np.asarray(packet['joint_velocities'])))>.10 or
                np.linalg.norm(packet['imu_ang_rate'])>.03 or
                abs(np.linalg.norm(packet['imu_acceleration'])-9.81)>.50)
        if active or planned_motion:self.last_motion=t
        return bool(planned_motion or active or t-self.last_motion<self.quiet_duration)
