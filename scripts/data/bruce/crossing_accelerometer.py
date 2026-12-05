"""Simulation-only interval-mean IMU specific-force measurement generator.

Physical acceleration is the velocity increment over the last 5ms interval.
Only specific force, not true velocity, is supplied to the state estimator.
Passive acceleration residuals retain their recorded body-axis correlation.
"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


class IntervalAccelerometer:
    def __init__(self,record,phase,seed,bias_std=.01):
        rows=[x for x in json.loads(Path(record).read_text()) if x['seconds']>.2]
        self.times=np.array([x['seconds'] for x in rows]);self.times-=self.times[0]
        self.residual=np.array([x['accel'] for x in rows]);self.residual-=self.residual.mean(0)
        self.phase=phase;self.tick=0;self.previous=None
        self.bias=np.random.default_rng(seed+44000).normal(0,bias_std,3)
        self.config=dict(interval_seconds=.005,source='physical mean acceleration over preceding interval; no velocity truth supplied to estimator',passive_record=str(record),calibration='Passive mean removed; stationary zero-velocity/IMU bias calibration required before real motion',residual_bias_std_m_s2_assumed=bias_std,hardware_qualified=False)

    def observe(self,truth,dt=.005):
        velocity=np.array(truth['base_vel'],copy=True)
        acceleration=(velocity-self.previous)/dt if self.previous is not None else np.zeros(3)
        self.previous=velocity
        R=Rotation.from_quat(np.r_[truth['base_quat'][1:],truth['base_quat'][0]])
        t=(self.phase+self.tick*dt)%self.times[-1]
        disturbance=np.array([np.interp(t,self.times,self.residual[:,k]) for k in range(3)])
        self.tick+=1
        return R.inv().apply(acceleration+[0,0,9.81])+disturbance+self.bias
