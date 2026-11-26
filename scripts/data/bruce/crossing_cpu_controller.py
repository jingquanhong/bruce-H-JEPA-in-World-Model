"""CPU-only candidate controller API; this module never opens robot devices.

Supply estimator/encoder states in the documented BRUCE joint order. A real
driver must retain its existing enable/stop, telemetry and communication guards.
"""
import json
import time
import numpy as np
from model_based_crossing import WalkingWBC, CrossingPlan


class CrossingCPUController:
    def __init__(self, initial_row, profile):
        self.profile=dict(profile)
        self.wbc=WalkingWBC(initial_row,attitude_scale=profile['attitude_scale'],
            com_weight=profile['com_weight'],swing_weight=profile['swing_weight'],
            stance_weight=profile['stance_weight'])
        self.plan=CrossingPlan(self.wbc.com0,self.wbc.feet0,
            far=profile['center']+profile['thickness']/2,height=profile['height'],
            swing=profile['swing'],transfer=profile['transfer'],middle=profile['middle'],
            landing_margin=profile['landing_margin'],clearance=profile['clearance'],
            settle_forward_bias=profile.get('settle_forward_bias',0.))
        self.time=0.
        self.jb=self.wbc.jb
        self.bj=self.wbc.bj
        self.burst=np.zeros(10);self.dose=np.zeros(10)

    def requested_torque(self, state, elapsed_s=None):
        """Pure floating-base WBC output, before drive limits, in joint Nm."""
        t=self.time if elapsed_s is None else float(elapsed_s)
        return self.wbc.command(state,self.plan.sample(t))

    def step(self, state, battery_voltage, dt=.005):
        """Return bounded requests, without writing any shared memory or bus.

        base_quat is wxyz; base_vel/base_ang are world-frame velocities;
        dof_pos/dof_vel contain six base slots then ten joints (right, left).
        The onboard IMU/estimator supplies orientation and angular rate.
        """
        if not .001<=dt<=.01 or not np.isfinite(battery_voltage) or not 12<=battery_voltage<=16.8:
            raise ValueError('Invalid control interval or measured 4S voltage')
        for key in ('base_pos','base_quat','base_vel','base_ang','dof_pos','dof_vel'):
            if not np.isfinite(state[key]).all():raise ValueError('Invalid state '+key)
        q=np.asarray(state['dof_pos'])[6:16];dq=np.asarray(state['dof_vel'])[6:16]
        motor_q=self.jb@q;motor_v=self.jb@dq
        if np.max(np.abs(motor_v))>10:raise RuntimeError('Motor speed operating guard')
        bounds=np.full(10,3.);bounds[[0,5]]=np.pi/2
        if np.any(np.abs(motor_q)>bounds-.02):raise RuntimeError('Motor angle operating guard')
        raw=self.requested_torque(state)
        joint=np.clip(raw,-10.5,10.5)
        motor=self.bj.T@joint
        motor*=min(1.,10.46/max(float(np.max(np.abs(motor))),1e-8))
        omega0=27.3*float(battery_voltage)*2*np.pi/60
        motoring=motor*motor_v>0
        cap=np.where(motoring,10.46*np.maximum(0,1-np.abs(motor_v)/omega0),10.46)
        cap=np.minimum(cap,np.where(self.burst>=1.5,3.5,10.46))
        budget=10.46**2*1.5
        cap=np.minimum(cap,np.sqrt(np.maximum(0,budget-self.dose)/dt))
        motor=np.clip(motor,-cap,cap)
        self.burst+=dt*(np.abs(motor)>3.5)
        self.dose+=motor**2*dt
        self.time+=dt
        return dict(joint_torque_Nm=np.linalg.solve(self.bj.T,motor),
                    motor_torque_Nm=motor,motor_current_A=motor/.35,
                    requested_joint_torque_Nm=raw,phase=self.wbc.debug['phase'],
                    reference_elapsed_s=self.time,stop_after_s=float(self.plan.ends[-1]+2.),
                    hardware_qualified=False)
