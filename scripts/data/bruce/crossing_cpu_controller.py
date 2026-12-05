"""CPU-only candidate controller API; this module never opens robot devices.

Supply estimator/encoder states in the documented BRUCE joint order. A real
driver must retain its existing enable/stop, telemetry and communication guards.
"""
import json
import time
import numpy as np
from model_based_crossing import WalkingWBC, CrossingPlan, CaptureLanding
from bruce_hardware_frames import urdf_to_native, native_jacobian, NATIVE_BEAR_TO_DH, NATIVE_DH_TO_BEAR, MOTOR_TO_DH_OFFSET


class CrossingCPUController:
    def __init__(self, initial_row, profile):
        self.profile=dict(profile)
        self.wbc=WalkingWBC(initial_row,attitude_scale=profile['attitude_scale'],
            com_weight=profile['com_weight'],swing_weight=profile['swing_weight'],
            stance_weight=profile['stance_weight'],
            contact_aware=profile.get('contact_aware',False),stance_kp=profile.get('stance_kp',0.),
            hard_contact=profile.get('hard_contact',False),
            foot_attitude_weight=profile.get('foot_attitude_weight',1.),
            predictive_speed_limit=profile.get('predictive_speed_limit',0.),
            landing_priority=profile.get('landing_priority',False),
            hip_yaw_weight=profile.get('hip_yaw_weight',0.),posture_weight=profile.get('posture_weight',0.),
            mesh_contacts=profile.get('mesh_contacts',False),
            stance_orientation_weight=profile.get('stance_orientation_weight',0.),
            com_damping_scale=profile.get('com_damping_scale',1.))
        self.plan=CrossingPlan(self.wbc.com0,self.wbc.feet0,
            far=profile['center']+profile['thickness']/2,height=profile['height'],
            swing=profile['swing'],transfer=profile['transfer'],middle=profile['middle'],
            landing_margin=profile['landing_margin'],clearance=profile['clearance'],
            settle_forward_bias=profile.get('settle_forward_bias',0.),
            swing_profile=profile.get('swing_profile','plateau'),x_delay=profile.get('x_delay',0.),
            cop_outward_bias=profile.get('cop_outward_bias',0.),second_swing=profile.get('second_swing'))
        self.capture=CaptureLanding(self.plan,profile.get('capture_gain',0.),
            profile.get('second_capture_gain',0.),profile.get('early_capture',False),
            profile.get('first_capture_bias',0.),profile.get('capture_adapt_start',.45)) if any(
                profile.get(k) for k in ('capture_gain','second_capture_gain','early_capture')) else None
        self.time=0.
        self.jb=self.wbc.jb
        self.bj=self.wbc.bj
        self.burst=np.zeros(10);self.dose=np.zeros(10)

    def requested_torque(self, state, elapsed_s=None):
        """Pure floating-base WBC output, before drive limits, in joint Nm."""
        t=self.time if elapsed_s is None else float(elapsed_s)
        reference=self.plan.sample(t)
        if self.capture is not None:
            reference=self.capture.sample(t,reference,getattr(self.wbc,'debug',None))
        return self.wbc.command(state,reference)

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
        transform=native_jacobian(q)
        motor_q=NATIVE_DH_TO_BEAR@(urdf_to_native(q)-MOTOR_TO_DH_OFFSET)
        motor_v=NATIVE_DH_TO_BEAR@transform@dq
        motor_q=motor_q.copy();motor_q[[0,5]]-=np.pi/2
        if np.max(np.abs(motor_v))>10:raise RuntimeError('Motor speed operating guard')
        bounds=np.full(10,3.);bounds[[0,5]]=np.pi/2
        if np.any(np.abs(motor_q)>bounds-.02):raise RuntimeError('Motor angle operating guard')
        raw=self.requested_torque(state)
        joint=np.clip(raw,-10.5,10.5)
        motor=NATIVE_BEAR_TO_DH.T@np.linalg.solve(transform.T,joint)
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
        native_torque=NATIVE_DH_TO_BEAR.T@motor
        return dict(joint_torque_Nm=transform.T@native_torque,
                    native_DH_joint_torque_Nm=native_torque,
                    motor_torque_Nm=motor,motor_current_A=motor/.35,
                    requested_joint_torque_Nm=raw,phase=self.wbc.debug['phase'],
                    reference_elapsed_s=self.time,stop_after_s=float(self.plan.ends[-1]+2.),
                    hardware_qualified=False)
