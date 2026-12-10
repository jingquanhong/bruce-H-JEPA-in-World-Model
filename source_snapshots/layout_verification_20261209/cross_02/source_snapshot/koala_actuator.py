"""Conservative operating model for original BRUCE Koala BEAR actuators.

The linear motoring envelope and squared-torque budget are engineering
approximations, not an identified winding/temperature model. Speeds are on the
BEAR output shaft, after its internal 9:1 gearbox and before the leg linkage.
"""
import math
import torch
from qualification import BEAR_TO_JOINT_RIGHT, BEAR_TO_JOINT_LEFT


PROFILE = {
    'actuator': 'original Koala BEAR; original leg linkage; user confirmed 2026-11-26',
    'internal_gear_ratio': 9., 'torque_constant_Nm_A': .35,
    'speed_constant_rpm_V': 27.3, 'nominal_battery_V': 14.8,
    'peak_torque_Nm': 10.46, 'manufacturer_1_5s_stall_torque_Nm': 10.5,
    'manufacturer_15s_stall_torque_Nm_air': 3.5,
    'reference_motor_speed_rad_s': 4., 'reference_motor_acceleration_rad_s2': 5.,
    'conservative_motor_speed_operating_guard_rad_s': 10.,
    'squared_torque_budget_Nm2_s': 10.46**2 * 1.5,
    'torque_response_time_s_assumed': .010,
    'manufacturer_manual': 'https://www.westwoodrobotics.io/wp-content/uploads/2023/10/BEAR_SDK_Manual_EN_0.3.2.pdf',
    'battery_source': 'https://wiki.bruce-op.com/index.php/Main_Page',
    'calibration_status': 'nominal specifications and conservative command ceilings; NOT hardware calibrated',
    'limitations': ['Linear torque-speed motoring envelope; winding resistance not identified',
                   'Squared-torque budget is a proxy, not measured temperature',
                   'Command speed ceiling is not the physical no-load speed',
                   'URDF mass/inertia, friction, backlash and latency remain unmeasured',
                   'Reflected inertia diagonal approximation omits linkage off-diagonal terms'],
}


class KoalaActuator:
    def __init__(self, n, device, initial_q, lower, upper):
        self.bj = torch.block_diag(torch.tensor(BEAR_TO_JOINT_RIGHT),
                                   torch.tensor(BEAR_TO_JOINT_LEFT)).to(device=device, dtype=torch.float32)
        self.jb = torch.linalg.inv(self.bj)
        self.lower, self.upper = lower, upper
        self.motor_lower = torch.tensor([-math.pi/2, -3, -3, -3, -3]*2, device=device) + .02
        self.motor_upper = -self.motor_lower
        self.reference_motor = initial_q @ self.jb.T
        self.reference_velocity = torch.zeros_like(initial_q)
        self.actual_torque = torch.zeros_like(initial_q)
        self.dose = torch.zeros_like(initial_q)
        self.burst_seconds = torch.zeros_like(initial_q)
        self.voltage = torch.full((n, 1), 14.8, device=device)
        self.response_time_s=PROFILE['torque_response_time_s_assumed']
        self.torque_gain=1.;self.torque_noise_std=0.;self.torque_bias=0.
        self.native_frames=False
        self.local_damping=0.

    def configure_perturbations(self,seed,level):
        """Assumed current-loop gain/ripple and response-time uncertainty.

        Disturbances enter BEFORE all existing physical torque/speed/thermal
        limits. They never add a root force or bypass actuator clipping.
        """
        self.noise_rng=torch.Generator(device=self.actual_torque.device).manual_seed(seed)
        shape=self.actual_torque.shape;device=self.actual_torque.device
        def uniform():return torch.rand(shape,device=device,generator=self.noise_rng)
        self.torque_gain=1+(2*uniform()-1)*.02*level
        self.torque_bias=(2*uniform()-1)*.01*level
        base_response_time_s=float(self.response_time_s)
        self.response_time_s=base_response_time_s*(1+(2*uniform()-1)*.20*level)
        self.response_time_s=self.response_time_s.clamp(min=.00005)
        self.torque_noise_std=.03*level
        return dict(calibrated=False,scope='assumed motor command/current-loop perturbations',
                    gain_range=[1-.02*level,1+.02*level],
                    input_torque_white_std_Nm=.03*level,bias_range_Nm=[-.01*level,.01*level],
                    response_time_range_s=[max(.00005,base_response_time_s*(1-.20*level)),base_response_time_s*(1+.20*level)])

    def reset(self, ids, q, randomize=True):
        self.reference_motor[ids] = q @ self.jb.T
        self.reference_velocity[ids] = 0
        self.actual_torque[ids] = 0
        self.dose[ids] = 0
        self.burst_seconds[ids] = 0
        self.voltage[ids] = 13.5 + 3*torch.rand((len(ids), 1), device=q.device) if randomize else 14.8

    def govern_reference(self, desired_q, dt):
        desired_q = desired_q.clamp(self.lower + .01, self.upper - .01)
        desired_motor = desired_q @ self.jb.T
        delta = desired_motor - self.reference_motor
        # One radial projection preserves both the joint box and motor box.
        room = torch.where(delta >= 0, self.motor_upper-self.reference_motor,
                           self.reference_motor-self.motor_lower)
        alpha = (room / delta.abs().clamp(min=1e-8)).clamp(0, 1).amin(-1, keepdim=True)
        desired_motor = self.reference_motor + alpha*delta
        delta = desired_motor-self.reference_motor
        acceleration, speed = 5., 4.
        desired_v = delta.sign()*torch.sqrt(2*acceleration*delta.abs()).clamp(max=speed)
        velocity = self.reference_velocity + (desired_v-self.reference_velocity).clamp(-acceleration*dt, acceleration*dt)
        # Prevent a reference from leaving the motor box. Physical velocities
        # are never overwritten; measured overspeed is a failed trial instead.
        motor = (self.reference_motor+dt*velocity).clamp(self.motor_lower, self.motor_upper)
        q = motor @ self.bj.T
        q = q.clamp(self.lower+.01, self.upper-.01)
        motor = q @ self.jb.T
        self.reference_velocity = (motor-self.reference_motor)/dt
        self.reference_motor = motor
        return q

    def native_maps(self, q):
        from bruce_hardware_frames import native_jacobian, motor_state, NATIVE_DH_TO_BEAR
        import numpy as np
        angles=q.detach().cpu().numpy()
        velocity=np.stack([NATIVE_DH_TO_BEAR@native_jacobian(x) for x in angles])
        position=np.stack([motor_state(x,np.zeros(10))[0] for x in angles])
        position[:,[0,5]]-=np.pi/2
        vm=torch.as_tensor(velocity,device=q.device,dtype=q.dtype)
        pm=torch.as_tensor(position,device=q.device,dtype=q.dtype)
        return pm,vm,torch.linalg.inv(vm).transpose(-1,-2)

    def apply(self, desired_joint_torque, joint_velocity, dt, joint_position=None):
        if self.native_frames:
            _,vm,tm=self.native_maps(joint_position)
            motor_speed=(vm@joint_velocity[...,None]).squeeze(-1)
            desired=(tm@desired_joint_torque.clamp(-10.5,10.5)[...,None]).squeeze(-1)
        else:
            motor_speed = joint_velocity @ self.jb.T
            desired = desired_joint_torque.clamp(-10.5, 10.5) @ self.bj
        if self.torque_noise_std:
            desired=desired*self.torque_gain+self.torque_bias+self.torque_noise_std*torch.randn(
                desired.shape,device=desired.device,generator=self.noise_rng)
        if self.local_damping:
            # Candidate drive-side viscous feedback; leg motors only, and
            # braking remains inside all current/speed/thermal envelopes.
            local_speed=motor_speed+.006*torch.randn(motor_speed.shape,device=motor_speed.device,generator=self.noise_rng)
            mask=torch.tensor([.2,0,0,0,1.]*2,device=motor_speed.device)
            desired=desired-self.local_damping*mask*local_speed
        lag = dt/(self.response_time_s+dt)
        desired = self.actual_torque + lag*(desired-self.actual_torque)
        no_load_speed = self.voltage * (27.3*2*math.pi/60)
        peak = torch.where(self.burst_seconds < 1.5, 10.46, 3.5)
        remaining = (PROFILE['squared_torque_budget_Nm2_s']-self.dose).clamp(min=0)
        peak = torch.minimum(peak, torch.sqrt(remaining/dt))
        motoring = desired*motor_speed > 0
        envelope = peak*torch.where(motoring, (1-motor_speed.abs()/no_load_speed).clamp(0, 1), 1.)
        motor_torque = desired.clamp(-envelope, envelope)
        joint_torque = (vm.transpose(-1,-2)@motor_torque[...,None]).squeeze(-1) if self.native_frames else motor_torque @ self.jb
        scale = (10.5/joint_torque.abs().amax(-1, keepdim=True).clamp(min=1e-8)).clamp(max=1)
        motor_torque *= scale
        self.actual_torque = motor_torque
        self.dose += motor_torque.square()*dt
        self.burst_seconds += (motor_torque.abs() > 3.5).float()*dt
        return joint_torque*scale, motor_speed, motor_torque, envelope

    def guard(self, q, dq):
        if self.native_frames:
            motor_q,vm,_=self.native_maps(q)
            speed=(vm@dq[...,None]).squeeze(-1)
        else:
            motor_q, speed = q@self.jb.T, dq@self.jb.T
        return ((speed.abs() > 10).any(-1) |
                (motor_q < self.motor_lower-.03).any(-1) |
                (motor_q > self.motor_upper+.03).any(-1) |
                (self.dose >= PROFILE['squared_torque_budget_Nm2_s']-.01).any(-1))
