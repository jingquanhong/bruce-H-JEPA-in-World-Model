"""CPU version of the frozen 903 crossing law. No hardware writes or enable.

Inputs are conditioned URDF states, as in the successful simulation. Hardware
must supply calibrated IMU, native encoders, contacts and a separate supervisor.
"""
import numpy as np
from model_based_crossing import WalkingWBC, CrossingPlan, CaptureLanding
from bruce_hardware_frames import native_jacobian, NATIVE_DH_TO_BEAR


class ConditionedCrossingCPU:
    def __init__(self, row, profile):
        self.profile = profile
        names = ('attitude_scale', 'com_weight', 'swing_weight', 'stance_weight',
                 'contact_aware', 'stance_kp', 'hard_contact', 'foot_attitude_weight',
                 'predictive_speed_limit', 'landing_priority', 'hip_yaw_weight',
                 'posture_weight', 'mesh_contacts', 'stance_orientation_weight',
                 'com_damping_scale')
        self.wbc = WalkingWBC(row, native_frames=True,
                              **{k: profile[k] for k in names})
        transform = NATIVE_DH_TO_BEAR @ native_jacobian(np.asarray(row)[6:16])
        self.wbc.rotor_diagonal = .00182 * np.square(transform).sum(axis=0)
        names = ('height', 'swing', 'transfer', 'middle', 'landing_margin',
                 'clearance', 'settle_forward_bias', 'swing_profile', 'x_delay',
                 'cop_outward_bias', 'second_swing')
        self.plan = CrossingPlan(self.wbc.com0, self.wbc.feet0,
            far=profile['center'] + profile['thickness']/2,
            **{k: profile[k] for k in names})
        self.capture = CaptureLanding(self.plan, profile['capture_gain'],
            profile['second_capture_gain'], profile['early_capture'],
            profile['first_capture_bias'], profile['capture_adapt_start'],
            profile['stand_recenter_seconds'])
        self.previous = None
        self.slope = np.zeros(10)

    def command(self, state, elapsed, hold=False):
        """Same reference prediction and bounded torque lead as frozen run."""
        t = float(elapsed) + self.profile['command_predict_ms']*.001
        if hold:
            reference = (0, self.wbc.com0.copy(), np.zeros(3), np.zeros(3),
                         self.wbc.feet0.copy(), np.zeros((2,3)), np.zeros((2,3)), [0,1])
        else:
            reference = self.plan.sample(t)
            reference = self.capture.sample(t, reference, getattr(self.wbc, 'debug', None))
        raw = self.wbc.command(state, reference)
        if self.previous is not None:
            self.slope = .5*self.slope + .5*(raw-self.previous)/.005
        self.previous = raw.copy()
        return raw + np.clip(self.profile['torque_lead_ms']*.001*self.slope, -2., 2.)


def unpack_state(row, contact):
    row = np.asarray(row, dtype=float)
    return dict(base_pos=row[:3], base_quat=row[3:7], base_vel=row[17:20],
                base_ang=row[20:23], dof_pos=np.r_[np.zeros(6), row[7:17]],
                dof_vel=np.r_[np.zeros(6), row[23:33]], contact=np.asarray(contact, bool))
