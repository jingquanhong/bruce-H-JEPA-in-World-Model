"""Simulation measurement renderer, kept outside the controller boundary.

Ground truth is used only to render encoder/IMU/binary-switch measurements.
The estimator receives none of the underlying world pose, velocity or force.
Toe/heel switches and their thresholds are assumptions, not calibrated hardware.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from bruce_hardware_frames import urdf_to_native, native_jacobian


def sole_contact_switches(vertices, world_vertices, contact, urdf_to_native):
    """Split the sole along native forward, not the URDF link's height axis."""
    forward = np.asarray(vertices) @ np.asarray(urdf_to_native)[0]
    midpoint = .5 * (forward.max() + forward.min())
    masks = (forward >= midpoint, forward < midpoint)
    bottom = np.asarray(world_vertices)[:, 2].min()
    return [bool(contact and world_vertices[mask, 2].min() < bottom + .0015)
            for mask in masks]


class NativeSimSensors:
    def __init__(self, seed, noise=0., replay=None, velocity_filter=True, *, foot_frame_rotations, contact_profile='strict3N'):
        if contact_profile not in ('strict3N','hysteresis3_0p5_40ms'):raise ValueError('Unknown contact measurement profile')
        self.contact_profile=contact_profile;self.contact_latched=np.zeros(2,dtype=bool);self.last_loaded=np.full(2,-np.inf)
        self.foot_frame_rotations = np.asarray(foot_frame_rotations, dtype=float)
        if self.foot_frame_rotations.shape != (2,3,3) or not np.isfinite(self.foot_frame_rotations).all():
            raise ValueError('Need two fixed URDF-to-native foot rotations')
        for rotation in self.foot_frame_rotations:
            if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(rotation), 1.):
                raise ValueError('Foot-frame transforms must be proper rotations')
        self.rng = np.random.default_rng(seed + 222)
        self.noise = noise
        self.encoder_bias = self.rng.normal(0, .0003 * noise, 10)
        self.gyro_bias = self.rng.normal(0, .003 * noise, 3)
        self.accel_bias = self.rng.normal(0, .01 * noise, 3)
        self.previous_velocity = None
        self.filtered_velocity = None
        self.velocity_filter = velocity_filter
        self.replay = None
        self.phase = 0.
        if replay is not None:
            rows = [row for row in relocate_recorded_paths(json.loads(Path(replay).read_text())) if row['seconds'] > .2]
            times = np.array([row['seconds'] for row in rows]); times -= times[0]
            accel = np.array([row['accel'] for row in rows]); accel -= accel.mean(axis=0)
            gyro = np.array([row['omega'] for row in rows])
            self.replay = times, accel, gyro
            self.phase = self.rng.uniform(0, times[-1])
            # Replay replaces synthetic IMU bias/white noise. Encoder noise
            # remains independently controlled by the requested noise level.
            self.gyro_bias[:]=0.;self.accel_bias[:]=0.

    def observe(self, truth, timestamp_s, foot_positions, foot_quats, sole_vertices, foot_contact, foot_normal_force=None):
        dt = .002
        R = Rotation.from_quat(np.r_[truth['base_quat'][1:], truth['base_quat'][0]])
        velocity = truth['base_vel']
        acceleration = (velocity - self.previous_velocity) / dt if self.previous_velocity is not None else np.zeros(3)
        self.previous_velocity = velocity.copy()
        # Interval mean at body origin. IMU mounting/lever-arm and transport
        # delay remain explicit uncalibrated limitations of this renderer.
        accel = R.inv().apply(acceleration + [0, 0, 9.81]) + self.accel_bias
        gyro = R.inv().apply(truth['base_ang']) + self.gyro_bias
        if self.replay is not None:
            times, a, w = self.replay
            t = (timestamp_s + self.phase) % times[-1]
            accel += np.array([np.interp(t, times, a[:, k]) for k in range(3)])
            gyro += np.array([np.interp(t, times, w[:, k]) for k in range(3)])
        if self.replay is None:
            accel += self.rng.normal(0, .03 * self.noise, 3)
            gyro += self.rng.normal(0, .01 * self.noise, 3)
        q = truth['dof_pos'][6:16]
        measured_q = urdf_to_native(q) + self.encoder_bias + self.rng.normal(0, .0005 * self.noise, 10)
        measured_dq = native_jacobian(q) @ truth['dof_vel'][6:16]
        measured_dq += self.rng.normal(0, .005 * self.noise, 10)
        if self.filtered_velocity is None:
            self.filtered_velocity = measured_dq.copy()
        if self.velocity_filter:
            # Existing BEAR driver uses previous weight .9 at 1 kHz.
            self.filtered_velocity += (1 - .9**2) * (measured_dq - self.filtered_velocity)
            measured_dq = self.filtered_velocity.copy()
        switches = []
        for k, vertices in enumerate(sole_vertices):
            quat = foot_quats[k]
            world = Rotation.from_quat(np.r_[quat[1:], quat[0]]).apply(vertices) + foot_positions[k]
            contact=bool(foot_contact[k])
            if self.contact_profile!='strict3N':
                if foot_normal_force is None:raise ValueError('Contact renderer requires normal force measurement source')
                force=float(foot_normal_force[k]);bottom=float(world[:,2].min())
                if force>3.:self.contact_latched[k]=True
                if force>.5:self.last_loaded[k]=timestamp_s
                if bottom>.0015 or timestamp_s-self.last_loaded[k]>.04:self.contact_latched[k]=False
                contact=bool(self.contact_latched[k])
            switches.extend(sole_contact_switches(vertices, world, contact, self.foot_frame_rotations[k]))
        return dict(timestamp_s=timestamp_s, joint_positions=measured_q,
            joint_velocities=measured_dq, imu_ang_rate=gyro, imu_acceleration=accel,
            foot_switches=np.array(switches, dtype=bool))
