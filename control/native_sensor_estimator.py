"""Offline adapter for the saved BRUCE orientation filter and position KF.

The input boundary contains only LEG_STATE encoders, body IMU and four binary
toe/heel switches. No simulator position, velocity, attitude or force is accepted.
Initial heading is zero; initial translation comes from level-standing FK.
This adapter has no hardware, serial or shared-memory I/O.
"""
import ast
from pathlib import Path
import types
import numpy as np
from scipy.spatial.transform import Rotation


def load_estimator_source(path):
    """Evaluate the saved AOT equations without compiling/importing ARM binaries."""
    path = Path(path)
    tree = ast.parse(path.read_text(), filename=str(path))
    kept = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == 'numba.pycc':
            continue
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'cc' for t in node.targets):
            continue
        if isinstance(node, ast.If) and '__name__' in ast.unparse(node.test):
            continue
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = [d for d in node.decorator_list if not ast.unparse(d).startswith('cc.export')]
        kept.append(node)
    tree.body = kept
    namespace = {'__name__': '_offline_' + path.stem}
    exec(compile(ast.fix_missing_locations(tree), str(path), 'exec'), namespace)
    return types.SimpleNamespace(**namespace)


class BinaryContactFilter:
    def __init__(self, samples=2):
        self.samples = samples
        self.value = np.zeros(4, dtype=bool)
        self.count = np.zeros(4, dtype=int)

    def update(self, raw):
        raw = np.asarray(raw, dtype=bool)
        different = raw != self.value
        self.count = np.where(different, self.count + 1, 0)
        change = self.count >= self.samples
        self.value[change] = raw[change]
        self.count[change] = 0
        return self.value.copy()


class NativeSensorEstimator:
    fields = {'timestamp_s', 'joint_positions', 'joint_velocities',
              'imu_ang_rate', 'imu_acceleration', 'foot_switches'}

    def __init__(self, repo, kin, contact_point='ankle', moving_orientation_gain=.001, velocity_lead=0.,run_translation_kf=True,
                 imu_calibrate=False,velocity_smoothing_tau=0.,compiled_filters=False):
        directory = Path(repo) / 'Library/STATE_ESTIMATION'
        if compiled_filters:
            import importlib
            self.orientation=importlib.import_module('Library.STATE_ESTIMATION.BRUCE_orientation')
        else:self.orientation = load_estimator_source(directory / 'BRUCE_ORIENTATION_AOT.py')
        self.kf = load_estimator_source(directory / 'BRUCE_ESTIMATION_KF_AOT.py')
        self.kin = kin
        self.R = np.eye(3)
        self.gyro = np.zeros(3)
        self.position = self.velocity = self.acceleration = None
        self.bias = np.zeros(3)
        self.covariance = np.eye(15) * 1e-2
        self.contact_count = np.zeros(2)
        self.switch_filter = BinaryContactFilter()
        self.last_timestamp = None
        self.calls = 0
        self.contact_point = contact_point
        self.moving_orientation_gain = moving_orientation_gain
        self.previous_pivot = None
        self.velocity_lead = velocity_lead
        self.previous_measured_velocity = None
        self.run_translation_kf=run_translation_kf
        self.smoothed_velocity=None;self.velocity_smoothing_tau=velocity_smoothing_tau
        self.calibration=None
        if imu_calibrate:
            from native_stationary_imu_calibration import StationaryIMUCalibration
            self.calibration=StationaryIMUCalibration()

    def update(self, packet, moving=False):
        if set(packet) != self.fields:
            raise ValueError('Estimator accepts sensor fields only: ' + ','.join(sorted(self.fields)))
        for key, size in (('joint_positions', 10), ('joint_velocities', 10),
                          ('imu_ang_rate', 3), ('imu_acceleration', 3), ('foot_switches', 4)):
            value = np.asarray(packet[key])
            if value.shape != (size,) or not np.isfinite(value).all():
                raise ValueError('Invalid sensor field: ' + key)
        if not np.isin(packet['foot_switches'],[0,1]).all():
            raise ValueError('Invalid contact bits')
        timestamp = float(packet['timestamp_s'])
        if not np.isfinite(timestamp) or (self.last_timestamp is not None and
                abs(timestamp - self.last_timestamp - .002) > 1e-7):
            raise ValueError('KF requires one fresh 2 ms sensor packet per update')
        self.last_timestamp = timestamp
        if self.calibration is not None:packet=self.calibration.update(packet,self.R,moving)
        self.last_sensor_packet=packet
        q = np.asarray(packet['joint_positions'])
        dq = np.asarray(packet['joint_velocities'])
        if self.previous_measured_velocity is not None:
            correction=np.clip(.9**2/(1-.9**2)*(dq-self.previous_measured_velocity),-1.,1.)
            corrected_dq=dq+self.velocity_lead*correction
        else:corrected_dq=dq
        self.previous_measured_velocity=dq.copy()
        dq=corrected_dq
        if self.smoothed_velocity is None:self.smoothed_velocity=dq.copy()
        if self.velocity_smoothing_tau>0:
            self.smoothed_velocity+=.002/(self.velocity_smoothing_tau+.002)*(dq-self.smoothed_velocity)
            dq=self.smoothed_velocity.copy()
        fk = self.kin.legFK(*q, *dq)
        self.last_fk=fk;self.last_native_velocity=dq.copy()
        ankles = np.array([fk[8], fk[25]])
        ankle_velocity = np.array([fk[9], fk[26]])
        switches = self.switch_filter.update(packet['foot_switches'])
        contacts = switches.reshape(2, 2).any(axis=1)
        self.contact_count = np.where(contacts, self.contact_count + 1, 0.)
        previous_R = self.R.copy()
        if np.linalg.norm(packet['imu_acceleration'])<.1:
            # A valid near-freefall IMU packet has almost zero specific force;
            # it supplies no gravity direction. Propagate the gyro instead of
            # normalizing a zero vector in the saved orientation equations.
            self.R=self.R@Rotation.from_rotvec(self.gyro*.002).as_matrix()
            self.gyro=np.asarray(packet['imu_ang_rate']).copy()
        else:
            self.R, self.gyro = self.orientation.run(self.R, self.gyro,
                np.asarray(packet['imu_ang_rate']), np.asarray(packet['imu_acceleration']),
                9.81, self.moving_orientation_gain if moving else .002)
        if self.position is None:
            # Calibrated level-standing frame, obtained from the measured leg
            # angles and the model floor. Never initialize from simulation pose.
            self.position = -ankles.mean(axis=0)
            self.position[2] = -min(fk[i][2] for i in (0, 4, 17, 21))
            self.velocity = np.zeros(3)
            self.acceleration = np.zeros(3)
            self.anchors = self.position + ankles
            self.world_ankles = self.anchors.copy()
        points=ankles.copy();point_velocity=ankle_velocity.copy()
        if self.contact_point=='switch':
            pivot=[]
            for k,start in enumerate((0,17)):
                selected=[start+4*j for j in range(2) if switches[2*k+j]]
                pivot.append(tuple(selected))
                if selected:
                    points[k]=np.mean([fk[j] for j in selected],axis=0)
                    point_velocity[k]=np.mean([fk[j+1] for j in selected],axis=0)
                if self.previous_pivot is None or pivot[k]!=self.previous_pivot[k]:
                    # A rolling foot changes its no-slip pivot. Reset the KF
                    # contact anchor at the estimated new point, using no force
                    # or world-position measurement.
                    if contacts[k]:self.contact_count[k]=1
            self.previous_pivot=pivot
            self.world_ankles=(self.R@points.T).T+self.position
        if self.run_translation_kf:
            result = self.kf.run(previous_R, self.gyro, self.position, self.velocity,
                self.acceleration, self.bias, *self.anchors, self.covariance,
                *points, *point_velocity, *self.world_ankles,
                self.R, self.gyro, np.asarray(packet['imu_acceleration']), self.contact_count, 9.81)
            (R, gyro, self.position, self.velocity, self.acceleration, self.bias,
             right_anchor, left_anchor, self.covariance, _, _) = result
            self.anchors = np.array([right_anchor, left_anchor])
        else:R,gyro=self.R,self.gyro
        self.world_ankles = (R @ points.T).T + self.position
        from native_coordinate_kernels import native_to_urdf_state
        urdf_q,urdf_dq=native_to_urdf_state(q,dq)
        quat = Rotation.from_matrix(R).as_quat()
        self.calls += 1
        return dict(base_pos=self.position.copy(), base_vel=self.velocity.copy(),
            base_quat=np.r_[quat[3], quat[:3]], base_ang=R @ gyro,
            base_acc=R@np.asarray(packet['imu_acceleration'])-np.array([0.,0.,9.81]),
            dof_pos=np.r_[np.zeros(6), urdf_q], dof_vel=np.r_[np.zeros(6), urdf_dq],
            contact=contacts, foot_switches=switches)


def support_ready(estimated, expected_dcm, omega, support, lifting, target_ankle_z):
    """Kinematic/contact phase gate; does not claim to measure load fraction."""
    error = estimated['com_position'][:2] + estimated['com_velocity'][:2] / omega - expected_dcm[:2]
    contact = np.asarray(estimated['foot_contacts']).reshape(2, 2).any(axis=1)[support]
    if lifting:
        ready = contact and abs(error[1]) < .004 and abs(error[0]) < .025
    else:
        side = ('right', 'left')[support]
        ready = contact and abs(estimated[side + '_ankle_position'][2] - target_ankle_z) < .015
    return bool(ready), error
