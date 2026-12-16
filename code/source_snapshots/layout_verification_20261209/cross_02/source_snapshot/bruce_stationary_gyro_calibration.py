"""Causal gyro-only bias calibration during the existing initial stance."""
import numpy as np


class StationaryGyroCalibration:
    def __init__(self):
        self.gyro_sum = np.zeros(3)
        self.samples = 0
        self.bias = None
        self.applied_packets = 0

    def update(self, packet, rotation, moving):
        timestamp = float(packet['timestamp_s'])
        gyro = np.asarray(packet['imu_ang_rate'])
        accel = np.asarray(packet['imu_acceleration'])
        stable = (not moving and 1.0 <= timestamp <= 1.9
            and np.asarray(packet['foot_switches']).reshape(2, 2).any(1).all()
            and np.max(np.abs(packet['joint_velocities'])) < .02
            and np.linalg.norm(gyro) < .005
            and abs(np.linalg.norm(accel) - 9.81) < .1)
        if stable and self.bias is None:
            self.gyro_sum += gyro
            self.samples += 1
        if self.bias is None and self.samples >= 100 and timestamp >= 1.95:
            self.bias = self.gyro_sum / self.samples
        result = {k: np.array(v, copy=True) if k != 'timestamp_s' else v for k, v in packet.items()}
        if self.bias is not None:
            result['imu_ang_rate'] = gyro - self.bias
            self.applied_packets += 1
        return result

    def diagnostics(self):
        return dict(samples=self.samples, applied=self.bias is not None, applied_packets=self.applied_packets,
            gyro_bias_rad_s=(self.gyro_sum / max(1, self.samples)).tolist(),
            collection_window_s=[1.0, 1.9], minimum_samples=100,
            accelerometer_bias_corrected=False, simulator_truth_used=False,
            limitation='Stationary encoders and dual-foot switches cannot exclude externally imposed rigid-body motion; simulation-only validation')
