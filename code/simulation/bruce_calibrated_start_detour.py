"""Complete causal gyro calibration before launching the short-forward gait."""

from tools.project_paths import relocate as relocate_recorded_paths
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import bruce_short_forward_detour as short
from bruce_stationary_gyro_calibration import StationaryGyroCalibration


class PreparedGyroCalibration(StationaryGyroCalibration):
    def update(self, packet, rotation, moving):
        t = float(packet['timestamp_s'])
        gyro = np.asarray(packet['imu_ang_rate'])
        accel = np.asarray(packet['imu_acceleration'])
        stable = (not moving and 1.4 <= t <= 2.6
            and np.asarray(packet['foot_switches']).reshape(2, 2).any(1).all()
            and np.max(np.abs(packet['joint_velocities'])) < .02
            and np.linalg.norm(gyro) < .005 and abs(np.linalg.norm(accel)-9.81) < .1)
        if stable and self.bias is None:
            self.gyro_sum += gyro
            self.samples += 1
        if self.bias is None and self.samples >= 100 and t >= 2.65:
            self.bias = self.gyro_sum/self.samples
        result = {k:np.array(v, copy=True) if k != 'timestamp_s' else v for k,v in packet.items()}
        if self.bias is not None:
            result['imu_ang_rate'] = gyro-self.bias
            self.applied_packets += 1
        return result

    def diagnostics(self):
        result = super().diagnostics()
        result.update(collection_window_s=[1.4,2.6], freeze_after_s=2.65,
            first_plan_not_before_s=2.7, original_stationarity_thresholds_unchanged=True)
        return result


class PreparedStartDetour(short.ShortForwardDetour):
    def prepare(self, est, **kwargs):
        if float(est['time_stamp'][0])-.6 < 2.7-1e-8:
            return
        return super().prepare(est, **kwargs)


if __name__ == '__main__':
    planar = short.planar
    original_task, original_calibration = planar.PlanarCaptureDetour, planar.recovery.StationaryGyroCalibration
    planar.PlanarCaptureDetour = PreparedStartDetour
    planar.recovery.StationaryGyroCalibration = PreparedGyroCalibration
    out = Path(sys.argv[sys.argv.index('--out')+1])
    try:
        planar.main()
    finally:
        planar.PlanarCaptureDetour, planar.recovery.StationaryGyroCalibration = original_task, original_calibration
        path = out/'result.json'
        if path.exists():
            value = relocate_recorded_paths(json.loads(path.read_text()))
            value['strategy'].update(short_forward_increment_m=.04, initial_stance_duration_s=2.7)
            for source in (Path(__file__), Path(short.__file__)):
                value['source_sha256'][str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
                (out/'source_snapshot'/source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(value,indent=2)+'\n')
