"""Require a measured planar capture state before the forward second swing."""

from tools.project_paths import relocate as relocate_recorded_paths
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import bruce_recovery_replanning as recovery
import native_sensor_estimator as sensors

FORWARD_ACTIVE = False


class PlanarCaptureDetour(recovery.RecoveryDetour):
    def prepare(self, est, **kwargs):
        global FORWARD_ACTIVE
        super().prepare(est, **kwargs)
        self.plan.planar_forward_capture = self.strategy_events[-1]['kind'] == 'forward'
        self.plan.forward_capture_margin = float(getattr(self.config, 'forward_capture_margin', .02))
        FORWARD_ACTIVE = self.plan.planar_forward_capture


def main():
    base = recovery.base
    sample = base.nt.continuous_sample
    original_guard = sensors.support_ready
    original_tasks = base.RecedingDetour
    original_gate = recovery.imu_motion_gate.SensorMotionGate
    original_calibration = recovery.calibration.StationaryIMUCalibration

    def reference(plan, t):
        ref = sample(plan, t)
        if not getattr(plan, 'planar_forward_capture', False) or not hasattr(plan, 'causal_launch'):
            return ref
        launch = plan.causal_launch
        ref = list(ref)
        for index in (1, 2, 3):
            ref[index] = ref[index].copy()
        w = plan.omega
        if abs(t - plan.ends[2]) < 1e-6:
            terminal_dcm = plan.feet2[0, :2] + [plan.forward_capture_margin, plan.launch_margin]
            expected = launch['support'][:2] + (terminal_dcm - launch['support'][:2]) * np.exp(-w * plan.second_swing)
            ref[2][:2] = w * (expected - ref[1][:2])
        if ref[0] == 3:
            if not hasattr(plan, 'second_launch'):
                plan.second_launch = dict(launch, t=t)
            launch = plan.second_launch
            elapsed = max(0., t - launch['t'])
            offset = launch['com'][:2] - launch['support'][:2]
            velocity = launch['velocity'][:2]
            ref[1][:2] = launch['support'][:2] + offset * np.cosh(w*elapsed) + velocity/w * np.sinh(w*elapsed)
            ref[2][:2] = w * offset * np.sinh(w*elapsed) + velocity * np.cosh(w*elapsed)
            ref[3][:2] = w*w * (ref[1][:2] - launch['support'][:2])
        return ref

    def capture_guard(est, expected, w, support, lifting, z):
        ready, error = original_guard(est, expected, w, support, lifting, z)
        if FORWARD_ACTIVE and support == 1 and lifting:
            ready = ready and abs(error[0]) < .003
        return bool(ready), error

    base.nt.continuous_sample = reference
    sensors.support_ready = capture_guard
    base.RecedingDetour = PlanarCaptureDetour
    recovery.imu_motion_gate.SensorMotionGate = recovery.RecoveryMotionGate
    recovery.calibration.StationaryIMUCalibration = recovery.StationaryGyroCalibration
    out = Path(sys.argv[sys.argv.index('--out') + 1])
    try:
        base.main()
    finally:
        base.nt.continuous_sample = sample
        sensors.support_ready = original_guard
        base.RecedingDetour = original_tasks
        recovery.imu_motion_gate.SensorMotionGate = original_gate
        recovery.calibration.StationaryIMUCalibration = original_calibration
        path = out / 'result.json'
        if path.exists():
            value = relocate_recorded_paths(json.loads(path.read_text()))
            value['strategy'].update(planar_measured_second_swing=True,
                forward_second_lift_dcm_tolerance_m=.003, recovery_aware_stationary_imu=True)
            for source in [Path(__file__), Path(recovery.__file__), Path(__file__).with_name('bruce_stationary_gyro_calibration.py')]:
                value['source_sha256'][str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
                (out / 'source_snapshot' / source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    main()
