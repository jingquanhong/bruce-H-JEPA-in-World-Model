"""Observed recovery readiness and stationary IMU correction between steps."""

from tools.project_paths import relocate as relocate_recorded_paths
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import bruce_receding_detour as base
import imu_motion_gate
import native_stationary_imu_calibration as calibration
from bruce_stationary_gyro_calibration import StationaryGyroCalibration
from observed_contact_terminal import support_hull

RECOVERY = False


def dcm_support_margin(est, omega):
    bits = np.asarray(est['foot_contacts'], dtype=bool)
    points = np.asarray([est[f'{side}_{part}_position'][:2]
                         for side in ('right', 'left') for part in ('toe', 'heel')])
    hull = support_hull(points[bits])
    if len(hull) < 3:
        return -float('inf')
    dcm = np.asarray(est['com_position'])[:2] + np.asarray(est['com_velocity'])[:2] / omega
    return min(float(np.cross(b-a, dcm-a) / np.linalg.norm(b-a))
               for a, b in zip(hull, np.roll(hull, -1, axis=0)))


class RecoveryMotionGate(imu_motion_gate.SensorMotionGate):
    def moving(self, packet, planned_motion=False):
        # A standing recovery task is not a planned swing. The original sensor
        # thresholds and quiet-duration hysteresis still decide stationarity.
        return super().moving(packet, planned_motion=planned_motion and not RECOVERY)


class RecoveryDetour(base.RecedingDetour):
    def prepare(self, est, **kwargs):
        super().prepare(est, **kwargs)
        with (Path(self.config.out) / 'route_replanning.jsonl').open('a') as f:
            f.write(json.dumps(self.strategy_events[-1]) + '\n')

    def update(self, est, state, clock, **kwargs):
        global RECOVERY
        if not getattr(self.config, 'observed_support_replan', False):
            command = super().update(est, state, clock, **kwargs)
        else:
            if self.plan is not None:
                contacts = np.asarray(est['foot_contacts']).reshape(2, 2).any(1)
                settled = (self.plan_clock >= self.plan.ends[3] + 1. and contacts.all()
                    and np.linalg.norm(est['com_velocity'][:2]) < .035
                    and est['body_rot_matrix'][2, 2] > .995
                    and dcm_support_margin(est, self.plan.omega) >= .004)
                self.ready_since = clock if settled and self.ready_since is None else self.ready_since if settled else None
                if not self.done and self.ready_since is not None and clock - self.ready_since >= .25:
                    self.stage += 1
                    self.plan = self.landing = self.terminal = self.ready_since = None
                    self.plan_clock = self.gate_wait = 0.
                    self.gate_passed.clear()
                    self.gate_fault = False
                    self.prepare(est)
                self.plan.causal_launch = dict(com=est['com_position'] - self.reference_origin,
                    velocity=est['com_velocity'].copy(), support=est['left_foot_position'] - self.reference_origin, clock=clock)
            command = base.NativeCrossingTasks.update(self, est, state, clock, **kwargs)
            if self.plan is not None:
                if self.terminal is not None and int(command['phase'][0]) == 0:
                    if self.recovery is None:
                        self.recovery = base.ObservedContactTerminal(self.plan.omega,
                            self.route_height - self.reference_origin[2], self.config.stand_forward)
                    c, v, a = self.recovery.sample(clock, est, self.reference_origin)
                    command['com_position'] = c + self.reference_origin
                    command['com_velocity'], self.last_correction = base.corrected_com_velocity(
                        (4, c, v, a), est['com_position'] - self.reference_origin, 0, est['body_rot_matrix'])
                for side, start, end in [('left', self.plan.ends[0], self.plan.ends[1]),
                                         ('right', self.plan.ends[2], self.plan.ends[3])]:
                    duration = (end - start) * .25
                    u = float(np.clip((self.plan_clock - (end - duration)) / duration, 0, 1))
                    command[side + '_foot_position'][2] -= .003 * base.minjerk(u)
                    command[side + '_foot_velocity'][2] -= .003 * 30 * u*u * (1-u)**2 / duration
        RECOVERY = bool(self.plan is not None and self.terminal is not None
                        and self.plan_clock >= self.plan.ends[3] + .3 and int(command['phase'][0]) == 0)
        if self.plan is not None and clock >= getattr(self, 'telemetry_due', 0.):
            margin = dcm_support_margin(est, self.plan.omega)
            with (Path(self.config.out) / 'route_telemetry.jsonl').open('a') as f:
                f.write(json.dumps(dict(clock=clock, stage=self.stage, phase=int(command['phase'][0]),
                    plan_clock=self.plan_clock, recovery=RECOVERY, done=self.done,
                    dcm_margin_m=margin if np.isfinite(margin) else None,
                    com=est['com_position'].tolist(), velocity=est['com_velocity'].tolist(),
                    ready_since=self.ready_since)) + '\n')
            self.telemetry_due = clock + 1.
        return command


if __name__ == '__main__':
    out = Path(sys.argv[sys.argv.index('--out') + 1])
    originals = (base.RecedingDetour, calibration.StationaryIMUCalibration, imu_motion_gate.SensorMotionGate)
    base.RecedingDetour = RecoveryDetour
    calibration.StationaryIMUCalibration = StationaryGyroCalibration
    imu_motion_gate.SensorMotionGate = RecoveryMotionGate
    try:
        base.main()
    finally:
        base.RecedingDetour, calibration.StationaryIMUCalibration, imu_motion_gate.SensorMotionGate = originals
        path = out / 'result.json'
        if path.exists():
            value = relocate_recorded_paths(json.loads(path.read_text()))
            value['strategy']['recovery_aware_stationary_imu'] = True
            value['strategy']['observed_support_readiness'] = value['arguments'].get('observed_support_replan', False)
            for source in [Path(__file__), Path(__file__).with_name('bruce_stationary_gyro_calibration.py')]:
                value['source_sha256'][str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
                (out / 'source_snapshot' / source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(value, indent=2) + '\n')
