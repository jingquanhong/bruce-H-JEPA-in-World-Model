"""Offline-only landing transition exploration of a few candidate weights.

This does not control a robot or modify existing simulation files. It uses a
model with unmeasured mass, friction and inertia. Scores are research metrics,
not a prediction of real stability or a hardware go/no-go criterion.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def main():
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    cases = []
    best = None
    with tempfile.TemporaryDirectory(prefix='jump-transition-research-') as tmp:
        flight_path = Path(tmp) / 'flight.json'
        impact_path = Path(tmp) / 'impact.json'
        for momentum in (0, 10, 20, 30, 40, 50):
            for weight in (.002, .004, .008, .016, .03):
                for offset in (.003, .005, .007, .009):
                    down_speed = .05
                    cmd = [sys.executable, str(ROOT / 'flight_foot_placement_level_research.py'),
                           '--push-accel', '3', '--push-time', '.12147', '--taper', '.04',
                           '--depth', '.03', '--flight-period', '.0404', '--heights', '.002',
                           '--landing-speed', str(down_speed), '--body-weight', str(weight),
                           '--push-momentum-weight', str(momentum), '--forward-target-m', str(offset), '--out', str(flight_path)]
                    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
                    info = {'momentum_weight': momentum, 'orientation_weight': weight, 'forward_target_m': offset,
                            'nominal_foot_down_speed_m_s': down_speed}
                    if proc.returncode:
                        info['failure'] = 'flight script failed: ' + proc.stderr[-300:]
                        cases.append(info)
                        continue
                    flight = json.loads(flight_path.read_text())
                    case = flight['cases'][0]
                    info.update(ending=case['ending'], cleared_1mm=case['achieved_both_feet_over_1mm'],
                                max_tilt_deg=max(r['body_tilt_deg'] for r in case['samples']))
                    if case['ending'] and 'reached floor' in case['ending']['reason']:
                        proc = subprocess.run([sys.executable, str(ROOT / 'landing_impulse_research.py'),
                                               '--flight', str(flight_path), '--out', str(impact_path)],
                                              env=env, capture_output=True, text=True)
                        if proc.returncode:
                            info['failure'] = 'impact script failed: ' + proc.stderr[-300:]
                        else:
                            impact = json.loads(impact_path.read_text())
                            stick = next(c for c in impact['cases'] if c['impact_contact_assumption'] == 'first_point')
                            slip = next(c for c in impact['cases'] if c['impact_contact_assumption'] == 'first_point_sliding')
                            info.update(sticking=stick['solver_status'], sliding=slip['solver_status'])
                            if slip['solver_status'] == 'solved':
                                vx, vy, _ = slip['postimpact_contact_velocities_m_s'][0]
                                info['postimpact_slip_speed_m_s'] = (vx * vx + vy * vy) ** .5
                                omega = slip['postimpact_model_velocity'][3:6]
                                info['postimpact_body_ang_speed_rad_s'] = sum(x*x for x in omega)**.5
                                # Only ranks this grid; not a robot safety measure.
                                score = info['postimpact_slip_speed_m_s'] + .1*info['postimpact_body_ang_speed_rad_s'] + .02*info['max_tilt_deg']
                                if best is None or score < best[0]:
                                    best = (score, flight, impact, dict(info))
                    cases.append(info)
    report = {'status': 'MODEL_ONLY_NOT_READY_FOR_HARDWARE', 'cases': cases,
              'best_heuristic_grid_case': best[3] if best else None,
              'physical_jump_validated': False, 'hardware_actuation': False,
              'limitations': ['One assumed nominal robot and a narrow parameter grid.',
                              'Ideal rigid impact snapshot, no realistic compliance or landing recovery.',
                              'No actuator speed, thermal, contact sensing or command latency model.',
                              'Lower heuristic score does not establish real stability.']}
    (ROOT / 'level-ground-search-20261117.json').write_text(json.dumps(report, indent=2))
    if best:
        (ROOT / 'level-ground-flight-best-20261117.json').write_text(json.dumps(best[1], indent=2))
        (ROOT / 'level-ground-impact-best-20261117.json').write_text(json.dumps(best[2], indent=2))
    print(json.dumps({'count': len(cases), 'best': report['best_heuristic_grid_case'],
                      'sticking_solved': sum(c.get('sticking') == 'solved' for c in cases),
                      'failures': sum('failure' in c for c in cases)}, indent=2))


if __name__ == '__main__':
    main()
