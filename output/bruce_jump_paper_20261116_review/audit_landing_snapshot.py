"""Read-only offline audit of saved model jump/landing results.

Does not import Pinocchio, OSQP, motor control, network or BEAR libraries.
Never authorizes or invokes hardware motion. Archived source files are not
recomputed and remain historical records.
"""
import argparse
import json
import math
from pathlib import Path
from contact_geometry_gate import contact_plane_screen

ROOT = Path(__file__).resolve().parent


def evaluate(flight, impact, recovery):
    flight_cases = flight.get('cases', [])
    if not flight_cases or not flight_cases[0].get('samples'):
        raise ValueError('Expected a complete flight case with samples')
    flight_last = flight_cases[0]['samples'][-1]
    screen = contact_plane_screen(flight_last['foot_heights_m'], range(4))
    cases = impact.get('cases', [])
    four = next((x for x in cases if x.get('impact_contact_assumption') == 'four_points'), None)
    if four is None:
        raise ValueError('Four-point impact assumption missing')
    recovery_cases = recovery.get('cases', [])
    if not recovery_cases:
        raise ValueError('Landing recovery cases missing')
    angular = four.get('postimpact_model_velocity', [None] * 6)[3:6]
    omega_rad_s = None
    if len(angular) == 3 and all(isinstance(v,(float,int)) and math.isfinite(v) for v in angular):
        omega_rad_s = math.sqrt(sum(v*v for v in angular))
    summaries=[]
    for c in recovery_cases:
        rows=c.get('rows',[])
        initial = rows[0] if rows else None
        last = rows[-1] if rows else None
        summaries.append({
            'requested_acceleration_m_s2': c.get('target_acceleration_m_s2'),
            'archived_model_stable_for_100ms': c.get('model_stable_for_100ms', False),
            'archived_failure': c.get('failure'),
            'first_sample_tilt_deg': initial.get('body_tilt_deg') if initial else None,
            'last_sample_tilt_deg': last.get('body_tilt_deg') if last else None,
            'last_sample_time_s': last.get('time_s') if last else None,
        })
    issues=[]
    if not screen['compatible_with_first_touch_plane']:
        issues.append('Archived four-point impact assumes simultaneous rigid contact despite unequal first-touch heights')
    if any(not x['archived_model_stable_for_100ms'] for x in summaries):
        issues.append('Archived standing-recovery model candidate did not achieve 100 ms stable recovery')
    if four.get('solver_status') == 'solved' and not screen['compatible_with_first_touch_plane']:
        issues.append('A numerically solved four-point impulse is not a geometrically admissible first-touch impulse')
    return {
        'status': 'NOT_READY_FOR_HARDWARE',
        'hardware_io': False,
        'physical_jump_validated': False,
        'four_point_first_touch_screen': screen,
        'archived_four_point_solver_status': four.get('solver_status'),
        'archived_four_point_postimpact_body_angular_speed_rad_s': omega_rad_s,
        'recovery_cases': summaries,
        'issues': issues,
        'limitations': [
            'Uses historical model results, not a rerun of the dynamics solver',
            'First-touch level plane is assumed from the minimum model height, not a measured floor',
            'Even geometrically aligned feet do not prove real contact or landing controllability',
            'Motor speed/torque, latency, friction, thermal status and impact compliance remain unverified',
        ],
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flight', type=Path, default=ROOT/'level-ground-flight-best-20261117.json')
    parser.add_argument('--impact', type=Path, default=ROOT/'level-ground-impact-best-20261117.json')
    parser.add_argument('--recovery', type=Path, default=ROOT/'landing-recovery-level-ground-20261117.json')
    parser.add_argument('--out', type=Path, default=ROOT/'landing-snapshot-audit-reviewed.json')
    args=parser.parse_args()
    report=evaluate(json.loads(args.flight.read_text()), json.loads(args.impact.read_text()), json.loads(args.recovery.read_text()))
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='limitations'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
