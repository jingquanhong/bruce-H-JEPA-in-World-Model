"""Stitch existing model-only push, flight and impact outputs into an audit.

No motor, network, shared-memory or hardware I/O. A numerical audit alone
cannot validate a jump, and failure is not proof that all jumps are infeasible.
"""
import json
from pathlib import Path
import numpy as np
from integrate_push_research import run
from contact_geometry_gate import contact_plane_screen

ROOT = Path(__file__).resolve().parent


def main():
    flight = json.loads((ROOT / 'flight-grid-best-research.json').read_text())
    impact = json.loads((ROOT / 'impact-grid-best-research.json').read_text())
    cfg = flight['push_configuration']
    push = run(cfg['accel_m_s2'], cfg['push_s'], cfg['taper_s'], .001,
               initial_depth_m=cfg['depth_m'],
               body_damping_weight=cfg['body_damping_weight'],
               angular_momentum_weight=cfg['angular_momentum_weight'])
    if not push['samples']:
        raise RuntimeError('No push samples')
    case = flight['cases'][0]
    first, last = case['samples'][0], case['samples'][-1]
    first_touch_geometry = contact_plane_screen(last['foot_heights_m'], range(4))
    pend = push['samples'][-1]
    q_gap = float(np.max(np.abs(np.array(pend['model_configuration']) -
                                np.array(first['model_configuration']))))
    v_gap = float(np.max(np.abs(np.array(pend['model_velocity']) -
                                np.array(first['model_velocity']))))
    stick = next(c for c in impact['cases'] if c['impact_contact_assumption'] == 'first_point')
    sliding = next(c for c in impact['cases'] if c['impact_contact_assumption'] == 'first_point_sliding')
    checks = {
        'push_integrator_completed': push['status'] == 'INTEGRATED_MODEL_ONLY',
        'push_to_flight_configuration_continuity_1e-8': q_gap < 1e-8,
        'push_to_flight_velocity_continuity_1e-8': v_gap < 1e-8,
        'model_both_feet_over_1mm': case['achieved_both_feet_over_1mm'],
        'four_point_first_touch_geometry_compatible_0_1mm': first_touch_geometry['compatible_with_first_touch_plane'],
        'first_contact_sticking_model_solved': stick['solver_status'] == 'solved',
        # None of these has evidence from hardware or a full simulation.
        'controlled_landing_recovery_verified': False,
        'physical_motor_dynamics_and_thermal_verified': False,
        'flight_contact_detection_verified_on_real_motion': False,
    }
    report = {
        'status': 'NOT_READY_FOR_HARDWARE',
        'checks': checks,
        'push_flight_configuration_max_abs_gap': q_gap,
        'push_flight_velocity_max_abs_gap': v_gap,
        'push_end_normal_force_n': pend['ground_normal_force_N'],
        'push_end_com_vertical_speed_m_s': pend['com_vz_m_s'],
        'flight_end_reason': case['ending'],
        'flight_end_tilt_deg': last['body_tilt_deg'],
        'first_touch_four_point_geometry': first_touch_geometry,
        'first_contact_sticking_solver': stick['solver_status'],
        'first_contact_sliding_solver': sliding['solver_status'],
        'sliding_postimpact_contact_velocities_m_s': sliding.get('postimpact_contact_velocities_m_s'),
        'hardware_io': False,
        'physical_jump_validated': False,
        'limitations': [
            'Four simultaneous points require a single first-touch level plane; a solved QP alone is insufficient.',
            'Rigid approximate contacts and unmeasured mass, inertia and friction.',
            'Impact is a single mathematical snapshot, not landing control.',
            'Joint torque-speed, impact duration, actuator delay, temperature and compliance not modeled.',
            'Numerical agreement only audits one candidate; neither success nor failure generalizes.',
        ],
    }
    (ROOT / 'jump-offline-acceptance-20261117.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
